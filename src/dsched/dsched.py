#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Async DSL Scheduler (Token-Budget GPU Batching)
================================================================================
This file is a "merged runnable" version of your original async_dsl_scheduler,
extended with vLLM-style token-budget batching for GPU compute.

Key changes vs. the original file:
- GPU compute is no longer a single "compute task". Instead we submit a GPU_BATCH
  containing a list of compute_token work-items, with a fixed token_budget
  (e.g., 2048 tokens).
- compute_token kinds:
    - MISS_CHUNK        : mandatory compute for a prefix chunk (meta kind == COMPUTE)
    - RECOMPUTE_CHUNK   : convert an SSD IO chunk into compute (meta kind == IO)
    - PREFILL           : post-prefix prompt prefill (variable token count chosen by policy)
    - DECODE            : 1 token per step per request, until decode_target reached
- Policy interface now returns:
    (io_task_or_None, token_tasks_or_None)
  where token_tasks_or_None is a list[compute_token] (all with num_of_tokens=int).

Arrival times:
- Not hard-coded to 0.0; run_to_completion supports future arrivals by jumping
  to the next arrival event when queues are empty.

Dependencies:
- Prefix chunk dependencies are enforced exactly as before:
  to compute/recompute chunk i, chunks 0..i-1 must be completed.
- PREFILL/DECODE are available only after all prefix chunks completed.

NOTE:
- This is a simulation framework: SerialQueue models a serial device with an
  inflight window (submit now, actual start time may be in the future).
"""

from __future__ import annotations

import logging
from collections import deque
from typing import List, Dict, Optional, Tuple, Any, Callable, Union
from abc import ABC, abstractmethod

# Use vLLM's logger if available, otherwise fall back to standard logging
# Use vllm.dsched.* prefix so logs inherit vLLM's logging configuration
try:
    from vllm.logger import init_logger
    logger = init_logger("vllm.dsched.dsched")
except ImportError:
    logger = logging.getLogger(__name__)

# Optional import (kept for compatibility with your environment).
# If missing, we provide trivial placeholders so the file can still run.
try:
    from kv_cache_loading_model import (
        CHUNK_SIZE_K,
        io_time_ssd_ms,
        io_time_cpu_ms,
        recompute_time_ms,
    )
except Exception:  # pragma: no cover
    CHUNK_SIZE_K = 1

    def io_time_ssd_ms(n_tokens: int) -> float:
        return float(n_tokens)

    def io_time_cpu_ms(n_tokens: int) -> float:
        return float(n_tokens)

    def recompute_time_ms(n_tokens: int) -> float:
        return float(n_tokens)


# =============================================================================
# GPU Memory tracking constants
# =============================================================================
GPU_PAGE_SIZE_TOKENS = 16  # tokens per page (page-aligned allocation)
GPU_TOKEN_SIZE_KB = 56     # KB per token (configurable)
GPU_PAGE_SIZE_KB = GPU_PAGE_SIZE_TOKENS * GPU_TOKEN_SIZE_KB  # 896 KB per page


# =============================================================================
# Part 1: DSL Query class (Q)
# =============================================================================
class Q:
    """Chainable query DSL for lists of dict tasks."""

    def __init__(self, tasks):
        self._tasks = list(tasks)

    def filter_by(self, pred: Callable[[dict], bool]) -> "Q":
        return Q([t for t in self._tasks if pred(t)])

    def filter_by_key(self, key: str, value: Any) -> "Q":
        return self.filter_by(lambda t: t.get(key) == value)

    def order_by(self, key_fn: Callable[[dict], Any], asc: bool = True) -> "Q":
        return Q(sorted(self._tasks, key=key_fn, reverse=not asc))

    def order_by_key(self, key: str, asc: bool = True) -> "Q":
        # stable-ish tie breaks
        def k(t):
            return (t.get(key, 0), t.get("req_id", 0), t.get("chunk_index", -1))

        return self.order_by(k, asc=asc)

    def order_by_keys(self, *keys, asc: bool = True) -> "Q":
        return self.order_by(lambda t: tuple(t.get(k, 0) for k in keys), asc=asc)

    def first(self, default=None) -> Optional[dict]:
        return self._tasks[0] if self._tasks else default

    def to_list(self) -> List[dict]:
        return list(self._tasks)

    def __len__(self) -> int:
        return len(self._tasks)

    def __iter__(self):
        return iter(self._tasks)


# =============================================================================
# Part 2: SerialQueue (IO/GPU) with inflight window
# =============================================================================
class SerialQueue:
    """
    Serial device queue with inflight window.
    - Tasks execute serially, but can be submitted ahead (up to max_inflight).
    - start_time = max(now, tail_time)
    - end_time = start_time + duration
    - inter_task_gap: overhead between consecutive tasks (e.g., scheduling latency)
    """

    def __init__(self, max_inflight: int, inter_task_gap: float = 0.0):
        self.max_inflight = int(max_inflight)
        self.inter_task_gap = float(inter_task_gap)
        self.tail_time: float = 0.0
        self.inflight = deque()  # each: {"end_time": float, "payload": dict}

    def free_slots(self) -> int:
        return self.max_inflight - len(self.inflight)

    def can_submit(self) -> bool:
        return self.free_slots() > 0

    def submit(self, now: float, duration: float, payload: dict) -> Tuple[float, float]:
        # Add inter-task gap if there was a previous task
        effective_tail = self.tail_time
        if self.tail_time > 0 and self.inter_task_gap > 0:
            effective_tail = self.tail_time + self.inter_task_gap
        start = max(float(now), effective_tail)
        end = start + float(duration)
        self.tail_time = end
        self.inflight.append({"end_time": end, "payload": payload})
        return start, end

    def poll_completed(self, now: float) -> List[dict]:
        done = []
        while self.inflight and self.inflight[0]["end_time"] <= now:
            done.append(self.inflight.popleft())
        return done

    def queue_wall_time(self, now: float) -> float:
        return max(0.0, self.tail_time - float(now))

    def peek_next_completion(self) -> Optional[float]:
        return self.inflight[0]["end_time"] if self.inflight else None


# =============================================================================
# Part 3: Compute time model (pluggable)
# =============================================================================
class ComputeTimeModel:
    """
    Accurate compute-time model based on prefill mechanism.

    Model for prefill batch:
        T_ms = base_ms + sum_{(S,N)} [ B*N + A*(N*S + N*(N-1)/2) ]

    Where:
      - S: start_token_offset (tokens)
      - N: number of prefill tokens in this segment
      - base_ms: fixed per-batch floor (memory traffic / launch overhead)
      - B: linear per-token cost (ms/token) - MLP/projection
      - A: attention interaction cost (ms/token^2)

    For decode:
        T_ms = decode_base_ms + decode_per_token_ms * batch_size

    Fitted parameters (from real measurements):
      - (0, 2048) -> 136.318 ms
      - (65536, 2048) -> 476.243 ms
      - (0, 8192) -> 581.665 ms
      - (65536, 8192) -> 1908.104 ms
    """

    def __init__(
        self,
        *,
        base_ms: float = 11.0,
        B_ms_per_token: float = 0.0595,
        A_ms_per_token2: float = 2.47e-6,
        decode_base_ms: float = 5.0,
        decode_per_token_ms: float = 0.5,
    ):
        self.base_ms = float(base_ms)
        self.B = float(B_ms_per_token)
        self.A = float(A_ms_per_token2)
        self.decode_base_ms = float(decode_base_ms)
        self.decode_per_token_ms = float(decode_per_token_ms)

    def segment_time(self, kind: str, n_tokens: int, start_offset: int = 0) -> float:
        """
        Estimate time for a single segment.

        Args:
            kind: "PREFILL", "DECODE", "MISS_CHUNK", "RECOMPUTE_CHUNK"
            n_tokens: number of tokens
            start_offset: start token offset (for attention calculation)
        """
        n = int(n_tokens)
        s = int(start_offset)

        if kind == "DECODE":
            # Decode: simpler model, typically 1 token per request
            return self.decode_base_ms + self.decode_per_token_ms * n

        # PREFILL, MISS_CHUNK, RECOMPUTE_CHUNK all use prefill model
        # Linear (MLP/proj) + attention (sum_{i=0..N-1}(S+i))
        attn_tokens = n * s + (n * (n - 1)) / 2.0
        return self.B * n + self.A * attn_tokens

    def batch_time(self, token_tasks: List[dict]) -> float:
        """
        Estimate time for an entire GPU batch.

        Args:
            token_tasks: list of task dicts with keys:
                - kind: "PREFILL", "DECODE", "MISS_CHUNK", "RECOMPUTE_CHUNK"
                - num_of_tokens: int
                - start_token_offset: int
        """
        if not token_tasks:
            return self.base_ms

        total = self.base_ms

        # Separate decode tasks (they have different batching behavior)
        decode_count = 0
        prefill_segments = []  # (start_offset, num_tokens)

        for t in token_tasks:
            kind = t.get("kind", "PREFILL")
            n_tokens = int(t.get("num_of_tokens", 0))
            start_offset = int(t.get("start_token_offset", 0))

            if kind == "DECODE":
                decode_count += 1
            else:
                # PREFILL, MISS_CHUNK, RECOMPUTE_CHUNK
                prefill_segments.append((start_offset, n_tokens))

        # Add decode time (batched together)
        if decode_count > 0:
            total += self.decode_per_token_ms * decode_count

        # Add prefill time for each segment
        for s, n in prefill_segments:
            attn_tokens = n * s + (n * (n - 1)) / 2.0
            total += self.B * n + self.A * attn_tokens

        return total


# Alias for backward compatibility
SimpleComputeTimeModel = ComputeTimeModel


# =============================================================================
# Part 3.5: IO time model
# =============================================================================
class IOTimeModel:
    """
    IO time model based on KV cache size and SSD bandwidth.

    Model:
        data_bytes = n_tokens * kv_bytes_per_token
        io_time_ms = data_bytes / ssd_bandwidth_bytes_per_ms

    For Qwen2.5-7B:
        - num_layers: 28
        - num_kv_heads: 4 (GQA)
        - head_dim: 128
        - dtype: fp16 (2 bytes)
        - KV per token = 2 * num_kv_heads * head_dim * dtype * num_layers
                       = 2 * 4 * 128 * 2 * 28 = 57344 bytes = 56 KB

    Example (256 tokens, 2.2 GB/s SSD):
        data = 256 * 56KB = 14 MB
        io_time = 14MB / 2.2GB/s = 6.21 ms
    """

    def __init__(
        self,
        *,
        # Model architecture (Qwen2.5-7B defaults)
        num_layers: int = 28,
        num_kv_heads: int = 4,
        head_dim: int = 128,
        dtype_bytes: int = 2,  # fp16/bf16
        # SSD parameters
        ssd_bandwidth_gbps: float = 2.2,  # GB/s
    ):
        # KV cache per token (bytes)
        # K and V each: num_kv_heads * head_dim * dtype_bytes * num_layers
        self.kv_bytes_per_token = 2 * num_kv_heads * head_dim * dtype_bytes * num_layers

        # SSD bandwidth in bytes/ms
        self.ssd_bandwidth_bytes_per_ms = ssd_bandwidth_gbps * 1024 * 1024 * 1024 / 1000

    def io_time(self, n_tokens: int) -> float:
        """
        Calculate IO time for loading n_tokens from SSD.

        Args:
            n_tokens: number of tokens to load

        Returns:
            IO time in milliseconds
        """
        data_bytes = int(n_tokens) * self.kv_bytes_per_token
        return data_bytes / self.ssd_bandwidth_bytes_per_ms


# =============================================================================
# Part 4: ScheduleContext (policy-agnostic helpers)
# =============================================================================
class ScheduleContext:
    def __init__(
        self,
        *,
        now: float,
        requests_by_id: Dict[int, dict],
        io_q: SerialQueue,
        gpu_q: SerialQueue,
        io_tasks: List[dict],
        ready_tokens: List[dict],
        token_budget: int,
        compute_time_model: SimpleComputeTimeModel,
        task_db: Optional[Dict[int, dict]] = None,
        cpu_pinned_bytes: int = 0,
        cpu_pin_max_bytes: Optional[int] = None,
    ):
        self.now = float(now)
        self.requests_by_id = requests_by_id
        self.io_q = io_q
        self.gpu_q = gpu_q
        self.io_tasks = io_tasks
        self.ready_tokens = ready_tokens
        self.token_budget = int(token_budget)
        self.compute_time_model = compute_time_model
        self.task_db = task_db or {}
        self.cpu_pinned_bytes = cpu_pinned_bytes
        self.cpu_pin_max_bytes = cpu_pin_max_bytes

    # ---- CPU pin memory helper ----
    def cpu_pin_remaining_bytes(self) -> float:
        """Get remaining CPU pinned memory capacity in bytes."""
        if self.cpu_pin_max_bytes is None:
            return float('inf')
        return max(0, self.cpu_pin_max_bytes - self.cpu_pinned_bytes)

    # ---- request status helpers ----
    def req_arrival_time(self, req_id: int) -> float:
        return float(self.requests_by_id[req_id]["arrival_time"])

    def _prefill_total(self, req: dict) -> int:
        # scheduler precomputes prefill_total/hit_prefix_len; keep fallback.
        if "prefill_total" in req:
            return int(req["prefill_total"])
        hit_prefix_len = int(req.get("hit_prefix_len", 0))
        return max(0, int(req["prompt_len"]) - hit_prefix_len)

    def is_done(self, req_id: int) -> bool:
        req = self.requests_by_id[req_id]
        chunks_done = all(
            c["status"] in ("IO_Completed", "Recom_Completed") for c in req["chunks"]
        )
        if not chunks_done:
            return False

        prefill_total = self._prefill_total(req)
        if int(req.get("prefill_done", 0)) != prefill_total:
            return False
        if int(req.get("prefill_inflight", 0)) != 0:
            return False

        if int(req.get("decode_done", 0)) != int(req["decode_target"]):
            return False
        if int(req.get("decode_inflight", 0)) != 0:
            return False

        return True

    def active_req_ids(self) -> List[int]:
        out = []
        for rid, req in self.requests_by_id.items():
            if float(req["arrival_time"]) <= self.now and (not self.is_done(rid)):
                out.append(int(rid))
        return out

    def order_req_ids(
        self,
        req_ids: List[int],
        mode: Union[str, List[int], Callable] = "fifo",
    ) -> List[int]:
        req_ids = list(req_ids)

        if callable(mode):
            return sorted(req_ids, key=lambda rid: mode(rid, self))

        if isinstance(mode, list):
            rank = {rid: i for i, rid in enumerate(mode)}
            return sorted(
                req_ids,
                key=lambda rid: (rank.get(rid, 10**9), self.req_arrival_time(rid), rid),
            )

        if mode == "fifo":
            return sorted(req_ids, key=lambda rid: (self.req_arrival_time(rid), rid))

        if mode == "reverse_fifo":
            return sorted(req_ids, key=lambda rid: (-self.req_arrival_time(rid), -rid))

        if mode == "sjf":
            return sorted(
                req_ids,
                key=lambda rid: (self.remaining_io_work(rid), self.req_arrival_time(rid), rid),
            )

        raise ValueError(f"Unknown request order mode: {mode}")

    # ---- time slack helpers (same semantics as before; time-based) ----
    def remaining_io_work(self, req_id: int) -> float:
        pending = Q(self.io_tasks).filter_by_key("req_id", req_id).to_list()
        return self.io_q.queue_wall_time(self.now) + sum(
            float(t["predict_io_time"]) for t in pending
        )

    def recompute_budget(self, req_id: int) -> float:
        return max(0.0, self.remaining_io_work(req_id) - self.gpu_q.queue_wall_time(self.now))

    # ---- token helpers ----
    def materialize_prefill(self, prefill_token: dict, n_tokens: int) -> dict:
        assert prefill_token["kind"] == "PREFILL"
        n = min(int(n_tokens), int(prefill_token["max_num_of_tokens"]))
        start_offset = int(prefill_token.get("start_token_offset", 0))
        return {
            **prefill_token,
            "num_of_tokens": n,
            "predict_compute_time": self.compute_time_model.segment_time(
                "PREFILL", n, start_offset=start_offset
            ),
        }

    def predict_batch_compute_time(self, token_tasks: List[dict]) -> float:
        return self.compute_time_model.batch_time(token_tasks)

    def make_recompute_task(self, io_task: dict) -> dict:
        """
        将 IO 任务转换为 RECOMPUTE_CHUNK 任务。

        策略调用此方法主动决定将某个 IO chunk 转为重算。
        """
        return {
            "kind": "RECOMPUTE_CHUNK",
            "req_id": io_task["req_id"],
            "chunk_index": io_task["chunk_index"],
            "start_token_offset": io_task["start_token_offset"],
            "num_of_tokens": io_task["num_of_tokens"],
            "max_num_of_tokens": None,
            "predict_compute_time": self.compute_time_model.segment_time(
                "RECOMPUTE_CHUNK", io_task["num_of_tokens"],
                start_offset=io_task["start_token_offset"]
            ),
        }

    def make_merged_recompute_task(self, io_tasks: List[dict]) -> dict:
        """
        将多个连续 IO 任务合并为一个 RECOMPUTE_CHUNK 任务。

        要求: io_tasks 按 chunk_index 升序排列且连续。
        合并后是一个大的 recompute segment，共享 attention 计算。
        完成后需要通过 merged_chunk_indices 更新所有 chunk 状态。
        """
        assert len(io_tasks) > 0
        if len(io_tasks) == 1:
            return self.make_recompute_task(io_tasks[0])
        total_tokens = sum(int(t["num_of_tokens"]) for t in io_tasks)
        first = io_tasks[0]
        return {
            "kind": "RECOMPUTE_CHUNK",
            "req_id": first["req_id"],
            "chunk_index": first["chunk_index"],
            "start_token_offset": first["start_token_offset"],
            "num_of_tokens": total_tokens,
            "max_num_of_tokens": None,
            "predict_compute_time": self.compute_time_model.segment_time(
                "RECOMPUTE_CHUNK", total_tokens,
                start_offset=first["start_token_offset"]
            ),
            "merged_chunk_indices": [int(t["chunk_index"]) for t in io_tasks],
        }

    def is_recompute_free(
        self, req_id, recompute_tasks: List[dict]
    ) -> bool:
        """判断把这些 IO 任务转为 recompute 是否不会拖延该请求。

        关键路径分析:

            io_after  = remaining_io_work(req_id) - Σ saved_io_time
                        (剩余 IO 时间，减去不再需要加载的 IO 时间)

            gpu_after = gpu_q.queue_wall_time(now) + recompute_cost
                        (GPU 完成当前任务 + 执行 recompute 的时间)

            无副作用 ⟺  io_after > gpu_after

        含义: IO 仍然是关键路径 → recompute 在 GPU 等 IO 的空闲时间内完成。

        Args:
            req_id: 请求 ID
            recompute_tasks: 要 recompute 的 IO 任务列表，需有
                predict_io_time, num_of_tokens, start_token_offset

        Returns:
            True: recompute 无副作用
            False: recompute 会延迟该请求
        """
        io_total = self.remaining_io_work(req_id)
        if io_total <= 0:
            return False

        saved_io_time = sum(
            float(t.get("predict_io_time", 0.0)) for t in recompute_tasks
        )
        io_after = io_total - saved_io_time

        gpu_remaining = self.gpu_q.queue_wall_time(self.now)
        rc_dicts = [
            {
                "kind": "RECOMPUTE_CHUNK",
                "num_of_tokens": int(t.get("num_of_tokens", 0)),
                "start_token_offset": int(t.get("start_token_offset", 0)),
            }
            for t in recompute_tasks
        ]
        recompute_cost = self.predict_batch_compute_time(rc_dicts)
        gpu_after = gpu_remaining + recompute_cost

        return io_after > gpu_after


# =============================================================================
# Part 5: Policy interface + example policies
# =============================================================================
class SchedulingPolicy(ABC):
    name: str = "base_policy"

    @abstractmethod
    def decide(
        self,
        ctx: ScheduleContext,
        io_tasks: List[dict],
        ready_tokens: List[dict],
    ) -> Tuple[Optional[dict], Optional[List[dict]]]:
        """
        Returns:
            (io_task_or_None, token_tasks_or_None)
        token_tasks_or_None: list of compute_token dicts (each with num_of_tokens=int).
        """
        raise NotImplementedError

# 注册
# /opt/lsched/src/dsched/vllm/adapter.py:82

class PolicySingleToken(SchedulingPolicy):
    """
    最简策略：每次只取一个任务。
    IO: 取第一个
    GPU: 取第一个 ready_token
    PREFILL 使用自身 budget 限制（默认 2048）
    """

    name = "single_token"

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        io_pick = Q(io_tasks).first()

        t = Q(ready_tokens).first()
        if t is None:
            return io_pick, None

        if t["kind"] == "PREFILL":
            n = min(t["max_num_of_tokens"], self.budget)
            t = ctx.materialize_prefill(t, n)

        return io_pick, [t]

class PolicyVllmDefaultLMcacheDefault(SchedulingPolicy):
    """
    vLLM 默认调度策略 + LMCache 默认行为（不主动预取）

    模拟 vLLM 原生调度器与 LMCache 默认配置的组合行为：
    - GPU：贪心填充 ready_tokens，尽量用满 token budget
    - PREFILL 支持部分 chunk：如果 budget 不够完整 chunk，用剩余 budget
    - IO 只在 GPU 空闲时提交（不主动预取）

    调度逻辑：
    1. 贪心填充 batch：遍历 ready_tokens，尽量凑满 budget
    2. 如果 budget 用完（batch 已满）→ 只提交 batch，不提交 IO
    3. 如果 budget 未用完但有 IO 可做 → 只提交 IO，不提交 batch
       （GPU 等 IO 完成后再调度，避免浪费小 batch 的计算资源）
    4. 如果 budget 未用完且无 IO → 提交当前 batch（已无更多工作可做）

    与 PolicyVllmDefaultLMCachePrefetch 的区别：
    - 本策略：IO 和 GPU 互斥，不主动预取，GPU 空闲时才做 IO
    - Prefetch：IO 和 GPU 并行，总是同时提交 IO 和 batch
    """

    name = "vllm_default_lmcache_default"

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        # 决策逻辑：
        # - budget 用完 → batch 已满，直接下发（不提交 IO）
        # - budget 未用完 + 有 IO → 优先 IO（等 IO 完成后再凑更大 batch）
        # - budget 未用完 + 无 IO → 下发当前 batch（没有更多工作了）
        budget_full = (budget <= 0)

        if budget_full:
            return (None, batch or None)

        if io_tasks:
            return (io_tasks[0], None)

        return (None, batch or None)


class PolicyVllmDefaultLMcacheDefaultSync(PolicyVllmDefaultLMcacheDefault):
    """
    同步版 PolicyVllmDefaultLMcacheDefault — IO 和 compute 完全互斥。

    与 PolicyVllmDefaultLMcacheDefault 的唯一区别：
    - LMcacheDefault：不检查 inflight，每个 step 都可能调度新任务
    - 本策略：GPU 或 IO 有 inflight 任务时，直接返回 (None, None)，等它跑完

    效果：
    - 计算的时候不 IO，IO 的时候不计算
    - 同一时刻只有一个方向在工作

    与 PolicyComputeFirstSync 的区别：
    - ComputeFirstSync：有自己的 DECODE 优先 + MISS_CHUNK + 依赖规划逻辑
    - 本策略：复用 LMcacheDefault 的贪心三分支决策，只加 inflight guard
    """

    name = "vllm_default_lmcache_default_sync"

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        # 同步模式：队列有任务在跑就等待
        if ctx.gpu_q.inflight or ctx.io_q.inflight:
            return (None, None)

        # 都空闲，走父类的正常三分支决策
        return super().decide(ctx, io_tasks, ready_tokens)


class PolicyVllmDefaultLargePrefillBudget(SchedulingPolicy):
    """
    基于 LMcacheDefault（IO/GPU 互斥，不主动预取），纯 PREFILL 时使用更大的 budget。

    与 LMcacheDefault 的唯一区别：
    - LMcacheDefault：始终使用固定 budget（2048）
    - 本策略：有 DECODE 时用 default_budget（2048），纯 PREFILL 时用 prefill_only_budget（16384）

    动机：
    - 有 DECODE 时需要为 DECODE 留空间，用较小 budget
    - 纯 PREFILL 时不需要为 DECODE 留空间，可以更充分利用 GPU，用大 budget 一次算更多

    IO 行为与 LMcacheDefault 完全一致：
    - budget 用完 → 只提交 batch，不提交 IO
    - budget 未用完 + 有 IO → 只提交 IO，不提交 batch
    - budget 未用完 + 无 IO → 提交当前 batch

    参数：
    - default_budget: 默认 token budget（有 DECODE 时使用），默认 2048
    - prefill_only_budget: 纯 PREFILL 时的 token budget，默认 16384
    """

    name = "vllm_default_large_prefill_budget"

    def __init__(self, default_budget: int = 2048, prefill_only_budget: int = 16384):
        self.default_budget = default_budget
        self.prefill_only_budget = prefill_only_budget

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        # 检查是否有 DECODE 任务，选择 budget
        has_decode = any(t.get("kind") == "DECODE" for t in ready_tokens)
        budget = self.default_budget if has_decode else self.prefill_only_budget

        batch = []

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        # 与 LMcacheDefault 一致的三分支决策
        budget_full = (budget <= 0)

        if budget_full:
            return (None, batch or None)

        if io_tasks:
            return (io_tasks[0], None)

        return (None, batch or None)



class PolicyVllmDefaultLMCachePrefetch(SchedulingPolicy):
    """
    vLLM 默认调度策略 + LMCache 主动预取

    模拟 vLLM 原生调度器与 LMCache 预取模式的组合行为：
    - IO：总是取第一个可用的 IO 任务（主动预取，与 GPU 并行）
    - GPU：贪心填充 ready_tokens，尽量用满 token budget
    - PREFILL 支持部分 chunk：如果 budget 不够完整 chunk，用剩余 budget
    - IO 和 GPU 真正并行：不等 IO 完成就提交 batch

    示例：budget=2048, ready_tokens=[DECODE(1), PREFILL(max=2048)]
    - Default 策略：DECODE(1) 未填满 budget，若有 IO 则只提交 IO
    - Prefetch 策略：提交 DECODE(1) + PREFILL(2047) 同时提交 IO，真正并行

    与 PolicyVllmDefaultLmcacheDefault 的区别：
    - Default：IO 和 GPU 互斥，GPU 空闲时才做 IO
    - 本策略：IO 和 GPU 并行，总是同时提交 IO 和 batch，提高吞吐
    """

    name = "vllm_default_lmcache_prefetch"

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        io_pick = io_tasks[0] if io_tasks else None
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        return (io_pick, batch or None)


class PolicyVllmDefaultLMCachePrefetchOneReq(SchedulingPolicy):
    """
    vLLM 默认调度策略 + LMCache 单请求预取

    与 PolicyVllmDefaultLMCachePrefetch 完全一致，唯一区别：
    - Prefetch：无限制预取，io_tasks[0] 是啥就取啥（可能同时预取多个请求）
    - 本策略：最多只预取一个请求的 IO，直到该请求开始被消费（出现在 ready_tokens 中），
      才允许预取下一个请求

    动机：
    - 预取太多、太早会将大量 KV cache 从 disk 搬到 CPU 内存，挤占有限的 CPU cache 空间
    - CPU 空间被占满后会触发驱逐，反而导致后续请求缓存失效
    - 限制为单请求预取，按需搬运，减少 CPU 内存压力
    """

    name = "vllm_default_lmcache_prefetch_one_req"

    def __init__(self, budget: int = 2048):
        self.budget = budget
        self._prefetching_req_id = None  # 当前正在预取的请求 ID

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        # ============ GPU：与 Prefetch 完全一致 ============
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        # ============ IO：单请求预取限制 ============
        io_pick = None

        if io_tasks:
            # 正在被计算的请求 ID 集合
            computing_rids = set(t.get("req_id") for t in ready_tokens)

            # 如果当前预取的请求已经开始计算了，释放锁，允许预取下一个
            if self._prefetching_req_id is not None:
                if self._prefetching_req_id in computing_rids:
                    self._prefetching_req_id = None

            # 如果当前预取的请求已经没有 IO 任务了（全部完成），也释放锁
            if self._prefetching_req_id is not None:
                has_io = any(t.get("req_id") == self._prefetching_req_id for t in io_tasks)
                if not has_io:
                    self._prefetching_req_id = None

            if self._prefetching_req_id is None:
                # 没有锁定的请求 → 选第一个 IO 任务的请求，锁定它
                self._prefetching_req_id = io_tasks[0].get("req_id")

            # 只预取锁定请求的 IO
            for t in io_tasks:
                if t.get("req_id") == self._prefetching_req_id:
                    io_pick = t
                    break

        return (io_pick, batch or None)


class PolicyVllmDefaultIoReverse(SchedulingPolicy):
    """
    与 PolicyVllmDefaultLMCachePrefetch 完全相同，但同一请求内 IO 提交顺序倒过来：
    从 chunk index 大到 chunk index 小。

    具体做法：找到 io_tasks[0] 所属的请求，在该请求的 IO 任务中
    选 chunk_index 最大的。GPU 调度逻辑完全不变。
    """

    name = "vllm_default_lmcache_prefetch_io_reverse"

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        # IO: 与 vllm_default 选同一个请求，但在该请求内选 chunk_index 最大的
        io_pick = None
        if io_tasks:
            target_rid = io_tasks[0].get("req_id")
            same_req = [t for t in io_tasks if t.get("req_id") == target_rid]
            io_pick = max(same_req, key=lambda t: t.get("chunk_index", 0))

        # GPU: 与 vllm_default 完全一致
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                # PREFILL 支持部分 chunk：用 min(n, budget)
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                # DECODE, MISS_CHUNK 等：需要完整 token 数
                if n <= budget:
                    batch.append(t)
                    budget -= n

        return (io_pick, batch or None)


class PolicyBidir(SchedulingPolicy):
    """
    双向加载策略

    基于 vllm_default_lmcache_default（无预取）的行为扩展：
    - 正常情况下与 lmcache_default 完全一致：贪心填充 batch
    - 当 budget 未填满、需要等 IO 时，启用 双向加载：
      1. 找到要提交 IO 的请求（io_tasks 中第一个请求）
      2. 该请求的 IO 任务中，选 chunk_index 最大的提交 IO（从后往前加载）
      3. 同时选该请求 chunk_index 最小的 IO 任务转为 RECOMPUTE（从前往后计算）
      4. 这样 IO 从后端加载，GPU 从前端重算，双向夹逼，加速收敛

    前提条件：
    - 该请求至少有 2 个 IO 任务时才做双向（否则只提交 IO，不重算）
    - 重算的 token 数必须在剩余 budget 内

    与其他策略的对比：
    - lmcache_default：budget 未满时只提交正序 IO，GPU 空等
    - lmcache_prefetch：总是并行提交 IO + batch，但 IO 是正序的
    - bidir：budget 未满时反向 IO + 正向重算，IO/GPU 并行且双向收敛
    - bidirectional_simple：总是反向 IO + 正向重算（不管 budget 是否满）
    """

    name = "bidir"

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        # ============ 第一步：与 lmcache_default 一致的贪心 batch 构建 ============
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        budget_full = (budget <= 0)

        # ============ 第二步：决策分支 ============

        # Case 1: budget 用完 → 直接下发 batch（与 lmcache_default 一致）
        if budget_full:
            return (None, batch or None)

        # Case 2: budget 未用完 + 无 IO → 下发当前 batch（与 lmcache_default 一致）
        if not io_tasks:
            return (None, batch or None)

        # Case 3: budget 未用完 + 有 IO → 双向加载
        # 进入此路径后，丢弃之前贪心凑的 batch，只提交 IO + 重算
        target_rid = io_tasks[0].get("req_id")
        cur_io_tasks = [t for t in io_tasks if t.get("req_id") == target_rid]

        if len(cur_io_tasks) < 2:
            # 只有 1 个 IO 任务：无法做双向，只提交 IO
            return (cur_io_tasks[0], None)

        # 反向 IO：选 chunk_index 最大的
        io_pick = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))

        # 正向重算：选 chunk_index 最小的，转为 RECOMPUTE，单独提交
        front_io = min(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))

        # 确保 io_pick 和 front_io 不是同一个 chunk
        if front_io.get("chunk_index") == io_pick.get("chunk_index"):
            remaining = [t for t in cur_io_tasks
                         if t.get("chunk_index") != front_io.get("chunk_index")]
            io_pick = max(remaining, key=lambda t: t.get("chunk_index", 0)) if remaining else None

        rec = ctx.make_recompute_task(front_io)
        return (io_pick, [rec])


class PolicyBidirIOUnblock(SchedulingPolicy):
    """
    双向加载 + IO 解除阻塞优化

    基于 PolicyBidir，在 Case 3（budget 未满 + 有 IO）进行细分：

    - Sub-case 3a: batch 不为空（有计算任务）
      → 提交 batch + 反向 IO（正常倒序加载）
      → 充分利用 GPU 资源，不丢弃可执行的计算任务

    - Sub-case 3b: batch 为空（GPU 将空闲）
      → 启用双向加载：反向 IO + 正向重算
      → 将部分 IO 转为重算，解除 IO 阻塞

    设计理念：
    - 优先利用 GPU 已有的计算任务（batch）
    - 仅当 GPU 将空闲时才使用双向加载来解除 IO 瓶颈
    - 避免丢弃可执行的工作负载

    与 PolicyBidir 的对比：
    - PolicyBidir: Case 3 无条件丢弃 batch，总是双向加载
    - PolicyBidirIOUnblock: Case 3 检查 batch，有任务时保留并提交
    """

    name = "bidir_io_unblock"

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        # ============ 第一步：与 lmcache_default 一致的贪心 batch 构建 ============
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        budget_full = (budget <= 0)

        # ============ 第二步：决策分支 ============

        # Case 1: budget 用完 → 直接下发 batch（与 lmcache_default 一致）
        if budget_full:
            return (None, batch or None)

        # Case 2: budget 未用完 + 无 IO → 下发当前 batch（与 lmcache_default 一致）
        if not io_tasks:
            return (None, batch or None)

        # Case 3: budget 未用完 + 有 IO → 细分决策
        target_rid = io_tasks[0].get("req_id")
        cur_io_tasks = [t for t in io_tasks if t.get("req_id") == target_rid]

        # Sub-case 3a: batch 不为空 → 提交 batch + 反向 IO
        if batch:
            # 选 chunk_index 最大的提交反向 IO（正常倒序加载）
            io_pick = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))
            return (io_pick, batch)

        # Sub-case 3b: batch 为空 → 双向加载（与 PolicyBidir 一致）
        # GPU 将空闲，使用双向加载来解除 IO 阻塞

        if len(cur_io_tasks) < 2:
            # 只有 1 个 IO 任务：无法做双向，只提交 IO
            return (cur_io_tasks[0], None)

        # 反向 IO：选 chunk_index 最大的
        io_pick = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))

        # 正向重算：选 chunk_index 最小的，转为 RECOMPUTE，单独提交
        front_io = min(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))

        # 确保 io_pick 和 front_io 不是同一个 chunk
        if front_io.get("chunk_index") == io_pick.get("chunk_index"):
            remaining = [t for t in cur_io_tasks
                         if t.get("chunk_index") != front_io.get("chunk_index")]
            io_pick = max(remaining, key=lambda t: t.get("chunk_index", 0)) if remaining else None

        rec = ctx.make_recompute_task(front_io)
        return (io_pick, [rec])


class PolicyBidirSafe(SchedulingPolicy):
    """
    双向加载 + 重算无副作用保护

    与 PolicyBidir 的唯一区别在 Case 3（budget 未满 + 有 IO）：
    - PolicyBidir: 无条件将最前端 IO chunk 转为 recompute
    - PolicyBidirSafe: 先调用 ctx.is_recompute_free() 检查重算是否会
      拖延该请求。只有当 IO 仍是关键路径时才做 recompute，否则只提交 IO。

    is_recompute_free 的判据（关键路径分析）:
        io_after  = remaining_io_work - saved_io_time
        gpu_after = gpu_queue_remaining + recompute_cost
        无副作用 ⟺ io_after > gpu_after

    其余逻辑（贪心 batch 构建、反向 IO 选择）与 PolicyBidir 完全一致。
    """

    name = "bidir_safe"

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def decide(self, ctx, io_tasks: List[dict], ready_tokens: List[dict]):
        # ============ 第一步：与 lmcache_default 一致的贪心 batch 构建 ============
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        budget_full = (budget <= 0)

        # ============ 第二步：决策分支 ============

        # Case 1: budget 用完 → 直接下发 batch
        if budget_full:
            return (None, batch or None)

        # Case 2: budget 未用完 + 无 IO → 下发当前 batch
        if not io_tasks:
            return (None, batch or None)

        # Case 3: budget 未用完 + 有 IO → 双向加载（带安全检查）
        target_rid = io_tasks[0].get("req_id")
        cur_io_tasks = [t for t in io_tasks if t.get("req_id") == target_rid]

        if len(cur_io_tasks) < 2:
            # 只有 1 个 IO 任务：无法做双向，只提交 IO
            return (cur_io_tasks[0], None)

        # 正向重算候选：chunk_index 最小的 IO 任务
        front_io = min(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))

        # 反向 IO：选 chunk_index 最大的
        io_pick = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))

        # 确保 io_pick 和 front_io 不是同一个 chunk
        if front_io.get("chunk_index") == io_pick.get("chunk_index"):
            remaining = [t for t in cur_io_tasks
                         if t.get("chunk_index") != front_io.get("chunk_index")]
            io_pick = max(remaining, key=lambda t: t.get("chunk_index", 0)) if remaining else None

        # ---- 安全检查：重算是否无副作用 ----
        if ctx.is_recompute_free(target_rid, [front_io]):
            # IO 仍是关键路径 → recompute 免费，双向加载
            rec = ctx.make_recompute_task(front_io)
            return (io_pick, [rec])
        else:
            # recompute 会延迟请求 → 只提交 IO，不做重算
            return (io_pick, None)


class PolicyBidirSafeMerge(SchedulingPolicy):
    """
    双向加载 + 重算安全检查 + 自适应 IO 合并 — 异步版

    与 PolicyBidirSafe 的区别：
    IO 阻塞时间足够长时，自适应地将最多 MAX_MERGE 个 front IO task 合并为更大的 recompute batch。
    贪心策略：从最大合并数开始尝试，逐步降级直到 is_recompute_free 通过。

    与 PolicyBidirSafeSyncMerge 的区别：
    异步版本，使用与 PolicyBidirSafe 相同的贪心 batch 构建 + 决策分支结构，
    而非同步版的互斥模式。
    """

    name = "bidir_safe_merge"
    MAX_MERGE = 4

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def _greedy_recompute(self, ctx, rid, pool):
        """贪心尝试合并 pool 中最多 MAX_MERGE 个 front IO → 一个合并的 recompute。

        合并后是一个 RECOMPUTE_CHUNK task，num_of_tokens 为所有 chunk 之和，
        merged_chunk_indices 记录所有被合并的 chunk index。

        Args:
            ctx: ScheduleContext
            rid: request id
            pool: IO tasks sorted by chunk_index ascending (front first)

        Returns:
            list containing one (possibly merged) recompute task, or None
        """
        # Bug14 fix: 仅保留从 pool 头部起 chunk_index 连续的前缀。
        # CPU chunks 不在 io_tasks 中会产生 gap（如 [chunk3, chunk9, chunk10]），
        # make_merged_recompute_task 要求 chunk_index 连续，跨 gap 合并会
        # 导致 GPU 重算区间覆盖中间的 CPU chunks。
        contiguous = [pool[0]]
        for i in range(1, len(pool)):
            if int(pool[i]["chunk_index"]) == int(contiguous[-1]["chunk_index"]) + 1:
                contiguous.append(pool[i])
            else:
                break
        pool = contiguous

        max_n = min(len(pool), self.MAX_MERGE)
        for n in range(max_n, 0, -1):
            candidates = pool[:n]
            # 构造合并后的虚拟 IO task 用于 is_recompute_free 的准确成本估算
            if n > 1:
                merged_io = {
                    "req_id": candidates[0]["req_id"],
                    "num_of_tokens": sum(int(t["num_of_tokens"]) for t in candidates),
                    "start_token_offset": candidates[0]["start_token_offset"],
                    "predict_io_time": sum(float(t.get("predict_io_time", 0.0)) for t in candidates),
                }
                if ctx.is_recompute_free(rid, [merged_io]):
                    return [ctx.make_merged_recompute_task(candidates)]
            else:
                if ctx.is_recompute_free(rid, candidates):
                    return [ctx.make_recompute_task(candidates[0])]
        return None

    def decide(self, ctx, io_tasks: List[dict], ready_tokens: List[dict]):
        # ============ 第一步：与 lmcache_default 一致的贪心 batch 构建 ============
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        budget_full = (budget <= 0)

        # ============ 第二步：决策分支 ============

        # Case 1: budget 用完 → 直接下发 batch
        if budget_full:
            return (None, batch or None)

        # Case 2: budget 未用完 + 无 IO → 下发当前 batch
        if not io_tasks:
            return (None, batch or None)

        # Case 3: budget 未用完 + 有 IO → 双向加载（带安全检查 + 贪心合并）
        target_rid = io_tasks[0].get("req_id")
        cur_io_tasks = sorted(
            [t for t in io_tasks if t.get("req_id") == target_rid],
            key=lambda t: t.get("chunk_index", 0)
        )

        if len(cur_io_tasks) < 2:
            # 只有 1 个 IO 任务：无法做双向，只提交 IO
            return (cur_io_tasks[0], None)

        # 反向 IO：chunk_index 最大的
        back_io = cur_io_tasks[-1]
        # front pool：除了 back_io 之外的所有 IO task（已按 chunk_index 升序）
        front_pool = [t for t in cur_io_tasks
                      if t.get("chunk_index") != back_io.get("chunk_index")]

        if front_pool:
            recs = self._greedy_recompute(ctx, target_rid, front_pool)
            if recs:
                return (back_io, recs)

        # 贪心合并失败 → 只提交反向 IO，不做重算
        return (back_io, None)


class PolicyBidirSafeIOUnblock(SchedulingPolicy):
    """
    双向加载 + 重算安全检查 + IO 解除阻塞优化

    结合 PolicyBidirSafe 和 PolicyBidirIOUnblock 的优点：

    - Sub-case 3a: batch 不为空（有计算任务）
      → 提交 batch + 反向 IO（充分利用 GPU）

    - Sub-case 3b: batch 为空（GPU 将空闲）
      → 启用双向加载 + 安全检查
      → 调用 ctx.is_recompute_free() 检查重算是否会拖延请求
      → 只有当 IO 仍是关键路径时才做 recompute

    设计理念：
    - 优先利用 GPU 已有的计算任务（避免丢弃可执行的工作）
    - 仅当 GPU 将空闲时考虑双向加载
    - 重算前必须通过安全检查，避免延迟请求
    """

    name = "bidir_safe_io_unblock"

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        # ============ 第一步：与 lmcache_default 一致的贪心 batch 构建 ============
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        budget_full = (budget <= 0)

        # ============ 第二步：决策分支 ============

        # Case 1: budget 用完 → 直接下发 batch（与 lmcache_default 一致）
        if budget_full:
            return (None, batch or None)

        # Case 2: budget 未用完 + 无 IO → 下发当前 batch（与 lmcache_default 一致）
        if not io_tasks:
            return (None, batch or None)

        # Case 3: budget 未用完 + 有 IO → 自适应决策（IO 解除阻塞 + 安全检查）
        target_rid = io_tasks[0].get("req_id")
        cur_io_tasks = [t for t in io_tasks if t.get("req_id") == target_rid]

        # Sub-case 3a: batch 不为空 → 提交 batch + 反向 IO
        if batch:
            # 选 chunk_index 最大的提交反向 IO（正常倒序加载）
            io_pick = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))
            return (io_pick, batch)

        # Sub-case 3b: batch 为空 → 双向加载（带安全检查）
        # GPU 将空闲，使用双向加载来解除 IO 阻塞

        if len(cur_io_tasks) < 2:
            # 只有 1 个 IO 任务：无法做双向，只提交 IO
            return (cur_io_tasks[0], None)

        # 反向 IO：选 chunk_index 最大的
        io_pick = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))

        # 正向重算候选：选 chunk_index 最小的
        front_io = min(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))

        # 确保 io_pick 和 front_io 不是同一个 chunk
        if front_io.get("chunk_index") == io_pick.get("chunk_index"):
            remaining = [t for t in cur_io_tasks
                         if t.get("chunk_index") != front_io.get("chunk_index")]
            io_pick = max(remaining, key=lambda t: t.get("chunk_index", 0)) if remaining else None

        # 安全检查：只有当重算不会拖延请求时才执行
        if ctx.is_recompute_free(target_rid, [front_io]):
            # IO 仍是关键路径 → 重算是免费的，执行双向加载
            rec = ctx.make_recompute_task(front_io)
            return (io_pick, [rec])
        else:
            # 重算会延迟请求 → 只提交 IO，不做重算
            return (io_pick, None)


class PolicyBidirSafeMergeIOUnblock(SchedulingPolicy):
    """
    双向加载 + 重算安全检查 + 自适应 IO 合并 + IO 解除阻塞

    在 PolicyBidirSafeIOUnblock 基础上增加自适应 IO 合并：

    - Sub-case 3a: batch 不为空
      → 提交 batch + 反向 IO（充分利用 GPU）

    - Sub-case 3b: batch 为空
      → 贪心合并：尝试将最多 MAX_MERGE 个 front IO 合并为大 recompute batch
      → 从最大合并数开始降级，直到 is_recompute_free 通过
      → 合并失败则只提交反向 IO

    设计理念：
    - 保留 io_unblock 的批次保护逻辑
    - 在 GPU 空闲时，通过合并多个 IO 为一个大 recompute 提高效率
    - 共享 attention 计算，减少重算开销
    """

    name = "bidir_safe_merge_io_unblock"
    MAX_MERGE = 4

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def _greedy_recompute(self, ctx, rid, pool):
        """贪心尝试合并 pool 中最多 MAX_MERGE 个 front IO → 一个合并的 recompute。

        合并后是一个 RECOMPUTE_CHUNK task，num_of_tokens 为所有 chunk 之和，
        merged_chunk_indices 记录所有被合并的 chunk index。

        Args:
            ctx: ScheduleContext
            rid: request id
            pool: IO tasks sorted by chunk_index ascending (front first)

        Returns:
            list containing one (possibly merged) recompute task, or None
        """
        # Bug14 fix: 仅保留从 pool 头部起 chunk_index 连续的前缀。
        # CPU chunks 不在 io_tasks 中会产生 gap（如 [chunk3, chunk9, chunk10]），
        # make_merged_recompute_task 要求 chunk_index 连续，跨 gap 合并会
        # 导致 GPU 重算区间覆盖中间的 CPU chunks。
        contiguous = [pool[0]]
        for i in range(1, len(pool)):
            if int(pool[i]["chunk_index"]) == int(contiguous[-1]["chunk_index"]) + 1:
                contiguous.append(pool[i])
            else:
                break
        pool = contiguous

        max_n = min(len(pool), self.MAX_MERGE)
        for n in range(max_n, 0, -1):
            candidates = pool[:n]
            # 构造合并后的虚拟 IO task 用于 is_recompute_free 的准确成本估算
            if n > 1:
                merged_io = {
                    "req_id": candidates[0]["req_id"],
                    "num_of_tokens": sum(int(t["num_of_tokens"]) for t in candidates),
                    "start_token_offset": candidates[0]["start_token_offset"],
                    "predict_io_time": sum(float(t.get("predict_io_time", 0.0)) for t in candidates),
                }
                if ctx.is_recompute_free(rid, [merged_io]):
                    return [ctx.make_merged_recompute_task(candidates)]
            else:
                if ctx.is_recompute_free(rid, candidates):
                    return [ctx.make_recompute_task(candidates[0])]
        return None

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        # ============ 第一步：与 lmcache_default 一致的贪心 batch 构建 ============
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        budget_full = (budget <= 0)

        # ============ 第二步：决策分支 ============

        # Case 1: budget 用完 → 直接下发 batch
        if budget_full:
            return (None, batch or None)

        # Case 2: budget 未用完 + 无 IO → 下发当前 batch
        if not io_tasks:
            return (None, batch or None)

        # Case 3: budget 未用完 + 有 IO → 自适应决策（IO 解除阻塞 + 安全检查 + 贪心合并）
        target_rid = io_tasks[0].get("req_id")
        cur_io_tasks = sorted(
            [t for t in io_tasks if t.get("req_id") == target_rid],
            key=lambda t: t.get("chunk_index", 0)
        )

        # Sub-case 3a: batch 不为空 → 提交 batch + 反向 IO
        if batch:
            # 选 chunk_index 最大的提交反向 IO
            io_pick = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))
            return (io_pick, batch)

        # Sub-case 3b: batch 为空 → 双向加载（带贪心合并 + 安全检查）

        if len(cur_io_tasks) < 2:
            # 只有 1 个 IO 任务：无法做双向，只提交 IO
            return (cur_io_tasks[0], None)

        # 反向 IO：chunk_index 最大的
        back_io = cur_io_tasks[-1]
        # front pool：除了 back_io 之外的所有 IO task（已按 chunk_index 升序）
        front_pool = [t for t in cur_io_tasks
                      if t.get("chunk_index") != back_io.get("chunk_index")]

        if front_pool:
            # 尝试贪心合并 + 安全检查
            recs = self._greedy_recompute(ctx, target_rid, front_pool)
            if recs:
                return (back_io, recs)

        # 贪心合并失败 → 只提交反向 IO，不做重算
        return (back_io, None)
    
class PolicyBidirSafeMergeIOUnblockParallel(SchedulingPolicy):
    """
    双向加载 + 重算安全检查 + 自适应 IO 合并 + IO 解除阻塞

    在 PolicyBidirSafeIOUnblock 基础上增加自适应 IO 合并：

    - Sub-case 3a: batch 不为空
      → 提交 batch + 反向 IO（充分利用 GPU）

    - Sub-case 3b: batch 为空
      → 贪心合并：尝试将最多 MAX_MERGE 个 front IO 合并为大 recompute batch
      → 从最大合并数开始降级，直到 is_recompute_free 通过
      → 合并失败则只提交反向 IO

    设计理念：
    - 保留 io_unblock 的批次保护逻辑
    - 在 GPU 空闲时，通过合并多个 IO 为一个大 recompute 提高效率
    - 共享 attention 计算，减少重算开销
    """

    name = "bidir_safe_merge_io_unblock_parallel"
    MAX_MERGE = 4

    def __init__(self, budget: int = 2048):
        self.budget = budget

    def _greedy_recompute(self, ctx, rid, pool):
        """贪心尝试合并 pool 中最多 MAX_MERGE 个 front IO → 一个合并的 recompute。

        合并后是一个 RECOMPUTE_CHUNK task，num_of_tokens 为所有 chunk 之和，
        merged_chunk_indices 记录所有被合并的 chunk index。

        Args:
            ctx: ScheduleContext
            rid: request id
            pool: IO tasks sorted by chunk_index ascending (front first)

        Returns:
            list containing one (possibly merged) recompute task, or None
        """
        # Bug14 fix: 仅保留从 pool 头部起 chunk_index 连续的前缀。
        # CPU chunks 不在 io_tasks 中会产生 gap（如 [chunk3, chunk9, chunk10]），
        # make_merged_recompute_task 要求 chunk_index 连续，跨 gap 合并会
        # 导致 GPU 重算区间覆盖中间的 CPU chunks。
        contiguous = [pool[0]]
        for i in range(1, len(pool)):
            if int(pool[i]["chunk_index"]) == int(contiguous[-1]["chunk_index"]) + 1:
                contiguous.append(pool[i])
            else:
                break
        pool = contiguous

        max_n = min(len(pool), self.MAX_MERGE)
        for n in range(max_n, 0, -1):
            candidates = pool[:n]
            # 构造合并后的虚拟 IO task 用于 is_recompute_free 的准确成本估算
            if n > 1:
                merged_io = {
                    "req_id": candidates[0]["req_id"],
                    "num_of_tokens": sum(int(t["num_of_tokens"]) for t in candidates),
                    "start_token_offset": candidates[0]["start_token_offset"],
                    "predict_io_time": sum(float(t.get("predict_io_time", 0.0)) for t in candidates),
                }
                if ctx.is_recompute_free(rid, [merged_io]):
                    return [ctx.make_merged_recompute_task(candidates)]
            else:
                if ctx.is_recompute_free(rid, candidates):
                    return [ctx.make_recompute_task(candidates[0])]
        return None

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        # ============ 第一步：与 lmcache_default 一致的贪心 batch 构建 ============
        batch = []
        budget = self.budget

        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        budget_full = (budget <= 0)

        # ============ 第二步：决策分支 ============

        # Case 1: budget 用完 → 直接下发 batch
        # if budget_full:
        #     return (None, batch or None)

        # Case 2: budget 未用完 + 无 IO → 下发当前 batch
        if not io_tasks:
            return (None, batch or None)

        # Case 3: budget 未用完 + 有 IO → 自适应决策（IO 解除阻塞 + 安全检查 + 贪心合并）
        target_rid = io_tasks[0].get("req_id")
        cur_io_tasks = sorted(
            [t for t in io_tasks if t.get("req_id") == target_rid],
            key=lambda t: t.get("chunk_index", 0)
        )

        # Sub-case 3a: batch 不为空 → 提交 batch + 反向 IO
        if batch:
            # 选 chunk_index 最大的提交反向 IO
            io_pick = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))
            return (io_pick, batch)

        # Sub-case 3b: batch 为空 → 双向加载（带贪心合并 + 安全检查）

        if len(cur_io_tasks) < 2:
            # 只有 1 个 IO 任务：无法做双向，只提交 IO
            return (cur_io_tasks[0], None)

        # 反向 IO：chunk_index 最大的
        back_io = cur_io_tasks[-1]
        # front pool：除了 back_io 之外的所有 IO task（已按 chunk_index 升序）
        front_pool = [t for t in cur_io_tasks
                      if t.get("chunk_index") != back_io.get("chunk_index")]

        if front_pool:
            # 尝试贪心合并 + 安全检查
            recs = self._greedy_recompute(ctx, target_rid, front_pool)
            if recs:
                return (back_io, recs)

        # 贪心合并失败 → 只提交反向 IO，不做重算
        return (back_io, None)

class PolicyBidirSafeMergeIOUnblockPrefetchCtl(SchedulingPolicy):
    """
    PolicyBidirSafeMergeIOUnblock + 预取资源控制（双维度）

    在原有策略基础上增加一层 IO 过滤，通过两个独立维度限制预取：

    维度 1 — 请求数:  等待中（未开始 GPU 计算）的预取活跃请求数上限
    维度 2 — 字节量:  等待中的 pin+inflight 字节总量上限

    任一维度超限时，阻止新请求的 IO 任务，只允许已活跃请求继续。

    "正在计算"的请求（prefill_done > 0）不计入限制，因为其 pin 正在
    随 GPU 消费逐步释放。

    环境变量:
        DSCHED_MAX_PREFETCH_REQUESTS   等待中预取请求数上限（不设 = 不限）
        DSCHED_MAX_PREFETCH_PINNED_KIB 等待中预取 pin 字节上限 KiB（不设 = 不限）
    """

    name = "bidir_safe_merge_io_unblock_prefetch_ctl"

    def __init__(self, budget: int = 2048):
        import os
        self._inner = PolicyBidirSafeMergeIOUnblock(budget)

        _max_req = os.environ.get("DSCHED_MAX_PREFETCH_REQUESTS")
        self.max_prefetch_requests = int(_max_req) if _max_req else None

        _max_kib = os.environ.get("DSCHED_MAX_PREFETCH_PINNED_KIB")
        self.max_prefetch_pinned_bytes = (
            int(_max_kib) * 1024 if _max_kib else None
        )

        logger.info(
            "[PREFETCH-CTL] max_prefetch_requests=%s, "
            "max_prefetch_pinned_bytes=%s",
            self.max_prefetch_requests, self.max_prefetch_pinned_bytes,
        )

    def decide(self, ctx, io_tasks, ready_tokens):
        filtered = self._filter_io_tasks(ctx, io_tasks)
        return self._inner.decide(ctx, filtered, ready_tokens)

    def _filter_io_tasks(self, ctx, io_tasks):
        if not io_tasks:
            return io_tasks
        # Both limits unset → no filtering
        if (self.max_prefetch_requests is None
                and self.max_prefetch_pinned_bytes is None):
            return io_tasks

        get_status = getattr(ctx, "get_prefetch_status", None)
        if get_status is None:
            return io_tasks

        status = get_status()
        if not status:
            return io_tasks

        # Byte size of one chunk (for memory estimation)
        get_chunk_bytes = getattr(ctx, "get_chunk_kv_bytes", None)
        chunk_bytes = get_chunk_bytes() if get_chunk_bytes else 0

        # Single pass: aggregate pending stats + collect active request ids
        pending_active_count = 0
        pending_committed_bytes = 0
        active_reqs: set = set()
        for rid, s in status.items():
            committed = s["pinned_chunks"] + s["inflight_chunks"]
            if committed > 0:
                active_reqs.add(rid)
            if s["is_computing"]:
                continue  # GPU is consuming these pins — don't count
            if committed > 0:
                pending_active_count += 1
                pending_committed_bytes += committed * chunk_bytes

        # Check limits
        over_limit = False
        if (self.max_prefetch_requests is not None
                and pending_active_count >= self.max_prefetch_requests):
            over_limit = True
        if (self.max_prefetch_pinned_bytes is not None
                and pending_committed_bytes >= self.max_prefetch_pinned_bytes):
            over_limit = True

        if not over_limit:
            return io_tasks

        # Over limit: only allow IO for already-active requests
        before = len(io_tasks)
        filtered = [t for t in io_tasks if t["req_id"] in active_reqs]
        logger.info(
            "[PREFETCH-CTL] over limit: pending_reqs=%d/%s "
            "pending_pinned=%.1fMiB/%s io_tasks %d->%d "
            "active_reqs=%s",
            pending_active_count, self.max_prefetch_requests,
            pending_committed_bytes / (1024 * 1024),
            (f"{self.max_prefetch_pinned_bytes / (1024*1024):.1f}MiB"
             if self.max_prefetch_pinned_bytes is not None else "unlimited"),
            before, len(filtered),
            active_reqs,
        )
        return filtered


class PolicyBidirSafeMergeIOUnblockPF1(PolicyBidirSafeMergeIOUnblockPrefetchCtl):
    """Shortcut: prefetch_ctl with max_prefetch_requests=1, no env var needed."""
    name = "bidir_safe_merge_io_unblock_pf1"

    def __init__(self, budget: int = 2048):
        super().__init__(budget)
        self.max_prefetch_requests = 1


class PolicyBidirSafeMergeIOUnblockPF2(PolicyBidirSafeMergeIOUnblockPrefetchCtl):
    """Shortcut: prefetch_ctl with max_prefetch_requests=2, no env var needed."""
    name = "bidir_safe_merge_io_unblock_pf2"

    def __init__(self, budget: int = 2048):
        super().__init__(budget)
        self.max_prefetch_requests = 2


class PolicyBidirSafeMergeIOUnblockPF3(PolicyBidirSafeMergeIOUnblockPrefetchCtl):
    """Shortcut: prefetch_ctl with max_prefetch_requests=3, no env var needed."""
    name = "bidir_safe_merge_io_unblock_pf3"

    def __init__(self, budget: int = 2048):
        super().__init__(budget)
        self.max_prefetch_requests = 3


class PolicyBidirSafeMergeIOUnblockPF4(PolicyBidirSafeMergeIOUnblockPrefetchCtl):
    """Shortcut: prefetch_ctl with max_prefetch_requests=4, no env var needed."""
    name = "bidir_safe_merge_io_unblock_pf4"

    def __init__(self, budget: int = 2048):
        super().__init__(budget)
        self.max_prefetch_requests = 4


class PolicyBidirSync(PolicyVllmDefaultLMcacheDefaultSync):
    """
    双向加载 — 同步版

    同步规则（同一请求内 recompute 与 IO 可互相重叠，其余互斥）：
    - 原始计算 inflight → 什么都不调度
    - recompute inflight → 可调度同请求的 IO（继续加载）
    - IO inflight → 可调度同请求的 IO 转重算
    - 都空闲 → LMcacheDefault 三分支，IO 分支做 双向：
      反向 IO + 正向重算同时提交
    """

    name = "bidir_sync"

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        gpu_inflight = ctx.gpu_q.inflight
        io_inflight = ctx.io_q.inflight

        if gpu_inflight:
            picks = gpu_inflight[0].get("token_picks", [])
            is_all_recompute = picks and all(
                t.get("kind") == "RECOMPUTE_CHUNK" for t in picks
            )
            if is_all_recompute:
                # recompute inflight → 可调度同请求的 IO
                recompute_req_ids = set(t["req_id"] for t in picks)
                for rid in recompute_req_ids:
                    same_req_io = [t for t in io_tasks if t["req_id"] == rid]
                    if same_req_io:
                        io_pick = max(same_req_io, key=lambda t: t.get("chunk_index", 0))
                        return (io_pick, None)
                return (None, None)
            else:
                # 原始计算 inflight → 什么都不调度
                return (None, None)

        if io_inflight:
            # IO inflight → 可调度同请求的 IO 转重算
            inflight_req_ids = set(
                info.get("req_id") for info in io_inflight if info.get("req_id")
            )
            for rid in inflight_req_ids:
                same_req_io = [t for t in io_tasks if t["req_id"] == rid]
                if same_req_io:
                    front_io = min(same_req_io, key=lambda t: t.get("chunk_index", 0))
                    rec = ctx.make_recompute_task(front_io)
                    return (None, [rec])
            return (None, None)

        # 都空闲 → 父类三分支，IO 分支做 双向
        io_pick, token_picks = PolicyVllmDefaultLMcacheDefault.decide(
            self, ctx, io_tasks, ready_tokens)

        if io_pick is not None and token_picks is None:
            target_rid = io_pick["req_id"]
            cur_io_tasks = [t for t in io_tasks if t["req_id"] == target_rid]
            if len(cur_io_tasks) >= 2:
                front_io = min(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))
                back_io = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))
                if front_io.get("chunk_index") == back_io.get("chunk_index"):
                    remaining = [t for t in cur_io_tasks
                                 if t.get("chunk_index") != front_io.get("chunk_index")]
                    back_io = max(remaining, key=lambda t: t.get("chunk_index", 0)) if remaining else None
                if back_io is not None:
                    rec = ctx.make_recompute_task(front_io)
                    return (back_io, [rec])

        return (io_pick, token_picks)


class PolicyBidirOriginalSync(PolicyVllmDefaultLMcacheDefaultSync):
    """
    双向加载 — 同步版

    同步规则（同一请求内 recompute 与 IO 可互相重叠，其余互斥）：
    - 原始计算 inflight → 什么都不调度
    - recompute inflight → 可调度同请求的 IO（继续加载）
    - IO inflight → 可调度同请求的 IO 转重算
    - 都空闲 → LMcacheDefault 三分支，IO 分支做 双向：
      反向 IO + 正向重算同时提交
    TODO: 感觉可以修一下看看，尽量和原版的对齐
    """

    name = "bidir_sync"

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        gpu_inflight = ctx.gpu_q.inflight
        io_inflight = ctx.io_q.inflight

        if gpu_inflight:
            picks = gpu_inflight[0].get("token_picks", [])
            is_all_recompute = picks and all(
                t.get("kind") == "RECOMPUTE_CHUNK" for t in picks
            )
            if is_all_recompute:
                # recompute inflight → 可调度同请求的 IO
                recompute_req_ids = set(t["req_id"] for t in picks)
                for rid in recompute_req_ids:
                    same_req_io = [t for t in io_tasks if t["req_id"] == rid]
                    if same_req_io:
                        io_pick = max(same_req_io, key=lambda t: t.get("chunk_index", 0))
                        return (io_pick, None)
                return (None, None)
            else:
                # 原始计算 inflight → 什么都不调度
                return (None, None)
        
        # 如果此时有计算任务要做，那就正常流程
    

        if io_inflight:
            # IO inflight → 可调度同请求的 IO 转重算
            inflight_req_ids = set(
                info.get("req_id") for info in io_inflight if info.get("req_id")
            )
            for rid in inflight_req_ids:
                same_req_io = [t for t in io_tasks if t["req_id"] == rid]
                if same_req_io:
                    front_io = min(same_req_io, key=lambda t: t.get("chunk_index", 0))
                    rec = ctx.make_recompute_task(front_io)
                    return (None, [rec])
            return (None, None)

        # 都空闲 → 父类三分支，IO 分支做 双向
        io_pick, token_picks = PolicyVllmDefaultLMcacheDefault.decide(
            self, ctx, io_tasks, ready_tokens)
        
        if io_pick is not None and token_picks is None:
            target_rid = io_pick["req_id"]
            cur_io_tasks = [t for t in io_tasks if t["req_id"] == target_rid]
            if len(cur_io_tasks) >= 2:
                front_io = min(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))
                back_io = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))
                if front_io.get("chunk_index") == back_io.get("chunk_index"):
                    remaining = [t for t in cur_io_tasks
                                 if t.get("chunk_index") != front_io.get("chunk_index")]
                    back_io = max(remaining, key=lambda t: t.get("chunk_index", 0)) if remaining else None
                if back_io is not None:
                    rec = ctx.make_recompute_task(front_io)
                    return (back_io, [rec])

        return (io_pick, token_picks)

class PolicyBidirSafeSync(PolicyVllmDefaultLMcacheDefaultSync):
    """
    双向加载 + 重算安全检查 — 同步版

    与 PolicyBidirSync 的唯一区别：
    转重算前调用 ctx.is_recompute_free() 检查，不合理则不做重算。
    """

    name = "bidir_safe_sync"

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        gpu_inflight = ctx.gpu_q.inflight
        io_inflight = ctx.io_q.inflight

        if gpu_inflight:
            picks = gpu_inflight[0].get("token_picks", [])
            is_all_recompute = picks and all(
                t.get("kind") == "RECOMPUTE_CHUNK" for t in picks
            )
            if is_all_recompute:
                recompute_req_ids = set(t["req_id"] for t in picks)
                for rid in recompute_req_ids:
                    same_req_io = [t for t in io_tasks if t["req_id"] == rid]
                    if same_req_io:
                        io_pick = max(same_req_io, key=lambda t: t.get("chunk_index", 0))
                        return (io_pick, None)
                return (None, None)
            else:
                return (None, None)

        if io_inflight:
            inflight_req_ids = set(
                info.get("req_id") for info in io_inflight if info.get("req_id")
            )
            for rid in inflight_req_ids:
                same_req_io = [t for t in io_tasks if t["req_id"] == rid]
                if same_req_io:
                    front_io = min(same_req_io, key=lambda t: t.get("chunk_index", 0))
                    if ctx.is_recompute_free(rid, [front_io]):
                        rec = ctx.make_recompute_task(front_io)
                        return (None, [rec])
            return (None, None)

        # 都空闲 → 父类三分支，IO 分支做 双向（带安全检查）
        io_pick, token_picks = PolicyVllmDefaultLMcacheDefault.decide(
            self, ctx, io_tasks, ready_tokens)

        if io_pick is not None and token_picks is None:
            target_rid = io_pick["req_id"]
            cur_io_tasks = [t for t in io_tasks if t["req_id"] == target_rid]
            if len(cur_io_tasks) >= 2:
                front_io = min(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))
                if ctx.is_recompute_free(target_rid, [front_io]):
                    back_io = max(cur_io_tasks, key=lambda t: t.get("chunk_index", 0))
                    if front_io.get("chunk_index") == back_io.get("chunk_index"):
                        remaining = [t for t in cur_io_tasks
                                     if t.get("chunk_index") != front_io.get("chunk_index")]
                        back_io = max(remaining, key=lambda t: t.get("chunk_index", 0)) if remaining else None
                    if back_io is not None:
                        rec = ctx.make_recompute_task(front_io)
                        return (back_io, [rec])

        return (io_pick, token_picks)


class PolicyBidirSafeSyncMerge(PolicyVllmDefaultLMcacheDefaultSync):
    """
    双向加载 + 重算安全检查 + 自适应 IO 合并 — 同步版

    与 PolicyBidirSafeSync 的区别：
    IO 阻塞时间足够长时，自适应地将最多 MAX_MERGE 个 IO task 合并为更大的 recompute batch。
    贪心策略：从最大合并数开始尝试，逐步降级直到 is_recompute_free 通过。
    """

    name = "bidir_safe_sync_merge"
    MAX_MERGE = 4

    def _greedy_recompute(self, ctx, rid, pool):
        """贪心尝试合并 pool 中最多 MAX_MERGE 个 front IO → 一个合并的 recompute。

        合并后是一个 RECOMPUTE_CHUNK task，num_of_tokens 为所有 chunk 之和，
        merged_chunk_indices 记录所有被合并的 chunk index。

        Args:
            ctx: ScheduleContext
            rid: request id
            pool: IO tasks sorted by chunk_index ascending (front first)

        Returns:
            list containing one (possibly merged) recompute task, or None
        """
        # Bug14 fix: 仅保留从 pool 头部起 chunk_index 连续的前缀。
        # CPU chunks 不在 io_tasks 中会产生 gap（如 [chunk3, chunk9, chunk10]），
        # make_merged_recompute_task 要求 chunk_index 连续，跨 gap 合并会
        # 导致 GPU 重算区间覆盖中间的 CPU chunks。
        contiguous = [pool[0]]
        for i in range(1, len(pool)):
            if int(pool[i]["chunk_index"]) == int(contiguous[-1]["chunk_index"]) + 1:
                contiguous.append(pool[i])
            else:
                break
        pool = contiguous

        max_n = min(len(pool), self.MAX_MERGE)
        for n in range(max_n, 0, -1):
            candidates = pool[:n]
            # 构造合并后的虚拟 IO task 用于 is_recompute_free 的准确成本估算
            if n > 1:
                merged_io = {
                    "req_id": candidates[0]["req_id"],
                    "num_of_tokens": sum(int(t["num_of_tokens"]) for t in candidates),
                    "start_token_offset": candidates[0]["start_token_offset"],
                    "predict_io_time": sum(float(t.get("predict_io_time", 0.0)) for t in candidates),
                }
                if ctx.is_recompute_free(rid, [merged_io]):
                    return [ctx.make_merged_recompute_task(candidates)]
            else:
                if ctx.is_recompute_free(rid, candidates):
                    return [ctx.make_recompute_task(candidates[0])]
        return None

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        gpu_inflight = ctx.gpu_q.inflight
        io_inflight = ctx.io_q.inflight

        # ── Mode 1: GPU recompute inflight → 调度 back IO（不变）──
        if gpu_inflight:
            picks = gpu_inflight[0].get("token_picks", [])
            is_all_recompute = picks and all(
                t.get("kind") == "RECOMPUTE_CHUNK" for t in picks
            )
            if is_all_recompute:
                recompute_req_ids = set(t["req_id"] for t in picks)
                for rid in recompute_req_ids:
                    same_req_io = [t for t in io_tasks if t["req_id"] == rid]
                    if same_req_io:
                        io_pick = max(same_req_io, key=lambda t: t.get("chunk_index", 0))
                        return (io_pick, None)
                return (None, None)
            else:
                return (None, None)

        # ── Mode 2: IO inflight, GPU 空闲 → 贪心 merge recomputes ──
        if io_inflight:
            inflight_req_ids = set(
                info.get("req_id") for info in io_inflight if info.get("req_id")
            )
            for rid in inflight_req_ids:
                same_req_io = sorted(
                    [t for t in io_tasks if t["req_id"] == rid],
                    key=lambda t: t.get("chunk_index", 0)
                )
                if same_req_io:
                    recs = self._greedy_recompute(ctx, rid, same_req_io)
                    if recs:
                        return (None, recs)
            return (None, None)

        # ── Mode 3: 都空闲 → 父类三分支 + 贪心 merge 双向 ──
        io_pick, token_picks = PolicyVllmDefaultLMcacheDefault.decide(
            self, ctx, io_tasks, ready_tokens)

        if io_pick is not None and token_picks is None:
            target_rid = io_pick["req_id"]
            cur_io_tasks = sorted(
                [t for t in io_tasks if t["req_id"] == target_rid],
                key=lambda t: t.get("chunk_index", 0)
            )

            if len(cur_io_tasks) >= 2:
                back_io = cur_io_tasks[-1]
                # front pool = 除了 back_io 之外的所有 IO task
                front_pool = [t for t in cur_io_tasks
                              if t.get("chunk_index") != back_io.get("chunk_index")]
                if front_pool:
                    recs = self._greedy_recompute(ctx, target_rid, front_pool)
                    if recs:
                        return (back_io, recs)

        return (io_pick, token_picks)


class PolicyBidaw(SchedulingPolicy):
    """
    Bidaw I/O-aware request scheduling (dual-queue separation + disk-HRRN).

    请求分类：
    - 有 SSD IO → PreparingQueue（disk-HRRN 排序，sticky 服务到完成）
    - 无 SSD IO → ReadyQueue（FIFO 调度计算）

    IO 调度规则：
    - disk-HRRN 选请求后，持续服务该请求的所有 IO（正序，一次一个 chunk）
    - 该请求 IO 全部完成后，重新 HRRN 排序选下一个请求
    - disk-HRRN 公式：ResponseRatio = 1 + WaitingTime / KVSize
      WaitingTime = 当前时间 - 请求到达时间
      KVSize = 该请求待 IO 的 chunk 数量（所有 chunk 等大，256 tokens）

    两个调度器独立并行：
    - IO 侧：disk-HRRN + sticky serving
    - GPU 侧：只调度 ReadyQueue 中的请求，FIFO 贪心填充 budget
    """

    name = "bidaw"

    def __init__(self, budget: int = 2048):
        self.budget = budget
        self._io_serving_req_id = None  # 当前正在服务 IO 的请求

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        # ============ 1. 按 req_id 分组 io_tasks ============
        io_by_req: Dict[int, List[dict]] = {}
        for t in io_tasks:
            io_by_req.setdefault(t["req_id"], []).append(t)
        io_req_ids = set(io_by_req)

        # ============ 2. IO pick: sticky serving + disk-HRRN ============
        io_pick = None
        if io_by_req:
            # 如果当前服务的请求还有 IO，继续服务
            if (self._io_serving_req_id is not None
                    and self._io_serving_req_id in io_by_req):
                io_pick = min(io_by_req[self._io_serving_req_id],
                              key=lambda t: t.get("chunk_index", 0))
            else:
                # 请求 IO 完成或首次选择 → HRRN 选新请求
                self._io_serving_req_id = None
                best_rid, best_score = None, -1.0
                for rid, tasks in io_by_req.items():
                    wait = ctx.now - ctx.req_arrival_time(rid)
                    kv_size = len(tasks)
                    score = 1.0 + wait / kv_size if kv_size > 0 else float('inf')
                    if score > best_score:
                        best_score, best_rid = score, rid
                if best_rid is not None:
                    self._io_serving_req_id = best_rid
                    io_pick = min(io_by_req[best_rid],
                                  key=lambda t: t.get("chunk_index", 0))
        else:
            self._io_serving_req_id = None

        # ============ 3. Compute pick: FIFO for non-IO requests only ============
        ready_non_io = [t for t in ready_tokens if t["req_id"] not in io_req_ids]

        KIND_PRI = {"DECODE": 0, "MISS_CHUNK": 1, "PREFILL": 2}
        ready_non_io.sort(key=lambda t: (
            ctx.req_arrival_time(t["req_id"]),
            t["req_id"],
            KIND_PRI.get(t["kind"], 99),
        ))

        batch = []
        budget = self.budget
        for t in ready_non_io:
            if budget <= 0:
                break
            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)
            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                if n <= budget:
                    batch.append(t)
                    budget -= n

        return (io_pick, batch or None)


class PolicyBidirectionalSimple(SchedulingPolicy):
    """
    简单双向调度策略：IO 单请求 FIFO + 倒序 IO + 正序重算

    核心思想：
    - IO 单请求处理：先完成一个请求的所有 IO，再处理下一个请求的 IO
    - GPU 跨请求混合：允许 DECODE + PREFILL 来自不同请求（与 vllm_default 一致）
    - IO：从后往前（高 chunk index 优先）
    - 重算：将最前面的 IO 任务转为重算，实现 IO/计算并行

    与 vllm_default 的区别：
    - vllm_default：IO 正序（先进先出），不做重算
    - 本策略：IO 倒序 + 前端重算，实现真正的双向并行

    执行逻辑：
    1. GPU 任务：贪心填充所有 ready_tokens（跨请求）
    2. IO 任务：
       a) 维护"当前 IO 请求"指针（有 IO 任务的请求 FIFO）
       b) 只处理当前请求的 IO 任务，从后往前
       c) 如果当前请求有多个 IO 任务，考虑将最前面的转为重算

    使用场景：测试双向调度的基本效果
    """

    name = "bidirectional_simple"

    def __init__(self, request_order: Union[str, List[int], Callable] = "fifo",
                 budget: int = 2048):
        self.request_order = request_order
        self.budget = budget
        self.cur_io_req_id = None  # 当前正在处理 IO 的请求 ID

    def _ensure_cur_io(self, ctx: ScheduleContext, io_tasks: List[dict]):
        """确保 cur_io_req_id 指向一个有 IO 任务的活跃请求"""
        # 如果当前请求还有 IO 任务，保持不变
        if self.cur_io_req_id is not None:
            has_io = any(t.get("req_id") == self.cur_io_req_id for t in io_tasks)
            if has_io:
                return
        # 否则切换到下一个有 IO 任务的请求（按 FIFO 顺序）
        io_req_ids = list(set(t.get("req_id") for t in io_tasks))
        if not io_req_ids:
            self.cur_io_req_id = None
            return
        order = ctx.order_req_ids(io_req_ids, mode=self.request_order)
        self.cur_io_req_id = order[0] if order else None

    def decide(self, ctx: ScheduleContext, io_tasks: List[dict], ready_tokens: List[dict]):
        batch = []
        budget = self.budget

        # ============ GPU 任务规划（跨请求，与 vllm_default 一致）============
        for t in ready_tokens:
            if budget <= 0:
                break

            kind = t.get("kind")
            n = t.get("num_of_tokens") or t.get("max_num_of_tokens", 0)

            if kind == "PREFILL":
                actual_n = min(n, budget)
                if actual_n > 0:
                    batch.append(ctx.materialize_prefill(t, actual_n))
                    budget -= actual_n
            else:
                # DECODE, MISS_CHUNK 等：需要完整 token 数
                if n <= budget:
                    batch.append(t)
                    budget -= n

        # ============ IO 任务规划（单请求，倒序 + 可选重算）============
        self._ensure_cur_io(ctx, io_tasks)
        rid = self.cur_io_req_id

        io_pick = None
        recompute_chunk_idx = None

        if rid is not None:
            # 过滤当前请求的 IO 任务，从后往前排序
            cur_io_tasks = [t for t in io_tasks if t.get("req_id") == rid]
            io_sorted = sorted(cur_io_tasks, key=lambda t: -t.get("chunk_index", 0))

            # 如果 GPU 还有 budget 且当前请求有多个 IO 任务，考虑重算
            if budget > 0 and len(io_sorted) >= 4:
                # 选最前面的 IO 任务转为重算（chunk_index 最小的）
                front_io = min(io_sorted, key=lambda t: t.get("chunk_index", 0))
                n_tokens = front_io.get("num_of_tokens", 0)

                if n_tokens <= budget:
                    rec = ctx.make_recompute_task(front_io)
                    batch.append(rec)
                    budget -= n_tokens
                    recompute_chunk_idx = front_io.get("chunk_index")

            # IO 选择：从后往前，排除重算的 chunk
            for t in io_sorted:
                if recompute_chunk_idx is not None and t.get("chunk_index") == recompute_chunk_idx:
                    continue
                io_pick = t
                break

        return (io_pick, batch if batch else None)


# =============================================================================
# Part 6: AsyncScheduler (event-driven simulation)
# =============================================================================
class AsyncScheduler:
    """
    Event-driven async scheduler:
    - IO queue: SerialQueue
    - GPU queue: SerialQueue, but payload is a GPU_BATCH with token budget
    """

    def __init__(
        self,
        *,
        requests: List[dict],
        task_db: Dict[int, dict],
        policy: SchedulingPolicy,
        max_inflight_io: int = 4,
        max_inflight_compute: int = 2,
        token_budget: int = 2048,
        compute_time_model: Optional[SimpleComputeTimeModel] = None,
        io_time_model: Optional[IOTimeModel] = None,
        gpu_inter_task_gap: float = 0.1,  # overhead between GPU batches (ms)
        cpu_pin_max_bytes: Optional[int] = None,  # CPU pinned memory threshold (None = unlimited)
        gpu_memory_max_pages: Optional[int] = None,  # GPU memory threshold in pages (None = unlimited)
    ):
        self.requests_by_id = {int(r["req_id"]): r for r in requests}
        self.task_db = task_db
        self.policy = policy

        self.io_q = SerialQueue(max_inflight=max_inflight_io)
        self.gpu_q = SerialQueue(max_inflight=max_inflight_compute, inter_task_gap=gpu_inter_task_gap)

        self.token_budget = int(token_budget)
        self.compute_time_model = compute_time_model or SimpleComputeTimeModel()
        self.io_time_model = io_time_model or IOTimeModel()

        self.now: float = 0.0
        self.actions: List[dict] = []

        # GPU memory tracking: req_id -> current token position (end of computed range)
        self.gpu_memory_tokens: Dict[int, int] = {}

        # CPU pinned memory tracking: (req_id, chunk_index) -> pinned bytes
        self.cpu_pinned_chunks: Dict[Tuple[int, int], int] = {}
        self.cpu_pin_max_bytes = cpu_pin_max_bytes

        # GPU memory threshold (pages)
        self.gpu_memory_max_pages = gpu_memory_max_pages

        self._normalize_requests()

    # -------- request/chunk helpers --------
    def _chunk(self, req_id: int, chunk_index: int) -> dict:
        return self.requests_by_id[req_id]["chunks"][chunk_index]

    def _normalize_requests(self):
        """
        Fill defaults and precompute:
          - chunk_start_offsets
          - hit_prefix_len
          - prefill_total
          - timing metrics fields
        """
        for req in self.requests_by_id.values():
            req.setdefault("arrival_time", 0.0)

            if "prompt_len" not in req:
                raise ValueError(f"req {req['req_id']} missing prompt_len")
            if "decode_target" not in req:
                raise ValueError(f"req {req['req_id']} missing decode_target")

            req.setdefault("prefill_done", 0)
            req.setdefault("prefill_inflight", 0)
            req.setdefault("decode_done", 0)
            req.setdefault("decode_inflight", 0)
            req.setdefault("num_of_computed", 0)

            # Timing metrics (initialized to None, set during scheduling)
            req["_first_action_ts"] = None      # 第一个任务开始的时间戳
            req["_prefill_end_ts"] = None       # prefill 阶段结束时间（最后一个 PREFILL 完成）
            req["_decode_start_ts"] = None      # 第一个 DECODE 开始的时间
            req["_decode_records"] = []         # 每次 decode 的记录: [{start_ts, end_ts, duration}]
            req["_current_decode_start"] = None # 当前 decode 的开始时间（临时）

            # Precompute prefix chunk offsets and prefix length
            offsets = []
            off = 0
            for ch in req["chunks"]:
                offsets.append(off)
                meta = self.task_db[ch["task_id"]]
                off += int(meta["num_of_tokens"])
            req["chunk_start_offsets"] = offsets
            req["hit_prefix_len"] = off
            req["prefill_total"] = max(0, int(req["prompt_len"]) - int(req["hit_prefix_len"]))

    # -------- GPU memory tracking helpers --------
    def _tokens_to_pages(self, num_tokens: int) -> int:
        """Convert token count to pages (ceil division, 16 tokens/page)."""
        return (num_tokens + GPU_PAGE_SIZE_TOKENS - 1) // GPU_PAGE_SIZE_TOKENS

    def _get_total_gpu_pages(self) -> int:
        """Get total GPU memory usage in pages."""
        return sum(self._tokens_to_pages(t) for t in self.gpu_memory_tokens.values())

    def _get_gpu_memory_mb(self, pages: int) -> float:
        """Convert pages to MB."""
        return pages * GPU_PAGE_SIZE_KB / 1024.0

    # -------- CPU pinned memory tracking helpers --------
    def _get_chunk_bytes(self, num_tokens: int) -> int:
        """Calculate bytes for a chunk based on token count."""
        return num_tokens * self.io_time_model.kv_bytes_per_token

    def _get_total_cpu_pinned_bytes(self) -> int:
        """Get total CPU pinned memory in bytes."""
        return sum(self.cpu_pinned_chunks.values())

    def _get_cpu_pinned_mb(self) -> float:
        """Get total CPU pinned memory in MB."""
        return self._get_total_cpu_pinned_bytes() / (1024 * 1024)

    def _can_pin_cpu_memory(self, additional_bytes: int) -> bool:
        """Check if we can pin additional CPU memory without exceeding threshold."""
        if self.cpu_pin_max_bytes is None:
            return True
        return self._get_total_cpu_pinned_bytes() + additional_bytes <= self.cpu_pin_max_bytes

    def _pin_cpu_chunk(self, req_id: int, chunk_index: int, num_tokens: int):
        """Mark a chunk as pinned in CPU memory (called on IO completion)."""
        key = (req_id, chunk_index)
        if key not in self.cpu_pinned_chunks:
            self.cpu_pinned_chunks[key] = self._get_chunk_bytes(num_tokens)

    def _unpin_cpu_chunk(self, req_id: int, chunk_index: int):
        """Unpin a chunk from CPU memory."""
        self.cpu_pinned_chunks.pop((req_id, chunk_index), None)

    def _unpin_completed_io_chunks(self, req_id: int):
        """Unpin all IO_Completed chunks for a request (called when compute starts)."""
        req = self.requests_by_id[req_id]
        for idx, ch in enumerate(req["chunks"]):
            if ch["status"] == "IO_Completed":
                self._unpin_cpu_chunk(req_id, idx)

    def _req_done(self, req: dict) -> bool:
        chunks_done = all(
            c["status"] in ("IO_Completed", "Recom_Completed") for c in req["chunks"]
        )
        if not chunks_done:
            return False

        if int(req["prefill_done"]) != int(req["prefill_total"]):
            return False
        if int(req["prefill_inflight"]) != 0:
            return False

        if int(req["decode_done"]) != int(req["decode_target"]):
            return False
        if int(req["decode_inflight"]) != 0:
            return False

        return True

    def _all_done(self) -> bool:
        return all(self._req_done(req) for req in self.requests_by_id.values())

    # -------- dependency: refresh Ready for MISS chunks --------
    def _refresh_compute_ready_flags(self, req: dict):
        """
        For prefix chunks with meta.kind == "COMPUTE", set Pending->Ready when all previous chunks completed.
        This is unchanged from your original design.
        """
        deps_done = True
        for idx, ch in enumerate(req["chunks"]):
            meta = self.task_db[ch["task_id"]]
            status = ch["status"]
            completed = status in ("IO_Completed", "Recom_Completed")

            if meta["kind"] == "COMPUTE":
                if status == "Pending" and deps_done:
                    ch["status"] = "Ready"
                deps_done = deps_done and completed
            else:
                deps_done = deps_done and completed

    # -------- build task candidates --------
    def _build_tasks(self) -> Tuple[List[dict], List[dict]]:
        io_tasks: List[dict] = []
        ready_tokens: List[dict] = []

        for req in self.requests_by_id.values():
            if float(req["arrival_time"]) > self.now:
                continue

            self._refresh_compute_ready_flags(req)

            rid = int(req["req_id"])
            deps_done = True

            # --- prefix chunks ---
            for idx, ch in enumerate(req["chunks"]):
                meta = self.task_db[ch["task_id"]]
                start_off = int(req["chunk_start_offsets"][idx])
                completed = ch["status"] in ("IO_Completed", "Recom_Completed")

                if meta["kind"] == "IO":
                    if ch["status"] == "Pending":
                        n_tokens = int(meta["num_of_tokens"])
                        chunk_bytes = self._get_chunk_bytes(n_tokens)
                        # Pre-policy: only offer IO task if CPU pin memory has headroom
                        if self._can_pin_cpu_memory(chunk_bytes):
                            io_tasks.append(
                                {
                                    "req_id": rid,
                                    "chunk_index": idx,
                                    "start_token_offset": start_off,
                                    "num_of_tokens": n_tokens,
                                    "chunk_bytes": chunk_bytes,
                                    "predict_io_time": self.io_time_model.io_time(n_tokens),
                                    "predict_recompute_time": self.compute_time_model.segment_time(
                                        "RECOMPUTE_CHUNK", n_tokens, start_offset=start_off
                                    ),
                                }
                            )

                else:  # meta["kind"] == "COMPUTE" (MISS chunk)
                    if ch["status"] == "Ready":
                        n_tokens = int(meta["num_of_tokens"])
                        ready_tokens.append(
                            {
                                "kind": "MISS_CHUNK",
                                "req_id": rid,
                                "chunk_index": idx,
                                "start_token_offset": start_off,
                                "num_of_tokens": n_tokens,
                                "max_num_of_tokens": None,
                                "predict_compute_time": self.compute_time_model.segment_time(
                                    "MISS_CHUNK", n_tokens, start_offset=start_off
                                ),
                            }
                        )

                deps_done = deps_done and completed

            # --- post-prefix PREFILL / DECODE ---
            if deps_done:
                assigned = int(req["prefill_done"]) + int(req["prefill_inflight"])
                remaining_prefill = int(req["prefill_total"]) - assigned
                if remaining_prefill > 0:
                    ready_tokens.append(
                        {
                            "kind": "PREFILL",
                            "req_id": rid,
                            "chunk_index": None,
                            "start_token_offset": int(req["hit_prefix_len"]) + assigned,
                            "num_of_tokens": None,
                            "max_num_of_tokens": remaining_prefill,
                            "predict_compute_time": None,
                        }
                    )

                # DECODE is available only when PREFILL fully done and no inflight
                if remaining_prefill == 0 and int(req["prefill_inflight"]) == 0:
                    if int(req["decode_done"]) < int(req["decode_target"]) and int(
                        req["decode_inflight"]
                    ) == 0:
                        decode_offset = int(req["prompt_len"]) + int(req["decode_done"])
                        ready_tokens.append(
                            {
                                "kind": "DECODE",
                                "req_id": rid,
                                "chunk_index": None,
                                "start_token_offset": decode_offset,
                                "num_of_tokens": 1,
                                "max_num_of_tokens": None,
                                "predict_compute_time": self.compute_time_model.segment_time(
                                    "DECODE", 1, start_offset=decode_offset
                                ),
                            }
                        )

        return io_tasks, ready_tokens

    # -------- submit IO --------
    def _submit_io(self, io_task: dict) -> bool:
        ch = self._chunk(io_task["req_id"], io_task["chunk_index"])
        if ch["status"] != "Pending":
            return False

        # Post-policy: verify CPU pin memory constraint
        chunk_bytes = io_task.get("chunk_bytes",
                                   self._get_chunk_bytes(io_task["num_of_tokens"]))
        if not self._can_pin_cpu_memory(chunk_bytes):
            return False

        # Pin CPU memory immediately when IO is submitted (reserve memory)
        # Memory will be unpinned when compute task that uses this chunk starts
        self._pin_cpu_chunk(io_task["req_id"], io_task["chunk_index"], io_task["num_of_tokens"])

        ch["status"] = "Running"
        start, end = self.io_q.submit(
            self.now,
            float(io_task["predict_io_time"]),
            payload={"type": "IO", **io_task},
        )

        # Record first action timestamp
        rid = io_task["req_id"]
        req = self.requests_by_id[rid]
        if req["_first_action_ts"] is None:
            req["_first_action_ts"] = start

        self.actions.append(
            {
                "time_ms": start,
                "action_type": "SSD_IO_START",
                "req_id": io_task["req_id"],
                "chunk_index": io_task["chunk_index"],
                "num_of_tokens": io_task["num_of_tokens"],
                "start_token_offset": io_task["start_token_offset"],
                "duration_ms": end - start,
                "end_time_ms": end,
                "cpu_pinned_bytes": self._get_total_cpu_pinned_bytes(),
                "cpu_pinned_mb": self._get_cpu_pinned_mb(),
            }
        )
        return True

    # -------- submit GPU batch --------
    def _submit_gpu_batch(self, token_tasks: List[dict]) -> bool:
        if not token_tasks:
            return False

        # validate and compute total tokens
        total_tokens = 0
        for t in token_tasks:
            if t.get("num_of_tokens") is None:
                return False
            total_tokens += int(t["num_of_tokens"])
        if total_tokens <= 0:
            return False

        # mark inflight / running state to prevent duplicates
        for t in token_tasks:
            rid = int(t["req_id"])
            req = self.requests_by_id[rid]
            kind = t["kind"]

            if kind in ("MISS_CHUNK", "RECOMPUTE_CHUNK"):
                # merged recompute: 多个 chunk 合并为一个 task
                chunk_indices = t.get("merged_chunk_indices", [int(t["chunk_index"])])
                for idx in chunk_indices:
                    ch = self._chunk(rid, idx)

                    if kind == "MISS_CHUNK" and ch["status"] != "Ready":
                        return False
                    if kind == "RECOMPUTE_CHUNK" and ch["status"] != "Pending":
                        return False

                    ch["status"] = "Running"

            elif kind == "PREFILL":
                n = int(t["num_of_tokens"])
                if n <= 0:
                    return False
                # In this simplified model, prefill can be queued freely as long as it is contiguous,
                # which is guaranteed by _build_tasks() (start offset uses prefill_done + prefill_inflight).
                req["prefill_inflight"] = int(req["prefill_inflight"]) + n

            elif kind == "DECODE":
                if int(req["decode_inflight"]) != 0:
                    return False
                if int(req["decode_done"]) >= int(req["decode_target"]):
                    return False
                req["decode_inflight"] = 1

            else:
                raise ValueError(f"Unknown token kind: {kind}")

        duration = self.compute_time_model.batch_time(token_tasks)
        start, end = self.gpu_q.submit(
            self.now,
            float(duration),
            payload={
                "type": "GPU_BATCH",
                "token_tasks": token_tasks,
                "total_tokens": total_tokens,
            },
        )

        # Store start/end in payload after submit (for completion handler)
        self.gpu_q.inflight[-1]["payload"]["start_time"] = start
        self.gpu_q.inflight[-1]["payload"]["end_time"] = end

        # Record timing metrics for each task in batch
        for t in token_tasks:
            rid = int(t["req_id"])
            req = self.requests_by_id[rid]
            kind = t["kind"]

            # First action timestamp
            if req["_first_action_ts"] is None:
                req["_first_action_ts"] = start

            # Decode timing
            if kind == "DECODE":
                if req["_decode_start_ts"] is None:
                    req["_decode_start_ts"] = start
                # Record current decode start for later completion handling
                req["_current_decode_start"] = start

        # ---- CPU pinned memory tracking: unpin chunks loaded to GPU ----
        # When PREFILL or DECODE starts, load completed IO chunks to GPU and unpin
        # RECOMPUTE_CHUNK and MISS_CHUNK don't use IO-loaded data, so no unpin
        cpu_pinned_before = self._get_total_cpu_pinned_bytes()

        for t in token_tasks:
            rid = int(t["req_id"])
            kind = t["kind"]

            if kind in ("PREFILL", "DECODE"):
                # These tasks use all completed prefix chunks
                # Unpin all IO_Completed chunks for this request
                self._unpin_completed_io_chunks(rid)

        cpu_pinned_after = self._get_total_cpu_pinned_bytes()

        # ---- GPU memory tracking ----
        # Memory BEFORE compute (current state)
        memory_before_pages = self._get_total_gpu_pages()

        # Update memory for each task in batch (state AFTER compute completes)
        for t in token_tasks:
            rid = int(t["req_id"])
            end_token = t["start_token_offset"] + t["num_of_tokens"]
            current_end = self.gpu_memory_tokens.get(rid, 0)
            if end_token > current_end:
                self.gpu_memory_tokens[rid] = end_token

        # Memory AFTER compute
        memory_after_pages = self._get_total_gpu_pages()

        # Post-policy check: GPU memory threshold (warning only, no constraint)
        if self.gpu_memory_max_pages is not None and memory_after_pages > self.gpu_memory_max_pages:
            logger.warning(
                f"[GPU Memory] Exceeds threshold: {memory_after_pages} pages "
                f"({self._get_gpu_memory_mb(memory_after_pages):.1f} MB) > "
                f"{self.gpu_memory_max_pages} pages "
                f"({self._get_gpu_memory_mb(self.gpu_memory_max_pages):.1f} MB) "
                f"at t={self.now:.2f}ms"
            )

        self.actions.append(
            {
                "time_ms": start,
                "action_type": "GPU_BATCH_START",
                "total_tokens": total_tokens,
                "duration_ms": end - start,
                "end_time_ms": end,
                "gpu_memory_before_pages": memory_before_pages,
                "gpu_memory_before_mb": self._get_gpu_memory_mb(memory_before_pages),
                "gpu_memory_after_pages": memory_after_pages,
                "gpu_memory_after_mb": self._get_gpu_memory_mb(memory_after_pages),
                "cpu_pinned_before_bytes": cpu_pinned_before,
                "cpu_pinned_before_mb": cpu_pinned_before / (1024 * 1024),
                "cpu_pinned_after_bytes": cpu_pinned_after,
                "cpu_pinned_after_mb": cpu_pinned_after / (1024 * 1024),
                "token_tasks": [
                    {
                        "kind": t["kind"],
                        "req_id": t["req_id"],
                        "chunk_index": t.get("chunk_index"),
                        "num_of_tokens": t["num_of_tokens"],
                        "start_token_offset": t["start_token_offset"],
                    }
                    for t in token_tasks
                ],
            }
        )
        return True

    # -------- completion polling --------
    def _poll_completed_and_update(self):
        # IO completion
        for item in self.io_q.poll_completed(self.now):
            t = item["payload"]
            rid = t["req_id"]
            idx = t["chunk_index"]
            self._chunk(rid, idx)["status"] = "IO_Completed"

            # Note: CPU memory was already pinned when IO was submitted
            # It will be unpinned when compute task that uses this chunk starts

            self.actions.append(
                {
                    "time_ms": self.now,
                    "action_type": "SSD_IO_END",
                    "req_id": rid,
                    "chunk_index": idx,
                    "cpu_pinned_bytes": self._get_total_cpu_pinned_bytes(),
                    "cpu_pinned_mb": self._get_cpu_pinned_mb(),
                }
            )

        # GPU batch completion
        for item in self.gpu_q.poll_completed(self.now):
            payload = item["payload"]
            token_tasks = payload["token_tasks"]
            batch_start = payload.get("start_time", self.now)
            batch_end = payload.get("end_time", self.now)

            for t in token_tasks:
                rid = int(t["req_id"])
                req = self.requests_by_id[rid]
                kind = t["kind"]

                if kind in ("MISS_CHUNK", "RECOMPUTE_CHUNK"):
                    # merged recompute: 更新所有合并 chunk 的状态
                    chunk_indices = t.get("merged_chunk_indices", [int(t["chunk_index"])])
                    for cidx in chunk_indices:
                        self._chunk(rid, cidx)["status"] = "Recom_Completed"

                elif kind == "PREFILL":
                    n = int(t["num_of_tokens"])
                    req["prefill_inflight"] = int(req["prefill_inflight"]) - n
                    req["prefill_done"] = int(req["prefill_done"]) + n
                    req["num_of_computed"] = int(req["num_of_computed"]) + n

                    # Check if this completes prefill phase
                    if req["prefill_done"] == req["prefill_total"] and req["prefill_inflight"] == 0:
                        req["_prefill_end_ts"] = self.now

                elif kind == "DECODE":
                    req["decode_inflight"] = int(req["decode_inflight"]) - 1
                    req["decode_done"] = int(req["decode_done"]) + 1
                    req["num_of_computed"] = int(req["num_of_computed"]) + 1

                    # Record decode duration
                    decode_start = req.get("_current_decode_start", batch_start)
                    req["_decode_records"].append({
                        "start_ts": decode_start,
                        "end_ts": self.now,
                        "duration_ms": self.now - decode_start,
                    })
                    req["_current_decode_start"] = None

            # ---- GPU/CPU memory tracking: release memory for completed requests ----
            completed_req_ids = set()
            for t in token_tasks:
                rid = int(t["req_id"])
                if rid not in completed_req_ids:
                    req = self.requests_by_id[rid]
                    if self._req_done(req):
                        self.gpu_memory_tokens.pop(rid, None)
                        # Cleanup any remaining CPU pinned chunks
                        for idx in range(len(req["chunks"])):
                            self._unpin_cpu_chunk(rid, idx)
                        completed_req_ids.add(rid)

            self.actions.append(
                {
                    "time_ms": self.now,
                    "action_type": "GPU_BATCH_END",
                    "total_tokens": payload["total_tokens"],
                    "gpu_memory_pages": self._get_total_gpu_pages(),
                    "gpu_memory_mb": self._get_gpu_memory_mb(self._get_total_gpu_pages()),
                    "cpu_pinned_bytes": self._get_total_cpu_pinned_bytes(),
                    "cpu_pinned_mb": self._get_cpu_pinned_mb(),
                }
            )

    # -------- one scheduling step --------
    def step(self, now: float):
        self.now = float(now)
        self._poll_completed_and_update()

        if (not self.io_q.can_submit()) and (not self.gpu_q.can_submit()):
            return

        # fill inflight windows
        while self.io_q.can_submit() or self.gpu_q.can_submit():
            io_tasks, ready_tokens = self._build_tasks()

            ctx = ScheduleContext(
                now=self.now,
                requests_by_id=self.requests_by_id,
                io_q=self.io_q,
                gpu_q=self.gpu_q,
                io_tasks=io_tasks,
                ready_tokens=ready_tokens,
                token_budget=self.token_budget,
                compute_time_model=self.compute_time_model,
                task_db=self.task_db,
                cpu_pinned_bytes=self._get_total_cpu_pinned_bytes(),
                cpu_pin_max_bytes=self.cpu_pin_max_bytes,
            )

            io_pick, token_picks = self.policy.decide(ctx, io_tasks, ready_tokens)

            # conflict guard: if a chunk is selected for RECOMPUTE on GPU, do not also submit its IO.
            if io_pick is not None and token_picks:
                io_rid = io_pick["req_id"]
                io_cidx = io_pick["chunk_index"]
                for t in token_picks:
                    if t.get("kind") == "RECOMPUTE_CHUNK" and t["req_id"] == io_rid and t["chunk_index"] == io_cidx:
                        io_pick = None
                        break

            submitted = False
            if io_pick is not None and self.io_q.can_submit():
                submitted |= self._submit_io(io_pick)

            if token_picks is not None and self.gpu_q.can_submit():
                submitted |= self._submit_gpu_batch(token_picks)

            if not submitted:
                break

    # -------- collect request statistics --------
    def get_request_stats(self) -> Dict[int, dict]:
        """
        Collect timing statistics for each request.

        LLM Inference Latency Metrics:
            - TTFT (Time To First Token): arrival to first decode start
            - TPOT (Time Per Output Token): average time per token during decode
            - ITL (Inter-Token Latency): time between consecutive tokens (same as TBT)

        Returns dict keyed by req_id with:
            - arrival_time: request arrival timestamp
            - wait_duration: time from arrival to first action
            - first_action_ts: timestamp of first IO or GPU task
            - prefill_end_ts: timestamp when prefill phase completed
            - prefill_duration: duration of prefill phase (first_action to prefill_end)
            - decode_start_ts: timestamp of first decode
            - ttft: Time To First Token (arrival to decode_start)
            - tpot: Time Per Output Token (average, excluding first token)
            - decode_records: list of {start_ts, end_ts, duration_ms, itl_ms} for each decode
              - itl_ms: Inter-Token Latency (time since previous token's end_ts)
            - total_duration: from arrival to last decode completion
        """
        stats = {}
        for rid, req in self.requests_by_id.items():
            arrival = float(req["arrival_time"])
            first_action = req.get("_first_action_ts")
            prefill_end = req.get("_prefill_end_ts")
            decode_start = req.get("_decode_start_ts")
            decode_records_raw = req.get("_decode_records", [])

            # Calculate derived metrics
            wait_duration = None
            if first_action is not None:
                wait_duration = first_action - arrival

            prefill_duration = None
            if first_action is not None and prefill_end is not None:
                prefill_duration = prefill_end - first_action
            elif first_action is not None and decode_start is not None:
                # If no prefill (e.g., only MISS chunks), use decode_start
                prefill_duration = decode_start - first_action

            # TTFT: Time To First Token (from arrival to first decode start)
            ttft = None
            if decode_start is not None:
                ttft = decode_start - arrival

            total_duration = None
            if decode_records_raw:
                last_decode_end = decode_records_raw[-1]["end_ts"]
                total_duration = last_decode_end - arrival

            # Add ITL (Inter-Token Latency) to decode_records
            # ITL = current end_ts - previous end_ts
            decode_records = []
            prev_end_ts = None
            for rec in decode_records_raw:
                new_rec = dict(rec)  # Copy original record
                if prev_end_ts is not None:
                    new_rec["itl_ms"] = rec["end_ts"] - prev_end_ts
                else:
                    new_rec["itl_ms"] = None  # First token has no ITL
                prev_end_ts = rec["end_ts"]
                decode_records.append(new_rec)

            # TPOT: Time Per Output Token
            # = (last_token_end - first_token_end) / (num_tokens - 1)
            # This gives average inter-token time
            tpot = None
            if len(decode_records_raw) > 1:
                first_end = decode_records_raw[0]["end_ts"]
                last_end = decode_records_raw[-1]["end_ts"]
                tpot = (last_end - first_end) / (len(decode_records_raw) - 1)
            elif len(decode_records_raw) == 1:
                # Only one token, use its duration as TPOT
                tpot = decode_records_raw[0]["duration_ms"]

            stats[rid] = {
                "arrival_time": arrival,
                "wait_duration": wait_duration,
                "first_action_ts": first_action,
                "prefill_end_ts": prefill_end,
                "prefill_duration": prefill_duration,
                "decode_start_ts": decode_start,
                "ttft": ttft,
                "tpot": tpot,
                "decode_records": decode_records,
                "total_duration": total_duration,
            }
        return stats

    # -------- run simulation to completion --------
    def run_to_completion(self, max_iterations: int = 100000) -> Tuple[float, List[dict], Dict[int, dict]]:
        """
        Event-driven:
        - Always jump to the next earliest event among:
            - next IO completion
            - next GPU completion
            - next request arrival time

        Returns:
            (final_time_ms, actions, request_stats)
        """
        # Start at t=0
        self.step(0.0)

        for _ in range(int(max_iterations)):
            if self._all_done():
                return self.now, self.actions, self.get_request_stats()

            next_io = self.io_q.peek_next_completion()
            next_gpu = self.gpu_q.peek_next_completion()

            # next arrival event (if any future arrival exists)
            future_arrivals = [
                float(req["arrival_time"])
                for req in self.requests_by_id.values()
                if float(req["arrival_time"]) > self.now
            ]
            next_arrival = min(future_arrivals) if future_arrivals else None

            candidates = [t for t in [next_io, next_gpu, next_arrival] if t is not None]
            if not candidates:
                # Deadlock: no inflight work, no future arrivals, but not all done.
                raise RuntimeError("Deadlock: no events left but not all requests are done.")

            next_time = min(candidates)
            # Avoid infinite loops if next_time doesn't advance due to numerical issues
            if next_time <= self.now + 1e-12:
                next_time = self.now + 1e-6

            self.step(next_time)

        raise RuntimeError("Exceeded max_iterations without completion.")
