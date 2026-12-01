# SPDX-License-Identifier: Apache-2.0
"""
DSchedVLLMAdapter: dsched scheduling framework adapter for vLLM.

This adapter bridges vLLM's scheduler interface to dsched's policy-based
scheduling. It allows the same dsched policies to work for both simulation
and real vLLM execution.

Key components:
- VirtualIOQueue/VirtualGPUQueue: Simulate dsched's SerialQueue using vLLM state
- VLLMScheduleContext: Adapts vLLM state to dsched's ScheduleContext interface
- DSchedVLLMAdapter: Main scheduler class that overrides schedule() and schedule_io_only()

Usage:
    vllm serve model --scheduler-cls dsched.dsched_vllm.DSchedVLLMAdapter

    # Set policy via environment variable
    DSCHED_POLICY=vllm_decode_then_fill vllm serve ...
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, List, Optional, Tuple, Any, Union, Callable, Iterable, TYPE_CHECKING

from vllm.logger import init_logger
from dsched.trace.perfetto_collector import (
    is_perfetto_enabled,
    record_chunk_status_check,
    record_decide_both_start,
    record_decide_both_end,
    record_io_task_submit,
    record_policy_decide_start,
    record_policy_decide_end,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.output import (
    SchedulerOutput,
    NewRequestData,
    CachedRequestData,
)
from vllm.v1.request import Request, RequestStatus
from dsched.dsched_vllm.io_task_mq import IOTask, IOTaskResult

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlocks
    from dsched.dsched_vllm.io_task_mq import IOTaskMessageQueue
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.engine import EngineCoreOutputs

# Import dsched IO state management
from dsched.io_state import DSchedIOStateManager, DSchedChunkState, DSchedChunkLocation

# Use vllm.dsched.* prefix so logs inherit vLLM's logging configuration
logger = init_logger("vllm.dsched.adapter")

# Try to import dsched components
try:
    from dsched.dsched import (
        PolicySingleToken,
        PolicyVllmDefaultLMcacheDefault,
        PolicyVllmDefaultLMcacheDefaultSync,
        PolicyBidirSync,
        PolicyBidirSafeSync,
        PolicyBidirSafeSyncMerge,
        PolicyVllmDefaultLMCachePrefetch,
        PolicyVllmDefaultLMCachePrefetchOneReq,
        PolicyVllmDefaultLargePrefillBudget,
        PolicyVllmDefaultIoReverse,
        PolicyBidir,
        PolicyBidirIOUnblock,
        PolicyBidirSafe,
        PolicyBidirSafeMerge,
        PolicyBidirSafeIOUnblock,
        PolicyBidirSafeMergeIOUnblock,
        PolicyBidirSafeMergeIOUnblockParallel,
        PolicyBidirSafeMergeIOUnblockPrefetchCtl,
        PolicyBidirSafeMergeIOUnblockPF1,
        PolicyBidirSafeMergeIOUnblockPF2,
        PolicyBidirSafeMergeIOUnblockPF3,
        PolicyBidirSafeMergeIOUnblockPF4,
        PolicyBidaw,
        PolicyBidirectionalSimple,
        IOTimeModel,
        SchedulingPolicy,
    )
    from dsched.dsched_vllm.time_model import ComputeTimeModel
    DSCHED_AVAILABLE = True
except ImportError as e:
    DSCHED_AVAILABLE = False
    logger.warning(f"dsched not available: {e}")

# Policy registry
POLICY_REGISTRY = {}
if DSCHED_AVAILABLE:
    POLICY_REGISTRY = {
        "one": PolicySingleToken,
        "vllm_default_lmcache_default": PolicyVllmDefaultLMcacheDefault,
        "vllm_default_lmcache_default_sync": PolicyVllmDefaultLMcacheDefaultSync,
        "vllm_default_lmcache_prefetch": PolicyVllmDefaultLMCachePrefetch,
        "vllm_default_lmcache_prefetch_one_req": PolicyVllmDefaultLMCachePrefetchOneReq,
        "vllm_default_large_prefill_budget": PolicyVllmDefaultLargePrefillBudget,
        "vllm_default_io_reverse": PolicyVllmDefaultIoReverse,
        "bidir": PolicyBidir,
        "bidir_io_unblock": PolicyBidirIOUnblock,
        "bidir_safe": PolicyBidirSafe,
        "bidir_safe_merge": PolicyBidirSafeMerge,
        "bidir_safe_io_unblock": PolicyBidirSafeIOUnblock,
        "lsched": PolicyBidirSafeMergeIOUnblock,  # the LSched strategy evaluated in the paper
        "bidir_safe_merge_io_unblock": PolicyBidirSafeMergeIOUnblock,
        "bidir_safe_merge_io_unblock_parallel": PolicyBidirSafeMergeIOUnblockParallel,
        "bidir_safe_merge_io_unblock_prefetch_ctl": PolicyBidirSafeMergeIOUnblockPrefetchCtl,
        "bidir_safe_merge_io_unblock_pf1": PolicyBidirSafeMergeIOUnblockPF1,
        "bidir_safe_merge_io_unblock_pf2": PolicyBidirSafeMergeIOUnblockPF2,
        "bidir_safe_merge_io_unblock_pf3": PolicyBidirSafeMergeIOUnblockPF3,
        "bidir_safe_merge_io_unblock_pf4": PolicyBidirSafeMergeIOUnblockPF4,
        "bidir_sync": PolicyBidirSync,
        "bidir_safe_sync": PolicyBidirSafeSync,
        "bidir_safe_sync_merge": PolicyBidirSafeSyncMerge,
        "bidaw": PolicyBidaw,
        "bidirectional_simple": PolicyBidirectionalSimple,
        "vllm_default": PolicyVllmDefaultLMcacheDefault,
        "vllm_default_own_budget": PolicyVllmDefaultLargePrefillBudget,
    }


def get_policy(policy_name: str):
    """Get policy instance by name."""
    if policy_name not in POLICY_REGISTRY:
        raise ValueError(
            f"Unknown policy: {policy_name}. Available: {list(POLICY_REGISTRY.keys())}"
        )
    return POLICY_REGISTRY[policy_name]()


# =============================================================================
# Virtual Queue Classes
# =============================================================================


class VirtualIOQueue:
    """
    IO 队列的时间感知虚拟模型。

    通过 DSchedVLLMAdapter 上的 ``_inflight_io_tasks`` 追踪已提交 IO 任务的
    提交时间和预测耗时，提供精确的 queue_wall_time 估计。

    接口与 dsched 模拟器中的 SerialQueue 兼容:
    - inflight: 当前正在执行的 IO 任务列表
    - can_submit(): 是否还能提交更多 IO
    - queue_wall_time(now): 距离 IO 队列完全空闲还有多久 (ms)
    - queue_wall_time_for_request(now, req_id): 某请求已提交 IO 的剩余时间 (ms)
    """

    def __init__(self, scheduler: "DSchedVLLMAdapter"):
        self.scheduler = scheduler

    @property
    def inflight(self) -> List[dict]:
        """当前已提交但未完成的 IO 任务。

        从 adapter._inflight_io_tasks 中获取，每条记录包含
        (submit_time, predicted_io_time_ms, req_id)。
        """
        return [
            {"task_id": tid, "submit_time": st, "predicted_ms": pm, "req_id": rid}
            for tid, (st, pm, rid) in self.scheduler._inflight_io_tasks.items()
        ]

    def can_submit(self) -> bool:
        """是否还能提交更多 IO（受 max_inflight_io_chunks 限制）。"""
        current = self.scheduler.get_num_inflight_io_chunks()
        max_inflight = self.scheduler.MAX_INFLIGHT_IO_CHUNKS
        return current < max_inflight

    def queue_wall_time(self, now: float) -> float:
        """距离 IO 队列完全空闲还有多久 (ms)。

        遍历所有已提交但未完成的 IO 任务，取最晚预测完成时间的剩余时间。

        计算:
            对于每个 inflight IO 任务:
                elapsed_ms = (now - submit_time) * 1000
                remaining = max(0, predicted_io_time_ms - elapsed_ms)
            返回所有任务中 remaining 的最大值

        Returns:
            float: 剩余时间 (ms)。无 inflight IO 时返回 0。
        """
        if not self.scheduler._inflight_io_tasks:
            return 0.0
        max_remaining = 0.0
        for submit_time, predicted_ms, _ in self.scheduler._inflight_io_tasks.values():
            elapsed_ms = (now - submit_time) * 1000.0
            remaining = max(0.0, predicted_ms - elapsed_ms)
            max_remaining = max(max_remaining, remaining)
        return max_remaining

    def queue_wall_time_for_request(self, now: float, req_id: str) -> float:
        """某请求已提交但未完成的 IO 的剩余时间 (ms)。

        只考虑属于 req_id 的 inflight IO 任务，取其中最晚完成的剩余时间。

        Args:
            now: 当前时间戳 (time.time())
            req_id: 请求 ID

        Returns:
            float: 该请求的 inflight IO 剩余时间 (ms)。无该请求的 IO 时返回 0。
        """
        max_remaining = 0.0
        for submit_time, predicted_ms, rid in self.scheduler._inflight_io_tasks.values():
            if rid != req_id:
                continue
            elapsed_ms = (now - submit_time) * 1000.0
            remaining = max(0.0, predicted_ms - elapsed_ms)
            max_remaining = max(max_remaining, remaining)
        return max_remaining


class VirtualGPUQueue:
    """
    GPU 队列的时间感知虚拟模型。

    通过 DSchedVLLMAdapter 上的 ``_gpu_batch_submit_time`` 和
    ``_gpu_batch_predicted_ms`` 追踪当前正在执行的 GPU batch，
    使用 ComputeTimeModel.batch_time() 的预测值提供精确的 queue_wall_time。

    接口与 dsched 模拟器中的 SerialQueue 兼容:
    - inflight: 当前正在 GPU 上执行的 batch（0 或 1 个）
    - can_submit(): GPU 是否可用
    - queue_wall_time(now): 距离 GPU 空闲还有多久 (ms)
    """

    def __init__(self, scheduler: "DSchedVLLMAdapter"):
        self.scheduler = scheduler

    @property
    def inflight(self) -> List[dict]:
        """当前正在 GPU 上执行的 batch。

        如果有 batch 在执行（_gpu_batch_submit_time 不为 None），返回单元素列表；
        否则返回空列表。
        """
        if self.scheduler._gpu_batch_submit_time is not None:
            return [{
                "predicted_ms": self.scheduler._gpu_batch_predicted_ms,
                "token_picks": self.scheduler._gpu_batch_token_picks or [],
            }]
        return []

    def can_submit(self) -> bool:
        """GPU 是否可以接受新的 batch。

        在 vLLM 中，batch_queue 控制并发度，这里始终返回 True，
        实际并发由 step_with_both_io_compute 中的 batch_queue 容量控制。
        """
        return True

    def queue_wall_time(self, now: float) -> float:
        """距离 GPU 空闲还有多久 (ms)。

        基于 ComputeTimeModel.batch_time() 预测当前正在执行的 batch 时长，
        减去已经过的时间。

        计算:
            predicted_end = submit_time + predicted_ms / 1000
            remaining_ms = max(0, (predicted_end - now) * 1000)

        Returns:
            float: GPU batch 的剩余执行时间 (ms)。没有 batch 在执行时返回 0。
        """
        submit_time = self.scheduler._gpu_batch_submit_time
        if submit_time is None:
            return 0.0
        predicted_ms = self.scheduler._gpu_batch_predicted_ms
        elapsed_ms = (now - submit_time) * 1000.0
        return max(0.0, predicted_ms - elapsed_ms)


# =============================================================================
# VLLMScheduleContext
# =============================================================================


class VLLMScheduleContext:
    """
    Adapts vLLM Scheduler state to dsched's ScheduleContext interface.

    This class provides all the methods that dsched policies expect from
    ScheduleContext, mapping vLLM's Request objects to dsched's dict format.

    Key mappings:
    - vLLM Request.num_computed_tokens -> dsched prefill_done
    - vLLM Request.num_output_tokens -> dsched decode_done
    """

    # Default chunk size (tokens) - should match LMCache configuration
    CHUNK_SIZE = 256

    def __init__(
        self,
        scheduler: "DSchedVLLMAdapter",
        token_budget: int,
        compute_time_model: "ComputeTimeModel",
        io_time_model: "IOTimeModel",
    ):
        self.scheduler = scheduler
        self.token_budget = token_budget
        self.compute_time_model = compute_time_model
        self.io_time_model = io_time_model
        self.now = time.time()

        # Virtual queues
        self.io_q = VirtualIOQueue(scheduler)
        self.gpu_q = VirtualGPUQueue(scheduler)

        # Build dsched-compatible request dicts
        self.requests_by_id: Dict[str, dict] = {}
        self._build_requests_by_id()

        # Track IO tasks and ready tokens (built lazily)
        self._io_tasks: Optional[List[dict]] = None
        self._ready_tokens: Optional[List[dict]] = None

    def _build_requests_by_id(self):
        """Convert vLLM Request objects to dsched-compatible dicts."""
        for req_id, request in self.scheduler.requests.items():
            # Calculate prefix length from dsched's io_state_manager (actual lmcache status)
            # Only count contiguous HIT chunks (CPU or SSD) from the start
            # Stops at first MISS chunk to correctly handle gap MISS scenarios
            io_state_manager = self.scheduler._io_state_manager
            if io_state_manager.has_request(req_id):
                hit_prefix_len = io_state_manager.get_contiguous_hit_prefix_len(
                    req_id, self.CHUNK_SIZE
                )
            else:
                hit_prefix_len = 0

            # Calculate prefill progress
            # num_computed_tokens includes cached + computed
            computed = request.num_computed_tokens
            prefill_done = max(0, computed - hit_prefix_len)
            prefill_total = max(0, request.num_prompt_tokens - hit_prefix_len)

            # Calculate decode progress
            decode_done = request.num_output_tokens
            if self.scheduler.scheduler_config.async_scheduling:
                # Account for in-flight decode tokens (async scheduling).
                decode_done += request.num_output_placeholders
            decode_target = request.max_tokens

            self.requests_by_id[req_id] = {
                "req_id": req_id,
                "arrival_time": request.arrival_time,
                "prompt_len": request.num_prompt_tokens,
                "hit_prefix_len": hit_prefix_len,
                "prefill_total": prefill_total,
                "prefill_done": prefill_done,
                "prefill_inflight": 0,  # Track in parent
                "decode_target": decode_target,
                "decode_done": decode_done,
                "decode_inflight": 0,
                "_vllm_request": request,  # Keep reference for later
            }

    # ---- Request status helpers ----

    def req_arrival_time(self, req_id: str) -> float:
        """Return request arrival time."""
        req = self.requests_by_id.get(req_id)
        if req is None:
            return self.now
        return float(req["arrival_time"])

    def order_req_ids(
        self,
        req_ids: List[str],
        mode: Union[str, List[str], Callable] = "fifo",
    ) -> List[str]:
        """Order request IDs according to mode."""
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
            return sorted(req_ids, key=lambda rid: (-self.req_arrival_time(rid), rid))

        raise ValueError(f"Unknown request order mode: {mode}")

    # ---- Prefetch status helpers ----

    def get_prefetch_active_request_ids(self) -> set:
        """Return set of request IDs that have active SSD prefetch.

        A request is "prefetch-active" when at least one of its SSD-origin
        chunks has moved beyond IN_STORAGE (PENDING / LOADING / IN_CPU).
        Policies can use this to limit how many requests are being
        prefetched concurrently.
        """
        io_mgr = self.scheduler._io_state_manager
        active = set()
        for req_id in self.scheduler.requests:
            if io_mgr.is_request_prefetch_active(req_id):
                active.add(req_id)
        return active

    def get_prefetch_status(self) -> Dict[str, dict]:
        """Per-request SSD prefetch status for policy decisions.

        Returns: req_id -> {
            "pinned_chunks": int,      # SSD chunks in IN_CPU (pinning memory)
            "inflight_chunks": int,    # SSD chunks in PENDING/LOADING (committed)
            "remaining_chunks": int,   # SSD chunks in IN_STORAGE (not started)
            "total_ssd_chunks": int,   # total SSD-origin chunks
            "is_computing": bool,      # prefill_done > 0 (GPU consuming pins)
        }

        Only includes requests that have at least one SSD-origin chunk.
        """
        io_mgr = self.scheduler._io_state_manager
        result: Dict[str, dict] = {}
        for req_id, req in self.requests_by_id.items():
            pinned, inflight, remaining, total = (
                io_mgr.get_request_prefetch_counts(req_id)
            )
            if total == 0:
                continue
            result[req_id] = {
                "pinned_chunks": pinned,
                "inflight_chunks": inflight,
                "remaining_chunks": remaining,
                "total_ssd_chunks": total,
                "is_computing": req["prefill_done"] > 0,
            }
        return result

    def get_chunk_kv_bytes(self) -> int:
        """Bytes of KV cache per chunk (chunk_size × kv_bytes_per_token)."""
        return self.io_time_model.kv_bytes_per_token * self.CHUNK_SIZE

    # ---- Time/budget helpers ----

    def remaining_io_work(self, req_id: str) -> float:
        """该请求的剩余 IO 工作总时间 (ms)。

        = 该请求已提交 IO 的剩余时间 + 该请求未提交 IO 任务的预测时间之和。

        注意: 已提交 IO 的剩余时间来自 VirtualIOQueue 的实时追踪
        （基于提交时间 + IOTimeModel 预测），而非固定估计值。
        """
        inflight_remaining = self.io_q.queue_wall_time_for_request(
            self.now, req_id
        )
        pending = [t for t in self.io_tasks if t["req_id"] == req_id]
        pending_sum = sum(float(t["predict_io_time"]) for t in pending)
        return inflight_remaining + pending_sum

    def recompute_budget(self, req_id: str) -> float:
        """GPU 可用于 recompute 的时间预算 (ms)。

        = remaining_io_work(req_id) - time_until_compute_idle()

        含义: 该请求在等 IO 完成期间，GPU 有多少空闲时间可以做 recompute。
        如果值 > 0，说明 IO 是瓶颈，GPU 有空闲窗口。
        """
        return max(
            0.0,
            self.remaining_io_work(req_id) - self.gpu_q.queue_wall_time(self.now)
        )

    # ====================================================================
    # 时间查询接口（策略使用）
    #
    # 核心概念:
    #   - time_until_io_idle():    全局 IO 队列的剩余忙碌时间
    #   - time_until_compute_idle(): GPU 当前 batch 的剩余执行时间
    #   - io_block_time(req_id):   某请求的全部剩余 IO 时间（= recompute 免费窗口）
    #   - is_recompute_free():     精确判断 recompute 是否不延迟请求
    #
    # 判断 recompute 是否有副作用的精确公式:
    #
    #   设 recompute_tasks 为要重算的 IO 任务列表，则:
    #
    #   io_after  = io_block_time(req_id) - Σ(recompute_tasks 的 predict_io_time)
    #              (IO 完成时间，减去不再需要加载的 IO 任务)
    #
    #   gpu_after = time_until_compute_idle() + batch_time(recompute_tasks)
    #              (GPU 完成当前 batch 后 + 执行 recompute 的时间)
    #
    #   recompute 无副作用 ⟺  io_after > gpu_after
    #
    #   含义: IO 仍然是关键路径 → recompute 在等 IO 的空闲时间内完成，
    #         不延迟该请求的总完成时间。
    # ====================================================================

    def time_until_io_idle(self) -> float:
        """距离 IO 队列完全空闲还有多久 (ms)。

        返回所有已提交但未完成的 IO 任务中，最晚完成的那个还需要多久。
        不包含未提交的 IO 任务。

        策略用途: 判断 IO 子系统当前的繁忙程度。
        """
        return self.io_q.queue_wall_time(self.now)

    def time_until_compute_idle(self) -> float:
        """距离 GPU 空闲还有多久 (ms)。

        基于 ComputeTimeModel.batch_time() 预测当前正在执行的 batch 的剩余时间。
        如果没有 batch 在执行，返回 0。

        策略用途: 判断 GPU 当前的繁忙程度，决定是否需要提交新的 batch。
        """
        return self.gpu_q.queue_wall_time(self.now)

    def io_block_time(self, req_id: str) -> float:
        """某请求的剩余 IO 等待时间 (ms) — per-request。

        = 该请求已提交 IO 的剩余时间 + 该请求未提交 IO 任务的预测时间之和。
        等价于 remaining_io_work(req_id)。

        这是该请求的 "IO 阻塞窗口"：在这段时间内该请求在等 IO 完成，
        GPU 可以做其他工作（包括 recompute）而不拖延该请求。

        策略用法:
            block = ctx.io_block_time(req_id)
            # block 越大，recompute 的"免费窗口"越长
            # block == 0 表示该请求没有待完成的 IO，不适合做 recompute
        """
        return self.remaining_io_work(req_id)

    def is_recompute_free(
        self, req_id: str, recompute_tasks: List[dict]
    ) -> bool:
        """精确判断: 把这些 IO 任务转为 recompute 是否不会拖延该请求。

        使用关键路径分析:

            io_after  = io_block_time(req_id) - Σ saved_io_time
                        (剩余 IO 时间，减去不再需要加载的 IO 时间)

            gpu_after = time_until_compute_idle() + recompute_cost
                        (GPU 完成当前 batch + 执行 recompute 的时间)

            无副作用 ⟺  io_after > gpu_after

        含义:
            即使做了 recompute，IO 仍然是关键路径（IO 完成时间 > GPU 完成时间）。
            recompute 在 GPU 等 IO 的空闲时间内完成，不增加请求总耗时。

        Args:
            req_id: 请求 ID
            recompute_tasks: 要 recompute 的 IO 任务列表。每个 task 应包含:
                - predict_io_time: 该 chunk 的 IO 加载时间 (ms)
                - kind, num_of_tokens, start_token_offset: 用于计算 GPU 时间

        Returns:
            True: recompute 无副作用（IO 仍是瓶颈）
            False: recompute 会让 GPU 成为瓶颈，延迟该请求

        策略用法::

            # 选几个 IO 任务考虑转为 recompute
            candidates = io_tasks_for_req[:3]
            rc_tasks = [ctx.make_recompute_task(t) for t in candidates]
            if ctx.is_recompute_free(req_id, candidates):
                token_picks.extend(rc_tasks)  # 免费的 recompute

            # 如果 io_block_time 很长，可以多 recompute 几个 chunk:
            #   while candidates and ctx.is_recompute_free(req_id, candidates):
            #       candidates.append(next_io_task)
        """
        io_total = self.io_block_time(req_id)
        if io_total <= 0:
            return False

        # IO 侧: 减去被 recompute 替代的 IO 任务的加载时间
        saved_io_time = sum(
            float(t.get("predict_io_time", 0.0)) for t in recompute_tasks
        )
        io_after = io_total - saved_io_time

        # GPU 侧: 当前 batch 剩余 + recompute 执行时间
        gpu_remaining = self.time_until_compute_idle()
        # 构造 recompute task dicts 用于 batch_time 预测
        rc_task_dicts = []
        for t in recompute_tasks:
            rc_task_dicts.append({
                "kind": "RECOMPUTE_CHUNK",
                "num_of_tokens": int(t.get("num_of_tokens", 0)),
                "start_token_offset": int(t.get("start_token_offset", 0)),
            })
        recompute_cost = self.predict_batch_compute_time(rc_task_dicts)
        gpu_after = gpu_remaining + recompute_cost

        return io_after > gpu_after

    def analyze_batch_strategies(
        self, ready_tokens: List[dict]
    ) -> List[dict]:
        """给定一组 ready tokens，枚举不同 batch 拆分方式并预测各自的总耗时。

        核心问题: decode 和 prefill 放在同一个 batch (mixed) 还是分开 (separate)?

        背景 (来自 ComputeTimeModel):
          - Mixed batch (chunked-prefill kernel):
              decode token 的代价 = A_decode * S_d  (与 context 长度成正比)
              只有一次 base_ms 开销
          - Separate batch (flash-decoding kernel):
              decode token 的代价 = decode_per_token_ms (固定，与 context 无关)
              但有额外一次 base_ms 开销

          S_d < ~25k 时 mix 更优，S_d > ~25k 时 separate 更优。

        本接口枚举以下策略:

        1. "mixed"         — 所有 task 放入同一个 batch
        2. "decode_separate" — decode 和非 decode 分两个 batch (串行执行)
        3. "selective_mix"  — 低 S_d decode 混入 prefill batch，高 S_d decode 单独 batch

        Args:
            ready_tokens: 策略候选的 token task 列表，每个 dict 需包含:
                - kind: "DECODE" / "PREFILL" / "MISS_CHUNK" / "RECOMPUTE_CHUNK"
                - num_of_tokens: int
                - start_token_offset: int  (对 DECODE 即 context position S_d)

        Returns:
            按 total_time_ms 升序排列的列表，每个元素::

                {
                    "strategy":       str,              # 策略名
                    "batches":        List[List[dict]],  # 各 batch 的 task 列表
                    "batch_times_ms": List[float],       # 每个 batch 的预测时间
                    "total_time_ms":  float,             # 串行总时间 = Σ batch_times
                }

            第一个元素 ([0]) 就是最优策略。

        策略用法::

            plans = ctx.analyze_batch_strategies(ready_tokens)
            best = plans[0]
            # best["strategy"]  → "mixed" 或 "decode_separate" ...
            # best["batches"]   → 按此拆分提交 GPU

            # 也可以遍历对比:
            for plan in plans:
                print(f'{plan["strategy"]}: {plan["total_time_ms"]:.1f}ms')

        典型输出示例::

            # 3 个 DECODE (ctx=2k,5k,80k) + 1 个 PREFILL (256 tokens)
            [
              {"strategy": "selective_mix",  "total_time_ms": 31.2,
               "batches": [[decode_2k, decode_5k, prefill_256], [decode_80k]]},
              {"strategy": "mixed",          "total_time_ms": 86.5,
               "batches": [[decode_2k, decode_5k, decode_80k, prefill_256]]},
              {"strategy": "decode_separate","total_time_ms": 32.3,
               "batches": [[decode_2k, decode_5k, decode_80k], [prefill_256]]},
            ]
        """
        if not ready_tokens:
            return []

        model = self.compute_time_model

        # 分类: decode vs non-decode (prefill / miss_chunk / recompute_chunk)
        decode_tasks = []
        non_decode_tasks = []
        for t in ready_tokens:
            if t.get("kind") == "DECODE":
                decode_tasks.append(t)
            else:
                non_decode_tasks.append(t)

        plans: List[dict] = []

        # ---- Strategy 1: mixed (全部放一个 batch) ----
        t_mixed = model.batch_time(ready_tokens)
        plans.append({
            "strategy": "mixed",
            "batches": [ready_tokens],
            "batch_times_ms": [t_mixed],
            "total_time_ms": t_mixed,
        })

        # 如果只有一种类型，没有拆分的意义
        if not decode_tasks or not non_decode_tasks:
            return plans

        # ---- Strategy 2: decode_separate (decode 和 non-decode 分开) ----
        t_decode = model.batch_time(decode_tasks)
        t_nondecode = model.batch_time(non_decode_tasks)
        t_separate = t_decode + t_nondecode
        plans.append({
            "strategy": "decode_separate",
            "batches": [decode_tasks, non_decode_tasks],
            "batch_times_ms": [t_decode, t_nondecode],
            "total_time_ms": t_separate,
        })

        # ---- Strategy 3: selective_mix (按 S_d 阈值拆分 decode) ----
        # S_d < threshold 的 decode 混入 prefill batch，>= threshold 的单独
        # 理论 breakeven: A_decode * S_d = decode_base_ms + decode_per_token_ms
        # 实际偏高 (~25k)，使用 ComputeTimeModel 的参数动态计算
        if model.A_decode > 0:
            threshold = (model.decode_base_ms + model.decode_per_token_ms) / model.A_decode
        else:
            threshold = 25000.0  # fallback

        low_sd_decodes = [t for t in decode_tasks
                          if int(t.get("start_token_offset", 0)) < threshold]
        high_sd_decodes = [t for t in decode_tasks
                           if int(t.get("start_token_offset", 0)) >= threshold]

        # 只有当拆分后两组都非空时才有意义
        if low_sd_decodes and high_sd_decodes:
            batch_mix = non_decode_tasks + low_sd_decodes  # prefill + 低 S_d decode
            batch_hi = high_sd_decodes                     # 高 S_d decode (flash-decoding)
            t_batch_mix = model.batch_time(batch_mix)
            t_batch_hi = model.batch_time(batch_hi)
            t_selective = t_batch_mix + t_batch_hi
            plans.append({
                "strategy": "selective_mix",
                "batches": [batch_mix, batch_hi],
                "batch_times_ms": [t_batch_mix, t_batch_hi],
                "total_time_ms": t_selective,
            })

        # 按 total_time_ms 升序排列，[0] 即最优
        plans.sort(key=lambda p: p["total_time_ms"])
        return plans

    # ---- Token helpers ----

    def materialize_prefill(self, prefill_token: dict, n_tokens: int) -> dict:
        """Create concrete prefill task with specific token count."""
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

    def make_recompute_task(self, io_task: dict) -> dict:
        """Convert IO task to RECOMPUTE_CHUNK task."""
        return {
            "kind": "RECOMPUTE_CHUNK",
            "req_id": io_task["req_id"],
            "chunk_index": io_task["chunk_index"],
            "start_token_offset": io_task["start_token_offset"],
            "num_of_tokens": io_task["num_of_tokens"],
            "max_num_of_tokens": None,
            "predict_compute_time": self.compute_time_model.segment_time(
                "RECOMPUTE_CHUNK",
                io_task["num_of_tokens"],
                start_offset=io_task["start_token_offset"],
            ),
        }

    def make_merged_recompute_task(self, io_tasks: List[dict]) -> dict:
        """将多个连续 IO 任务合并为一个 RECOMPUTE_CHUNK 任务。"""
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
                start_offset=first["start_token_offset"],
            ),
            "merged_chunk_indices": [int(t["chunk_index"]) for t in io_tasks],
        }

    def predict_batch_compute_time(self, token_tasks: List[dict]) -> float:
        """Estimate time for a GPU batch."""
        return self.compute_time_model.batch_time(token_tasks)

    # ---- Task building ----

    @property
    def io_tasks(self) -> List[dict]:
        """Build dsched io_tasks from vLLM chunk states (cached)."""
        if self._io_tasks is not None:
            return self._io_tasks
        self._io_tasks = self._build_io_tasks()
        return self._io_tasks

    @property
    def ready_tokens(self) -> List[dict]:
        """Build dsched ready_tokens from vLLM request state (cached)."""
        if self._ready_tokens is not None:
            return self._ready_tokens
        self._ready_tokens = self._build_ready_tokens()
        return self._ready_tokens

    def _build_io_tasks(self) -> List[dict]:
        """Build io_tasks for SSD chunks that need IO loading.

        Uses dsched's own IO state tracking (DSchedIOStateManager).

        Chunk handling by location:
        - MISS chunks: Skip (need recompute, not IO)
        - CPU chunks: Skip (already in CPU, LoadSpec will handle CPU → GPU)
        - SSD chunks: Create IO task (need to load from disk to CPU)
        """
        io_tasks = []
        io_state_manager = self.scheduler._io_state_manager

        for req_id, request in self.scheduler.requests.items():
            if request.is_finished():
                continue

            # Get chunk info from dsched state manager
            num_chunks = io_state_manager.get_num_chunks(req_id)
            if num_chunks == 0:
                continue

            for idx in range(num_chunks):
                state = io_state_manager.get_chunk_state(req_id, idx)
                location = io_state_manager.get_chunk_location(req_id, idx)

                # Only process SSD chunks that are in IN_STORAGE state
                # - CPU chunks have state=IN_CPU (already ready for LoadSpec)
                # - MISS chunks need recompute, not IO
                # - Chunks already loading/loaded/failed are skipped
                if state != DSchedChunkState.IN_STORAGE:
                    continue

                if location != DSchedChunkLocation.SSD:
                    continue

                start_offset = idx * self.CHUNK_SIZE
                n_tokens = self.CHUNK_SIZE

                io_tasks.append({
                    "req_id": req_id,
                    "chunk_index": idx,
                    "start_token_offset": start_offset,
                    "num_of_tokens": n_tokens,
                    "location": "SSD",
                    "predict_io_time": self.io_time_model.io_time(n_tokens),
                    "predict_recompute_time": self.compute_time_model.segment_time(
                        "RECOMPUTE_CHUNK", n_tokens, start_offset=start_offset
                    ),
                })

        return io_tasks

    def _build_ready_tokens(self) -> List[dict]:
        """Build ready_tokens from dsched state manager.

        Uses dsched's own IO state tracking for chunk completion status.
        MISS chunks (location=0) generate MISS_CHUNK tasks for compute.
        """
        ready_tokens = []
        io_state_manager = self.scheduler._io_state_manager

        # [PERF] Removed debug logging to reduce overhead
        for req_id, req in self.requests_by_id.items():
            vllm_request = req["_vllm_request"]
            if vllm_request.is_finished():
                continue

            prefill_total = req["prefill_total"]
            prefill_done = req["prefill_done"]
            remaining_prefill = prefill_total - prefill_done

            # Fast path: if prefill is complete, skip chunk iteration and just handle decode
            if remaining_prefill <= 0:
                # Before entering decode, verify all IO chunks are actually
                # loaded.  When all tokens are cache hits (CPU+SSD mix),
                # prefill_total=0 but SSD chunks may still be IN_STORAGE.
                # We must wait for IO completion before scheduling decode.
                num_chunks = io_state_manager.get_num_chunks(req_id)
                all_chunks_ready = True
                for idx in range(num_chunks):
                    if not io_state_manager.is_chunk_ready(req_id, idx):
                        all_chunks_ready = False
                        break

                if not all_chunks_ready:
                    # SSD IO still pending — skip this request.
                    # IO tasks are handled by _build_io_tasks() separately.
                    continue

                decode_done = req["decode_done"]
                decode_target = req["decode_target"]

                if decode_done < decode_target:
                    prompt_len = req["prompt_len"]
                    decode_offset = prompt_len + decode_done
                    ready_tokens.append({
                        "kind": "DECODE",
                        "req_id": req_id,
                        "chunk_index": None,
                        "start_token_offset": decode_offset,
                        "num_of_tokens": 1,
                        "max_num_of_tokens": None,
                        "predict_compute_time": self.compute_time_model.segment_time(
                            "DECODE", 1, start_offset=decode_offset
                        ),
                    })
                continue

            # Prefill phase: check chunks for MISS_CHUNK and completion status
            num_chunks = io_state_manager.get_num_chunks(req_id)
            all_chunks_done = True
            deps_done = True

            for idx in range(num_chunks):
                state = io_state_manager.get_chunk_state(req_id, idx)
                location = io_state_manager.get_chunk_location(req_id, idx)

                # Check if chunk is done (IO completed or recompute completed)
                is_done = state in (
                    DSchedChunkState.IN_CPU,
                    DSchedChunkState.IN_GPU,
                    DSchedChunkState.RECOMPUTE_COMPLETED,
                )

                # MISS chunk handling
                if location == DSchedChunkLocation.MISS:
                    is_trailing = io_state_manager.is_trailing_miss(req_id, idx)
                    if is_trailing:
                        # Trailing MISS - handled as part of PREFILL, not MISS_CHUNK
                        # Treat as "done" for chunk dependency tracking
                        is_done = True
                    else:
                        # Gap MISS - needs MISS_CHUNK compute task
                        is_pending = state == DSchedChunkState.IN_STORAGE
                        if is_pending and deps_done:
                            start_offset = idx * self.CHUNK_SIZE
                            n_tokens = self.CHUNK_SIZE
                            ready_tokens.append({
                                "kind": "MISS_CHUNK",
                                "req_id": req_id,
                                "chunk_index": idx,
                                "start_token_offset": start_offset,
                                "num_of_tokens": n_tokens,
                                "max_num_of_tokens": None,
                                "predict_compute_time": self.compute_time_model.segment_time(
                                    "MISS_CHUNK",
                                    n_tokens,
                                    start_offset=start_offset,
                                ),
                            })

                deps_done = deps_done and is_done
                all_chunks_done = all_chunks_done and is_done

            # Check for PREFILL (after all chunks done)
            if all_chunks_done:
                hit_prefix_len = req["hit_prefix_len"]
                start_offset = hit_prefix_len + prefill_done
                # Don't cap by token_budget here — let each strategy
                # decide its own budget in decide()
                ready_tokens.append({
                    "kind": "PREFILL",
                    "req_id": req_id,
                    "chunk_index": None,
                    "start_token_offset": start_offset,
                    "num_of_tokens": None,
                    "max_num_of_tokens": remaining_prefill,
                    "predict_compute_time": None,
                })

        # [PERF] Removed summary logging to reduce overhead
        return ready_tokens


# =============================================================================
# DSchedVLLMAdapter
# =============================================================================


class DSchedVLLMAdapter(Scheduler):
    """
    dsched scheduling adapter for vLLM.

    Inherits from vLLM Scheduler and overrides schedule() and schedule_io_only()
    to use dsched policies for scheduling decisions.

    Usage:
        vllm serve model --scheduler-cls dsched.dsched_vllm.DSchedVLLMAdapter

        # Set policy via environment variable
        DSCHED_POLICY=vllm_decode_then_fill vllm serve ...
    """

    # Maximum number of inflight IO chunks (SSD -> CPU transfers)
    # MAX_INFLIGHT_IO_CHUNKS = 16
    MAX_INFLIGHT_IO_CHUNKS = 8

    def __init__(self, *args, **kwargs):
        # Call parent initializer
        super().__init__(*args, **kwargs)

        # Load dsched policy
        policy_name = os.environ.get("DSCHED_POLICY", "one")

        if not DSCHED_AVAILABLE:
            raise RuntimeError(
                "DSchedVLLMAdapter requires dsched module but it's not available. "
                "Please ensure dsched is properly installed."
            )

        try:
            self._policy = get_policy(policy_name)
            # Initialize time models — auto-detect model for preset params
            params_path = os.environ.get("DSCHED_TIME_MODEL_PARAMS")
            if params_path:
                self._compute_time_model = ComputeTimeModel.load(params_path)
                logger.info("ComputeTimeModel: loaded from %s", params_path)
            else:
                model_name = self.vllm_config.model_config.model
                tp = self.parallel_config.tensor_parallel_size
                self._compute_time_model = ComputeTimeModel.from_model_name(
                    model_name, tp=tp)
            self._io_time_model = IOTimeModel()
            logger.info("DSchedVLLMAdapter initialized with policy: %s, "
                        "time_model: %s", policy_name,
                        self._compute_time_model)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load dsched policy '{policy_name}': {e}. "
                f"Available policies: {list(POLICY_REGISTRY.keys())}"
            ) from e

        # Track pending IO picks from policy (for coordination)
        self._pending_io_picks: List[dict] = []

        # Auto-increment ID for Perfetto tracing
        self._decide_both_id = 0
        self._log_decide_time = (
            os.environ.get("DSCHED_LOG_DECIDE_TIME", "0") == "1"
        )
        self._debug_pin_stats_before_decide = (
            os.environ.get("DSCHED_DEBUG_PIN_STATS_BEFORE_DECIDE", "0") == "1"
        )
        self._debug_pin_stats_interval = max(
            1, int(os.environ.get("DSCHED_DEBUG_PIN_STATS_INTERVAL", "1"))
        )

        # =========================================================================
        # dsched IO state management (new)
        # =========================================================================
        # IO state manager - tracks chunk states for dsched scheduling
        # Pass world_size so per-rank IO completion tracking works for TP>=2
        world_size = self.parallel_config.world_size
        self._io_state_manager = DSchedIOStateManager(world_size=world_size)
        logger.info("DSchedVLLMAdapter: IO state manager initialized "
                    "(world_size=%d)", world_size)

        # GPU prefix cache: stores computed blocks per request for allocate_slots() reuse
        self._gpu_computed_blocks: Dict[str, Any] = {}

        # Cache tier hit metrics (cumulative across all lookups)
        self._metrics_total_gpu: int = 0
        self._metrics_total_cpu: int = 0
        self._metrics_total_ssd: int = 0
        self._metrics_total_miss: int = 0
        self._metrics_total_chunks: int = 0
        self._metrics_lookup_count: int = 0

        # Message queues for direct IO submission (set by EngineCore)
        self._io_task_mq: Optional["IOTaskMessageQueue"] = None
        # Per-rank result MQs: rank -> MessageQueue
        self._io_task_result_mqs: Dict[int, "MessageQueue"] = {}

        # =========================================================================
        # Time tracking for VirtualGPUQueue / VirtualIOQueue
        # =========================================================================
        # GPU batch 时间追踪: 记录当前正在 GPU 上执行的 batch 的提交时间和预测时长
        # 由 record_gpu_batch() 写入, clear_gpu_batch() 清除
        self._gpu_batch_submit_time: Optional[float] = None
        self._gpu_batch_predicted_ms: float = 0.0
        self._gpu_batch_token_picks: Optional[List[dict]] = None

        # IO 任务时间追踪: task_id → (submit_time, predicted_io_time_ms, req_id)
        # 由 submit_io_direct() 写入, poll_dsched_io_completions() 移除
        self._inflight_io_tasks: Dict[str, Tuple[float, float, str]] = {}

        # KV connector for cache status queries
        # Use parent's connector which is initialized in Scheduler.__init__
        # This enables build_connector_meta() to work
        self._kv_connector: Optional[Any] = self.connector
        # Direct access to LMCache lookup_client for cache status queries
        self._lookup_client: Optional[Any] = None
        if self._kv_connector is not None:
            logger.info("DSchedVLLMAdapter: Using parent's KV connector")
            # Try to extract lookup_client from connector
            self._extract_lookup_client(self._kv_connector)

    def _extract_lookup_client(self, connector: Any):
        """Extract lookup_client from connector for direct LMCache access."""
        if hasattr(connector, '_lmcache_engine'):
            impl = connector._lmcache_engine
            if hasattr(impl, 'lookup_client') and impl.lookup_client is not None:
                self._lookup_client = impl.lookup_client
                logger.info("DSchedVLLMAdapter: Extracted lookup_client from connector")

    def set_kv_connector(self, connector: Any):
        """Set KV connector and extract lookup_client for cache status queries.

        Called by EngineCore after executor initialization.
        Extracts lookup_client from connector for direct LMCache access.
        """
        self._kv_connector = connector
        logger.info("DSchedVLLMAdapter: KV connector set")
        # Extract lookup_client for direct LMCache access
        self._extract_lookup_client(connector)

    def set_policy(self, policy_name: str):
        """Dynamically switch policy."""
        if DSCHED_AVAILABLE:
            self._policy = get_policy(policy_name)
            logger.info(f"Switched to policy: {policy_name}")

    def get_policy_name(self) -> str:
        """Get current policy name."""
        if self._policy:
            return getattr(self._policy, "name", "unknown")
        return "base"

    # -------------------------------------------------------------------------
    # dsched IO State Management
    # -------------------------------------------------------------------------

    def set_io_task_mq(self, mq: "IOTaskMessageQueue"):
        """Set IO task message queue (called by EngineCore after executor init)."""
        self._io_task_mq = mq
        logger.info("DSchedVLLMAdapter: IO task message queue set")

    def set_io_task_result_mq(self, mq: "MessageQueue"):
        """Set IO task result message queue (backward compatible, rank 0 only)."""
        self._io_task_result_mqs = {0: mq}
        logger.info("DSchedVLLMAdapter: IO task result message queue set (rank 0)")

    def set_io_task_result_mqs(self, mqs: dict):
        """Set per-rank IO task result message queues."""
        self._io_task_result_mqs = dict(mqs)
        logger.info("DSchedVLLMAdapter: IO task result MQs set for %d ranks",
                    len(mqs))

    def _get_pinned_prefetch_stats(self) -> Optional[dict]:
        """Get pinned prefetch stats from LMCache connector implementation."""
        if self._kv_connector is None:
            return None

        try:
            # Most deployments use dynamic connector -> _lmcache_engine impl.
            if hasattr(self._kv_connector, "_lmcache_engine"):
                impl = self._kv_connector._lmcache_engine
                if hasattr(impl, "get_pinned_prefetch_stats"):
                    return impl.get_pinned_prefetch_stats()

            # Fallback if connector directly exposes this method.
            if hasattr(self._kv_connector, "get_pinned_prefetch_stats"):
                return self._kv_connector.get_pinned_prefetch_stats()
        except Exception as e:
            logger.warning(
                "[DSCHED-PIN-STATS] Failed to get pinned prefetch stats: %s",
                e,
            )

        return None

    def _maybe_log_pin_stats_before_decide(self, ctx: "VLLMScheduleContext") -> None:
        if not self._debug_pin_stats_before_decide:
            return
        if self._decide_both_id % self._debug_pin_stats_interval != 0:
            return

        stats = self._get_pinned_prefetch_stats()
        if stats is None:
            logger.debug(
                "[DSCHED-PIN-STATS-BEFORE-DECIDE] step=%d policy=%s "
                "stats_unavailable waiting=%d running=%d io_candidates=%d "
                "ready_tokens=%d",
                self._decide_both_id,
                self.get_policy_name(),
                len(self.waiting),
                len(self.running),
                len(ctx.io_tasks),
                len(ctx.ready_tokens),
            )
            return

        pinned_count = int(stats.get("pinned_count", 0))
        pinned_bytes = int(stats.get("pinned_bytes", 0))
        logger.debug(
            "[DSCHED-PIN-STATS-BEFORE-DECIDE] step=%d policy=%s "
            "pinned_count=%d pinned_bytes=%d pinned_mib=%.2f "
            "waiting=%d running=%d io_candidates=%d ready_tokens=%d",
            self._decide_both_id,
            self.get_policy_name(),
            pinned_count,
            pinned_bytes,
            pinned_bytes / (1024**2),
            len(self.waiting),
            len(self.running),
            len(ctx.io_tasks),
            len(ctx.ready_tokens),
        )

    def init_request_io_state(self, req_id: str, num_chunks: int):
        """Initialize IO state tracking for a new request."""
        self._io_state_manager.init_request(req_id, num_chunks)

    def cleanup_request_io_state(self, req_id: str):
        """Clean up IO state for a finished request."""
        # Safety-net: try to unpin any remaining lookup pins from Scheduler side.
        # In normal flow, Worker-side wait_for_save -> lookup_unpin_prefix handles this.
        unpin_called = False
        if self._kv_connector is not None:
            if hasattr(self._kv_connector, 'lookup_unpin'):
                try:
                    self._kv_connector.lookup_unpin(req_id)
                    unpin_called = True
                    logger.debug(f"[DSCHED] Unpinned LMCache resources for {req_id}")
                except Exception as e:
                    logger.warning(f"[DSCHED] Failed to unpin LMCache resources for {req_id}: {e}")
            else:
                impl = getattr(self._kv_connector, '_lmcache_engine', None)
                if impl is not None and hasattr(impl, 'lookup_unpin'):
                    try:
                        impl.lookup_unpin(req_id)
                        unpin_called = True
                        logger.debug(f"[DSCHED] Used impl.lookup_unpin for {req_id}")
                    except Exception as e:
                        logger.warning(f"[DSCHED] Failed to unpin via impl for {req_id}: {e}")

        logger.debug(
            "[DSCHED] cleanup_request_io_state req=%s unpin_called=%s",
            req_id, unpin_called,
        )

        # Clean GPU computed blocks cache
        self._gpu_computed_blocks.pop(req_id, None)
        # Then clean dsched state
        self._io_state_manager.cleanup_request(req_id)

    def get_dsched_chunk_state(self, req_id: str, chunk_idx: int) -> DSchedChunkState:
        """Get dsched's chunk state."""
        return self._io_state_manager.get_chunk_state(req_id, chunk_idx)

    def get_dsched_inflight_count(self) -> int:
        """Get number of inflight IO chunks according to dsched state."""
        return self._io_state_manager.get_inflight_count()

    def get_num_inflight_io_chunks(self) -> int:
        """Get number of inflight IO chunks (alias for compatibility)."""
        return self._io_state_manager.get_inflight_count()

    # -------------------------------------------------------------------------
    # GPU / IO 时间追踪（供 VirtualGPUQueue / VirtualIOQueue 使用）
    # -------------------------------------------------------------------------

    def record_gpu_batch(self, token_picks: List[dict]):
        """记录 GPU batch 提交时间和预测时长。

        在 execute_model(non_block=True) 之后由 step_with_both_io_compute() 调用。
        VirtualGPUQueue.queue_wall_time() 用此信息计算 GPU 剩余执行时间。

        Args:
            token_picks: 策略选出的 token task 列表，传给 ComputeTimeModel.batch_time()
        """
        self._gpu_batch_submit_time = time.time()
        self._gpu_batch_token_picks = token_picks
        if self._compute_time_model is not None:
            self._gpu_batch_predicted_ms = self._compute_time_model.batch_time(
                token_picks
            )
        else:
            self._gpu_batch_predicted_ms = 5.0  # fallback

    def clear_gpu_batch(self):
        """清除 GPU batch 追踪状态。

        在 harvest 完成（batch_queue 中取出已完成的 batch）后调用。
        """
        self._gpu_batch_submit_time = None
        self._gpu_batch_predicted_ms = 0.0
        self._gpu_batch_token_picks = None

    def create_load_spec_for_request(self, request: Request) -> bool:
        """Create or update LoadSpec for a request based on dsched chunk states.

        This is called when dsched decides to execute compute tasks for a request.
        It creates/updates a LoadSpec that tells start_load_kv() how many tokens
        to load from lmcache (CPU) to GPU.

        The LoadSpec is set with can_load=True, allowing immediate loading.

        Args:
            request: The vLLM Request object

        Returns:
            True if LoadSpec created/updated, False otherwise
        """
        if self._kv_connector is None:
            logger.debug(f"[DSCHED] create_load_spec: kv_connector is None")
            return False

        if not hasattr(self._kv_connector, '_lmcache_engine'):
            logger.debug(f"[DSCHED] create_load_spec: no _lmcache_engine attr")
            return False
        if not hasattr(self._kv_connector._lmcache_engine, 'load_specs'):
            logger.debug(f"[DSCHED] create_load_spec: no load_specs attr")
            return False

        req_id = request.request_id
        pass  # was: logger.debug(f"[DSCHED] create_load_spec: processing {req_id}")

        # Calculate lmcache_cached_tokens from dsched chunk states
        # Count chunks that are IN_CPU (ready for GPU transfer via LoadSpec)
        num_chunks = self._io_state_manager.get_num_chunks(req_id)
        pass  # was: logger.debug create_load_spec num_chunks
        if num_chunks == 0:
            # No dsched state for this request - remove any existing LoadSpec
            # to prevent using stale data from other sources
            if req_id in self._kv_connector._lmcache_engine.load_specs:
                logger.debug(
                    f"[DSCHED] Removing stale LoadSpec for {req_id} (no dsched state)"
                )
                del self._kv_connector._lmcache_engine.load_specs[req_id]
            return False

        # Count CONTIGUOUS prefix chunks that need to be loaded from lmcache
        # CRITICAL: We must count from chunk 0 and stop at the first non-ready chunk.
        #
        # The LoadSpec specifies how many tokens to load from lmcache CPU cache to GPU.
        # - IN_GPU: Already in GPU (vllm_cached_tokens) - don't count for lmcache
        # - RECOMPUTE_COMPLETED: Just computed, in GPU now - don't count for lmcache
        # - IN_CPU: In lmcache CPU cache, needs transfer to GPU - count this!
        # - IN_STORAGE/PENDING/LOADING: Not ready yet - stop counting
        #
        # The Worker will call retrieve(tokens[:lmcache_cached_tokens]), so we must
        # ensure all tokens from 0 to lmcache_cached_tokens are actually in lmcache.

        # First, count contiguous prefix chunks already in GPU (or scheduled for GPU)
        # RECOMPUTE_PENDING from a previous scheduling round is safe to count here
        # because model_runner processes SchedulerOutputs in FIFO order, guaranteeing
        # the recomputed data will be in GPU before the current round's execution.
        # NOTE: create_load_spec_for_request() must be called BEFORE
        # mark_recompute_pending() in the scheduling loop, so that only previous
        # rounds' RECOMPUTE_PENDING chunks are counted (current round's chunk is
        # still IN_STORAGE at this point).
        gpu_prefix_chunks = 0
        for idx in range(num_chunks):
            state = self._io_state_manager.get_chunk_state(req_id, idx)
            if state in (DSchedChunkState.IN_GPU, DSchedChunkState.RECOMPUTE_COMPLETED,
                         DSchedChunkState.RECOMPUTE_PENDING):
                gpu_prefix_chunks += 1
            else:
                break

        # Then count contiguous IN_CPU chunks after the GPU prefix
        cpu_chunks = 0
        for idx in range(gpu_prefix_chunks, num_chunks):
            state = self._io_state_manager.get_chunk_state(req_id, idx)
            if state == DSchedChunkState.IN_CPU:
                cpu_chunks += 1
            else:
                break

        # Total "ready" chunks for LoadSpec calculation
        chunks_ready = gpu_prefix_chunks + cpu_chunks

        pass  # was: logger.debug create_load_spec chunks_ready
        if chunks_ready == 0:
            # No chunks ready for GPU transfer
            # Check if LoadSpec already exists - if so, keep it (it was created earlier
            # and chunks may have been marked IN_GPU already)
            existing_spec = self._kv_connector._lmcache_engine.load_specs.get(req_id)
            if existing_spec is not None:
                pass  # was: logger.debug no IN_CPU chunks but LoadSpec exists
                return True
            pass  # was: logger.debug no chunks ready, skipping
            return False

        # Import LoadSpec from lmcache
        try:
            from lmcache.integration.vllm.vllm_v1_adapter import LoadSpec
        except ImportError:
            logger.warning("[DSCHED] Cannot import LoadSpec from lmcache")
            return False

        # Calculate token counts
        # - vllm_cached_tokens: tokens already in GPU (from recompute or previous loads)
        # - lmcache_cached_tokens: total prefix tokens that are ready (GPU + CPU cache)
        # The Worker will retrieve tokens[vllm_cached:lmcache_cached] from lmcache.
        chunk_size = 256  # Standard chunk size

        # GPU prefix chunks are already in GPU from recompute - count as vllm_cached
        vllm_cached_tokens = gpu_prefix_chunks * chunk_size
        # Total ready = GPU prefix + CPU chunks that can be loaded
        lmcache_cached_tokens = chunks_ready * chunk_size  # = (gpu_prefix + cpu) * chunk_size

        pass  # was: logger.debug create_load_spec vllm_cached/lmcache_cached

        # Check if LoadSpec needs update or creation
        existing_spec = self._kv_connector._lmcache_engine.load_specs.get(req_id)
        if existing_spec is not None:
            # Update existing LoadSpec if lmcache_cached_tokens changed
            if existing_spec.lmcache_cached_tokens != lmcache_cached_tokens:
                existing_spec.lmcache_cached_tokens = lmcache_cached_tokens
                existing_spec.vllm_cached_tokens = vllm_cached_tokens
                logger.info(
                    f"[DSCHED] Updated LoadSpec for {req_id}: "
                    f"lmcache_cached={lmcache_cached_tokens}, "
                    f"vllm_cached={vllm_cached_tokens}"
                )
                # Update prompt token cache when lmcache_cached_tokens changes
                if hasattr(self._kv_connector._lmcache_engine, '_prompt_token_ids_cache'):
                    prompt_token_ids = list(request.all_token_ids)[:lmcache_cached_tokens]
                    self._kv_connector._lmcache_engine._prompt_token_ids_cache[req_id] = prompt_token_ids
                    logger.debug(f"[DSCHED] Updated {len(prompt_token_ids)} prompt tokens for {req_id}")
            # Ensure can_load is True
            existing_spec.can_load = True
            return True

        # Create new LoadSpec with can_load=True (dsched controls activation)
        load_spec = LoadSpec(
            vllm_cached_tokens=vllm_cached_tokens,
            lmcache_cached_tokens=lmcache_cached_tokens,
            can_load=True,  # Activate immediately
        )

        self._kv_connector._lmcache_engine.load_specs[req_id] = load_spec

        # Store full prompt tokens for retrieve (needed in chunked prefill with bidirectional loading)
        # When using bidirectional_simple policy, retrieve() may be called with only partial tokens
        # scheduled for the current step, but it needs the full prefix tokens to compute chunk hashes.
        if hasattr(self._kv_connector._lmcache_engine, '_prompt_token_ids_cache'):
            prompt_token_ids = list(request.all_token_ids)[:lmcache_cached_tokens]
            self._kv_connector._lmcache_engine._prompt_token_ids_cache[req_id] = prompt_token_ids
            pass  # was: logger.debug Stored prompt tokens

        # Mark contiguous prefix IN_CPU chunks as IN_GPU since LoadSpec will trigger transfer
        # Only mark chunks 0 to chunks_ready-1, not arbitrary IN_CPU chunks
        for idx in range(chunks_ready):
            state = self._io_state_manager.get_chunk_state(req_id, idx)
            if state == DSchedChunkState.IN_CPU:
                self._io_state_manager.set_chunk_state(
                    req_id, idx, DSchedChunkState.IN_GPU
                )

        # CRITICAL: Update request.num_computed_tokens to include loaded tokens
        # This tells vLLM scheduler that these tokens are already "computed"
        # (loaded from cache), so it won't schedule them for recomputation.
        if lmcache_cached_tokens > request.num_computed_tokens:
            old_computed = request.num_computed_tokens
            old_placeholders = request.num_output_placeholders

            request.num_computed_tokens = lmcache_cached_tokens

            # CRITICAL: When LMCache loads tokens, reset num_output_placeholders
            # to maintain the invariant: num_computed_tokens == num_tokens + num_output_placeholders
            # Since loaded tokens are "already computed", placeholders should be 0
            request.num_output_placeholders = 0

            logger.info(
                f"[DSCHED] Updated {req_id} num_computed_tokens: "
                f"{old_computed} -> {lmcache_cached_tokens} (from LMCache load)"
            )
            logger.debug(
                f"[PLACEHOLDER-FIX] req={req_id} LMCache load: "
                f"num_computed_tokens {old_computed}->{lmcache_cached_tokens} "
                f"(+{lmcache_cached_tokens - old_computed}), "
                f"num_output_placeholders {old_placeholders}->0 (reset), "
                f"num_tokens={request.num_tokens}"
            )

        pass  # was: logger.info Created LoadSpec
        return True

    def init_request_chunk_status(self, request: Request) -> bool:
        """Query lmcache for chunk status and initialize dsched state.

        Should be called when a request first becomes available for scheduling.
        Queries the KV connector for per-chunk cache locations (CPU vs SSD vs miss)
        and stores this information in the dsched IO state manager.

        Args:
            request: The vLLM Request object

        Returns:
            True if successful, False if connector not available or already initialized
        """
        if self._lookup_client is None:
            logger.debug("lookup_client not set, cannot query chunk status")
            return False

        req_id = request.request_id

        # Skip if already initialized
        if self._io_state_manager.has_request(req_id):
            return True

        # Step 1: Check GPU prefix cache FIRST (pure read, no side effects).
        # This tells us how many leading chunks are already in GPU, so we can
        # skip pinning them in LMCache (they'll never be loaded from LMCache).
        num_gpu_chunks = 0
        gpu_result = None  # Will store (computed_blocks, num_gpu_tokens, aligned_gpu_tokens)
        if self.kv_cache_manager.enable_caching:
            try:
                computed_blocks, num_gpu_tokens = \
                    self.kv_cache_manager.get_computed_blocks(request)
                if num_gpu_tokens > 0:
                    chunk_size = 256
                    num_gpu_chunks = num_gpu_tokens // chunk_size
                    aligned_gpu_tokens = num_gpu_chunks * chunk_size
                    if num_gpu_chunks > 0:
                        gpu_result = (computed_blocks, num_gpu_tokens, aligned_gpu_tokens)
                    logger.info(
                        f"[DSCHED] GPU prefix cache hit: {req_id} "
                        f"{num_gpu_tokens} tokens "
                        f"({num_gpu_chunks} full chunks, "
                        f"aligned={aligned_gpu_tokens}) in GPU")
            except Exception as e:
                logger.warning(
                    f"[DSCHED] Failed to query GPU prefix cache "
                    f"for {req_id}: {e}")

        # Step 2: Query LMCache for chunk locations.
        # skip_pin_prefix avoids pinning chunks already in GPU prefix cache.
        try:
            locations, chunk_hashes = self._lookup_client.lookup_chunk_status(
                token_ids=request.all_token_ids,
                request_configs=getattr(request, 'kv_transfer_params', None),
                lookup_id=req_id,
                pin=True,
                skip_pin_prefix=num_gpu_chunks,
            )
        except Exception as e:
            logger.warning(f"[DSCHED] Failed to query chunk status for {req_id}: {e}")
            import traceback
            logger.warning(f"[DSCHED] Traceback: {traceback.format_exc()}")
            return False

        if not locations:
            return False

        # [DEBUG] Log chunk status for each chunk
        location_names = {0: "MISS", 1: "CPU", 2: "SSD"}
        chunk_details = [f"chunk{i}={location_names.get(loc, f'UNKNOWN({loc})')}"
                         for i, loc in enumerate(locations)]
        logger.info(
            f"[DSCHED] Chunk status for {req_id}: "
            f"total={len(locations)} chunks, "
            f"details=[{', '.join(chunk_details)}]"
        )

        # [PERFETTO] Record chunk status check result (compute stats only if enabled)
        if is_perfetto_enabled():
            num_miss = sum(1 for l in locations if l == 0)
            num_cpu = sum(1 for l in locations if l == 1)
            num_ssd = sum(1 for l in locations if l == 2)
            record_chunk_status_check(
                request_id=req_id,
                num_chunks=len(locations),
                miss_count=num_miss,
                cpu_count=num_cpu,
                ssd_count=num_ssd,
                locations=locations,
            )

        # Step 3: Initialize dsched state with location info
        self._io_state_manager.init_request_with_locations(
            req_id=req_id,
            locations=locations,
            chunk_hashes=chunk_hashes,
        )

        # Step 4: Apply GPU prefix cache result (state mutation).
        # Must be after init_request_with_locations since it modifies dsched state.
        if gpu_result is not None:
            computed_blocks, num_gpu_tokens, aligned_gpu_tokens = gpu_result
            # Store computed_blocks for allocate_slots() block reuse.
            # CRITICAL: Truncate to chunk-aligned boundary.
            # get_computed_blocks() returns blocks at block granularity
            # (e.g. 540 blocks for 8640 tokens), but num_computed_tokens
            # is set to chunk-aligned value (e.g. 8448). Without truncation,
            # save_new_computed_blocks sets num_cached_block=540, but
            # cache_blocks computes num_full_blocks based on 8448 tokens
            # (=528), regressing num_cached_block to 528. Later cache_blocks
            # calls then hit blocks[528] which already has block_hash set,
            # causing "assert blk.block_hash is None" crash. (Bug #4)
            block_size = self.kv_cache_manager.block_size
            aligned_block_count = aligned_gpu_tokens // block_size
            from vllm.v1.core.kv_cache_manager import KVCacheBlocks
            truncated_blocks = KVCacheBlocks(tuple(
                blk_list[:aligned_block_count]
                for blk_list in computed_blocks.blocks
            ))
            self._gpu_computed_blocks[req_id] = truncated_blocks
            # Mark GPU-cached chunks as IN_GPU in dsched state
            for idx in range(num_gpu_chunks):
                self._io_state_manager.set_chunk_state(
                    req_id, idx, DSchedChunkState.IN_GPU)
            # Update num_computed_tokens aligned to chunk boundary
            if aligned_gpu_tokens > request.num_computed_tokens:
                request.num_computed_tokens = aligned_gpu_tokens

        # Per-lookup cache tier metrics
        total_chunks = len(locations)
        # GPU prefix chunks override lmcache results for indices 0..num_gpu_chunks-1
        cur_gpu = num_gpu_chunks
        cur_cpu = sum(1 for i, loc in enumerate(locations)
                      if i >= num_gpu_chunks and loc == 1)
        cur_ssd = sum(1 for i, loc in enumerate(locations)
                      if i >= num_gpu_chunks and loc == 2)
        cur_miss = sum(1 for i, loc in enumerate(locations)
                       if i >= num_gpu_chunks and loc == 0)

        self._metrics_lookup_count += 1
        self._metrics_total_gpu += cur_gpu
        self._metrics_total_cpu += cur_cpu
        self._metrics_total_ssd += cur_ssd
        self._metrics_total_miss += cur_miss
        self._metrics_total_chunks += total_chunks

        logger.info(
            f"[DSCHED-METRICS] Lookup #{self._metrics_lookup_count} "
            f"req={req_id} | "
            f"this: total={total_chunks} "
            f"gpu={cur_gpu} cpu={cur_cpu} ssd={cur_ssd} miss={cur_miss} | "
            f"cumul: total={self._metrics_total_chunks} "
            f"gpu={self._metrics_total_gpu} cpu={self._metrics_total_cpu} "
            f"ssd={self._metrics_total_ssd} miss={self._metrics_total_miss}"
        )

        return True

    def _free_request(self, request: Request) -> Optional[dict]:
        """Override to cleanup dsched IO state when requests are freed.

        This is the primary cleanup path for naturally-completing requests.
        The parent's _free_request is called from update_from_output() when
        a request finishes generation, and from finish_requests() for
        external aborts. By overriding here, we cover BOTH paths.

        Without this, IO state persists after request completion, causing
        has_request() to return True for subsequent requests with the same
        ID (e.g., warm benchmark reruns), which skips LMCache chunk status
        queries entirely. (Bug #6)
        """
        self.cleanup_request_io_state(request.request_id)
        return super()._free_request(request)

    def finish_requests(
        self,
        request_ids: Union[str, Iterable[str]],
        finished_status: RequestStatus,
    ) -> None:
        """Override to cleanup dsched IO state when requests finish.

        This handles the external abort path. The _free_request override
        handles naturally-completing requests. Both call
        cleanup_request_io_state which is idempotent.
        """
        # Normalize to iterable
        if isinstance(request_ids, str):
            req_ids_to_cleanup = [request_ids]
        else:
            req_ids_to_cleanup = list(request_ids)

        # Cleanup dsched IO state unconditionally before calling parent.
        # The parent's finish_requests may skip requests already removed
        # from self.requests, so we must clean IO state here as a fallback.
        for req_id in req_ids_to_cleanup:
            self.cleanup_request_io_state(req_id)
            logger.debug(f"[DSCHED] Cleaned up IO state for finished request {req_id}")

        # Call parent implementation to handle the actual finish logic
        super().finish_requests(request_ids, finished_status)

    # -------------------------------------------------------------------------
    # Direct IO Submission (for step_with_both_io_compute)
    # -------------------------------------------------------------------------

    def submit_io_direct(self, io_pick: dict) -> Optional[str]:
        """Submit IO task directly to worker via message queue.

        Called by step_with_both_io_compute() where dsched policy
        has already made the scheduling decision.

        This directly enqueues IOTask to the worker, bypassing vLLM's
        scheduler submission logic. Uses chunk hashes from dsched state
        manager (queried from lmcache during init_request_chunk_status).

        Args:
            io_pick: Dict with keys: req_id, chunk_index

        Returns:
            task_id if submitted successfully, None otherwise
        """
        req_id = io_pick["req_id"]
        chunk_idx = io_pick["chunk_index"]

        request = self.requests.get(req_id)
        if request is None:
            logger.warning(f"Request {req_id} not found for direct IO submit")
            return None

        # Get chunk hash from dsched state manager (stored during init_request_chunk_status)
        chunk_hash = self._io_state_manager.get_chunk_hash(req_id, chunk_idx)
        if chunk_hash is None:
            logger.error(
                f"[DSCHED-DIRECT-IO] No chunk hash for {req_id} chunk {chunk_idx}. "
                "Was init_request_chunk_status() called?"
            )
            return None

        # Bounds check using dsched state
        num_chunks = self._io_state_manager.get_num_chunks(req_id)
        if chunk_idx < 0 or chunk_idx >= num_chunks:
            logger.error(
                f"[DSCHED-DIRECT-IO] Invalid chunk_idx {chunk_idx} for {req_id} "
                f"(num_chunks={num_chunks})"
            )
            return None

        if self._io_task_mq is None:
            logger.error("[DSCHED-DIRECT-IO] io_task_mq not set!")
            return None

        # Generate task ID using dsched's state manager
        task_id = self._io_state_manager.generate_task_id()

        # Update dsched IO state
        self._io_state_manager.mark_pending_batch(
            task_id=task_id,
            request_id=req_id,
            chunk_indices=[chunk_idx],
            chunk_hashes=[chunk_hash],
            request_configs=getattr(request, 'kv_transfer_params', None),
        )

        # Construct IOTask and directly enqueue to worker
        task = IOTask(
            task_id=task_id,
            request_id=req_id,
            chunk_hashes=[chunk_hash],
            chunk_indices=[chunk_idx],
            request_configs=getattr(request, 'kv_transfer_params', None),
        )

        try:
            self._io_task_mq.enqueue(task)

            # [PERFETTO] Record IO task submission
            if is_perfetto_enabled():
                record_io_task_submit(
                    task_id=task_id,
                    req_id=req_id,
                    chunk_idx=chunk_idx,
                    num_chunks=num_chunks,
                    location=io_pick.get("location", "SSD"),
                    num_tokens=io_pick.get("num_of_tokens", 256),
                    inflight_io_count=self.get_num_inflight_io_chunks(),
                    max_inflight_io=self.MAX_INFLIGHT_IO_CHUNKS,
                )

            # 记录 IO 提交时间用于 VirtualIOQueue 时间追踪
            predict_io_time = float(io_pick.get("predict_io_time", 6.0))
            self._inflight_io_tasks[task_id] = (time.time(), predict_io_time, req_id)

            logger.debug(
                f"[DSCHED-DIRECT-IO] Enqueued IO task {task_id} for {req_id} chunk {chunk_idx}"
            )
        except Exception as e:
            logger.error(f"[DSCHED-DIRECT-IO] Failed to enqueue: {e}")
            # Revert state on failure
            self._io_state_manager.mark_completed(task_id, req_id, success=False)
            return None

        return task_id

    def poll_dsched_io_completions(self) -> List[IOTaskResult]:
        """Poll IO completions from all ranks and update dsched IO state.

        This method reads results from per-rank io_task_result_mqs and uses
        mark_rank_completed to track per-rank completion. A task is only
        considered fully done when ALL ranks have reported completion.

        Returns:
            List of IOTaskResult objects for fully completed tasks
        """
        if not self._io_task_result_mqs:
            return []

        results = []
        for rank, mq in self._io_task_result_mqs.items():
            while True:
                try:
                    # Non-blocking dequeue with very short timeout
                    result = mq.dequeue(timeout=0.0001)
                    if result is None:
                        break

                    # Use per-rank completion tracking
                    all_done = self._io_state_manager.mark_rank_completed(
                        task_id=result.task_id,
                        request_id=result.request_id,
                        rank=rank,
                        success=result.success,
                    )

                    if all_done:
                        # All ranks completed — remove from inflight tracking
                        self._inflight_io_tasks.pop(result.task_id, None)
                        results.append(result)

                except TimeoutError:
                    break
                except Exception as e:
                    logger.warning(
                        "[DSCHED-IO-POLL] Error polling rank %d: %s",
                        rank, e)
                    continue

        return results

    def decide_both(self) -> Tuple[Optional[dict], Optional[List[dict]], Optional["VLLMScheduleContext"]]:
        """Make unified IO+Compute decision via dsched policy.

        Called by step_with_both_io_compute() for unified scheduling.

        Returns:
            (io_pick, token_picks, ctx) where:
            - io_pick: Single IO task dict or None
            - token_picks: List of compute token dicts or None
            - ctx: VLLMScheduleContext for building SchedulerOutput
        """
        # [PERFETTO] Track event ID and check if enabled
        self._decide_both_id += 1
        _decide_id = self._decide_both_id
        _perfetto_enabled = is_perfetto_enabled()
        if self._log_decide_time:
            _t0 = time.perf_counter()

        # if _perfetto_enabled:
        #     record_decide_both_start(
        #         event_id=_decide_id,
        #         num_waiting=len(self.waiting),
        #         num_running=len(self.running),
        #         token_budget=self.max_num_scheduled_tokens,
        #     )

        # Policy must be initialized - should never be None after __init__
        assert self._policy is not None, \
            "Policy is None - this should have raised an error during initialization"

        # Poll IO completions using dsched's own polling
        if self._log_decide_time:
            _t_poll0 = time.perf_counter()
        self.poll_dsched_io_completions()
        if self._log_decide_time:
            _t_poll1 = time.perf_counter()

        # Initialize chunk status for requests that don't have it yet
        # This queries lmcache for per-chunk cache locations (CPU vs SSD vs miss)
        for request in list(self.waiting) + list(self.running):
            if not request.is_finished():
                self.init_request_chunk_status(request)
        if self._log_decide_time:
            _t_init1 = time.perf_counter()

        ctx = VLLMScheduleContext(
            scheduler=self,
            token_budget=self.max_num_scheduled_tokens,
            compute_time_model=self._compute_time_model,
            io_time_model=self._io_time_model,
        )
        if self._log_decide_time:
            _t_ctx1 = time.perf_counter()

        # [PERF] Removed pinned_stats query and debug logging to reduce overhead

        # [PERFETTO] Record policy.decide() start
        # if _perfetto_enabled:
        #     # Build io_tasks summary
        #     _io_tasks_summary = []
        #     for it in ctx.io_tasks[:10]:  # Limit to first 10
        #         _io_tasks_summary.append({
        #             "req": it.get("req_id", "?")[:8],
        #             "chunk": it.get("chunk_index"),
        #             "loc": it.get("location", "?"),
        #             "tokens": it.get("num_of_tokens", 0),
        #         })
        #     if len(ctx.io_tasks) > 10:
        #         _io_tasks_summary.append({"...": f"+{len(ctx.io_tasks)-10}"})
        #
        #     # Build ready_tokens summary
        #     _ready_tokens_summary = []
        #     for rt in ctx.ready_tokens[:10]:  # Limit to first 10
        #         _ready_tokens_summary.append({
        #             "req": rt.get("req_id", "?")[:8],
        #             "kind": rt.get("kind", "?"),
        #             "tokens": rt.get("num_of_tokens") or rt.get("max_num_of_tokens", 0),
        #         })
        #     if len(ctx.ready_tokens) > 10:
        #         _ready_tokens_summary.append({"...": f"+{len(ctx.ready_tokens)-10}"})
        #
        #     record_policy_decide_start(
        #         event_id=_decide_id,
        #         policy_name=type(self._policy).__name__,
        #         num_io_tasks=len(ctx.io_tasks),
        #         num_ready_tokens=len(ctx.ready_tokens),
        #         token_budget=ctx.token_budget,
        #         io_tasks_summary=str(_io_tasks_summary),
        #         ready_tokens_summary=str(_ready_tokens_summary),
        #     )

        self._maybe_log_pin_stats_before_decide(ctx)
        if self._log_decide_time:
            _t_decide0 = time.perf_counter()
        io_pick, token_picks = self._policy.decide(ctx, ctx.io_tasks, ctx.ready_tokens)
        if self._log_decide_time:
            _t_decide1 = time.perf_counter()

        # Enforce max inflight IO limit: drop io_pick if queue is full
        if io_pick is not None:
            inflight = self.get_num_inflight_io_chunks()
            if inflight >= self.MAX_INFLIGHT_IO_CHUNKS:
                logger.debug(
                    "[DSCHED] Dropping io_pick: inflight=%d >= max=%d",
                    inflight, self.MAX_INFLIGHT_IO_CHUNKS,
                )
                io_pick = None

        # [PERFETTO] Record policy.decide() end
        # if _perfetto_enabled:
        #     # Build io_pick summary
        #     _io_pick_summary = ""
        #     if io_pick is not None:
        #         _io_pick_summary = (
        #             f"req={io_pick.get('req_id', '?')[:8]},"
        #             f"chunk={io_pick.get('chunk_index')},"
        #             f"loc={io_pick.get('location', '?')},"
        #             f"tokens={io_pick.get('num_of_tokens', 0)}"
        #         )
        #
        #     # Build token_picks summary
        #     _token_picks_summary = []
        #     if token_picks:
        #         for tp in token_picks[:10]:  # Limit to first 10
        #             _token_picks_summary.append({
        #                 "req": tp.get("req_id", "?")[:8],
        #                 "kind": tp.get("kind", "?"),
        #                 "tokens": tp.get("num_of_tokens", 0),
        #                 "chunk": tp.get("chunk_index"),
        #             })
        #         if len(token_picks) > 10:
        #             _token_picks_summary.append({"...": f"+{len(token_picks)-10}"})
        #
        #     _total_tokens = sum(int(t.get("num_of_tokens", 0)) for t in token_picks) if token_picks else 0
        #
        #     record_policy_decide_end(
        #         event_id=_decide_id,
        #         has_io_pick=(io_pick is not None),
        #         io_pick_summary=_io_pick_summary,
        #         num_token_picks=len(token_picks) if token_picks else 0,
        #         token_picks_summary=str(_token_picks_summary),
        #         total_tokens=_total_tokens,
        #     )

            # [PERFETTO] Record end event
            # record_decide_both_end(
            #     event_id=_decide_id,
            #     has_io_pick=(io_pick is not None),
            #     num_token_picks=len(token_picks) if token_picks else 0,
            #     total_tokens_scheduled=_total_tokens,
            # )

        # [PERF] Removed logger.info to reduce overhead

        if self._log_decide_time:
            _dt_us = (time.perf_counter() - _t0) * 1e6
            _dt_poll = (_t_poll1 - _t_poll0) * 1e6
            _dt_init = (_t_init1 - _t_poll1) * 1e6
            _dt_ctx = (_t_ctx1 - _t_init1) * 1e6
            _dt_decide = (_t_decide1 - _t_decide0) * 1e6
            logger.info(
                "[DSCHED] decide_both #%d took %.1f us "
                "(poll=%.1f init_chunk=%.1f ctx=%.1f decide=%.1f)",
                _decide_id, _dt_us, _dt_poll, _dt_init, _dt_ctx, _dt_decide)

        return io_pick, token_picks, ctx

    def build_scheduler_output_from_picks(
        self, token_picks: Optional[List[dict]], ctx: "VLLMScheduleContext"
    ) -> SchedulerOutput:
        """Build SchedulerOutput from token picks (public wrapper).

        Called by step_with_both_io_compute() after decide_both().
        """
        if self._log_decide_time:
            _t0 = time.perf_counter()
        scheduler_output = self._build_scheduler_output(token_picks, ctx)
        if self._log_decide_time:
            _t1 = time.perf_counter()

        # CRITICAL: Advance num_computed_tokens for scheduled requests.
        # Without this, the same tokens will be scheduled repeatedly because
        # the next scheduling cycle will see the same num_computed_tokens value.
        if scheduler_output.total_num_scheduled_tokens > 0:
            self._update_after_schedule(scheduler_output)

        if self._log_decide_time:
            _t2 = time.perf_counter()
            logger.info(
                "[DSCHED] build_output took %.1f us "
                "(build=%.1f update=%.1f)",
                (_t2 - _t0) * 1e6, (_t1 - _t0) * 1e6, (_t2 - _t1) * 1e6)

        return scheduler_output

    def _update_after_schedule(
        self,
        scheduler_output: SchedulerOutput,
    ) -> None:
        super()._update_after_schedule(scheduler_output)
        if not self.scheduler_config.async_scheduling:
            return
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if (request.num_computed_tokens == request.num_tokens +
                    request.num_output_placeholders):
                # The request will generate a new token in this scheduling step.
                old_val = request.num_output_placeholders
                request.num_output_placeholders += 1
                logger.debug(
                    f"[PLACEHOLDER-FIX] req={request.request_id} "
                    f"increment placeholder: {old_val}->{request.num_output_placeholders} "
                    f"(num_computed_tokens={request.num_computed_tokens}, "
                    f"num_tokens={request.num_tokens})"
                )

    def _update_request_with_output(
        self,
        request: Request,
        new_token_ids: list[int],
    ) -> tuple[list[int], bool]:
        status_before_update = request.status
        new_token_ids, stopped = super()._update_request_with_output(
            request, new_token_ids)
        if not self.scheduler_config.async_scheduling:
            return new_token_ids, stopped

        # Update the number of output placeholders.
        old_placeholders = request.num_output_placeholders
        new_token_count = len(new_token_ids)

        request.num_output_placeholders -= new_token_count

        # Check if we need to clamp (would go negative)
        if request.num_output_placeholders < 0:
            logger.warning(
                f"[PLACEHOLDER-FIX] req={request.request_id} "
                f"num_output_placeholders would go negative "
                f"({old_placeholders} - {new_token_count} = {request.num_output_placeholders}), "
                f"clamped to 0. This indicates the invariant was broken."
            )
            request.num_output_placeholders = 0

        logger.debug(
            f"[PLACEHOLDER-FIX] req={request.request_id} "
            f"decrement placeholder: {old_placeholders}->{request.num_output_placeholders} "
            f"(new_tokens={new_token_count}, "
            f"num_computed_tokens={request.num_computed_tokens}, "
            f"num_tokens={request.num_tokens}, "
            f"clamped={old_placeholders - new_token_count < 0})"
        )

        assert request.num_output_placeholders >= 0

        # Cache the new tokens. Preempted requests should be skipped.
        if status_before_update == RequestStatus.RUNNING:
            self.kv_cache_manager.cache_blocks(
                request,
                request.num_computed_tokens - request.num_output_placeholders)
        return new_token_ids, stopped

    # -------------------------------------------------------------------------
    # Build SchedulerOutput from Token Picks
    # -------------------------------------------------------------------------

    def _build_scheduler_output(
        self,
        token_picks: Optional[List[dict]],
        ctx: VLLMScheduleContext,
    ) -> SchedulerOutput:
        """Translate dsched token decisions to vLLM SchedulerOutput."""

        # If no policy or no token picks, use parent's schedule
        if token_picks is None or not token_picks:
            return self._create_empty_output()

        # [PERF] Removed logging to reduce overhead
        scheduled_new_reqs: List[Request] = []
        scheduled_running_reqs: List[Request] = []
        req_to_new_blocks: Dict[str, "KVCacheBlocks"] = {}
        num_scheduled_tokens: Dict[str, int] = {}
        is_recompute = False
        if self._log_decide_time:
            _dt_load_spec_us = 0.0
            _dt_alloc_us = 0.0

        for task in token_picks:
            req_id = task["req_id"]
            request = self.requests.get(req_id)
            if request is None:
                logger.warning(f"Request {req_id} not found for token pick")
                continue

            n_tokens = int(task["num_of_tokens"])
            kind = task["kind"]

            if self._log_decide_time:
                _t_ls0 = time.perf_counter()
            self.create_load_spec_for_request(request)
            if self._log_decide_time:
                _dt_load_spec_us += (time.perf_counter() - _t_ls0) * 1e6

            # Handle RECOMPUTE_CHUNK - these tokens are computed locally
            # NOTE: num_new_computed_tokens must stay 0 for RECOMPUTE/MISS chunks.
            # In vLLM's allocate_slots, num_new_computed_tokens means "tokens from
            # prefix cache already in GPU (no model execution needed)". RECOMPUTE/MISS
            # tokens DO need model execution, so they must only be counted as
            # num_new_tokens (tokens_to_allocate). Setting both causes double-counting
            # in num_tokens_to_cache, making cache_blocks cache ahead of actual
            # computation. When _update_request_with_output later calls cache_blocks
            # with the real (lower) token count, num_cached_block regresses, and the
            # next scheduling step hits "assert blk.block_hash is None". (Bug #4b)
            num_new_computed_tokens = 0
            if kind == "RECOMPUTE_CHUNK":
                # merged recompute: 标记所有合并 chunk 为 RECOMPUTE_PENDING
                chunk_indices = task.get("merged_chunk_indices", [task["chunk_index"]])
                for chunk_idx in chunk_indices:
                    self._io_state_manager.mark_recompute_pending(req_id, chunk_idx)
                is_recompute = True
            elif kind == "MISS_CHUNK":
                chunk_idx = task["chunk_index"]
                self._io_state_manager.mark_recompute_pending(req_id, chunk_idx)
                is_recompute = True
            tokens_to_allocate = n_tokens

            # Get GPU prefix cache blocks for block reuse (pop to use only once)
            gpu_computed_blocks = self._gpu_computed_blocks.pop(req_id, None)

            if self._log_decide_time:
                _t_alloc0 = time.perf_counter()
            new_blocks = self.kv_cache_manager.allocate_slots(
                request,
                tokens_to_allocate,
                num_new_computed_tokens=num_new_computed_tokens,
                new_computed_blocks=gpu_computed_blocks,
                num_lookahead_tokens=self.num_lookahead_tokens,
            )
            if self._log_decide_time:
                _dt_alloc_us += (time.perf_counter() - _t_alloc0) * 1e6
            if new_blocks is None:
                # Log warning for debugging KV cache allocation failures
                free_blocks = self.kv_cache_manager.block_pool.get_num_free_blocks()
                block_size = self.kv_cache_manager.block_size
                total_tokens_needed = request.num_computed_tokens + tokens_to_allocate
                blocks_needed = (total_tokens_needed + block_size - 1) // block_size
                logger.warning(
                    f"[DSCHED] KV cache allocation FAILED for {req_id}: "
                    f"need {blocks_needed} blocks for {total_tokens_needed} tokens "
                    f"(computed={request.num_computed_tokens}, new={tokens_to_allocate}), "
                    f"but only {free_blocks} free blocks available. "
                    f"prompt_len={request.num_prompt_tokens}"
                )
                continue

            # For NEW requests: get_blocks() returns ALL blocks (computed +
            # new), matching the base scheduler.  For RUNNING requests: use
            # only the newly allocated blocks (the worker already has the
            # earlier ones in its block table).
            if request.status == RequestStatus.WAITING:
                req_to_new_blocks[req_id] = \
                    self.kv_cache_manager.get_blocks(req_id)
            else:
                req_to_new_blocks[req_id] = new_blocks

            # Accumulate tokens per request
            num_scheduled_tokens[req_id] = (
                num_scheduled_tokens.get(req_id, 0) + n_tokens
            )

            # Track scheduled requests
            if request.status == RequestStatus.WAITING:
                scheduled_new_reqs.append(request)
                self.waiting.remove_request(request)
                self.running.append(request)
                request.status = RequestStatus.RUNNING
            elif request not in scheduled_running_reqs:
                scheduled_running_reqs.append(request)

        # All scheduled requests for update_state_after_alloc
        # NOTE: LoadSpec is already created at line 1924 inside the token_picks loop.
        # DO NOT call create_load_spec_for_request() again here - it causes a race
        # condition with async IO (bidirectional loading), where more chunks become IN_CPU
        # between the first call and this point, leading to LoadSpec having more
        # tokens than allocated blocks.
        all_scheduled_reqs = scheduled_new_reqs + scheduled_running_reqs

        # [PERF] Removed LoadSpec summary logging

        # Call update_state_after_alloc for all scheduled requests
        # This populates _unfinished_requests in LMCacheConnectorV1Impl,
        # which is required for build_connector_meta() to work correctly
        if self._kv_connector is not None:
            from vllm.v1.core.kv_cache_manager import KVCacheBlocks
            empty_blocks = KVCacheBlocks(blocks=tuple(
                [] for _ in self.kv_cache_config.kv_cache_groups
            ))
            for req in all_scheduled_reqs:
                new_blocks = req_to_new_blocks.get(req.request_id)
                # Get num_external_tokens from load_spec if available
                num_external_tokens = 0
                if hasattr(self._kv_connector, '_lmcache_engine'):
                    load_spec = self._kv_connector._lmcache_engine.load_specs.get(
                        req.request_id
                    )
                    if load_spec is not None:
                        # num_external_tokens represents tokens to load from external
                        # storage (SSD/remote), not tokens to compute. The recalc_last
                        # logic for forcing logit recalculation is handled separately
                        # in the compute path, not during load decision.
                        num_external_tokens = max(
                            0,
                            load_spec.lmcache_cached_tokens
                            - load_spec.vllm_cached_tokens,
                        )
                        # Debug log for bug7 fix verification
                        is_full_hit = load_spec.lmcache_cached_tokens == req.num_tokens
                        logger.debug(
                            f"[BUG7-FIX] req={req.request_id} "
                            f"num_external_tokens={num_external_tokens} "
                            f"(lmcache={load_spec.lmcache_cached_tokens} "
                            f"- vllm={load_spec.vllm_cached_tokens}) "
                            f"full_hit={is_full_hit} req.num_tokens={req.num_tokens}"
                        )
                self._kv_connector.update_state_after_alloc(
                    req,
                    new_blocks if new_blocks else empty_blocks,
                    num_external_tokens,
                )

        # Build output
        new_req_data = [
            NewRequestData.from_request(
                req,
                req_to_new_blocks[req.request_id].get_block_ids()
                if req.request_id in req_to_new_blocks else ()
            )
            for req in scheduled_new_reqs
        ]

        cached_req_data = CachedRequestData.make_empty()
        for req in scheduled_running_reqs:
            cached_req_data.req_ids.append(req.request_id)
            cached_req_data.resumed_from_preemption.append(False)
            cached_req_data.new_token_ids.append([])
            new_blocks = req_to_new_blocks.get(req.request_id)
            cached_req_data.new_block_ids.append(
                new_blocks.get_block_ids(allow_none=True) if new_blocks else None
            )
            cached_req_data.num_computed_tokens.append(req.num_computed_tokens)

        # Get num_common_prefix_blocks (one per KV cache group)
        num_common_prefix_blocks = [0] * len(self.kv_cache_config.kv_cache_groups)
        if self.running:
            any_request = self.running[0]
            num_common_prefix_blocks = (
                self.kv_cache_manager.get_num_common_prefix_blocks(
                    any_request, len(self.running)))

        # [PERF] Removed output summary logging

        # Create SchedulerOutput
        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_req_data,
            scheduled_cached_reqs=cached_req_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=num_common_prefix_blocks,
            finished_req_ids=set(self.finished_req_ids),
            free_encoder_mm_hashes=[],
            structured_output_request_ids={},
            grammar_bitmask=None,
            is_recompute=is_recompute,
        )

        # Call build_connector_meta to populate kv_connector_metadata
        # This enables start_load_kv() on the worker side
        if self._kv_connector is not None:
            try:
                meta = self._kv_connector.build_connector_meta(scheduler_output)
                scheduler_output.kv_connector_metadata = meta
            except Exception as e:
                import traceback
                logger.error(
                    f"[DSCHED-BUILD] Failed to build connector meta: {e}\n"
                    f"Traceback: {traceback.format_exc()}"
                )

        if self._log_decide_time:
            logger.info(
                "[DSCHED] _build_sched_output breakdown "
                "(load_spec=%.1f alloc=%.1f)",
                _dt_load_spec_us, _dt_alloc_us)

        return scheduler_output

    def _create_empty_output(self) -> SchedulerOutput:
        """Create an empty SchedulerOutput."""
        return SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={},
            total_num_scheduled_tokens=0,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0] * len(self.kv_cache_config.kv_cache_groups),
            finished_req_ids=set(self.finished_req_ids),
            free_encoder_mm_hashes=[],
            structured_output_request_ids={},
            grammar_bitmask=None,
            is_recompute=False,
        )

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: "ModelRunnerOutput",
    ) -> dict[int, "EngineCoreOutputs"]:
        """Override to handle RECOMPUTE_COMPLETED state updates.

        After model execution completes, this method updates dsched's IO state
        to mark RECOMPUTE_PENDING chunks as RECOMPUTE_COMPLETED.
        """
        # Call parent implementation first
        outputs = super().update_from_output(scheduler_output, model_runner_output)

        # Mark recompute chunks as completed after batch execution
        if scheduler_output.is_recompute:
            for req_id in scheduler_output.num_scheduled_tokens:
                if not self._io_state_manager.has_request(req_id):
                    continue
                num_chunks = self._io_state_manager.get_num_chunks(req_id)
                for idx in range(num_chunks):
                    state = self._io_state_manager.get_chunk_state(req_id, idx)
                    if state == DSchedChunkState.RECOMPUTE_PENDING:
                        # Mark as completed since the batch was executed
                        self._io_state_manager.mark_recompute_completed(req_id, idx)
                        logger.debug(
                            f"[DSCHED] Marked recompute completed: {req_id}:{idx}"
                        )

        return outputs
