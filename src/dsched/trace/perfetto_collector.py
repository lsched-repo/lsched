"""
Perfetto Trace Collector for vLLM IO and Compute Events.

Usage:
    VLLM_PERFETTO_TRACE=/path/to/trace.perfetto-trace vllm serve ...

Events captured:
- request_arrival: Request arrives at engine (instant event)
- io_load: SSD -> CPU KV cache loading (slice)
- compute/recompute: GPU forward pass (slice)

All processes write events to JSON files, then merged into a single Perfetto trace.
View traces at: https://ui.perfetto.dev/
"""

from __future__ import annotations

import json
import os
import sys
import time
import threading
import atexit
import glob
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict

# Import PerfettoTraceWriter from dsched
# sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    # os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
from dsched.trace_perfetto import PerfettoTraceWriter, TrackDescriptor


# Environment variable for enabling tracing
PERFETTO_TRACE_PATH: Optional[str] = os.environ.get("VLLM_PERFETTO_TRACE")

# Process role names for track naming
PROCESS_ROLES = {
    "EngineCore": "EngineCore",
    "Worker": "Worker",
    "APIServer": "APIServer",
}


@dataclass
class TraceEvent:
    """Single trace event."""
    track_name: str
    ts_us: int  # Absolute timestamp in microseconds
    name: str
    event_type: str  # "begin", "end", "instant", or "complete"
    pid: int
    process_role: str  # "EngineCore", "Worker", etc.
    debug_annotations: Dict[str, Any] = field(default_factory=dict)
    dur_us: int = 0  # Duration in microseconds (only for "complete" type)


class PerfettoEventCollector:
    """Thread-safe event collector for a single process."""

    _instance: Optional["PerfettoEventCollector"] = None
    _lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> Optional["PerfettoEventCollector"]:
        if PERFETTO_TRACE_PATH is None:
            return None
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    BUFFER_SIZE = 256
    FLUSH_INTERVAL = 2.0  # seconds - flush at least this often

    def __init__(self):
        self._event_lock = threading.Lock()
        self.pid = os.getpid()
        self._flushed = False
        self._process_role = self._detect_process_role()
        self._write_buffer: List[str] = []
        self._file_handle: Optional[Any] = None
        self._last_flush_time: float = time.time()
        # Register atexit handler for THIS process
        atexit.register(self.flush_to_file)
        # NOTE: No signal handlers here. Worker/EngineCore register their own
        # SIGTERM handlers (raising SystemExit for clean shutdown). Registering
        # handlers here would overwrite those and break the atexit flush path.

    def _detect_process_role(self) -> str:
        """Detect process role based on module imports or process name."""
        import sys
        # Check common patterns in the call stack
        for frame_info in sys._current_frames().values():
            frame = frame_info
            while frame:
                code = frame.f_code
                filename = code.co_filename
                if "engine/core" in filename or "EngineCore" in filename:
                    return "EngineCore"
                if "worker" in filename.lower():
                    return "Worker"
                if "api_server" in filename:
                    return "APIServer"
                frame = frame.f_back
        return "Unknown"

    def _get_ts_us(self) -> int:
        """Get current timestamp in microseconds (absolute)."""
        return int(time.time() * 1_000_000)

    def record_event(
        self,
        track_name: str,
        name: str,
        event_type: str,
        debug_annotations: Optional[Dict[str, Any]] = None,
        ts_us: Optional[int] = None,
        dur_us: int = 0,
    ):
        """Record a trace event with buffered writing."""
        if self._flushed:
            return
        if ts_us is None:
            ts_us = self._get_ts_us()
        event = TraceEvent(
            track_name=track_name,
            ts_us=ts_us,
            name=name,
            event_type=event_type,
            pid=self.pid,
            process_role=self._process_role,
            debug_annotations=debug_annotations or {},
            dur_us=dur_us,
        )
        with self._event_lock:
            if self._flushed:
                return
            self._write_buffer.append(json.dumps(asdict(event)))
            now = time.time()
            if (len(self._write_buffer) >= self.BUFFER_SIZE
                    or now - self._last_flush_time >= self.FLUSH_INTERVAL):
                self._flush_buffer()
                self._last_flush_time = now

    def _get_file_handle(self):
        """Get or create the persistent file handle."""
        if self._file_handle is None:
            base_path = PERFETTO_TRACE_PATH
            if base_path.endswith(".perfetto-trace"):
                base_path = base_path[:-len(".perfetto-trace")]
            jsonl_path = f"{base_path}.events.{self.pid}.jsonl"
            self._file_handle = open(jsonl_path, 'a')
        return self._file_handle

    def _flush_buffer(self):
        """Write all buffered events to file in one batch. Caller holds _event_lock."""
        if not self._write_buffer:
            return
        try:
            f = self._get_file_handle()
            f.write('\n'.join(self._write_buffer))
            f.write('\n')
            f.flush()
        except Exception as e:
            print(f"[Perfetto] Failed to write events: {e}", flush=True)
        self._write_buffer.clear()

    def flush_to_file(self):
        """Flush remaining buffered events and close file handle. Called on shutdown."""
        if self._flushed:
            return
        self._flushed = True
        with self._event_lock:
            self._flush_buffer()
        if self._file_handle is not None:
            try:
                self._file_handle.close()
            except Exception:
                pass
            self._file_handle = None
        print(f"[Perfetto] Flushed trace events for PID {self.pid}", flush=True)


def merge_trace_files(base_path: Optional[str] = None) -> Optional[str]:
    """
    Merge all event JSON files into a single Perfetto trace.

    Args:
        base_path: Base path without extension. If None, uses VLLM_PERFETTO_TRACE.

    Returns:
        Path to merged trace file, or None if no events found.
    """
    if base_path is None:
        base_path = PERFETTO_TRACE_PATH
        if base_path is None:
            return None
        if base_path.endswith(".perfetto-trace"):
            base_path = base_path[:-len(".perfetto-trace")]

    # Find all event files (both .json and .jsonl)
    json_files = glob.glob(f"{base_path}.events.*.json")
    jsonl_files = glob.glob(f"{base_path}.events.*.jsonl")
    all_files = json_files + jsonl_files

    if not all_files:
        print(f"[Perfetto] No event files found matching: {base_path}.events.*")
        return None

    # Load all events
    all_events: List[Dict] = []
    for event_file in all_files:
        try:
            if event_file.endswith('.jsonl'):
                # JSON lines format
                with open(event_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            all_events.append(json.loads(line))
            else:
                # Regular JSON format
                with open(event_file, 'r') as f:
                    content = f.read().strip()
                    if content:
                        events = json.loads(content)
                        all_events.extend(events)
        except Exception as e:
            print(f"[Perfetto] Failed to load {event_file}: {e}")

    if not all_events:
        print("[Perfetto] No events to merge")
        return None

    # Find base timestamp (earliest event)
    base_ts = min(e['ts_us'] for e in all_events)

    # Normalize timestamps
    for event in all_events:
        event['ts_us'] -= base_ts

    # Sort events by timestamp
    all_events.sort(key=lambda e: e['ts_us'])

    # Group events by process
    events_by_process: Dict[int, List[Dict]] = {}
    for event in all_events:
        pid = event['pid']
        if pid not in events_by_process:
            events_by_process[pid] = []
        events_by_process[pid].append(event)

    # Write merged Perfetto trace
    output_path = f"{base_path}.perfetto-trace"

    try:
        with PerfettoTraceWriter(output_path) as writer:
            # Create root track
            root_uuid = writer.define_track(
                name="vLLM Trace",
                child_ordering=TrackDescriptor.EXPLICIT,
            )

            # Create process tracks
            process_uuids: Dict[int, int] = {}
            track_uuids: Dict[str, int] = {}  # "pid:track_name" -> uuid

            for idx, (pid, events) in enumerate(sorted(events_by_process.items())):
                # Get process role from first event
                role = events[0].get('process_role', 'Unknown')
                process_name = f"{role} (PID {pid})"

                process_uuid = writer.define_track(
                    name=process_name,
                    parent_uuid=root_uuid,
                    sibling_order_rank=idx,
                    child_ordering=TrackDescriptor.EXPLICIT,
                )
                process_uuids[pid] = process_uuid

                # Create sub-tracks for this process
                track_configs = [
                    ("DScheduler", 0),
                    ("Step Execution", 1),
                    ("Request Arrivals", 2),
                    ("Chunk Status", 3),
                    ("Prefetch Submit", 4),
                    ("Prefetch Done", 5),
                    ("Prefetch IO", 6),
                    ("Disk IO", 7),
                    ("IO Queue", 8),
                    ("KV Load", 9),
                    ("GPU Compute", 10),
                    ("KV Save", 11),
                    ("Disk Write Submit", 12),
                    ("Worker Pipeline", 13),
                ]
                for track_name, rank in track_configs:
                    key = f"{pid}:{track_name}"
                    track_uuids[key] = writer.define_track(
                        name=track_name,
                        parent_uuid=process_uuid,
                        sibling_order_rank=rank,
                    )

            # Counter for dynamically created tracks (after all static ones)
            dynamic_rank_counter: Dict[int, int] = {
                pid: len(track_configs) for pid in process_uuids
            }

            # Write events
            for event in all_events:
                pid = event['pid']
                track_name = event['track_name']
                key = f"{pid}:{track_name}"
                track_uuid = track_uuids.get(key)

                if track_uuid is None:
                    # Dynamically create track for unknown track names
                    process_uuid = process_uuids.get(pid)
                    if process_uuid is None:
                        continue
                    rank = dynamic_rank_counter.get(pid, len(track_configs))
                    dynamic_rank_counter[pid] = rank + 1
                    track_uuids[key] = writer.define_track(
                        name=track_name,
                        parent_uuid=process_uuid,
                        sibling_order_rank=rank,
                    )
                    track_uuid = track_uuids[key]

                if event['event_type'] == "instant":
                    writer.add_instant_event(
                        track_uuid=track_uuid,
                        ts_us=event['ts_us'],
                        name=event['name'],
                        debug_annotations=event['debug_annotations'],
                    )
                elif event['event_type'] == "begin":
                    writer.add_slice_begin(
                        track_uuid=track_uuid,
                        ts_us=event['ts_us'],
                        name=event['name'],
                        debug_annotations=event['debug_annotations'],
                    )
                elif event['event_type'] == "end":
                    writer.add_slice_end(
                        track_uuid=track_uuid,
                        ts_us=event['ts_us'],
                    )
                elif event['event_type'] == "complete":
                    writer.add_complete_slice(
                        track_uuid=track_uuid,
                        ts_us=event['ts_us'],
                        dur_us=event.get('dur_us', 0),
                        name=event['name'],
                        debug_annotations=event.get('debug_annotations'),
                    )

        print(f"[Perfetto] Merged trace written to: {output_path}")
        print(f"[Perfetto]   - {len(all_events)} events from {len(events_by_process)} processes")

        # Keep event files for debugging (don't delete)
        # for event_file in all_files:
        #     try:
        #         os.remove(event_file)
        #     except Exception:
        #         pass

        return output_path

    except Exception as e:
        print(f"[Perfetto] Failed to write merged trace: {e}")
        return None


# =============================================================================
# Global API
# =============================================================================

def is_perfetto_enabled() -> bool:
    """Check if Perfetto tracing is enabled."""
    return PERFETTO_TRACE_PATH is not None


def record_request_arrival(event_id: int, request_id: str, num_tokens: int):
    """Record a request arrival event (instant)."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="Request Arrivals",
            name=f"req {request_id[:8]}...{request_id[-8:]}",
            event_type="instant",
            debug_annotations={
                "id": event_id,
                "request_id": request_id,
                "num_tokens": num_tokens,
            },
        )


def record_io_start(event_id: int, request_id: str, kv_tokens: int, token_ranges: str):
    """Record IO load start event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="IO Queue",
            name=f"io",
            event_type="begin",
            debug_annotations={
                "id": event_id,
                "request_id": request_id,
                "kv_tokens": kv_tokens,
                "token_ranges": token_ranges,
            },
        )


def record_io_end(event_id: int, request_id: str, kv_tokens: int, token_ranges: str):
    """Record IO load end event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="IO Queue",
            name=f"io",
            event_type="end",
            debug_annotations={
                "id": event_id,
                "request_id": request_id,
                "kv_tokens": kv_tokens,
                "token_ranges": token_ranges,
            },
        )


def record_compute_start(
    event_id: int,
    event_name: str,
    num_tokens: int,
    num_reqs: int = 0,
    scheduled_tokens: int = 0,
    token_ranges: str = "",
):
    """Record compute/recompute start event.

    Args:
        num_tokens: Number of tokens after CUDA Graph padding.
        num_reqs: Number of requests in the batch.
        scheduled_tokens: Actual number of tokens scheduled (before padding).
        token_ranges: Per-request token ranges, e.g. "req1:0-128;req2:64-96".
    """
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="GPU Compute",
            name=event_name,
            event_type="begin",
            debug_annotations={
                "id": event_id,
                "num_tokens": num_tokens,
                "scheduled_tokens": scheduled_tokens,
                "num_reqs": num_reqs,
                "token_ranges": token_ranges,
            },
        )


def record_compute_end(
    event_id: int,
    event_name: str,
    num_tokens: int,
    num_reqs: int = 0,
    scheduled_tokens: int = 0,
    token_ranges: str = "",
):
    """Record compute/recompute end event.

    Args:
        num_tokens: Number of tokens after CUDA Graph padding.
        num_reqs: Number of requests in the batch.
        scheduled_tokens: Actual number of tokens scheduled (before padding).
        token_ranges: Per-request token ranges, e.g. "req1:0-128;req2:64-96".
    """
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="GPU Compute",
            name=event_name,
            event_type="end",
            debug_annotations={
                "id": event_id,
                "num_tokens": num_tokens,
                "scheduled_tokens": scheduled_tokens,
                "num_reqs": num_reqs,
                "token_ranges": token_ranges,
            },
        )


def record_compute_with_context(
    event_id: int,
    num_input_tokens: int,
    scheduled_tokens: int,
    is_recompute: bool,
    num_scheduled_tokens: Dict[str, int],
    requests: Dict[str, Any],
    phase: str,
    sync_cuda: bool = False,
):
    """Record compute start/end event with automatic token_ranges computation.

    This function computes token_ranges internally, avoiding the need for
    callers to check is_perfetto_enabled() before building the token ranges.

    Args:
        event_id: Unique event ID.
        num_input_tokens: Number of tokens after CUDA Graph padding.
        scheduled_tokens: Actual number of tokens scheduled (before padding).
        is_recompute: Whether this is a recompute pass.
        num_scheduled_tokens: Dict mapping request_id -> num_tokens.
        requests: Dict mapping request_id -> request object with num_computed_tokens.
        phase: "begin" or "end".
        sync_cuda: If True, call torch.cuda.synchronize() before recording (for end events).
    """
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        # Sync CUDA if requested (for accurate end timing)
        if sync_cuda:
            import torch
            torch.cuda.synchronize()

        _event_name = "recompute" if is_recompute else "compute"
        _num_reqs = len(num_scheduled_tokens)

        # Build per-request token ranges: "req_prefix:start-end"
        _parts = []
        for _rid, _n in num_scheduled_tokens.items():
            _rs = requests.get(_rid)
            _s = _rs.num_computed_tokens if _rs else 0
            _parts.append(f"{_rid}:{_s}-{_s + _n}")
        _token_ranges = ";".join(_parts)

        collector.record_event(
            track_name="GPU Compute",
            name=_event_name,
            event_type=phase,
            debug_annotations={
                "id": event_id,
                "num_tokens": num_input_tokens,
                "scheduled_tokens": scheduled_tokens,
                "num_reqs": _num_reqs,
                "token_ranges": _token_ranges,
            },
        )


def record_npu_compute_with_context(
    event_id: int,
    num_input_tokens: int,
    scheduled_tokens: int,
    is_recompute: bool,
    num_scheduled_tokens: Dict[str, int],
    requests: Dict[str, Any],
    phase: str,
    sync_npu: bool = False,
):
    """Record NPU compute start/end event with automatic token_ranges computation.

    Similar to record_compute_with_context but for Ascend NPU devices.
    Uses torch.npu.synchronize() instead of torch.cuda.synchronize().

    Args:
        event_id: Unique event ID.
        num_input_tokens: Number of tokens after graph padding.
        scheduled_tokens: Actual number of tokens scheduled (before padding).
        is_recompute: Whether this is a recompute pass.
        num_scheduled_tokens: Dict mapping request_id -> num_tokens.
        requests: Dict mapping request_id -> request object with num_computed_tokens.
        phase: "begin" or "end".
        sync_npu: If True, call torch.npu.synchronize() before recording (for end events).
    """
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        if sync_npu:
            import torch
            torch.npu.synchronize()

        _event_name = "recompute" if is_recompute else "compute"
        _num_reqs = len(num_scheduled_tokens)

        _parts = []
        for _rid, _n in num_scheduled_tokens.items():
            _rs = requests.get(_rid)
            _s = _rs.num_computed_tokens if _rs else 0
            _parts.append(f"{_rid}:{_s}-{_s + _n}")
        _token_ranges = ";".join(_parts)

        collector.record_event(
            track_name="NPU Compute",
            name=_event_name,
            event_type=phase,
            debug_annotations={
                "id": event_id,
                "num_tokens": num_input_tokens,
                "scheduled_tokens": scheduled_tokens,
                "num_reqs": _num_reqs,
                "token_ranges": _token_ranges,
            },
        )


def record_kv_load_start(
    req_id: str,
    num_tokens: int,
    num_chunks: int,
):
    """Record KV cache CPU→GPU load start event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="KV Load",
            name="kv_load",
            event_type="begin",
            debug_annotations={
                "req_id": req_id,
                "num_tokens": num_tokens,
                "num_chunks": num_chunks,
            },
        )


def record_kv_load_end(
    req_id: str,
    num_tokens: int,
    num_chunks: int,
):
    """Record KV cache CPU→GPU load end event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="KV Load",
            name="kv_load",
            event_type="end",
            debug_annotations={
                "req_id": req_id,
                "num_tokens": num_tokens,
                "num_chunks": num_chunks,
            },
        )


def record_kv_save_start(
    req_id: str,
    num_tokens: int,
    token_start: int = 0,
    token_end: int = 0,
):
    """Record KV cache GPU→CPU save start event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="KV Save",
            name=f"save:{req_id[-12:]}",
            event_type="begin",
            debug_annotations={
                "req_id": req_id,
                "num_tokens": num_tokens,
                "token_range": f"[{token_start},{token_end})",
            },
        )


def record_kv_save_end(
    req_id: str,
    num_tokens: int,
    token_start: int = 0,
    token_end: int = 0,
):
    """Record KV cache GPU→CPU save end event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="KV Save",
            name=f"save:{req_id[-12:]}",
            event_type="end",
            debug_annotations={
                "req_id": req_id,
                "num_tokens": num_tokens,
                "token_range": f"[{token_start},{token_end})",
            },
        )


def record_chunk_status_check(
    request_id: str,
    num_chunks: int,
    miss_count: int,
    cpu_count: int,
    ssd_count: int,
    locations: List[int],
):
    """Record chunk status check result (instant event).

    Args:
        request_id: The request ID being checked
        num_chunks: Total number of chunks
        miss_count: Number of MISS chunks (location=0)
        cpu_count: Number of CPU chunks (location=1)
        ssd_count: Number of SSD chunks (location=2)
        locations: List of per-chunk locations
    """
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        # Compact location format: "0,1,2,1,0,2,..."
        if len(locations) <= 100:
            locations_str = ",".join(str(l) for l in locations)
        else:
            locations_str = ",".join(str(l) for l in locations[:100]) + f"...(+{len(locations)-100})"

        collector.record_event(
            track_name="Chunk Status",
            name=f"check:{request_id[:8]}",
            event_type="instant",
            debug_annotations={
                "request_id": request_id,
                "num_chunks": num_chunks,
                "miss": miss_count,
                "cpu": cpu_count,
                "ssd": ssd_count,
                "locations": locations_str,
            },
        )


def flush_and_finalize():
    """Flush events and finalize trace file. Call on shutdown."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.flush_to_file()


# =============================================================================
# DScheduler and Step Execution Tracing
# =============================================================================


def record_decide_both_start(
    event_id: int,
    num_waiting: int,
    num_running: int,
    token_budget: int,
):
    """Record decide_both start event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="DScheduler",
            name=f"decide_both:{event_id}",
            event_type="begin",
            debug_annotations={
                "id": event_id,
                "num_waiting": num_waiting,
                "num_running": num_running,
                "token_budget": token_budget,
            },
        )


def record_decide_both_end(
    event_id: int,
    has_io_pick: bool,
    num_token_picks: int,
    total_tokens_scheduled: int,
):
    """Record decide_both end event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="DScheduler",
            name=f"decide_both:{event_id}",
            event_type="end",
            debug_annotations={
                "id": event_id,
                "has_io_pick": has_io_pick,
                "num_token_picks": num_token_picks,
                "total_tokens_scheduled": total_tokens_scheduled,
            },
        )


def record_policy_decide_start(
    event_id: int,
    policy_name: str,
    num_io_tasks: int,
    num_ready_tokens: int,
    token_budget: int,
    io_tasks_summary: str,
    ready_tokens_summary: str,
):
    """Record policy.decide() start event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="DScheduler",
            name=f"policy_decide:{event_id}",
            event_type="begin",
            debug_annotations={
                "id": event_id,
                "policy": policy_name,
                "num_io_tasks": num_io_tasks,
                "num_ready_tokens": num_ready_tokens,
                "token_budget": token_budget,
                "io_tasks": io_tasks_summary,
                "ready_tokens": ready_tokens_summary,
            },
        )


def record_policy_decide_end(
    event_id: int,
    has_io_pick: bool,
    io_pick_summary: str,
    num_token_picks: int,
    token_picks_summary: str,
    total_tokens: int,
):
    """Record policy.decide() end event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="DScheduler",
            name=f"policy_decide:{event_id}",
            event_type="end",
            debug_annotations={
                "id": event_id,
                "has_io_pick": has_io_pick,
                "io_pick": io_pick_summary,
                "num_token_picks": num_token_picks,
                "token_picks": token_picks_summary,
                "total_tokens": total_tokens,
            },
        )


def record_step_both_start(
    step_id: int,
    has_requests: bool,
    batch_queue_len: int,
):
    """Record step_with_both_io_compute start event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="Step Execution",
            name=f"step_both:{step_id}",
            event_type="begin",
            debug_annotations={
                "id": step_id,
                "has_requests": has_requests,
                "batch_queue_len": batch_queue_len,
            },
        )


def record_step_both_end(
    step_id: int,
    io_submitted: bool,
    compute_submitted: bool,
    model_executed: bool,
):
    """Record step_with_both_io_compute end event."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="Step Execution",
            name=f"step_both:{step_id}",
            event_type="end",
            debug_annotations={
                "id": step_id,
                "io_submitted": io_submitted,
                "compute_submitted": compute_submitted,
                "model_executed": model_executed,
            },
        )


def record_compute_harvest_start(step_id: int):
    """Record compute harvest start (waiting for future.result + update_from_output)."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="Step Execution",
            name=f"harvest:{step_id}",
            event_type="begin",
            debug_annotations={
                "step_id": step_id,
            },
        )


def record_compute_harvest_end(step_id: int, num_scheduled_tokens: int):
    """Record compute harvest end."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="Step Execution",
            name=f"harvest:{step_id}",
            event_type="end",
            debug_annotations={
                "step_id": step_id,
                "num_scheduled_tokens": num_scheduled_tokens,
            },
        )


def record_io_task_submit(
    task_id: str,
    req_id: str,
    chunk_idx: int,
    num_chunks: int,
    location: str,
    num_tokens: int,
    inflight_io_count: int,
    max_inflight_io: int,
):
    """Record IO task submission (instant event)."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="DScheduler",
            name=f"io_submit:{task_id}:{req_id[:8]}",
            event_type="instant",
            debug_annotations={
                "task_id": task_id,
                "request_id": req_id,
                "chunk_idx": chunk_idx,
                "num_chunks": num_chunks,
                "location": location,
                "num_tokens": num_tokens,
                "inflight_io_count": inflight_io_count,
                "max_inflight_io": max_inflight_io,
            },
        )


def record_compute_task_submit(
    step_id: int,
    total_tokens: int,
    num_new_reqs: int,
    num_cached_reqs: int,
    req_ids: List[str],
    token_picks: List[Dict[str, Any]],
    batch_queue_len: int,
    batch_queue_size: int,
):
    """Record compute task submission (instant event).

    Args:
        token_picks: List of token pick dicts with req_id, kind, num_of_tokens, chunk_index.
                    Processed internally to build summary.
    """
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        # Truncate req_ids if too many
        req_ids_str = ",".join(r[:8] for r in req_ids[:10])
        if len(req_ids) > 10:
            req_ids_str += f"...(+{len(req_ids)-10})"

        # Build token picks summary internally
        _picks_summary = []
        for tp in token_picks:
            _picks_summary.append({
                "req": tp["req_id"][:8],
                "kind": tp.get("kind", "?"),
                "tokens": tp.get("num_of_tokens", 0),
                "chunk": tp.get("chunk_index"),
            })

        collector.record_event(
            track_name="DScheduler",
            name=f"compute_submit:{step_id}",
            event_type="instant",
            debug_annotations={
                "step_id": step_id,
                "total_tokens": total_tokens,
                "num_new_reqs": num_new_reqs,
                "num_cached_reqs": num_cached_reqs,
                "req_ids": req_ids_str,
                "token_picks_summary": str(_picks_summary),
                "batch_queue_len": batch_queue_len,
                "batch_queue_size": batch_queue_size,
            },
        )


# =============================================================================
# Worker Pipeline Tracing (fine-grained worker overhead breakdown)
# =============================================================================


def record_worker_phase_start(step_id: int, phase: str):
    """Record a worker pipeline phase start.

    Phases: 'dequeue', 'prep', 'postprocess', 'enqueue'
    """
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="Worker Pipeline",
            name=f"{phase}:{step_id}",
            event_type="begin",
            debug_annotations={
                "step_id": step_id,
                "phase": phase,
            },
        )


def record_worker_phase_end(step_id: int, phase: str):
    """Record a worker pipeline phase end."""
    if PERFETTO_TRACE_PATH is None:
        return
    collector = PerfettoEventCollector.get_instance()
    if collector:
        collector.record_event(
            track_name="Worker Pipeline",
            name=f"{phase}:{step_id}",
            event_type="end",
            debug_annotations={
                "step_id": step_id,
                "phase": phase,
            },
        )


# NOTE: atexit handler is registered per-instance in PerfettoEventCollector.__init__
# This ensures each subprocess gets its own handler
