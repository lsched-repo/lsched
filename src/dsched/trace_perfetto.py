#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Perfetto Native Trace Generator
================================

Generates Perfetto native protobuf traces instead of legacy Chrome JSON.
This provides better support for:
- Custom track coloring
- Debug annotations (args)
- Efficient binary format

Usage:
    from trace_perfetto import PerfettoTraceWriter

    with PerfettoTraceWriter("trace.perfetto-trace") as writer:
        writer.add_process(pid=1, name="MyProcess")
        writer.add_thread(pid=1, tid=1, name="IO Queue")
        writer.add_slice(pid=1, tid=1, ts_us=0, dur_us=1000, name="IO Task",
                         category="IO", debug_annotations={"req_id": 0})

References:
    https://perfetto.dev/docs/reference/trace-packet-proto
    https://perfetto.dev/docs/instrumentation/track-events
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List, Optional, Tuple, BinaryIO
from dataclasses import dataclass, field
from contextlib import contextmanager


# =============================================================================
# Protobuf wire format helpers (manual encoding without protobuf library)
# =============================================================================

def _varint(value: int) -> bytes:
    """Encode unsigned varint."""
    parts = []
    while value > 0x7f:
        parts.append((value & 0x7f) | 0x80)
        value >>= 7
    parts.append(value)
    return bytes(parts) if parts else b'\x00'


def _signed_varint(value: int) -> bytes:
    """Encode signed varint (zigzag encoding)."""
    if value >= 0:
        return _varint(value << 1)
    else:
        return _varint(((-value) << 1) - 1)


def _field(field_number: int, wire_type: int, data: bytes) -> bytes:
    """Encode a protobuf field."""
    tag = (field_number << 3) | wire_type
    return _varint(tag) + data


def _length_delimited(field_number: int, data: bytes) -> bytes:
    """Encode length-delimited field (wire type 2)."""
    return _field(field_number, 2, _varint(len(data)) + data)


def _varint_field(field_number: int, value: int) -> bytes:
    """Encode varint field (wire type 0)."""
    return _field(field_number, 0, _varint(value))


def _fixed64_field(field_number: int, value: int) -> bytes:
    """Encode fixed64 field (wire type 1)."""
    return _field(field_number, 1, struct.pack('<Q', value))


def _string_field(field_number: int, value: str) -> bytes:
    """Encode string field."""
    return _length_delimited(field_number, value.encode('utf-8'))


# =============================================================================
# Perfetto protobuf message builders
# =============================================================================

# Field numbers from perfetto protos
class TracePacket:
    """perfetto.protos.TracePacket field numbers."""
    TIMESTAMP = 8
    TIMESTAMP_CLOCK_ID = 58
    TRACK_DESCRIPTOR = 60
    TRACK_EVENT = 11
    TRUSTED_PACKET_SEQUENCE_ID = 10
    INCREMENTAL_STATE_CLEARED = 41


class TrackDescriptor:
    """perfetto.protos.TrackDescriptor field numbers."""
    UUID = 1
    PARENT_UUID = 5
    NAME = 2
    PROCESS = 3
    THREAD = 4
    CHILD_ORDERING = 11
    SIBLING_ORDER_RANK = 12

    # ChildOrdering enum values
    UNKNOWN_ORDERING = 0
    LEXICOGRAPHIC = 1
    CHRONOLOGICAL = 2
    EXPLICIT = 3


class TrackEvent:
    """perfetto.protos.TrackEvent field numbers."""
    TRACK_UUID = 11
    CATEGORIES = 22  # repeated string (interned or raw)
    NAME = 23  # string (interned or raw)
    TYPE = 9
    DEBUG_ANNOTATIONS = 4

    # TrackEvent.Type enum
    TYPE_SLICE_BEGIN = 1
    TYPE_SLICE_END = 2
    TYPE_INSTANT = 3


class DebugAnnotation:
    """perfetto.protos.DebugAnnotation field numbers.

    From: https://github.com/google/perfetto/blob/main/protos/perfetto/trace/track_event/debug_annotation.proto
    """
    # oneof name_field
    NAME_IID = 1      # uint64 (interned string id)
    NAME = 10         # string (direct name)

    # oneof value
    BOOL_VALUE = 2    # bool
    UINT_VALUE = 3    # uint64
    INT_VALUE = 4     # int64
    DOUBLE_VALUE = 5  # double
    STRING_VALUE = 6  # string


def _int64_varint(value: int) -> bytes:
    """Encode int64 as varint (two's complement for negative values)."""
    if value < 0:
        value &= (1 << 64) - 1  # Convert to two's complement
    return _varint(value)


def build_debug_annotation(name: str, value: Any) -> bytes:
    """Build a DebugAnnotation message."""
    msg = _string_field(DebugAnnotation.NAME, name)  # field 10: string name

    if isinstance(value, str):
        msg += _string_field(DebugAnnotation.STRING_VALUE, value)  # field 6
    elif isinstance(value, bool):
        msg += _varint_field(DebugAnnotation.BOOL_VALUE, 1 if value else 0)  # field 2
    elif isinstance(value, int):
        msg += _field(DebugAnnotation.INT_VALUE, 0, _int64_varint(value))  # field 4: int64
    elif isinstance(value, float):
        msg += _field(DebugAnnotation.DOUBLE_VALUE, 1, struct.pack('<d', value))  # field 5: fixed64
    else:
        msg += _string_field(DebugAnnotation.STRING_VALUE, str(value))

    return msg


def build_track_descriptor(
    uuid: int,
    name: str,
    parent_uuid: Optional[int] = None,
    child_ordering: Optional[int] = None,
    sibling_order_rank: Optional[int] = None,
) -> bytes:
    """Build a TrackDescriptor message for custom track tree.

    NOTE: We intentionally do NOT use ProcessDescriptor/ThreadDescriptor here.
    When you fill desc.process.pid or desc.thread.tid, Perfetto UI groups tracks
    by OS process/thread semantics, which overrides the custom parent_uuid hierarchy.

    For simulation traces where "process groups" are just experiment strategies
    (not actual OS processes), use pure custom track tree with uuid/parent_uuid.

    Args:
        uuid: Unique identifier for this track
        name: Display name of the track
        parent_uuid: UUID of parent track (for hierarchy)
        child_ordering: How to order child tracks (use TrackDescriptor.EXPLICIT for manual ordering)
        sibling_order_rank: Explicit order rank when parent uses EXPLICIT ordering (lower = higher)
    """
    msg = _varint_field(TrackDescriptor.UUID, uuid)

    if parent_uuid is not None:
        msg += _varint_field(TrackDescriptor.PARENT_UUID, parent_uuid)

    if name:
        msg += _string_field(TrackDescriptor.NAME, name)

    # Child ordering for parent tracks
    if child_ordering is not None:
        msg += _varint_field(TrackDescriptor.CHILD_ORDERING, child_ordering)

    # Sibling order rank for child tracks
    if sibling_order_rank is not None:
        msg += _varint_field(TrackDescriptor.SIBLING_ORDER_RANK, sibling_order_rank)

    return msg


def build_track_event(
    track_uuid: int,
    event_type: int,
    name: Optional[str] = None,
    categories: Optional[List[str]] = None,
    debug_annotations: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Build a TrackEvent message."""
    msg = _varint_field(TrackEvent.TRACK_UUID, track_uuid)
    msg += _varint_field(TrackEvent.TYPE, event_type)

    if name:
        msg += _string_field(TrackEvent.NAME, name)

    if categories:
        for cat in categories:
            msg += _string_field(TrackEvent.CATEGORIES, cat)

    if debug_annotations:
        for k, v in debug_annotations.items():
            ann = build_debug_annotation(k, v)
            msg += _length_delimited(TrackEvent.DEBUG_ANNOTATIONS, ann)

    return msg


def build_trace_packet(
    timestamp_us: int,
    content_field: int,
    content: bytes,
    sequence_id: int = 1,
    incremental_state_cleared: bool = False,
) -> bytes:
    """Build a TracePacket message."""
    msg = _varint_field(TracePacket.TIMESTAMP, timestamp_us * 1000)  # Convert to ns
    msg += _varint_field(TracePacket.TIMESTAMP_CLOCK_ID, 6)  # BUILTIN_CLOCK_BOOTTIME
    msg += _varint_field(TracePacket.TRUSTED_PACKET_SEQUENCE_ID, sequence_id)

    if incremental_state_cleared:
        msg += _varint_field(TracePacket.INCREMENTAL_STATE_CLEARED, 1)

    msg += _length_delimited(content_field, content)

    return msg


# =============================================================================
# High-level trace writer
# =============================================================================

@dataclass
class TrackInfo:
    """Track metadata."""
    uuid: int
    name: str
    parent_uuid: Optional[int] = None


class PerfettoTraceWriter:
    """
    Writer for Perfetto native protobuf traces using custom track tree.

    NOTE: We use pure custom track tree (uuid/parent_uuid) instead of OS process/thread
    semantics. This gives full control over track ordering and grouping.

    Usage:
        with PerfettoTraceWriter("trace.perfetto-trace") as writer:
            # Define track tree
            root = writer.define_track("Simulation", child_ordering=EXPLICIT)
            group = writer.define_track("Policy1", parent_uuid=root, rank=0, child_ordering=EXPLICIT)
            io_track = writer.define_track("SSD IO Queue", parent_uuid=group, rank=0)
            gpu_track = writer.define_track("GPU Queue", parent_uuid=group, rank=1)

            # Add slices
            writer.add_complete_slice(io_track, ts_us=0, dur_us=1000, name="IO Task")
    """

    def __init__(self, path: str):
        self.path = path
        self.file: Optional[BinaryIO] = None
        self.sequence_id = 1
        self.next_uuid = 1
        self.tracks: Dict[int, TrackInfo] = {}  # uuid -> TrackInfo

    def __enter__(self):
        self.file = open(self.path, 'wb')
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()
            self.file = None

    def _write_packet(self, packet: bytes):
        """Write a trace packet wrapped as Trace.packet field."""
        self.file.write(_length_delimited(1, packet))

    def _alloc_uuid(self) -> int:
        """Allocate a unique track UUID."""
        uuid = self.next_uuid
        self.next_uuid += 1
        return uuid

    def define_track(
        self,
        name: str,
        parent_uuid: Optional[int] = None,
        sibling_order_rank: Optional[int] = None,
        child_ordering: Optional[int] = None,
    ) -> int:
        """Define a custom track. Returns the track UUID.

        Args:
            name: Track display name
            parent_uuid: UUID of parent track (for hierarchy/grouping)
            sibling_order_rank: Order rank among siblings (lower = higher in list)
            child_ordering: How to order children (EXPLICIT for manual control)
        """
        uuid = self._alloc_uuid()

        track_info = TrackInfo(uuid=uuid, name=name, parent_uuid=parent_uuid)
        self.tracks[uuid] = track_info

        track_desc = build_track_descriptor(
            uuid=uuid,
            name=name,
            parent_uuid=parent_uuid,
            child_ordering=child_ordering,
            sibling_order_rank=sibling_order_rank,
        )

        # First packet should clear incremental state
        is_first = (uuid == 1)
        packet = build_trace_packet(
            timestamp_us=0,
            content_field=TracePacket.TRACK_DESCRIPTOR,
            content=track_desc,
            sequence_id=self.sequence_id,
            incremental_state_cleared=is_first,
        )
        self._write_packet(packet)

        return uuid

    def add_slice_begin(
        self,
        track_uuid: int,
        ts_us: int,
        name: str,
        categories: Optional[List[str]] = None,
        debug_annotations: Optional[Dict[str, Any]] = None,
    ):
        """Add a slice begin event."""
        event = build_track_event(
            track_uuid=track_uuid,
            event_type=TrackEvent.TYPE_SLICE_BEGIN,
            name=name,
            categories=categories,
            debug_annotations=debug_annotations,
        )

        packet = build_trace_packet(
            timestamp_us=ts_us,
            content_field=TracePacket.TRACK_EVENT,
            content=event,
            sequence_id=self.sequence_id,
        )
        self._write_packet(packet)

    def add_slice_end(
        self,
        track_uuid: int,
        ts_us: int,
    ):
        """Add a slice end event."""
        event = build_track_event(
            track_uuid=track_uuid,
            event_type=TrackEvent.TYPE_SLICE_END,
        )

        packet = build_trace_packet(
            timestamp_us=ts_us,
            content_field=TracePacket.TRACK_EVENT,
            content=event,
            sequence_id=self.sequence_id,
        )
        self._write_packet(packet)

    def add_complete_slice(
        self,
        track_uuid: int,
        ts_us: int,
        dur_us: int,
        name: str,
        categories: Optional[List[str]] = None,
        debug_annotations: Optional[Dict[str, Any]] = None,
    ):
        """Add a complete slice (begin + end)."""
        self.add_slice_begin(
            track_uuid=track_uuid,
            ts_us=ts_us,
            name=name,
            categories=categories,
            debug_annotations=debug_annotations,
        )
        self.add_slice_end(
            track_uuid=track_uuid,
            ts_us=ts_us + dur_us,
        )

    def add_instant_event(
        self,
        track_uuid: int,
        ts_us: int,
        name: str,
        categories: Optional[List[str]] = None,
        debug_annotations: Optional[Dict[str, Any]] = None,
    ):
        """Add an instant event (point in time marker)."""
        event = build_track_event(
            track_uuid=track_uuid,
            event_type=TrackEvent.TYPE_INSTANT,
            name=name,
            categories=categories,
            debug_annotations=debug_annotations,
        )

        packet = build_trace_packet(
            timestamp_us=ts_us,
            content_field=TracePacket.TRACK_EVENT,
            content=event,
            sequence_id=self.sequence_id,
        )
        self._write_packet(packet)


# =============================================================================
# Converter: actions to Perfetto trace
# =============================================================================

def actions_to_perfetto_trace(
    actions: List[dict],
    requests: List[dict],
    output_path: str,
    policy_name: str = "Simulation",
) -> None:
    """
    Convert simulation actions to Perfetto native protobuf trace.

    Args:
        actions: List of action events from AsyncScheduler.run_to_completion()
        requests: List of request dicts for metadata
        output_path: Path to write the .perfetto-trace file
        policy_name: Name of the policy for display
    """
    with PerfettoTraceWriter(output_path) as writer:
        # Define custom track tree (no OS pid/tid to avoid UI grouping issues)
        # Root -> Policy Group -> IO/GPU tracks
        root_uuid = writer.define_track(
            name=policy_name,
            child_ordering=TrackDescriptor.EXPLICIT,
        )
        io_uuid = writer.define_track(
            name="SSD IO Queue",
            parent_uuid=root_uuid,
            sibling_order_rank=0,
        )
        gpu_uuid = writer.define_track(
            name="GPU Compute Queue",
            parent_uuid=root_uuid,
            sibling_order_rank=1,
        )

        for action in actions:
            action_type = action.get("action_type", "")
            ts_us = int(action.get("time_ms", 0) * 1000)  # ms to us

            if action_type == "SSD_IO_START":
                req_id = action["req_id"]
                chunk_idx = action["chunk_index"]
                num_tokens = action.get("num_of_tokens", 0)
                start_offset = action.get("start_token_offset", 0)
                dur_us = int(action.get("duration_ms", 0) * 1000)

                io_annotations = {
                    "req_id": req_id,
                    "chunk_index": chunk_idx,
                    "num_tokens": num_tokens,
                    "token_range": f"{start_offset}-{start_offset + num_tokens}",
                }
                # CPU pinned memory tracking
                if "cpu_pinned_bytes" in action:
                    io_annotations["cpu_pinned_bytes"] = action["cpu_pinned_bytes"]
                    io_annotations["cpu_pinned_mb"] = action.get("cpu_pinned_mb", 0.0)

                writer.add_complete_slice(
                    track_uuid=io_uuid,
                    ts_us=ts_us,
                    dur_us=dur_us,
                    name=f"{chr(65 + req_id % 26)}:R{req_id}:c{chunk_idx}",  # A:c0, B:c1, etc.
                    categories=["IO"],
                    debug_annotations=io_annotations,
                )

            elif action_type == "GPU_BATCH_START":
                dur_us = int(action.get("duration_ms", 0) * 1000)

                # Build batch summary
                task_summary = []

                for t in action.get("token_tasks", []):
                    req_id = t["req_id"]
                    kind = t["kind"]
                    num_tokens = t.get("num_of_tokens", 0)
                    if kind == "DECODE":
                        task_summary.append(f"R{req_id}:D")
                    elif kind == "PREFILL":
                        task_summary.append(f"R{req_id}:PF{num_tokens}")
                    elif kind == "RECOMPUTE_CHUNK":
                        task_summary.append(f"R{req_id}:RC{t.get('chunk_index')}")
                    elif kind == "MISS_CHUNK":
                        task_summary.append(f"R{req_id}:M{t.get('chunk_index')}")

                batch_name = " | ".join(task_summary) if task_summary else "GPU_BATCH"

                # Build debug annotations
                annotations = {
                    "batch_total_tokens": action.get("total_tokens", 0),
                    "num_tasks": len(action.get("token_tasks", [])),
                }

                # GPU memory tracking fields
                if "gpu_memory_before_pages" in action:
                    annotations["gpu_memory_before_pages"] = action["gpu_memory_before_pages"]
                    annotations["gpu_memory_before_mb"] = action.get("gpu_memory_before_mb", 0.0)
                    annotations["gpu_memory_after_pages"] = action.get("gpu_memory_after_pages", 0)
                    annotations["gpu_memory_after_mb"] = action.get("gpu_memory_after_mb", 0.0)

                # CPU pinned memory tracking fields
                if "cpu_pinned_before_bytes" in action:
                    annotations["cpu_pinned_before_bytes"] = action["cpu_pinned_before_bytes"]
                    annotations["cpu_pinned_before_mb"] = action.get("cpu_pinned_before_mb", 0.0)
                    annotations["cpu_pinned_after_bytes"] = action.get("cpu_pinned_after_bytes", 0)
                    annotations["cpu_pinned_after_mb"] = action.get("cpu_pinned_after_mb", 0.0)

                # Add per-task info
                for i, t in enumerate(action.get("token_tasks", [])):
                    annotations[f"task_{i}_req_id"] = t["req_id"]
                    annotations[f"task_{i}_kind"] = t["kind"]
                    if t.get("chunk_index") is not None:
                        annotations[f"task_{i}_chunk_index"] = t["chunk_index"]
                    num_tokens = t.get("num_of_tokens", 0)
                    start_offset = t.get("start_token_offset", 0)
                    annotations[f"task_{i}_tokens"] = num_tokens
                    annotations[f"task_{i}_token_range"] = f"{start_offset}-{start_offset + num_tokens}"

                writer.add_complete_slice(
                    track_uuid=gpu_uuid,
                    ts_us=ts_us,
                    dur_us=dur_us,
                    name=batch_name,
                    categories=["GPU_BATCH"],
                    debug_annotations=annotations,
                )

    print(f"Perfetto trace written to: {output_path}")


def combine_policy_traces_perfetto(
    policy_results: List[Tuple[str, List[dict], List[dict]]],
    output_path: str,
) -> None:
    """
    Combine traces from multiple policies into a single Perfetto trace.

    Args:
        policy_results: List of (policy_name, actions, requests) tuples
        output_path: Path to write the .perfetto-trace file

    Track tree structure (pure custom tracks, no OS pid/tid):
        Root: "Simulation" (child_ordering=EXPLICIT)
        ├── Group: "1_ComputeFirstSync" (rank=0, child_ordering=EXPLICIT)
        │   ├── "Request Arrivals" (rank=0)
        │   ├── "SSD IO Queue" (rank=1)
        │   └── "GPU Compute Queue" (rank=2)
        ├── Group: "2_ComputeFirstAsync" (rank=1, child_ordering=EXPLICIT)
        │   ├── "Request Arrivals" (rank=0)
        │   ├── "SSD IO Queue" (rank=1)
        │   └── "GPU Compute Queue" (rank=2)
        └── ...
    """
    with PerfettoTraceWriter(output_path) as writer:
        # Root track for all experiments
        root_uuid = writer.define_track(
            name="Simulation",
            child_ordering=TrackDescriptor.EXPLICIT,
        )

        for policy_idx, (policy_name, actions, requests) in enumerate(policy_results):
            # Group track for this policy
            group_uuid = writer.define_track(
                name=policy_name,
                parent_uuid=root_uuid,
                sibling_order_rank=policy_idx * 10,  # 0, 10, 20, ...
                child_ordering=TrackDescriptor.EXPLICIT,
            )

            # Request Arrivals track (instant events)
            arrivals_uuid = writer.define_track(
                name="Request Arrivals",
                parent_uuid=group_uuid,
                sibling_order_rank=0,
            )

            # IO and GPU tracks under this group
            io_uuid = writer.define_track(
                name="SSD IO Queue",
                parent_uuid=group_uuid,
                sibling_order_rank=1,
            )
            gpu_uuid = writer.define_track(
                name="GPU Compute Queue",
                parent_uuid=group_uuid,
                sibling_order_rank=2,
            )

            # Add request arrival events
            for req in requests:
                req_id = req.get("req_id", 0)
                arrival_time = float(req.get("arrival_time", 0.0))
                prompt_len = req.get("prompt_len", 0)
                decode_target = req.get("decode_target", 0)
                ts_us = int(arrival_time * 1000)  # ms to us

                writer.add_instant_event(
                    track_uuid=arrivals_uuid,
                    ts_us=ts_us,
                    name=f"R{req_id} arrives",
                    categories=["Arrival"],
                    debug_annotations={
                        "req_id": req_id,
                        "arrival_time_ms": arrival_time,
                        "prompt_len": prompt_len,
                        "decode_target": decode_target,
                    },
                )

            for action in actions:
                action_type = action.get("action_type", "")
                ts_us = int(action.get("time_ms", 0) * 1000)

                if action_type == "SSD_IO_START":
                    req_id = action["req_id"]
                    chunk_idx = action["chunk_index"]
                    num_tokens = action.get("num_of_tokens", 0)
                    start_offset = action.get("start_token_offset", 0)
                    dur_us = int(action.get("duration_ms", 0) * 1000)

                    io_annotations = {
                        "req_id": req_id,
                        "chunk_index": chunk_idx,
                        "num_tokens": num_tokens,
                        "token_range": f"{start_offset}-{start_offset + num_tokens}",
                    }
                    # CPU pinned memory tracking
                    if "cpu_pinned_bytes" in action:
                        io_annotations["cpu_pinned_bytes"] = action["cpu_pinned_bytes"]
                        io_annotations["cpu_pinned_mb"] = action.get("cpu_pinned_mb", 0.0)

                    writer.add_complete_slice(
                        track_uuid=io_uuid,
                        ts_us=ts_us,
                        dur_us=dur_us,
                        name=f"{chr(65 + req_id % 26)}:R{req_id}:c{chunk_idx}",  # A:c0, B:c1, etc.
                        categories=["IO"],
                        debug_annotations=io_annotations,
                    )

                elif action_type == "GPU_BATCH_START":
                    dur_us = int(action.get("duration_ms", 0) * 1000)

                    task_summary = []
                    for t in action.get("token_tasks", []):
                        req_id = t["req_id"]
                        kind = t["kind"]
                        num_tokens = t.get("num_of_tokens", 0)
                        if kind == "DECODE":
                            task_summary.append(f"R{req_id}:D")
                        elif kind == "PREFILL":
                            task_summary.append(f"R{req_id}:PF{num_tokens}")
                        elif kind == "RECOMPUTE_CHUNK":
                            task_summary.append(f"R{req_id}:RC{t.get('chunk_index')}")
                        elif kind == "MISS_CHUNK":
                            task_summary.append(f"R{req_id}:M{t.get('chunk_index')}")

                    batch_name = " | ".join(task_summary) if task_summary else "GPU_BATCH"

                    annotations = {
                        "batch_total_tokens": action.get("total_tokens", 0),
                        "num_tasks": len(action.get("token_tasks", [])),
                    }

                    # GPU memory tracking fields
                    if "gpu_memory_before_pages" in action:
                        annotations["gpu_memory_before_pages"] = action["gpu_memory_before_pages"]
                        annotations["gpu_memory_before_mb"] = action.get("gpu_memory_before_mb", 0.0)
                        annotations["gpu_memory_after_pages"] = action.get("gpu_memory_after_pages", 0)
                        annotations["gpu_memory_after_mb"] = action.get("gpu_memory_after_mb", 0.0)

                    # CPU pinned memory tracking fields
                    if "cpu_pinned_before_bytes" in action:
                        annotations["cpu_pinned_before_bytes"] = action["cpu_pinned_before_bytes"]
                        annotations["cpu_pinned_before_mb"] = action.get("cpu_pinned_before_mb", 0.0)
                        annotations["cpu_pinned_after_bytes"] = action.get("cpu_pinned_after_bytes", 0)
                        annotations["cpu_pinned_after_mb"] = action.get("cpu_pinned_after_mb", 0.0)

                    for i, t in enumerate(action.get("token_tasks", [])):
                        annotations[f"task_{i}_req_id"] = t["req_id"]
                        annotations[f"task_{i}_kind"] = t["kind"]
                        if t.get("chunk_index") is not None:
                            annotations[f"task_{i}_chunk_index"] = t["chunk_index"]
                        num_tokens = t.get("num_of_tokens", 0)
                        start_offset = t.get("start_token_offset", 0)
                        annotations[f"task_{i}_tokens"] = num_tokens
                        annotations[f"task_{i}_token_range"] = f"{start_offset}-{start_offset + num_tokens}"

                    writer.add_complete_slice(
                        track_uuid=gpu_uuid,
                        ts_us=ts_us,
                        dur_us=dur_us,
                        name=batch_name,
                        categories=["GPU_BATCH"],
                        debug_annotations=annotations,
                    )

    print(f"Combined Perfetto trace written to: {output_path}")
    print(f"  Policies: {len(policy_results)}")


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    # Simple test with custom track tree
    with PerfettoTraceWriter("test_trace.perfetto-trace") as writer:
        # Create track tree: Root -> Group -> IO/GPU
        root_uuid = writer.define_track(
            name="Test Simulation",
            child_ordering=TrackDescriptor.EXPLICIT,
        )
        group_uuid = writer.define_track(
            name="Policy1",
            parent_uuid=root_uuid,
            sibling_order_rank=0,
            child_ordering=TrackDescriptor.EXPLICIT,
        )
        io_uuid = writer.define_track(
            name="IO Queue",
            parent_uuid=group_uuid,
            sibling_order_rank=0,
        )
        gpu_uuid = writer.define_track(
            name="GPU Queue",
            parent_uuid=group_uuid,
            sibling_order_rank=1,
        )

        # Add some test slices
        writer.add_complete_slice(
            track_uuid=io_uuid,
            ts_us=0,
            dur_us=10000,
            name="A:R0:c0",
            categories=["IO"],
            debug_annotations={"req_id": 0, "chunk_index": 0},
        )

        writer.add_complete_slice(
            track_uuid=gpu_uuid,
            ts_us=5000,
            dur_us=15000,
            name="R0:PF256",
            categories=["GPU_BATCH"],
            debug_annotations={"req_id": 0, "batch_tokens": 256},
        )

        writer.add_complete_slice(
            track_uuid=io_uuid,
            ts_us=10000,
            dur_us=10000,
            name="B:R1:c0",
            categories=["IO"],
            debug_annotations={"req_id": 1, "chunk_index": 0},
        )

    print("Test trace written to: test_trace.perfetto-trace")
    print("Open in https://ui.perfetto.dev/")
