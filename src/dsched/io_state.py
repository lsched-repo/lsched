# SPDX-License-Identifier: Apache-2.0
"""
DSchedIOStateManager: dsched's own IO state management.

This module provides IO state tracking independent of vLLM's ChunkIOState,
allowing dsched to manage its own IO lifecycle.
"""

from __future__ import annotations

from enum import IntEnum, auto
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import time

from vllm.logger import init_logger

# Use vllm.dsched.* prefix so logs inherit vLLM's logging configuration
logger = init_logger("vllm.dsched.io_state")


class DSchedChunkState(IntEnum):
    """dsched's chunk IO state (replaces vLLM ChunkIOState for dsched's tracking)"""
    IN_STORAGE = auto()       # In storage (SSD/disk), not submitted
    PENDING = auto()          # Submitted, waiting for execution
    LOADING = auto()          # Currently loading
    IN_CPU = auto()           # Loaded to CPU memory
    IN_GPU = auto()           # Loaded to GPU memory
    RECOMPUTE_PENDING = auto()  # Marked for recompute instead of IO
    RECOMPUTE_COMPLETED = auto()  # Recompute completed
    FAILED = auto()           # Load failed


class DSchedChunkLocation(IntEnum):
    """Location of cached chunk data from lmcache lookup.

    These values match lmcache's lookup_chunk_status() return values:
    - 0: Cache miss (not found in any cache)
    - 1: In CPU memory (fast access)
    - 2: In SSD/disk (needs IO to load)
    """
    MISS = 0       # Cache miss - needs recompute
    CPU = 1        # In CPU memory - fast access
    SSD = 2        # On disk - needs IO


@dataclass
class DSchedIOTask:
    """dsched IO task descriptor"""
    task_id: str
    request_id: str
    chunk_hash: int
    chunk_index: int
    request_configs: Optional[dict] = None
    submit_time: float = field(default_factory=time.time)


@dataclass
class DSchedIOResult:
    """dsched IO result"""
    task_id: str
    request_id: str
    chunk_index: int
    success: bool
    elapsed_ms: float = 0.0
    error_msg: Optional[str] = None


class DSchedIOStateManager:
    """
    dsched IO state manager.

    Tracks IO state for each chunk independently of vLLM's ChunkIOState.
    This allows dsched to manage IO submission and completion with its own
    state machine.
    """

    def __init__(self, world_size: int = 1):
        self._world_size = world_size

        # req_id -> chunk_index -> state
        self._chunk_states: Dict[str, Dict[int, DSchedChunkState]] = {}
        # task_id -> DSchedIOTask
        self._pending_tasks: Dict[str, DSchedIOTask] = {}
        # task_id -> chunk_indices (for multi-chunk tasks)
        self._task_to_chunks: Dict[str, List[int]] = {}
        # req_id -> set of pending task_ids
        self._request_pending_tasks: Dict[str, Set[str]] = {}
        self._task_counter = 0

        # Location and hash tracking from lmcache
        # req_id -> list of chunk locations (from lookup_chunk_status)
        self._chunk_locations: Dict[str, List[DSchedChunkLocation]] = {}
        # req_id -> list of chunk hashes (from lookup_chunk_status)
        self._chunk_hashes: Dict[str, List[int]] = {}

        # Per-rank IO completion tracking (for TP >= 2)
        # task_id -> set of ranks that have reported completion
        self._task_rank_completions: Dict[str, Set[int]] = {}
        # task_id -> whether any rank reported failure
        self._task_rank_failures: Dict[str, bool] = {}

    def init_request(self, req_id: str, num_chunks: int,
                     initial_state: DSchedChunkState = DSchedChunkState.IN_STORAGE):
        """Initialize chunk states for a new request."""
        self._chunk_states[req_id] = {
            i: initial_state
            for i in range(num_chunks)
        }
        self._request_pending_tasks[req_id] = set()
        logger.debug(f"[DSCHED-IO] Initialized request {req_id} with {num_chunks} chunks")

    def has_request(self, req_id: str) -> bool:
        """Check if request is being tracked."""
        return req_id in self._chunk_states

    def get_num_chunks(self, req_id: str) -> int:
        """Get number of chunks for a request."""
        if req_id in self._chunk_locations:
            return len(self._chunk_locations[req_id])
        if req_id in self._chunk_states:
            return len(self._chunk_states[req_id])
        return 0

    def init_request_with_locations(
        self,
        req_id: str,
        locations: List[int],
        chunk_hashes: List[int],
    ):
        """Initialize request with cache location info from lmcache.

        Trailing MISS chunks (no HIT after them) are excluded from IO
        tracking — they are handled as regular PREFILL (recompute) and
        don't need state management.  Only IO-relevant chunks are tracked:
        CPU hits, SSD chunks, and gap MISS (MISS with HIT chunks after).

        Args:
            req_id: Request ID
            locations: List of location codes from lmcache (0=miss, 1=CPU, 2=SSD)
            chunk_hashes: List of chunk hashes from lmcache
        """
        # Find where trailing MISS starts (scan from end).
        # Trailing MISS = contiguous MISS chunks at the tail with no HIT after.
        num_tracked = len(locations)
        while (num_tracked > 0
               and locations[num_tracked - 1] == DSchedChunkLocation.MISS):
            num_tracked -= 1

        num_trailing_miss = len(locations) - num_tracked

        # Only track chunks that need IO management
        tracked_locs = locations[:num_tracked]
        tracked_hashes = chunk_hashes[:num_tracked]

        # Initialize chunk states based on location
        self._chunk_states[req_id] = {}
        for i, loc in enumerate(tracked_locs):
            if loc == DSchedChunkLocation.MISS:
                # Gap MISS (has HIT chunks after it) - needs recompute
                self._chunk_states[req_id][i] = DSchedChunkState.IN_STORAGE
            elif loc == DSchedChunkLocation.CPU:
                # Already in CPU - ready for GPU transfer via LoadSpec
                self._chunk_states[req_id][i] = DSchedChunkState.IN_CPU
            else:  # SSD
                # On disk - needs IO task to load to CPU
                self._chunk_states[req_id][i] = DSchedChunkState.IN_STORAGE

        # Store tracked locations and hashes (excludes trailing MISS)
        self._chunk_locations[req_id] = [
            DSchedChunkLocation(loc) for loc in tracked_locs
        ]
        self._chunk_hashes[req_id] = list(tracked_hashes)

        self._request_pending_tasks[req_id] = set()

        # Log summary with chunk type breakdown
        num_gap_miss = sum(
            1 for loc in tracked_locs if loc == DSchedChunkLocation.MISS)
        num_cpu = sum(
            1 for loc in tracked_locs if loc == DSchedChunkLocation.CPU)
        num_ssd = sum(
            1 for loc in tracked_locs if loc == DSchedChunkLocation.SSD)
        logger.info(
            f"[DSCHED-IO] Initialized {req_id}: {len(locations)} total chunks, "
            f"{num_tracked} tracked "
            f"(gap_miss={num_gap_miss}, cpu={num_cpu}, ssd={num_ssd}), "
            f"{num_trailing_miss} trailing MISS (handled as PREFILL)"
        )

    def get_chunk_location(self, req_id: str, chunk_idx: int) -> DSchedChunkLocation:
        """Get the cache location of a chunk.

        Returns:
            DSchedChunkLocation indicating where the chunk data is:
            - MISS (0): Not in cache, needs recompute
            - CPU (1): In CPU memory, fast access
            - SSD (2): On disk, needs IO to load
        """
        if req_id not in self._chunk_locations:
            return DSchedChunkLocation.MISS
        if chunk_idx >= len(self._chunk_locations[req_id]):
            return DSchedChunkLocation.MISS
        return self._chunk_locations[req_id][chunk_idx]

    def get_chunk_hash(self, req_id: str, chunk_idx: int) -> Optional[int]:
        """Get the hash of a chunk (used for IO submission)."""
        if req_id not in self._chunk_hashes:
            return None
        if chunk_idx >= len(self._chunk_hashes[req_id]):
            return None
        return self._chunk_hashes[req_id][chunk_idx]

    def get_chunk_state(self, req_id: str, chunk_idx: int) -> DSchedChunkState:
        """Get chunk state."""
        return self._chunk_states.get(req_id, {}).get(
            chunk_idx, DSchedChunkState.IN_STORAGE
        )

    def set_chunk_state(self, req_id: str, chunk_idx: int, state: DSchedChunkState):
        """Set chunk state directly."""
        if req_id in self._chunk_states:
            self._chunk_states[req_id][chunk_idx] = state
            logger.debug(f"[DSCHED-IO] Set {req_id}:{chunk_idx} -> {state.name}")

    def mark_pending(self, task: DSchedIOTask):
        """Mark chunk as pending (submitted for IO)."""
        req_id = task.request_id
        chunk_idx = task.chunk_index

        if req_id not in self._chunk_states:
            logger.warning(f"[DSCHED-IO] Request {req_id} not initialized, auto-init")
            self._chunk_states[req_id] = {}
            self._request_pending_tasks[req_id] = set()

        self._chunk_states[req_id][chunk_idx] = DSchedChunkState.PENDING
        self._pending_tasks[task.task_id] = task
        self._task_to_chunks[task.task_id] = [chunk_idx]
        self._request_pending_tasks[req_id].add(task.task_id)

        # Initialize per-rank completion tracking
        self._task_rank_completions[task.task_id] = set()
        self._task_rank_failures[task.task_id] = False

        logger.debug(f"[DSCHED-IO] Marked pending: {req_id}:{chunk_idx} task={task.task_id}")

    def mark_pending_batch(self, task_id: str, request_id: str,
                          chunk_indices: List[int], chunk_hashes: List[int],
                          request_configs: Optional[dict] = None):
        """Mark multiple chunks as pending (for batch IO submission)."""
        if request_id not in self._chunk_states:
            logger.warning(f"[DSCHED-IO] Request {request_id} not initialized, auto-init")
            self._chunk_states[request_id] = {}
            self._request_pending_tasks[request_id] = set()

        for idx in chunk_indices:
            self._chunk_states[request_id][idx] = DSchedChunkState.PENDING

        # Create task for first chunk (representative)
        task = DSchedIOTask(
            task_id=task_id,
            request_id=request_id,
            chunk_hash=chunk_hashes[0] if chunk_hashes else 0,
            chunk_index=chunk_indices[0] if chunk_indices else 0,
            request_configs=request_configs,
        )
        self._pending_tasks[task_id] = task
        self._task_to_chunks[task_id] = chunk_indices
        self._request_pending_tasks[request_id].add(task_id)

        # Initialize per-rank completion tracking
        self._task_rank_completions[task_id] = set()
        self._task_rank_failures[task_id] = False

        logger.debug(f"[DSCHED-IO] Marked pending batch: {request_id}:{chunk_indices} task={task_id}")

    def mark_loading(self, task_id: str):
        """Mark chunks as currently loading."""
        task = self._pending_tasks.get(task_id)
        if task:
            chunk_indices = self._task_to_chunks.get(task_id, [task.chunk_index])
            for idx in chunk_indices:
                self._chunk_states[task.request_id][idx] = DSchedChunkState.LOADING
            logger.debug(f"[DSCHED-IO] Marked loading: {task.request_id}:{chunk_indices}")

    def mark_completed(self, task_id: str, request_id: str, success: bool):
        """Mark task as completed."""
        chunk_indices = self._task_to_chunks.get(task_id, [])

        new_state = DSchedChunkState.IN_CPU if success else DSchedChunkState.FAILED

        if request_id in self._chunk_states:
            for idx in chunk_indices:
                self._chunk_states[request_id][idx] = new_state

            # Remove from pending tracking
            if request_id in self._request_pending_tasks:
                self._request_pending_tasks[request_id].discard(task_id)

        # Clean up task tracking
        if task_id in self._pending_tasks:
            del self._pending_tasks[task_id]
        if task_id in self._task_to_chunks:
            del self._task_to_chunks[task_id]

        logger.debug(f"[DSCHED-IO] Marked completed: {request_id}:{chunk_indices} "
                    f"success={success}")

    def mark_rank_completed(
        self, task_id: str, request_id: str, rank: int, success: bool
    ) -> bool:
        """Mark a single rank as completed for a task.

        Args:
            task_id: The IO task ID.
            request_id: The request this task belongs to.
            rank: The TP rank that completed.
            success: Whether this rank's IO succeeded.

        Returns:
            True if ALL ranks have now completed (task is fully done).
        """
        if task_id not in self._task_rank_completions:
            # Task may have been cleaned up already (e.g., request finished)
            logger.debug(
                "[DSCHED-IO] mark_rank_completed: task %s not tracked, "
                "falling back to mark_completed", task_id)
            self.mark_completed(task_id, request_id, success)
            return True

        self._task_rank_completions[task_id].add(rank)
        if not success:
            self._task_rank_failures[task_id] = True

        completed_count = len(self._task_rank_completions[task_id])
        all_done = completed_count >= self._world_size

        if all_done:
            any_failure = self._task_rank_failures.get(task_id, False)
            # All ranks done — mark chunks with final state
            self.mark_completed(task_id, request_id, success=not any_failure)
            # Clean up per-rank tracking
            self._task_rank_completions.pop(task_id, None)
            self._task_rank_failures.pop(task_id, None)
            logger.debug(
                "[DSCHED-IO] All %d ranks completed task %s (success=%s)",
                self._world_size, task_id, not any_failure,
            )
        else:
            logger.debug(
                "[DSCHED-IO] Rank %d completed task %s (%d/%d)",
                rank, task_id, completed_count, self._world_size,
            )

        return all_done

    def mark_recompute_pending(self, req_id: str, chunk_idx: int):
        """Mark chunk for recompute (instead of IO)."""
        if req_id in self._chunk_states:
            self._chunk_states[req_id][chunk_idx] = DSchedChunkState.RECOMPUTE_PENDING
            logger.debug(f"[DSCHED-IO] Marked recompute pending: {req_id}:{chunk_idx}")

    def mark_recompute_completed(self, req_id: str, chunk_idx: int):
        """Mark recompute as completed."""
        if req_id in self._chunk_states:
            self._chunk_states[req_id][chunk_idx] = DSchedChunkState.RECOMPUTE_COMPLETED
            logger.debug(f"[DSCHED-IO] Marked recompute completed: {req_id}:{chunk_idx}")

    def get_pending_tasks(self) -> List[DSchedIOTask]:
        """Get all pending tasks."""
        return list(self._pending_tasks.values())

    def get_request_pending_count(self, req_id: str) -> int:
        """Get number of pending tasks for a request."""
        return len(self._request_pending_tasks.get(req_id, set()))

    def get_inflight_count(self) -> int:
        """Get total number of inflight (pending + loading) chunks."""
        count = 0
        for req_states in self._chunk_states.values():
            for state in req_states.values():
                if state in (DSchedChunkState.PENDING, DSchedChunkState.LOADING):
                    count += 1
        return count

    def is_chunk_ready(self, req_id: str, chunk_idx: int) -> bool:
        """Check if chunk is ready for use (in CPU or GPU)."""
        state = self.get_chunk_state(req_id, chunk_idx)
        return state in (DSchedChunkState.IN_CPU, DSchedChunkState.IN_GPU,
                        DSchedChunkState.RECOMPUTE_COMPLETED)

    def is_chunk_io_done(self, req_id: str, chunk_idx: int) -> bool:
        """Check if chunk IO is done (success or failure)."""
        state = self.get_chunk_state(req_id, chunk_idx)
        return state in (DSchedChunkState.IN_CPU, DSchedChunkState.IN_GPU,
                        DSchedChunkState.FAILED, DSchedChunkState.RECOMPUTE_COMPLETED)

    def is_chunk_io_pending(self, req_id: str, chunk_idx: int) -> bool:
        """Check if chunk IO is pending or loading."""
        state = self.get_chunk_state(req_id, chunk_idx)
        return state in (DSchedChunkState.PENDING, DSchedChunkState.LOADING)

    def generate_task_id(self) -> str:
        """Generate unique task ID."""
        self._task_counter += 1
        return f"dsched_io_{self._task_counter}"

    def cleanup_request(self, req_id: str):
        """Clean up state for a finished request."""
        if req_id in self._chunk_states:
            del self._chunk_states[req_id]

        # Clean up location and hash tracking
        if req_id in self._chunk_locations:
            del self._chunk_locations[req_id]
        if req_id in self._chunk_hashes:
            del self._chunk_hashes[req_id]

        # Clean up any pending tasks for this request
        if req_id in self._request_pending_tasks:
            for task_id in list(self._request_pending_tasks[req_id]):
                if task_id in self._pending_tasks:
                    del self._pending_tasks[task_id]
                if task_id in self._task_to_chunks:
                    del self._task_to_chunks[task_id]
                # Clean up per-rank tracking
                self._task_rank_completions.pop(task_id, None)
                self._task_rank_failures.pop(task_id, None)
            del self._request_pending_tasks[req_id]

        logger.debug(f"[DSCHED-IO] Cleaned up request {req_id}")

    def get_all_chunk_states(self, req_id: str) -> Dict[int, DSchedChunkState]:
        """Get all chunk states for a request."""
        return self._chunk_states.get(req_id, {}).copy()

    def is_trailing_miss(self, req_id: str, chunk_idx: int) -> bool:
        """Check if a MISS chunk is trailing (no HIT chunks after it).

        Trailing MISS chunks should be treated as regular PREFILL, not MISS_CHUNK.
        Only MISS chunks with HIT chunks after them are true "gap" MISS.

        Args:
            req_id: Request ID
            chunk_idx: Chunk index to check

        Returns:
            True if this is a trailing MISS (no HIT after), False otherwise
        """
        if req_id not in self._chunk_locations:
            return False
        locations = self._chunk_locations[req_id]
        if chunk_idx >= len(locations):
            return False
        if locations[chunk_idx] != DSchedChunkLocation.MISS:
            return False

        # Check if any HIT (CPU, SSD, or GPU-cached) exists after this chunk
        for i in range(chunk_idx + 1, len(locations)):
            if locations[i] in (DSchedChunkLocation.CPU, DSchedChunkLocation.SSD):
                return False  # There's a HIT after, so this is a gap MISS
            # Also check GPU prefix cache: location may be MISS but state is IN_GPU
            if self._chunk_states.get(req_id, {}).get(i) == DSchedChunkState.IN_GPU:
                return False  # GPU-cached chunk after, so this is a gap MISS
        return True  # No HIT after, this is trailing MISS

    def is_request_prefetch_active(self, req_id: str) -> bool:
        """Check if request has active prefetch (any SSD chunk beyond IN_STORAGE).

        A request is "prefetch-active" when at least one of its SSD-origin
        chunks has been submitted, is loading, or has been loaded to CPU.
        This indicates IO work has started/completed and CPU memory may be
        pinned for this request.

        Returns:
            True if at least one SSD chunk is in PENDING/LOADING/IN_CPU state.
        """
        if req_id not in self._chunk_locations or req_id not in self._chunk_states:
            return False
        locations = self._chunk_locations[req_id]
        states = self._chunk_states[req_id]
        for idx, loc in enumerate(locations):
            if loc != DSchedChunkLocation.SSD:
                continue
            state = states.get(idx, DSchedChunkState.IN_STORAGE)
            if state != DSchedChunkState.IN_STORAGE:
                return True
        return False

    def get_request_prefetch_counts(self, req_id: str) -> Tuple[int, int, int, int]:
        """Get per-request SSD prefetch chunk counts.

        Only considers SSD-origin chunks (not CPU hits or MISS).

        Returns:
            (pinned, inflight, remaining, total) where:
            - pinned: chunks in IN_CPU (loaded, pinning CPU memory)
            - inflight: chunks in PENDING/LOADING (submitted, will pin soon)
            - remaining: chunks in IN_STORAGE (not yet submitted)
            - total: total SSD-origin chunks
        """
        if req_id not in self._chunk_locations or req_id not in self._chunk_states:
            return (0, 0, 0, 0)
        locations = self._chunk_locations[req_id]
        states = self._chunk_states[req_id]
        pinned = inflight = remaining = total = 0
        for idx, loc in enumerate(locations):
            if loc != DSchedChunkLocation.SSD:
                continue
            total += 1
            state = states.get(idx, DSchedChunkState.IN_STORAGE)
            if state == DSchedChunkState.IN_CPU:
                pinned += 1
            elif state in (DSchedChunkState.PENDING, DSchedChunkState.LOADING):
                inflight += 1
            elif state == DSchedChunkState.IN_STORAGE:
                remaining += 1
        return (pinned, inflight, remaining, total)

    def get_contiguous_hit_prefix_len(self, req_id: str, chunk_size: int) -> int:
        """Get length of contiguous HIT chunks from the start.

        Only counts CPU/SSD chunks that are contiguous from index 0.
        Stops at the first MISS chunk.

        Args:
            req_id: Request ID
            chunk_size: Size of each chunk in tokens

        Returns:
            Total token length of contiguous HIT prefix
        """
        if req_id not in self._chunk_locations:
            return 0
        locations = self._chunk_locations[req_id]
        count = 0
        for loc in locations:
            if loc in (DSchedChunkLocation.CPU, DSchedChunkLocation.SSD):
                count += 1
            else:
                break  # Stop at first MISS
        return count * chunk_size
