# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
IO Task Message Queue for communicating IO tasks between scheduler and GPU workers.

This module provides a message queue system for submitting IO tasks from the scheduler
to GPU workers. The workers then use LMCache to load KV cache chunks from SSD to CPU memory.

Usage:
    Scheduler side (writer):
        io_task_mq = IOTaskMessageQueue(n_reader=world_size, n_local_reader=world_size)
        handle = io_task_mq.export_handle()
        # Send handle to workers during initialization

        # Submit IO tasks
        task = IOTask(request_id="req_1", keys=[key1, key2, key3])
        io_task_mq.enqueue(task)

    Worker side (reader):
        io_task_mq = IOTaskMessageQueue.create_from_handle(handle, rank)
        io_task_mq.wait_until_ready()

        # In IO worker thread
        while True:
            task = io_task_mq.dequeue()
            # Process task using LMCache get() interface
"""

import threading
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from threading import Thread
from typing import Any, List, Optional

from vllm.distributed.device_communicators.shm_broadcast import (
    Handle, MessageQueue)
from vllm.distributed.utils import sched_yield
from vllm.logger import init_logger

logger = init_logger(__name__)


class IOTaskStatus(Enum):
    """Status of an IO task."""
    PENDING = auto()
    IN_PROGRESS = auto()
    COMPLETED = auto()
    FAILED = auto()


@dataclass
class IOTask:
    """
    Represents an IO task for loading KV cache chunks from SSD to CPU memory.

    Attributes:
        request_id: Unique identifier for the request this task belongs to.
        chunk_hashes: List of chunk hashes to load from SSD.
            Worker will construct CacheEngineKey from hash + local config.
        chunk_indices: List of chunk indices corresponding to chunk_hashes.
            Used for computing token ranges in timeline logs.
        request_configs: Optional request configs used for constructing cache keys.
            Contains lmcache.* prefixed configs that affect key equality (e.g., tags).
        task_id: Unique identifier for this specific IO task.
        priority: Task priority (higher = more urgent). Default is 0.
        batch_size: Number of chunks to process together. Default is 8.
        created_at: Timestamp when the task was created.
    """
    request_id: str
    chunk_hashes: List[int]  # Chunk hashes to load
    chunk_indices: List[int] = field(default_factory=list)  # Chunk indices for token range
    request_configs: Optional[dict] = None  # Request configs for cache key construction
    task_id: str = ""
    priority: int = 0
    batch_size: int = 8
    created_at: float = field(default_factory=time.time)

    def __post_init__(self):
        if not self.task_id:
            # Generate a unique task ID based on request_id and timestamp
            self.task_id = f"{self.request_id}_{int(self.created_at * 1000000)}"


@dataclass
class IOTaskResult:
    """
    Result of an IO task execution.

    Attributes:
        task_id: The ID of the completed task.
        request_id: The request ID this task belongs to.
        success: Whether the task completed successfully.
        num_loaded_keys: Number of keys successfully loaded.
        error_message: Error message if the task failed.
        elapsed_time: Time taken to complete the task in seconds.
        pinned_count: Current number of pinned memory objects (from worker).
        pinned_bytes: Current total bytes of pinned memory (from worker).
    """
    task_id: str
    request_id: str
    success: bool
    num_loaded_keys: int = 0
    error_message: str = ""
    elapsed_time: float = 0.0
    pinned_count: int = 0
    pinned_bytes: int = 0


class IOTaskMessageQueue:
    """
    Message queue for IO tasks between scheduler and GPU workers.

    This class wraps the existing MessageQueue to provide a specialized
    interface for IO task communication.

    The scheduler (writer) submits IOTask objects, and GPU workers (readers)
    receive and process them by loading KV cache chunks to CPU memory.
    """

    def __init__(
        self,
        n_reader: int,
        n_local_reader: int,
        local_reader_ranks: Optional[List[int]] = None,
        max_chunk_bytes: int = 1024 * 1024,  # 1MB default
        max_chunks: int = 32,
        connect_ip: Optional[str] = None,
    ):
        """
        Initialize the IO Task Message Queue.

        Args:
            n_reader: Total number of readers (workers).
            n_local_reader: Number of local readers (workers on same node).
            local_reader_ranks: List of local reader ranks. If None, defaults to [0, n_local_reader).
            max_chunk_bytes: Maximum size of each message chunk in bytes.
            max_chunks: Maximum number of chunks in the ring buffer.
            connect_ip: IP address to use for remote connections.
        """
        self._mq = MessageQueue(
            n_reader=n_reader,
            n_local_reader=n_local_reader,
            local_reader_ranks=local_reader_ranks,
            max_chunk_bytes=max_chunk_bytes,
            max_chunks=max_chunks,
            connect_ip=connect_ip,
        )
        self._is_writer = True
        self._is_reader = False
        self._rank = -1
        logger.info(
            "IOTaskMessageQueue created as writer with %d readers (%d local)",
            n_reader, n_local_reader
        )

    @staticmethod
    def create_from_handle(handle: Handle, rank: int) -> "IOTaskMessageQueue":
        """
        Create an IOTaskMessageQueue from a handle (for workers/readers).

        Args:
            handle: The handle exported from the writer's queue.
            rank: The rank of this worker.

        Returns:
            IOTaskMessageQueue configured as a reader.
        """
        self = IOTaskMessageQueue.__new__(IOTaskMessageQueue)
        self._mq = MessageQueue.create_from_handle(handle, rank)
        self._is_writer = False
        self._is_reader = True
        self._rank = rank
        logger.debug("IOTaskMessageQueue created as reader with rank %d", rank)
        return self

    def export_handle(self) -> Handle:
        """
        Export the handle for sharing with workers.

        Returns:
            Handle that can be used to create reader queues.
        """
        return self._mq.export_handle()

    def wait_until_ready(self) -> None:
        """
        Wait until all readers and writers are connected.

        This is a collective operation that must be called by all
        processes (both writer and readers).
        """
        self._mq.wait_until_ready()
        logger.debug("IOTaskMessageQueue ready (rank=%d)", self._rank)

    def enqueue(self, task: IOTask, timeout: Optional[float] = None) -> None:
        """
        Enqueue an IO task (scheduler/writer side).

        Args:
            task: The IOTask to enqueue.
            timeout: Optional timeout in seconds.

        Raises:
            AssertionError: If called from a reader.
            TimeoutError: If the operation times out.
        """
        assert self._is_writer, "Only writers can enqueue tasks"
        logger.debug("[IO-TASK-MQ] enqueue: Enqueuing task_id=%s, "
                    "request_id=%s, num_chunks=%d",
                    task.task_id, task.request_id, len(task.chunk_hashes))
        self._mq.enqueue(task, timeout)
        logger.debug("[IO-TASK-MQ] enqueue: Task enqueued successfully, "
                    "task_id=%s", task.task_id)

    def enqueue_batch(
        self,
        tasks: List[IOTask],
        timeout: Optional[float] = None
    ) -> None:
        """
        Enqueue multiple IO tasks at once.

        Args:
            tasks: List of IOTask objects to enqueue.
            timeout: Optional timeout in seconds for each enqueue operation.
        """
        assert self._is_writer, "Only writers can enqueue tasks"
        for task in tasks:
            self.enqueue(task, timeout)

    def dequeue(
        self,
        timeout: Optional[float] = None,
        cancel: Optional[threading.Event] = None,
        indefinite: bool = False
    ) -> IOTask:
        """
        Dequeue an IO task (worker/reader side).

        Args:
            timeout: Optional timeout in seconds.
            cancel: Optional event to cancel the operation.
            indefinite: If True, wait indefinitely without warnings.

        Returns:
            The next IOTask from the queue.

        Raises:
            AssertionError: If called from a writer.
            TimeoutError: If the operation times out.
            RuntimeError: If cancelled.
        """
        assert self._is_reader, "Only readers can dequeue tasks"
        pass  # was: logger.debug IO-TASK-MQ dequeue waiting
        task = self._mq.dequeue(timeout, cancel, indefinite)
        logger.debug("[IO-TASK-MQ] dequeue: Received task_id=%s, "
                    "request_id=%s, num_chunks=%d (rank=%d)",
                    task.task_id, task.request_id, len(task.chunk_hashes), self._rank)
        return task


class IOWorkerManager:
    """
    Manages the complete lifecycle of IO worker thread and message queues.

    This class encapsulates all IO-related logic that was previously spread
    across multiproc_executor.py. It provides a clean API for both executor
    and worker sides.

    Executor side usage:
        manager = IOWorkerManager()
        handle = manager.init_executor_side()
        # ... pass handle to workers ...
        manager.set_result_mq_from_handle(result_handle)
        manager.wait_until_ready()

        # Submit tasks
        task_id = manager.submit_task(task)
        result = manager.wait_result()

    Worker side usage:
        manager = IOWorkerManager()
        result_handle = manager.init_worker_side(io_task_handle, rank)
        # ... send result_handle back to executor ...
        manager.wait_until_ready()
        manager.start_worker()

        # On shutdown
        manager.shutdown()
    """

    def __init__(self):
        """Initialize the IOWorkerManager."""
        # Message queues
        self.io_task_mq: Optional[IOTaskMessageQueue] = None
        # Per-rank result MQs (executor side: rank -> MQ reader)
        self.io_task_result_mqs: dict[int, MessageQueue] = {}
        # Worker-side result MQ (writer, one per worker process)
        self._worker_result_mq: Optional[MessageQueue] = None

        # Worker thread management
        self.io_worker_thread: Optional[Thread] = None
        self.io_worker_stop_event = threading.Event()

        # Role and rank
        self._rank = -1
        self._is_executor = False

        # LMCache components (lazily acquired on worker side)
        self._storage_manager: Any = None
        self._token_database: Any = None
        self._lmcache_engine: Any = None
        self._chunk_size = 256

    # ==================== Executor Side API ====================

    def init_executor_side(
        self,
        world_size: int = 1,
        n_local_reader: int = 1,
        max_chunk_bytes: int = 1024 * 1024,
        max_chunks: int = 32,
    ) -> Handle:
        """
        Initialize the executor side of the IO system.

        Args:
            world_size: Total number of TP workers (broadcast IO tasks to all).
            n_local_reader: Number of local readers (typically equals world_size).
            max_chunk_bytes: Maximum size of each message chunk.
            max_chunks: Maximum number of chunks in the ring buffer.

        Returns:
            Handle to pass to workers for creating their reader queues.
        """
        self._is_executor = True
        self.io_task_mq = IOTaskMessageQueue(
            n_reader=world_size,
            n_local_reader=world_size,
            max_chunk_bytes=max_chunk_bytes,
            max_chunks=max_chunks,
        )
        logger.info("[IOWorkerManager] Executor side initialized "
                    "(world_size=%d)", world_size)
        return self.io_task_mq.export_handle()

    def set_result_mq_from_handle(self, handle: Handle) -> None:
        """
        Set up a single result message queue from worker's handle.
        Backward compatible: stores as rank 0.

        Args:
            handle: Handle exported from worker's result MQ.
        """
        self.io_task_result_mqs[0] = MessageQueue.create_from_handle(handle, 0)
        logger.debug("[IOWorkerManager] Result MQ set from handle (rank 0)")

    def set_result_mqs_from_handles(self, handles: dict[int, Handle]) -> None:
        """
        Set up result message queues from all workers' handles.

        Args:
            handles: Mapping of rank -> Handle exported from each worker's result MQ.
        """
        for rank, handle in handles.items():
            self.io_task_result_mqs[rank] = MessageQueue.create_from_handle(handle, 0)
        logger.info("[IOWorkerManager] Result MQs set for %d ranks", len(handles))

    def submit_task(
        self,
        task: IOTask,
        timeout: Optional[float] = None,
    ) -> str:
        """
        Submit an IO task to the worker.

        Args:
            task: The IOTask to submit.
            timeout: Optional timeout in seconds.

        Returns:
            The task ID of the submitted task.
        """
        if self.io_task_mq is None:
            logger.warning("[IOWorkerManager] submit_task: io_task_mq is None")
            return task.task_id

        logger.debug("[IOWorkerManager] submit_task: task_id=%s, request_id=%s, "
                    "num_chunks=%d", task.task_id, task.request_id,
                    len(task.chunk_hashes))
        self.io_task_mq.enqueue(task, timeout)
        return task.task_id

    @property
    def io_task_result_mq(self) -> Optional[MessageQueue]:
        """Backward compatible: return worker-side MQ or rank 0 executor MQ."""
        if self._worker_result_mq is not None:
            return self._worker_result_mq
        return self.io_task_result_mqs.get(0)

    def wait_result(
        self,
        timeout: float = 30.0,
    ) -> Optional[IOTaskResult]:
        """
        Wait for an IO task result from the worker (rank 0 only).

        Args:
            timeout: Timeout in seconds.

        Returns:
            IOTaskResult if available, None if timeout or MQ not available.
        """
        mq = self.io_task_result_mqs.get(0)
        if mq is None:
            logger.warning("[IOWorkerManager] wait_result: no result MQ for rank 0")
            return None

        try:
            result = mq.dequeue(timeout=timeout)
            logger.debug("[IOWorkerManager] wait_result: task_id=%s, success=%s, "
                        "loaded=%d", result.task_id, result.success,
                        result.num_loaded_keys)
            return result
        except TimeoutError:
            logger.debug("[IOWorkerManager] wait_result: timeout after %.1fs", timeout)
            return None

    # ==================== Worker Side API ====================

    def init_worker_side(
        self,
        io_task_handle: Handle,
        rank: int,
        create_result_mq: bool = True,
        max_chunk_bytes: int = 1024 * 1024,
        max_chunks: int = 64,
    ) -> Optional[Handle]:
        """
        Initialize the worker side of the IO system.

        Args:
            io_task_handle: Handle from executor's IO task MQ.
            rank: Worker rank.
            create_result_mq: Whether to create result MQ (only rank 0
                needs to send results back to executor).
            max_chunk_bytes: Maximum size of each message chunk for result MQ.
            max_chunks: Maximum number of chunks in result MQ ring buffer.

        Returns:
            Handle for the result MQ (to send back to executor), or None
            if create_result_mq is False.
        """
        self._rank = rank
        self.io_task_mq = IOTaskMessageQueue.create_from_handle(io_task_handle, rank)

        # Create result MQ as writer (all ranks send results to executor)
        if create_result_mq:
            self._worker_result_mq = MessageQueue(
                n_reader=1,
                n_local_reader=1,
                max_chunk_bytes=max_chunk_bytes,
                max_chunks=max_chunks,
            )
            logger.info("[IOWorkerManager] Worker side initialized for rank %d "
                        "(with result MQ)", rank)
            return self._worker_result_mq.export_handle()
        else:
            self._worker_result_mq = None
            logger.info("[IOWorkerManager] Worker side initialized for rank %d "
                        "(no result MQ)", rank)
            return None

    def wait_until_ready(self) -> None:
        """
        Wait until all message queues are ready.

        This is a collective operation that must be called by both
        executor and worker sides.
        """
        if self.io_task_mq is not None:
            self.io_task_mq.wait_until_ready()
        # Worker side: single writer MQ
        if self._worker_result_mq is not None:
            self._worker_result_mq.wait_until_ready()
        # Executor side: per-rank reader MQs
        for rank, mq in self.io_task_result_mqs.items():
            mq.wait_until_ready()
        logger.debug("[IOWorkerManager] MQs ready (rank=%d)", self._rank)

    def start_worker(self) -> None:
        """
        Start the IO worker thread.

        This method must be called AFTER wait_until_ready().
        Only starts the thread if io_task_mq is available (rank 0 worker).
        """
        if self.io_task_mq is None:
            logger.debug("[IOWorkerManager] start_worker: io_task_mq is None, "
                        "skipping for rank %d", self._rank)
            return

        logger.debug("[IOWorkerManager] start_worker: Starting IO worker thread "
                    "for rank %d", self._rank)

        self.io_worker_thread = Thread(
            target=self._io_worker_loop,
            daemon=True,
            name="IOWorkerThread"
        )
        self.io_worker_thread.start()
        logger.debug("[IOWorkerManager] start_worker: IO worker thread started "
                    "for rank %d", self._rank)

    def shutdown(self) -> None:
        """
        Shutdown the IO worker and clean up resources.
        """
        # Stop IO worker thread
        if self.io_worker_thread is not None:
            self.io_worker_stop_event.set()
            self.io_worker_thread.join(timeout=5.0)
            if self.io_worker_thread.is_alive():
                logger.warning("[IOWorkerManager] IO worker thread did not stop "
                              "within timeout")
            self.io_worker_thread = None

        # Clean up MQs
        self.io_task_mq = None
        self._worker_result_mq = None
        self.io_task_result_mqs.clear()

        logger.debug("[IOWorkerManager] Shutdown complete")

    # ==================== Internal Methods ====================

    def _acquire_lmcache_components(self) -> None:
        """
        Acquire LMCache components (storage_manager, token_database, etc.)

        This is called lazily when the IO worker starts, as the components
        are not available at initialization time.
        """
        try:
            from vllm.distributed.kv_transfer import (get_kv_transfer_group,
                                                       has_kv_transfer_group)

            logger.debug("[IOWorkerManager] Looking for storage_manager "
                        "via get_kv_transfer_group...")

            if has_kv_transfer_group():
                connector = get_kv_transfer_group()
                logger.debug("[IOWorkerManager] Found kv_connector via "
                            "get_kv_transfer_group: %s",
                            type(connector).__name__ if connector else None)

                if connector is not None and hasattr(connector, '_lmcache_engine'):
                    lmcache_impl = connector._lmcache_engine

                    # Get token_database and storage_manager from lmcache_engine
                    if hasattr(lmcache_impl, 'lmcache_engine'):
                        self._lmcache_engine = lmcache_impl.lmcache_engine
                        if hasattr(self._lmcache_engine, 'token_database'):
                            self._token_database = self._lmcache_engine.token_database
                            logger.debug("[IOWorkerManager] Got token_database")

                        if hasattr(self._lmcache_engine, 'storage_manager'):
                            self._storage_manager = self._lmcache_engine.storage_manager
                            logger.debug("[IOWorkerManager] Got storage_manager "
                                        "from lmcache_engine")

                    # Fallback: try to get storage_manager directly from lmcache_impl
                    if self._storage_manager is None and hasattr(lmcache_impl, 'storage_manager'):
                        self._storage_manager = lmcache_impl.storage_manager
                        logger.debug("[IOWorkerManager] Got storage_manager "
                                    "from LMCache connector")

                    if self._storage_manager is None:
                        logger.debug("[IOWorkerManager] lmcache has no "
                                    "storage_manager (may not be initialized yet)")
                else:
                    logger.warning("[IOWorkerManager] connector has no "
                                  "_lmcache_engine")
            else:
                logger.warning("[IOWorkerManager] has_kv_transfer_group() "
                              "returned False")
        except Exception as e:
            logger.warning("[IOWorkerManager] Could not get storage_manager: %s", e)

        # Get chunk_size from lmcache config
        if self._lmcache_engine is not None and hasattr(self._lmcache_engine, 'config'):
            self._chunk_size = getattr(self._lmcache_engine.config, 'chunk_size', 256)
            logger.debug("[IOWorkerManager] Got chunk_size=%d from config",
                        self._chunk_size)

    def _io_worker_loop(self) -> None:
        """Main loop for the IO worker thread."""
        logger.debug("[IOWorkerManager] _io_worker_loop: Started on rank %d", self._rank)

        # Acquire LMCache components, retrying if storage_manager is not yet
        # available (it is created during register_kv_caches -> post_init,
        # which may happen after this thread starts).
        max_retries = 60
        for attempt in range(max_retries):
            self._acquire_lmcache_components()
            if self._storage_manager is not None:
                break
            if self.io_worker_stop_event.is_set():
                return
            if attempt < max_retries - 1:
                logger.debug(
                    "[IOWorkerManager] storage_manager not ready yet, "
                    "retrying (%d/%d)...", attempt + 1, max_retries)
                time.sleep(0.5)
            else:
                raise RuntimeError(
                    f"[IOWorkerManager] storage_manager still not available "
                    f"after {max_retries} retries ({max_retries * 0.5:.0f}s). "
                    f"register_kv_caches() / post_init() may not have been called.")

        logger.debug("[IOWorkerManager] _io_worker_loop: Entering main loop, "
                    "storage_manager=%s, token_database=%s",
                    "available" if self._storage_manager else "None",
                    "available" if self._token_database else "None")

        # Import perfetto functions
        try:
            from dsched.trace.perfetto_collector import record_io_start, record_io_end
        except ImportError:
            record_io_start = lambda **kwargs: None
            record_io_end = lambda **kwargs: None

        # Auto-increment ID for IO task perfetto logging
        _io_task_id = 0

        while not self.io_worker_stop_event.is_set():
            try:
                # Dequeue with a timeout to allow periodic stop checks
                task = self.io_task_mq.dequeue(
                    timeout=1.0,
                    cancel=self.io_worker_stop_event,
                    indefinite=True
                )

                logger.debug("[IOWorkerManager] Received task from MQ, "
                            "task_id=%s, request_id=%s, num_chunks=%d",
                            task.task_id, task.request_id, len(task.chunk_hashes))

                # Process the task
                _io_task_id += 1
                result = self._process_task(task, _io_task_id,
                                           record_io_start, record_io_end)

                # Send result back to executor (all ranks with result MQ)
                if self._worker_result_mq is not None:
                    self._worker_result_mq.enqueue(result)
                    logger.debug("[IOWorkerManager] Result sent (rank=%d)",
                                self._rank)
                else:
                    logger.debug("[IOWorkerManager] Rank %d: no result MQ "
                                "(expected for non-rank-0)", self._rank)

                # Yield to other threads to reduce GIL contention
                sched_yield()

            except TimeoutError:
                # Normal timeout, continue checking stop event
                continue
            except RuntimeError as e:
                if "cancelled" in str(e).lower():
                    logger.debug("[IOWorkerManager] _io_worker_loop: Cancelled")
                    break
                logger.exception("[IOWorkerManager] _io_worker_loop: RuntimeError")
            except Exception:
                logger.exception("[IOWorkerManager] _io_worker_loop: Unexpected error")

        logger.debug("[IOWorkerManager] IO worker loop ended")

    def _process_task(
        self,
        task: IOTask,
        io_task_id: int,
        record_io_start,
        record_io_end,
    ) -> IOTaskResult:
        """
        Process a single IO task.

        Args:
            task: The IOTask to process.
            io_task_id: Unique ID for perfetto tracing.
            record_io_start: Perfetto start recording function.
            record_io_end: Perfetto end recording function.

        Returns:
            IOTaskResult with the processing outcome.
        """
        start_time = time.time()
        num_loaded = 0
        error_message = ""

        # Calculate token range for perfetto
        _kv_tokens = len(task.chunk_hashes) * self._chunk_size
        if task.chunk_indices:
            _start_token = min(task.chunk_indices) * self._chunk_size
            _end_token = (max(task.chunk_indices) + 1) * self._chunk_size
            _token_range = f"{task.request_id}:{_start_token}-{_end_token}"
        else:
            _token_range = f"{task.request_id}:unknown"

        # Record IO start
        record_io_start(
            event_id=io_task_id,
            request_id=task.request_id,
            kv_tokens=_kv_tokens,
            token_ranges=_token_range,
        )

        try:
            logger.debug("[IOWorkerManager] Processing task %s, "
                        "loading %d chunks for request %s",
                        task.task_id, len(task.chunk_hashes), task.request_id)

            if self._storage_manager is not None and self._token_database is not None:
                # Construct keys from hashes and load chunks
                if hasattr(self._token_database, 'get_cached_key'):
                    for chunk_hash, chunk_idx in zip(task.chunk_hashes, task.chunk_indices):
                        try:
                            cache_key = self._token_database.get_cached_key(
                                task.request_id, chunk_idx
                            )
                            if cache_key is None:
                                cache_key = self._token_database._make_key_by_hash(
                                    chunk_hash,
                                    request_configs=task.request_configs,
                                )
                            memory_obj = self._storage_manager.get(cache_key)
                            if memory_obj is not None:
                                num_loaded += 1
                                memory_obj.pin()
                                logger.debug("[IOWorkerManager] Pinned chunk hash=%x, "
                                            "pin_count=%d",
                                            chunk_hash, memory_obj.meta.pin_count)
                                memory_obj.ref_count_down()

                                # Register IO pin into lookup_pins for unified unpin
                                if self._lmcache_engine is not None:
                                    self._lmcache_engine.add_io_pin(
                                        task.request_id, cache_key, chunk_idx)
                            else:
                                logger.warning("[IOWorkerManager] Chunk hash=%x "
                                              "returned None", chunk_hash)
                        except Exception as e:
                            logger.error("[IOWorkerManager] Error loading chunk "
                                        "hash=%x: %s", chunk_hash, str(e))
                else:
                    logger.warning("[IOWorkerManager] token_database has no "
                                  "get_cached_key")
            elif self._storage_manager is None:
                raise RuntimeError(
                    "[IOWorkerManager] storage_manager is not available. "
                    "This indicates a initialization ordering bug: "
                    "IO worker started before register_kv_caches() / "
                    "post_init() completed.")
            else:
                logger.warning("[IOWorkerManager] token_database not available")

        except Exception as e:
            error_message = str(e)
            logger.exception("[IOWorkerManager] Error processing task %s", task.task_id)

        elapsed_time = time.time() - start_time

        # Get pinned memory stats from LMCache monitor
        pinned_count = 0
        pinned_bytes = 0
        try:
            from lmcache.v1.memory_management import TensorMemoryObj
            pinned_count = TensorMemoryObj.monitor.pinned_memory_objs_count
            pinned_bytes = TensorMemoryObj.monitor.pinned_memory_bytes
        except Exception:
            pass  # LMCache not available or monitor not initialized

        # Create result
        result = IOTaskResult(
            task_id=task.task_id,
            request_id=task.request_id,
            success=num_loaded > 0,
            num_loaded_keys=num_loaded,
            error_message=error_message,
            elapsed_time=elapsed_time,
            pinned_count=pinned_count,
            pinned_bytes=pinned_bytes,
        )

        logger.debug("[IOWorkerManager] Task %s completed, success=%s, "
                    "loaded=%d/%d, elapsed=%.3fs",
                    task.task_id, result.success, num_loaded,
                    len(task.chunk_hashes), elapsed_time)

        # Record IO end
        _loaded_kv_tokens = num_loaded * self._chunk_size
        record_io_end(
            event_id=io_task_id,
            request_id=task.request_id,
            kv_tokens=_loaded_kv_tokens,
            token_ranges=_token_range,
        )

        return result

