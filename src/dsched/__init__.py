# SPDX-License-Identifier: Apache-2.0
"""
dsched: Async DSL Scheduler with KV Cache hierarchical storage support.

Subpackages:
    - dsched.dsched_vllm: vLLM scheduler adapter
"""

# Re-export main components from dsched.py for convenience
from dsched.dsched import (
    SchedulingPolicy,
    ScheduleContext,
    ComputeTimeModel,
    IOTimeModel,
    Q,
    AsyncScheduler,
)

# Re-export IO state management
from dsched.io_state import (
    DSchedChunkState,
    DSchedIOTask,
    DSchedIOResult,
    DSchedIOStateManager,
)

__all__ = [
    "SchedulingPolicy",
    "ScheduleContext",
    "ComputeTimeModel",
    "IOTimeModel",
    "Q",
    "AsyncScheduler",
    # IO state management
    "DSchedChunkState",
    "DSchedIOTask",
    "DSchedIOResult",
    "DSchedIOStateManager",
]
__version__ = "0.1.0"
