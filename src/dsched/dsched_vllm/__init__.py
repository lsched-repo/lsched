# SPDX-License-Identifier: Apache-2.0
"""
dsched.dsched_vllm: vLLM 调度器适配器

使用方式:
    vllm serve model --scheduler-cls dsched.dsched_vllm.DSchedVLLMAdapter

    # 或指定策略
    DSCHED_POLICY=round_robin vllm serve model --scheduler-cls dsched.dsched_vllm.DSchedVLLMAdapter
"""

from dsched.dsched_vllm.adapter import (
    DSchedVLLMAdapter,
    POLICY_REGISTRY,
    DSCHED_AVAILABLE,
    get_policy,
)

__all__ = [
    "DSchedVLLMAdapter",
    "POLICY_REGISTRY",
    "DSCHED_AVAILABLE",
    "get_policy",
]
