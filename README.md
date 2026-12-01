# LSched

Source code for the paper *LSched: An I/O-Computation Decoupled Scheduler for LLM Inference*.

LSched schedules the prefill of LLM requests whose KVCache is spread over GPU memory, host DRAM and SSD.
It splits each request into fixed-size *logical tasks* (256-token chunks) and decides at every scheduling step
both **when** to run a task and **how**: load its KVCache from the cache tiers, or recompute it on the GPU.
LSched runs as an external scheduler inside vLLM, with LMCache as the KVCache storage layer.

> The Python package is called `dsched` (the project's working name); `LSched` and `dsched` refer to the same code.

## Layout

| Path | Contents |
| --- | --- |
| `src/dsched/dsched_vllm/adapter.py` | The vLLM scheduler class (`DSchedVLLMAdapter`), which runs LSched's policies inside vLLM. |
| `src/dsched/dsched.py` | Scheduling policies. |
| `src/dsched/dsched_vllm/time_model.py` | GPU compute-time model used to decide conversions, with fitted per-model coefficients. |
| `src/dsched/dsched_vllm/io_task_mq.py` | Message queue that sends KVCache load tasks from the scheduler to the GPU workers, which load the chunks through LMCache. |
| `patches/` | Changes LSched needs in vLLM ([`b8b302cde`](https://github.com/vllm-project/vllm/commit/b8b302cde434df8c9289a2b465406b47ebab1c2d)) and LMCache (`v0.3.12`). |
| `setup/install.sh` | Clones both, applies the patches and installs everything into `.venv`. |

## Installation

Requires an NVIDIA GPU, a CUDA toolkit and [uv](https://docs.astral.sh/uv/). The paper's experiments used CUDA 12.4,
Python 3.12 and A100 GPUs.

```bash
git clone https://github.com/lsched-repo/lsched && cd lsched
setup/install.sh
```

## Running

Start vLLM with the LSched scheduler and select the LSched strategy with `DSCHED_POLICY=lsched`
(the default, `one`, issues one task at a time):

```bash
cat > lmcache_config.yaml <<'EOF'
chunk_size: 256
local_cpu: true
max_local_cpu_size: 20          # GB of host DRAM for the CPU tier
local_disk: /path/on/nvme/lsched-cache
max_local_disk_size: 400        # GB on the SSD
extra_config:
  use_odirect: true
EOF

DSCHED_POLICY=lsched \
LMCACHE_CONFIG_FILE=lmcache_config.yaml \
.venv/bin/vllm serve Qwen/Qwen3-8B \
    --scheduler-cls dsched.dsched_vllm.DSchedVLLMAdapter --async-scheduling \
    --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
    --enable-prefix-caching --max-num-batched-tokens 2048
```

The server then accepts OpenAI-compatible requests as usual; requests that share a cached prefix have their
KVCache served from the DRAM and SSD tiers, and LSched decides per chunk whether to load or recompute it.
