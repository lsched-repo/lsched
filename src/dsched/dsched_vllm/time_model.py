"""
GPU Compute Time Model — predicts batch execution duration from token_ranges.

The model mirrors the formula in dsched.dsched.ComputeTimeModel and adds:
  - token_ranges parsing (vllm trace format)
  - parameter fitting from JSONL trace files
  - model/GPU metadata tracking
  - context-dependent decode cost in mixed batches
  - serialization (JSON)

================================================================================
Formulas
================================================================================

Pure prefill batch:
    T_ms = base_ms + Σ_{(S,N)} [ B·N + A·(N·S + N·(N-1)/2) ]

Pure decode batch (optimized flash-decoding kernel):
    T_ms = decode_base_ms + decode_per_token_ms · batch_size

Mixed batch (chunked prefill + decode in same forward pass):
    T_ms = base_ms
         + Σ_{(S,N)_prefill} [ B·N + A·(N·S + N·(N-1)/2) ]
         + A_decode · Σ S_d

================================================================================
Why two kernel paths for decode tokens
================================================================================

  1. Pure decode batch → flash-decoding kernel with split-KV parallelism.
     High fixed overhead (~10ms), but cost does NOT grow with context
     length because the KV dimension is parallelised across thread blocks.

  2. Mixed (chunked-prefill) batch → unified attention kernel.
     Decode tokens share the same kernel as prefill tokens. Each decode
     token at context position S_d must attend to all S_d cached KV
     entries, costing A_decode·S_d.  At small S_d this is partially
     hidden by GPU parallelism (the prefill work masks the extra memory
     reads), but at large S_d it dominates.

================================================================================
Scheduling insight — mix vs separate (Qwen2.5-7B / A100)
================================================================================

Theoretical breakeven:  S_d ≈ 17k  (A_decode·S_d = decode_batch_cost)
Empirical breakeven:    S_d ≈ 25k  (small-S_d overhead is masked by GPU)

    S_d range   | median overhead | vs pure decode (10.6ms) | verdict
    ------------|-----------------|-------------------------|--------
    0 – 5k     |  +2.2 ms        | saves  8.3 ms           | MIX
    5k – 10k   |  +3.7 ms        | saves  6.9 ms           | MIX
    10k – 17k  |  +5.4 ms        | saves  5.2 ms           | MIX
    17k – 25k  |  +9.5 ms        | saves  1.1 ms           | ~breakeven
    25k – 50k  | +17.3 ms        | costs  6.8 ms           | SEPARATE
    50k – 100k | +58.0 ms        | costs 47.4 ms           | SEPARATE
    100k+      | +78.7 ms        | costs 68.2 ms           | SEPARATE

================================================================================
4-case example: prefill(N=256) ± position shift ± decode (Qwen2.5-7B / A100)
================================================================================

    Case                              | Model  | Actual(med)
    ----------------------------------|--------|------------
    1. pf(S=0, N=256)                 | 28.1ms |  ~23.5ms
    2. pf(S=0, N=256) + dec(ctx=10k)  | 34.2ms |  ~26.6ms
    3. pf(S=10k, N=256)               | 34.5ms |   28.8ms  (n=9)
    4. pf(S=10k, N=256) + dec(ctx=10k)| 40.6ms |   37.5ms  (n=7)

Component breakdown of Case 4 (model):
    base_ms (kernel overhead)       = 13.85 ms   (34%)
    B × 256 (MLP, per token)        = 14.20 ms   (35%)
    A × attn_prefill (attention)    =  6.47 ms   (16%)
    A_decode × 10000 (decode KV)    =  6.10 ms   (15%)

Two independent effects, perfectly additive:
    A. Adding decode (ctx=10k):   model +6.1ms, actual +8.7ms
       vs pure decode batch 10.6ms → mixing saves ~1.9ms at ctx=10k
    B. Shifting prefill S: 0→10k: model +6.4ms, actual ~+5.3ms
       pure attention cost: 256 tokens × 10k more KV positions

At small S_d + small N, MLP and base overhead dominate (69% of total);
at large S_d or large S, attention and decode terms dominate.

================================================================================
Cross-strategy validation (same model/GPU, different scheduling policies)
================================================================================

Fitted parameters are hardware constants — independent of scheduling strategy.
Verified on test20 benchmark (327 requests, Qwen2.5-7B / A100):

    param              | vllm_default | bidirectional_simple | diff
    -------------------|--------------|----------------------|------
    B  (MLP/token)     |    0.05549   |    0.05630           | +1.5%
    A  (attention)     |    2.50e-6   |    2.53e-6           | +1.2%
    A_decode (mixed)   |    6.10e-4   |    6.11e-4           | +0.2%
    decode_base        |    9.671     |    9.719             | +0.5%
    decode_per_tok     |    0.890     |    0.854             | -4.0%

Cross-validation accuracy (fit on A, validate on B and vice versa):

    train → validate       | RMSE   | MAPE
    -----------------------|--------|------
    vllm_default → self    | 3.00ms | 5.89%
    vllm_default → bidir   | 3.25ms | 6.27%
    bidir → self           | 3.20ms | 6.06%
    bidir → vllm_default   | 3.04ms | 5.71%

Mix-vs-separate overhead table is also consistent across both traces
(median overhead per S_d bin differs by < 3ms between strategies).

A single trace from any scheduling strategy is sufficient to calibrate the
model for a given model/GPU combination.

NOTE: Default parameters are fitted from Qwen2.5-7B on A100-80GB.
      Different model/GPU combinations require re-fitting.
"""

from __future__ import annotations

import argparse
import datetime
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Use vLLM's logger if available, otherwise fall back to standard logging
try:
    from vllm.logger import init_logger
    logger = init_logger("vllm.dsched.time_model")
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-model parameter presets (fitted from traces, A100-80GB)
# Keyed by (model_name, tp) — different TP values yield different compute
# characteristics due to tensor-parallel splitting of attention and MLP.
# ---------------------------------------------------------------------------

MODEL_PRESETS: Dict[str, Dict[int, Dict[str, float]]] = {
    "qwen2.5-7b": {
        1: {
            "base_ms": 13.29,
            "B_ms_per_token": 0.05526,
            "A_ms_per_token2": 2.55e-6,
            "A_decode_ms_per_ctx": 6.29e-4,
            "decode_base_ms": 9.98,
            "decode_per_token_ms": 0.608,
        },
    },
    "qwen3-8b": {
        1: {
            "base_ms": 16.31,
            "B_ms_per_token": 0.06153,
            "A_ms_per_token2": 3.64e-6,
            "A_decode_ms_per_ctx": 8.69e-4,
            "decode_base_ms": 10.85,
            "decode_per_token_ms": 1.289,
        },
    },
    "qwen3-14b": {
        1: {
            "base_ms": 25.37,
            "B_ms_per_token": 0.11103,
            "A_ms_per_token2": 5.05e-6,
            "A_decode_ms_per_ctx": 0.0,
            "decode_base_ms": 5.0,
            "decode_per_token_ms": 0.5,
        },
        2: {
            "base_ms": 22.10,
            "B_ms_per_token": 0.06168,
            "A_ms_per_token2": 2.64e-6,
            "A_decode_ms_per_ctx": 0.0,
            "decode_base_ms": 5.0,
            "decode_per_token_ms": 0.5,
        },
    },
    "qwen3-32b": {
        2: {
            "base_ms": 45.83,
            "B_ms_per_token": 0.13726,
            "A_ms_per_token2": 6.83e-6,
            "A_decode_ms_per_ctx": 0.0,
            "decode_base_ms": 5.0,
            "decode_per_token_ms": 0.5,
        },
    },
    "qwen3-coder-30b-moe": {
        1: {
            "base_ms": 42.83,
            "B_ms_per_token": 0.03963,
            "A_ms_per_token2": 4.66e-6,
            "A_decode_ms_per_ctx": 0.0,
            "decode_base_ms": 5.0,
            "decode_per_token_ms": 0.5,
        },
        2: {
            "base_ms": 55.71,
            "B_ms_per_token": 0.02435,
            "A_ms_per_token2": 1.81e-6,
            "A_decode_ms_per_ctx": 0.0,
            "decode_base_ms": 5.0,
            "decode_per_token_ms": 0.5,
        },
    },
}


def _normalize_model_name(model_path: str) -> Optional[str]:
    """Extract short model name from path or HF ID and match to a preset.

    Tries progressively shorter prefixes of the basename (lowercased) to find
    a matching key in MODEL_PRESETS.

    Examples::

        /path/to/models/Qwen3-8B           -> "qwen3-8b"
        /path/to/models/qwen2.5-7b         -> "qwen2.5-7b"
        Qwen/Qwen2.5-7B-Instruct          -> "qwen2.5-7b"  (prefix match)
        /some/path/Llama-3-70B             -> None           (no preset)
    """
    basename = Path(model_path).name.lower()
    # Exact match first
    if basename in MODEL_PRESETS:
        return basename
    # Try prefix match: "qwen2.5-7b-instruct" should match "qwen2.5-7b"
    for key in sorted(MODEL_PRESETS.keys(), key=len, reverse=True):
        if basename.startswith(key):
            return key
    return None


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

@dataclass
class ModelMetadata:
    """Provenance of fitted parameters — different model/GPU/TP = different params."""

    model_name: str = "unknown"
    gpu_type: str = "unknown"
    tp: int = 1
    fitted_date: str = ""
    trace_file: str = ""
    num_events_used: int = 0
    fit_rmse_ms: float = 0.0
    fit_mape_pct: float = 0.0
    notes: str = ""


# ---------------------------------------------------------------------------
# ComputeTimeModel
# ---------------------------------------------------------------------------

class ComputeTimeModel:
    """
    GPU compute time model.

    Parameters
    ----------
    base_ms : float
        Fixed per-batch overhead (kernel launch, memory traffic).
    B_ms_per_token : float
        Linear per-token cost (MLP / projection layers).
    A_ms_per_token2 : float
        Quadratic attention cost (attention interaction).
    decode_base_ms : float
        Fixed overhead for a pure-decode batch (flash-decoding kernel).
    decode_per_token_ms : float
        Per-request cost in pure-decode mode (flash-decoding kernel).
    A_decode_ms_per_ctx : float
        Per-KV-position cost for decode tokens in a mixed batch.
        In mixed batches, decode tokens use the same unified attention
        kernel as prefill, so their cost is proportional to context
        length S_d rather than being a fixed per-token amount.
    metadata : ModelMetadata, optional
        Provenance information.
    """

    def __init__(
        self,
        *,
        base_ms: float = 11.0,
        B_ms_per_token: float = 0.0595,
        A_ms_per_token2: float = 2.47e-6,
        decode_base_ms: float = 5.0,
        decode_per_token_ms: float = 0.5,
        A_decode_ms_per_ctx: float = 7.2e-4,
        metadata: Optional[ModelMetadata] = None,
    ):
        self.base_ms = float(base_ms)
        self.B = float(B_ms_per_token)
        self.A = float(A_ms_per_token2)
        self.decode_base_ms = float(decode_base_ms)
        self.decode_per_token_ms = float(decode_per_token_ms)
        self.A_decode = float(A_decode_ms_per_ctx)
        self.metadata = metadata or ModelMetadata()

    # ------------------------------------------------------------------
    # Preset-based construction
    # ------------------------------------------------------------------

    @classmethod
    def from_model_name(cls, model_name: str, tp: int = 1) -> "ComputeTimeModel":
        """Create a ComputeTimeModel with preset parameters for a known model.

        Normalizes *model_name* (which may be a full filesystem path or
        HuggingFace model ID) and looks up matching parameters in
        ``MODEL_PRESETS``.  Falls back to defaults if no preset is found.

        Parameters
        ----------
        model_name : str
            Model path or HuggingFace model ID.
        tp : int
            Tensor parallelism degree (default 1). Different TP values
            produce different compute characteristics.
        """
        normalized = _normalize_model_name(model_name)
        if normalized is not None and normalized in MODEL_PRESETS:
            tp_presets = MODEL_PRESETS[normalized]
            if tp in tp_presets:
                params = tp_presets[tp]
                meta = ModelMetadata(
                    model_name=normalized, tp=tp,
                    notes=f"built-in preset (tp={tp})",
                )
                instance = cls(**params, metadata=meta)
                logger.info(
                    "ComputeTimeModel: matched '%s' -> preset '%s' tp=%d | %s",
                    model_name, normalized, tp, instance,
                )
                return instance
            # TP not found — try fallback to any available TP
            available_tps = sorted(tp_presets.keys())
            fallback_tp = available_tps[0]
            params = tp_presets[fallback_tp]
            meta = ModelMetadata(
                model_name=normalized, tp=tp,
                notes=f"built-in preset (tp={fallback_tp}, requested tp={tp})",
            )
            instance = cls(**params, metadata=meta)
            logger.warning(
                "ComputeTimeModel: no preset for '%s' tp=%d, "
                "falling back to tp=%d. Available TPs: %s",
                normalized, tp, fallback_tp, available_tps,
            )
            return instance
        logger.warning(
            "ComputeTimeModel: no preset found for model '%s' (tp=%d), "
            "using defaults (fitted for qwen2.5-7b). "
            "Available presets: %s",
            model_name, tp, list(MODEL_PRESETS.keys()),
        )
        return cls()

    # ------------------------------------------------------------------
    # token_ranges parsing
    # ------------------------------------------------------------------

    @staticmethod
    def parse_token_ranges(
        token_ranges: str,
    ) -> List[Tuple[str, int, int]]:
        """Parse a vllm trace ``token_ranges`` string.

        Format: ``req_id:start-end[;req_id:start-end]*``

        Returns list of ``(req_id, start, end)`` tuples.
        """
        if not token_ranges:
            return []
        result: List[Tuple[str, int, int]] = []
        for segment in token_ranges.split(";"):
            # rsplit in case req_id ever contains ':'
            req_id, range_part = segment.rsplit(":", 1)
            start_s, end_s = range_part.split("-")
            result.append((req_id, int(start_s), int(end_s)))
        return result

    @staticmethod
    def classify_segments(
        token_ranges: str,
    ) -> Tuple[List[Tuple[int, int]], List[int]]:
        """Classify token_ranges into prefill segments and decode offsets.

        A segment with N == 1 is classified as **decode**; N > 1 as **prefill**.

        Returns
        -------
        prefill_segments : list of (start_offset, num_tokens)
        decode_offsets : list of context positions (S_d) for each decode token
        """
        parsed = ComputeTimeModel.parse_token_ranges(token_ranges)
        prefill_segments: List[Tuple[int, int]] = []
        decode_offsets: List[int] = []
        for _req_id, start, end in parsed:
            n = end - start
            if n <= 0:
                continue
            if n == 1:
                decode_offsets.append(start)
            else:
                prefill_segments.append((start, n))
        return prefill_segments, decode_offsets

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, token_ranges: str) -> float:
        """Predict GPU compute duration (ms) for a batch given its token_ranges."""
        prefill_segs, decode_offsets = self.classify_segments(token_ranges)
        return self.predict_from_segments(prefill_segs, decode_offsets)

    def predict_from_segments(
        self,
        prefill_segments: List[Tuple[int, int]],
        decode_offsets: List[int],
    ) -> float:
        """Predict duration from already-parsed segments.

        Parameters
        ----------
        prefill_segments : list of (start_offset, num_tokens)
        decode_offsets : list of context positions S_d for each decode token
        """
        # Pure decode batch — uses separate flash-decoding kernel
        if not prefill_segments and decode_offsets:
            return self.decode_base_ms + self.decode_per_token_ms * len(decode_offsets)

        # Prefill (possibly mixed with decode)
        total = self.base_ms
        for s, n in prefill_segments:
            attn_tokens = n * s + n * (n - 1) / 2.0
            total += self.B * n + self.A * attn_tokens
        # Mixed batch: decode tokens use unified attention kernel,
        # cost proportional to each token's context length S_d
        if decode_offsets:
            total += self.A_decode * sum(decode_offsets)
        return total

    # ------------------------------------------------------------------
    # dsched-compatible API
    # ------------------------------------------------------------------

    def segment_time(
        self, kind: str, n_tokens: int, start_offset: int = 0
    ) -> float:
        """Estimate time for a single segment (dsched API)."""
        n = int(n_tokens)
        s = int(start_offset)
        if kind == "DECODE":
            return self.decode_base_ms + self.decode_per_token_ms * n
        attn_tokens = n * s + (n * (n - 1)) / 2.0
        return self.B * n + self.A * attn_tokens

    def batch_time(self, token_tasks: List[dict]) -> float:
        """Estimate time for a GPU batch (dsched API)."""
        if not token_tasks:
            return self.base_ms

        decode_offsets: List[int] = []
        has_prefill = False

        total = self.base_ms
        for t in token_tasks:
            kind = t.get("kind", "PREFILL")
            n_tokens = int(t.get("num_of_tokens", 0))
            start_offset = int(t.get("start_token_offset", 0))
            if kind == "DECODE":
                decode_offsets.append(start_offset)
            else:
                has_prefill = True
                attn = n_tokens * start_offset + n_tokens * (n_tokens - 1) / 2.0
                total += self.B * n_tokens + self.A * attn

        if decode_offsets:
            if has_prefill:
                # Mixed batch: unified attention kernel, cost ∝ S_d
                total += self.A_decode * sum(decode_offsets)
            else:
                # Pure decode: flash-decoding kernel, fixed per-token cost
                total = self.decode_base_ms + self.decode_per_token_ms * len(decode_offsets)
        return total

    # ------------------------------------------------------------------
    # Trace loading helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_trace_events(trace_path: str) -> List[dict]:
        """Load & pair GPU compute begin/end events from a JSONL trace."""
        raw: List[dict] = []
        with open(trace_path) as f:
            for line in f:
                e = json.loads(line)
                if e.get("name") == "compute":
                    raw.append(e)

        begins: Dict[int, dict] = {}
        paired: List[dict] = []
        for e in raw:
            eid = e["debug_annotations"]["id"]
            if e["event_type"] == "begin":
                begins[eid] = e
            elif e["event_type"] == "end" and eid in begins:
                b = begins.pop(eid)
                dur_ms = (e["ts_us"] - b["ts_us"]) / 1000.0
                ann = b["debug_annotations"]
                paired.append(
                    {
                        "id": eid,
                        "dur_ms": dur_ms,
                        "num_tokens": ann["num_tokens"],
                        "num_reqs": ann["num_reqs"],
                        "token_ranges": ann["token_ranges"],
                    }
                )
        return paired

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    @classmethod
    def fit_from_trace(
        cls,
        trace_path: str,
        model_name: str = "unknown",
        gpu_type: str = "unknown",
        min_events: int = 10,
    ) -> "ComputeTimeModel":
        """Fit model parameters from a JSONL trace file.

        Two-stage least-squares:
          1. Fit pure-decode params from decode-only events
             (flash-decoding kernel path).
          2. Fit [base, B, A, A_decode] jointly from all prefill-containing
             events (pure prefill + mixed batches) using 4-feature regression.
             Mixed-batch decode overhead is modelled as A_decode·Σ(S_d).
        """
        events = cls._load_trace_events(trace_path)
        if len(events) < min_events:
            raise ValueError(
                f"Only {len(events)} events found (need >= {min_events})"
            )

        # Classify each event
        decode_only_X: List[List[float]] = []
        decode_only_y: List[float] = []
        prefill_X: List[List[float]] = []
        prefill_y: List[float] = []

        for ev in events:
            prefill_segs, dec_offsets = cls.classify_segments(ev["token_ranges"])
            sum_N = sum(n for _s, n in prefill_segs)
            sum_attn = sum(n * s + n * (n - 1) / 2.0 for s, n in prefill_segs)
            sum_Sd = float(sum(dec_offsets))

            if sum_N == 0 and dec_offsets:
                # Pure decode
                decode_only_X.append([1.0, float(len(dec_offsets))])
                decode_only_y.append(ev["dur_ms"])
            elif sum_N > 0:
                # Has prefill (possibly mixed) — 4 features
                prefill_X.append([1.0, float(sum_N), sum_attn, sum_Sd])
                prefill_y.append(ev["dur_ms"])

        # --- Stage 1: fit pure-decode (flash-decoding kernel) ---
        decode_base_ms = 5.0
        decode_per_token_ms = 0.5
        if len(decode_only_X) >= 2:
            X_d = np.array(decode_only_X)
            y_d = np.array(decode_only_y)
            params_d, *_ = np.linalg.lstsq(X_d, y_d, rcond=None)
            decode_base_ms = max(0.0, params_d[0])
            decode_per_token_ms = max(0.0, params_d[1])

        # --- Stage 2: fit [base, B, A, A_decode] jointly ---
        base_ms = 11.0
        B = 0.0595
        A = 2.47e-6
        A_decode = 7.2e-4
        if len(prefill_X) >= 4:
            X_p = np.array(prefill_X)
            y_p = np.array(prefill_y)
            params_p, *_ = np.linalg.lstsq(X_p, y_p, rcond=None)
            base_ms = max(0.0, params_p[0])
            B = max(0.0, params_p[1])
            A = max(0.0, params_p[2])
            A_decode = max(0.0, params_p[3])

        model = cls(
            base_ms=base_ms,
            B_ms_per_token=B,
            A_ms_per_token2=A,
            decode_base_ms=decode_base_ms,
            decode_per_token_ms=decode_per_token_ms,
            A_decode_ms_per_ctx=A_decode,
        )

        # Compute fit statistics
        errors = []
        for ev in events:
            pred = model.predict(ev["token_ranges"])
            errors.append(pred - ev["dur_ms"])
        errors_arr = np.array(errors)
        actuals = np.array([ev["dur_ms"] for ev in events])
        rmse = float(np.sqrt(np.mean(errors_arr ** 2)))
        mape = float(np.mean(np.abs(errors_arr) / np.maximum(actuals, 1e-6)) * 100)

        model.metadata = ModelMetadata(
            model_name=model_name,
            gpu_type=gpu_type,
            fitted_date=datetime.datetime.now().isoformat(),
            trace_file=str(trace_path),
            num_events_used=len(events),
            fit_rmse_ms=round(rmse, 3),
            fit_mape_pct=round(mape, 3),
        )
        return model

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self, trace_path: str) -> dict:
        """Validate model against a trace file. Returns statistics dict."""
        events = self._load_trace_events(trace_path)

        categories: Dict[str, List[Tuple[float, float]]] = {
            "prefill_only": [],
            "decode_only": [],
            "mixed": [],
        }

        for ev in events:
            pred = self.predict(ev["token_ranges"])
            actual = ev["dur_ms"]
            prefill_segs, dec_offsets = self.classify_segments(ev["token_ranges"])
            has_prefill = len(prefill_segs) > 0

            if has_prefill and not dec_offsets:
                cat = "prefill_only"
            elif not has_prefill and dec_offsets:
                cat = "decode_only"
            else:
                cat = "mixed"
            categories[cat].append((pred, actual))

        def _stats(pairs: List[Tuple[float, float]]) -> dict:
            if not pairs:
                return {"count": 0}
            preds = np.array([p for p, _ in pairs])
            acts = np.array([a for _, a in pairs])
            errs = preds - acts
            return {
                "count": len(pairs),
                "rmse_ms": round(float(np.sqrt(np.mean(errs ** 2))), 3),
                "mae_ms": round(float(np.mean(np.abs(errs))), 3),
                "mape_pct": round(
                    float(np.mean(np.abs(errs) / np.maximum(acts, 1e-6)) * 100), 3
                ),
            }

        all_pairs = [p for pairs in categories.values() for p in pairs]

        # Top worst predictions
        worst = sorted(all_pairs, key=lambda p: abs(p[0] - p[1]), reverse=True)[:10]
        worst_list = [
            {"predicted_ms": round(p, 2), "actual_ms": round(a, 2), "error_ms": round(p - a, 2)}
            for p, a in worst
        ]

        return {
            "total_events": len(all_pairs),
            "overall": _stats(all_pairs),
            "per_category": {cat: _stats(pairs) for cat, pairs in categories.items()},
            "worst_predictions": worst_list,
        }

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "base_ms": self.base_ms,
            "B_ms_per_token": self.B,
            "A_ms_per_token2": self.A,
            "decode_base_ms": self.decode_base_ms,
            "decode_per_token_ms": self.decode_per_token_ms,
            "A_decode_ms_per_ctx": self.A_decode,
            "metadata": asdict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ComputeTimeModel":
        meta_d = d.get("metadata", {})
        meta = ModelMetadata(**meta_d)
        return cls(
            base_ms=d["base_ms"],
            B_ms_per_token=d["B_ms_per_token"],
            A_ms_per_token2=d["A_ms_per_token2"],
            decode_base_ms=d["decode_base_ms"],
            decode_per_token_ms=d["decode_per_token_ms"],
            A_decode_ms_per_ctx=d.get("A_decode_ms_per_ctx", 7.2e-4),
            metadata=meta,
        )

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ComputeTimeModel":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def __repr__(self) -> str:
        return (
            f"ComputeTimeModel(base={self.base_ms:.2f}, B={self.B:.6f}, "
            f"A={self.A:.2e}, A_decode={self.A_decode:.2e}, "
            f"decode_base={self.decode_base_ms:.2f}, "
            f"decode_per_tok={self.decode_per_token_ms:.4f}, "
            f"model={self.metadata.model_name}, tp={self.metadata.tp}, "
            f"gpu={self.metadata.gpu_type})"
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli_fit(args: argparse.Namespace) -> None:
    model = ComputeTimeModel.fit_from_trace(
        args.trace_path,
        model_name=args.model_name,
        gpu_type=args.gpu_type,
    )
    model.metadata.tp = args.tp
    print(f"Fitted: {model}")
    print(f"  RMSE : {model.metadata.fit_rmse_ms:.2f} ms")
    print(f"  MAPE : {model.metadata.fit_mape_pct:.2f} %")
    print(f"  Events: {model.metadata.num_events_used}")
    print()
    print("Parameters:")
    print(f"  base_ms            = {model.base_ms:.4f}")
    print(f"  B_ms_per_token     = {model.B:.6f}")
    print(f"  A_ms_per_token2    = {model.A:.2e}")
    print(f"  A_decode_ms_per_ctx= {model.A_decode:.2e}")
    print(f"  decode_base_ms     = {model.decode_base_ms:.4f}")
    print(f"  decode_per_token_ms= {model.decode_per_token_ms:.4f}")

    if args.output:
        model.save(args.output)
        print(f"\nSaved to {args.output}")

    if args.validate:
        print("\n--- Validation ---")
        stats = model.validate(args.trace_path)
        for cat, s in stats["per_category"].items():
            if s["count"] > 0:
                print(
                    f"  {cat:15s}: n={s['count']:5d}  "
                    f"RMSE={s['rmse_ms']:8.2f}ms  "
                    f"MAE={s['mae_ms']:8.2f}ms  "
                    f"MAPE={s['mape_pct']:6.2f}%"
                )
        ov = stats["overall"]
        print(
            f"  {'OVERALL':15s}: n={ov['count']:5d}  "
            f"RMSE={ov['rmse_ms']:8.2f}ms  "
            f"MAE={ov['mae_ms']:8.2f}ms  "
            f"MAPE={ov['mape_pct']:6.2f}%"
        )


def _cli_predict(args: argparse.Namespace) -> None:
    if args.params:
        model = ComputeTimeModel.load(args.params)
    else:
        model = ComputeTimeModel()
    pred = model.predict(args.token_ranges)
    print(f"Predicted: {pred:.2f} ms")
    prefill_segs, dec_offsets = model.classify_segments(args.token_ranges)
    print(f"  Prefill segments: {prefill_segs}")
    print(f"  Decode offsets:   {dec_offsets}  (count={len(dec_offsets)})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GPU Compute Time Model — fit, validate, predict"
    )
    sub = parser.add_subparsers(dest="command")

    # fit
    p_fit = sub.add_parser("fit", help="Fit model from trace data")
    p_fit.add_argument("trace_path", help="Path to JSONL trace file")
    p_fit.add_argument("--model-name", default="unknown")
    p_fit.add_argument("--gpu-type", default="unknown")
    p_fit.add_argument("--tp", type=int, default=1, help="Tensor parallelism degree")
    p_fit.add_argument("-o", "--output", help="Save fitted model to JSON")
    p_fit.add_argument(
        "--validate", action="store_true", help="Print validation stats"
    )

    # predict
    p_pred = sub.add_parser("predict", help="Predict duration from token_ranges")
    p_pred.add_argument("token_ranges", help="token_ranges string")
    p_pred.add_argument("--params", help="Load model params from JSON file")

    args = parser.parse_args()
    if args.command == "fit":
        _cli_fit(args)
    elif args.command == "predict":
        _cli_predict(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
