"""Taiwan 0-60 Min Rainfall Nowcasting Benchmark Suite.

Provides standardized, model-agnostic, strictly causal evaluation metrics,
anti-leakage diagnostics, and Apple-Weather-style visualization tools for
0-60 minute rainfall nowcasting models in Taiwan.
"""

from benchmark.accum_1h import (
    evaluate_1h_accum,
    evaluate_apple_1m_aux,
    evaluate_heavy_rain_alerts,
)
from benchmark.causality_audit import audit_full_island_submission, audit_1min_submission
from benchmark.curve_iou import (
    evaluate_curve_iou_batch,
    rate_to_visual_h,
    single_window_curve_iou,
)
from benchmark.ux60 import evaluate_ux60

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "rate_to_visual_h",
    "single_window_curve_iou",
    "evaluate_curve_iou_batch",
    "evaluate_ux60",
    "evaluate_1h_accum",
    "evaluate_heavy_rain_alerts",
    "evaluate_apple_1m_aux",
    "audit_full_island_submission",
    "audit_1min_submission",
]
