"""
inference_config.py

Central toggles for inference-time strategies (Phase 2 candidates).
Phase 1 safety features (Flask validation, tiny-box filter, EigenCAM try/except)
are always enabled in pipeline.py.

Defaults are set from benchmark_inference.py results and codebase evidence.
Override at runtime via environment variables (see from_env()).
"""

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class InferenceConfig:
    """Inference strategy flags (no model retraining)."""

    use_clahe: bool = False
    use_temporal_smoothing: bool = True
    use_sliding_windows: bool = True
    track_selection: str = "quality"  # "quality" | "longest"
    multi_track_aggregation: bool = False
    filter_tiny_boxes: bool = True  # Phase 1 — always on in production

    def __post_init__(self):
        if self.track_selection not in ("quality", "longest"):
            raise ValueError(f"track_selection must be 'quality' or 'longest', got {self.track_selection!r}")

    @classmethod
    def baseline_main(cls) -> "InferenceConfig":
        """Matches main-branch inference behavior (pre demo-improvements)."""
        return cls(
            use_clahe=True,
            use_temporal_smoothing=False,
            use_sliding_windows=False,
            track_selection="longest",
            multi_track_aggregation=False,
            filter_tiny_boxes=False,
        )

    @classmethod
    def production_defaults(cls) -> "InferenceConfig":
        """
        Demo defaults after benchmark + codebase evidence (see benchmark_inference.py).
        """
        return cls(
            use_clahe=False,
            use_temporal_smoothing=True,
            use_sliding_windows=True,
            track_selection="quality",
            multi_track_aggregation=False,
            filter_tiny_boxes=True,
        )

    @classmethod
    def from_env(cls) -> "InferenceConfig":
        defaults = cls.production_defaults()
        track = os.environ.get("CORAL_TRACK_SELECT", defaults.track_selection).strip().lower()
        return cls(
            use_clahe=_env_bool("CORAL_CLAHE", defaults.use_clahe),
            use_temporal_smoothing=_env_bool("CORAL_SMOOTHING", defaults.use_temporal_smoothing),
            use_sliding_windows=_env_bool("CORAL_SLIDING_WINDOWS", defaults.use_sliding_windows),
            track_selection=track if track in ("quality", "longest") else defaults.track_selection,
            multi_track_aggregation=_env_bool("CORAL_MULTI_TRACK", defaults.multi_track_aggregation),
            filter_tiny_boxes=True,
        )

    def label(self) -> str:
        parts = [
            f"clahe={'on' if self.use_clahe else 'off'}",
            f"smooth={'on' if self.use_temporal_smoothing else 'off'}",
            f"slide={'on' if self.use_sliding_windows else 'off'}",
            f"track={self.track_selection}",
            f"multi={'on' if self.multi_track_aggregation else 'off'}",
            f"tiny_filter={'on' if self.filter_tiny_boxes else 'off'}",
        ]
        return "|".join(parts)
