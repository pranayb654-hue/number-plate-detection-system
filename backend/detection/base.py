from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.preprocessing.pipeline import PreprocessedImages


@dataclass
class PlateCandidate:
    plate_id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image coordinates
    polygon: List[List[int]]         # [[x, y], ...] 4 corners in original coordinates
    confidence: float                # [0.0, 1.0] heuristic localization confidence
    aspect_ratio: float
    area_ratio: float
    edge_density: float
    character_component_count: int
    strategy: str
    perspective_corrected: bool
    cropped_bgr: np.ndarray
    original_cropped_bgr: Optional[np.ndarray] = None
    score_breakdown: Dict[str, float] = field(default_factory=dict)


@dataclass
class DetectionResult:
    detector_name: str
    candidates: List[PlateCandidate]
    annotated_bgr: np.ndarray
    preprocessed: PreprocessedImages


class BasePlateDetector(ABC):
    """Modular detector interface allowing contour-based or optional learned detectors."""

    name: str = "base"

    @abstractmethod
    def detect(
        self,
        image_bgr: np.ndarray,
        exif_transposed: bool = False,
        max_plates: int = 5,
    ) -> DetectionResult:
        """Detect license plate candidates and return cropped ROIs + annotated image."""
        raise NotImplementedError
