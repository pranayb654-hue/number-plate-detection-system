from __future__ import annotations

from typing import Dict, Type

from backend.detection.base import BasePlateDetector
from backend.detection.contour_detector import OpenCVContourPlateDetector
from backend.detection.yolo_detector import YOLOPlateDetector


_DETECTOR_REGISTRY: Dict[str, Type[BasePlateDetector]] = {
    YOLOPlateDetector.name: YOLOPlateDetector,
    OpenCVContourPlateDetector.name: OpenCVContourPlateDetector,
}


def register_detector(name: str, detector_cls: Type[BasePlateDetector]) -> None:
    """Register an optional additional detector backend (e.g., learned object detector)."""
    _DETECTOR_REGISTRY[name] = detector_cls


def get_detector(name: str = "yolo_plate", **kwargs) -> BasePlateDetector:
    if name not in _DETECTOR_REGISTRY:
        available = ", ".join(sorted(_DETECTOR_REGISTRY.keys()))
        raise ValueError(f"Unknown detector '{name}'. Available detectors: {available}")
    return _DETECTOR_REGISTRY[name](**kwargs)


def list_detectors() -> list[str]:
    return sorted(_DETECTOR_REGISTRY.keys())
