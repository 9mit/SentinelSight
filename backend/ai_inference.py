"""AI inference engine using YOLOv8 for object detection."""

import logging
from typing import List, Dict, Optional, Tuple
import numpy as np

try:
    from ultralytics import YOLO
    import torch
    HAS_YOLO = True
except ImportError:
    YOLO = None
    torch = None
    HAS_YOLO = False

from backend.config import YOLO_MODEL_PATH, CONFIDENCE_THRESHOLD, DETECT_CLASSES, DEVICE

logger = logging.getLogger(__name__)


class Detection:
    """Represents a single object detection."""
    
    def __init__(
        self,
        class_id: int,
        class_name: str,
        confidence: float,
        bbox: Tuple[int, int, int, int],  # x, y, w, h
        bbox_xyxy: Tuple[int, int, int, int]  # x1, y1, x2, y2
    ):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox  # x, y, width, height
        self.bbox_xyxy = bbox_xyxy  # x1, y1, x2, y2
        
    def get_center(self) -> Tuple[int, int]:
        """Get the center point of the bounding box."""
        x, y, w, h = self.bbox
        return (x + w // 2, y + h // 2)
    
    def __repr__(self):
        return f"Detection({self.class_name}, conf={self.confidence:.2f}, bbox={self.bbox})"


class AIInferenceEngine:
    """YOLOv8-based object detection engine."""
    
    def __init__(
        self,
        model_path: str = YOLO_MODEL_PATH,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        device: Optional[str] = None
    ):
        """
        Initialize the AI inference engine.
        
        Args:
            model_path: Path to YOLOv8 model file
            confidence_threshold: Minimum confidence for detections
            device: Device to run inference on ('cpu', 'cuda', or None for config/auto)
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        
        # Determine device: explicit arg > config > auto-detect
        if device is None:
            if DEVICE and DEVICE != 'auto':
                self.device = DEVICE
            else:
                self.device = 'cuda' if (torch and torch.cuda.is_available()) else 'cpu'
        else:
            self.device = device
        
        logger.info(f"Initializing YOLOv8 model: {model_path}")
        logger.info(f"Using device: {self.device}")
        
        if not HAS_YOLO:
            import os
            if os.getenv("MOCK_INFERENCE", "0").lower() in ("1", "true", "yes"):
                logger.info("Initializing AIInferenceEngine in MOCK mode for testing")
                self.model = None
                return
            logger.warning(
                "YOLO and PyTorch are not installed. AI inference will be disabled. "
                "Install with: pip install ultralytics torch"
            )
            self.model = None
            return
        
        try:
            # Load YOLOv8 model
            self.model = YOLO(model_path)
            
            # Move model to device
            if self.device != 'cpu':
                self.model.to(self.device)
            
            logger.info("YOLOv8 model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load YOLOv8 model: {e}")
            raise
    
    def detect(self, frame: np.ndarray, classes_filter: Optional[List[int]] = None) -> List[Detection]:
        """
        Run object detection on a frame.
        
        Args:
            frame: Input frame as numpy array (BGR format)
            classes_filter: List of class IDs to filter (None = use DETECT_CLASSES from config)
        
        Returns:
            List of Detection objects
        """
        if frame is None or frame.size == 0:
            return []
        
        # Use configured classes if no filter provided
        if classes_filter is None:
            classes_filter = list(DETECT_CLASSES.keys())
        
        if not HAS_YOLO or self.model is None:
            import os
            if os.getenv("MOCK_INFERENCE", "0").lower() in ("1", "true", "yes"):
                return self._mock_detect(frame, classes_filter)
            return []

        try:
            # Run inference
            results = self.model.predict(
                frame,
                conf=self.confidence_threshold,
                classes=classes_filter,
                verbose=False,
                device=self.device
            )
            
            detections = []
            
            # Process results
            if results and len(results) > 0:
                result = results[0]
                
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes
                    xyxy_arr = boxes.xyxy.cpu().numpy().astype(int)
                    cls_arr = boxes.cls.cpu().numpy().astype(int)
                    conf_arr = boxes.conf.cpu().numpy().astype(float)
                    
                    for i in range(len(boxes)):
                        x1, y1, x2, y2 = xyxy_arr[i]
                        x, y, w, h = int(x1), int(y1), int(x2 - x1), int(y2 - y1)
                        class_id = int(cls_arr[i])
                        confidence = float(conf_arr[i])
                        class_name = DETECT_CLASSES.get(class_id, f"class_{class_id}")
                        
                        detection = Detection(
                            class_id=class_id,
                            class_name=class_name,
                            confidence=confidence,
                            bbox=(x, y, w, h),
                            bbox_xyxy=(int(x1), int(y1), int(x2), int(y2))
                        )
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            logger.error(f"Detection error: {e}")
            return []
    
    def detect_persons(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect only persons in a frame.
        
        Args:
            frame: Input frame as numpy array
        
        Returns:
            List of Detection objects for persons
        """
        return self.detect(frame, classes_filter=[0])  # 0 = person in COCO
    
    def detect_vehicles(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect vehicles in a frame.
        
        Args:
            frame: Input frame as numpy array
        
        Returns:
            List of Detection objects for vehicles
        """
        # Vehicle classes: bicycle, car, motorcycle, bus, truck
        vehicle_classes = [1, 2, 3, 5, 7]
        return self.detect(frame, classes_filter=vehicle_classes)

    def _mock_detect(self, frame: np.ndarray, classes_filter: Optional[List[int]] = None) -> List[Detection]:
        """Generate mock detections for automated testing without YOLO weights."""
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        bw, bh = min(100, max(20, w // 4)), min(150, max(30, h // 3))
        x1, y1 = max(0, cx - bw // 2), max(0, cy - bh // 2)
        x2, y2 = min(w, x1 + bw), min(h, y1 + bh)
        return [
            Detection(
                class_id=0,
                class_name="person",
                confidence=0.92,
                bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                bbox_xyxy=(int(x1), int(y1), int(x2), int(y2))
            )
        ]
    
    def annotate_frame(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame.
        
        Args:
            frame: Input frame as numpy array
            detections: List of detections to draw
        
        Returns:
            Annotated frame
        """
        import cv2
        
        annotated = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            
            # Choose color based on class
            if det.class_name == "person":
                color = (0, 255, 0)  # Green
            elif det.class_name in ["car", "truck", "bus", "motorcycle", "bicycle"]:
                color = (0, 165, 255)  # Orange
            else:
                color = (255, 0, 0)  # Blue
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{det.class_name} {det.confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_y = max(y1, label_size[1] + 10)
            
            cv2.rectangle(
                annotated,
                (x1, label_y - label_size[1] - 5),
                (x1 + label_size[0], label_y + 5),
                color,
                -1
            )
            cv2.putText(
                annotated,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
        
        return annotated


import threading

# Global inference engine instance (singleton pattern with thread safety)
_inference_engine: Optional[AIInferenceEngine] = None
_engine_lock = threading.Lock()


def get_inference_engine() -> AIInferenceEngine:
    """Get the global inference engine instance (singleton)."""
    global _inference_engine
    if _inference_engine is None:
        with _engine_lock:
            if _inference_engine is None:
                _inference_engine = AIInferenceEngine()
    return _inference_engine
