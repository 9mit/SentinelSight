"""Rules engine for intrusion and loitering detection."""

import logging
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from collections import defaultdict

from backend.config import LOITERING_TIME_THRESHOLD, SNAPSHOTS_DIR
from backend.ai_inference import Detection
from backend.models import utcnow

logger = logging.getLogger(__name__)


class Zone:
    """Represents a detection zone (polygon or rectangle)."""
    
    def __init__(self, zone_id: str, zone_type: str, coordinates: List[Tuple[int, int]], name: str = ""):
        """
        Initialize a detection zone.
        
        Args:
            zone_id: Unique identifier for the zone
            zone_type: Type of zone ('polygon' or 'rectangle')
            coordinates: List of (x, y) coordinates defining the zone
            name: Optional human-readable name
        """
        self.zone_id = zone_id
        self.zone_type = zone_type
        self.coordinates = coordinates
        self.name = name or zone_id
        
        # Create shapely polygon
        if zone_type == "rectangle" and len(coordinates) == 2:
            # Convert rectangle (top-left, bottom-right) to 4-corner polygon
            x1, y1 = coordinates[0]
            x2, y2 = coordinates[1]
            min_x, max_x = min(x1, x2), max(x1, x2)
            min_y, max_y = min(y1, y2), max(y1, y2)
            self.coordinates = [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]
            self.polygon = Polygon(self.coordinates)
        elif len(coordinates) >= 3:
            # Create polygon from coordinates
            try:
                self.polygon = Polygon(coordinates)
            except Exception:
                self.polygon = Polygon()
        else:
            self.polygon = Polygon()
    
    def contains_point(self, point: Tuple[int, int]) -> bool:
        """Check if a point is inside the zone."""
        if self.polygon.is_empty or not self.polygon.is_valid:
            return False
        pt = Point(point)
        return self.polygon.covers(pt) or self.polygon.contains(pt)
    
    def contains_detection(self, detection: Detection) -> bool:
        """Check if a detection's center is inside the zone."""
        center = detection.get_center()
        return self.contains_point(center)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Zone':
        """Create Zone from dictionary."""
        return cls(
            zone_id=data.get('id', data.get('zone_id', 'zone')),
            zone_type=data.get('type', 'polygon'),
            coordinates=[(int(x), int(y)) for x, y in data['coordinates']],
            name=data.get('name', '')
        )
    
    def to_dict(self) -> Dict:
        """Convert Zone to dictionary."""
        return {
            'id': self.zone_id,
            'type': self.zone_type,
            'coordinates': self.coordinates,
            'name': self.name
        }


class TrackedObject:
    """Represents a tracked object across frames."""
    
    def __init__(self, obj_id: int, detection: Detection):
        """Initialize tracked object."""
        self.obj_id = obj_id
        self.class_name = detection.class_name
        self.first_seen = utcnow()
        self.last_seen = utcnow()
        self.positions = [detection.get_center()]
        self.last_bbox = list(detection.bbox)
        self.last_confidence = float(detection.confidence)
        self.zones_in_time: Dict[str, datetime] = {}
    
    @property
    def in_zone_since(self) -> Optional[datetime]:
        """Backward-compatible earliest zone entry time."""
        if not self.zones_in_time:
            return None
        return min(self.zones_in_time.values())
    
    @property
    def zone_id(self) -> Optional[str]:
        """Backward-compatible active zone ID."""
        if not self.zones_in_time:
            return None
        return next(iter(self.zones_in_time))
    
    def update(self, detection: Detection):
        """Update object with new detection."""
        self.last_seen = utcnow()
        self.positions.append(detection.get_center())
        if len(self.positions) > 100:
            self.positions = self.positions[-100:]
        self.last_bbox = list(detection.bbox)
        self.last_confidence = float(detection.confidence)
        self.class_name = detection.class_name
    
    def update_zone_status(self, in_zone: bool, zone_id: Optional[str] = None):
        """Update object zone status per zone."""
        if not zone_id:
            return
        if in_zone:
            if zone_id not in self.zones_in_time:
                self.zones_in_time[zone_id] = utcnow()
        else:
            self.zones_in_time.pop(zone_id, None)
    
    def time_in_zone(self, zone_id: Optional[str] = None) -> float:
        """Get time spent in specified zone (or any zone) in seconds."""
        if zone_id is not None:
            if zone_id not in self.zones_in_time:
                return 0.0
            return (utcnow() - self.zones_in_time[zone_id]).total_seconds()
        if not self.zones_in_time:
            return 0.0
        return max((utcnow() - t).total_seconds() for t in self.zones_in_time.values())
    
    def is_stale(self, max_age_seconds: float = 5.0) -> bool:
        """Check if object hasn't been seen recently."""
        age = (utcnow() - self.last_seen).total_seconds()
        return age > max_age_seconds


class SimpleTracker:
    """Simple centroid-based object tracker."""
    
    def __init__(self, max_distance: int = 50):
        """
        Initialize tracker.
        
        Args:
            max_distance: Maximum distance to consider same object
        """
        self.max_distance = max_distance
        self.next_id = 0
        self.tracked_objects: Dict[int, TrackedObject] = {}
    
    def update(self, detections: List[Detection]) -> Dict[int, TrackedObject]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of current frame detections
        
        Returns:
            Dictionary of tracked objects {obj_id: TrackedObject}
        """
        # Remove stale objects
        stale_ids = [obj_id for obj_id, obj in self.tracked_objects.items() if obj.is_stale()]
        for obj_id in stale_ids:
            del self.tracked_objects[obj_id]
        
        if not detections:
            return self.tracked_objects
        
        detection_centers = [det.get_center() for det in detections]
        
        # Match detections to existing tracked objects
        if self.tracked_objects:
            object_ids = list(self.tracked_objects.keys())
            object_centers = [self.tracked_objects[obj_id].positions[-1] for obj_id in object_ids]
            
            # Compute distance matrix
            matched_objects = set()
            matched_detections = set()
            
            for det_idx, det_center in enumerate(detection_centers):
                min_dist = float('inf')
                min_obj_id = None
                
                for obj_idx, obj_id in enumerate(object_ids):
                    if obj_id in matched_objects:
                        continue
                    
                    # Ensure matching only the same object class
                    if self.tracked_objects[obj_id].class_name != detections[det_idx].class_name:
                        continue
                    
                    obj_center = object_centers[obj_idx]
                    dist = np.sqrt((det_center[0] - obj_center[0])**2 + (det_center[1] - obj_center[1])**2)
                    
                    if dist < min_dist and dist < self.max_distance:
                        min_dist = dist
                        min_obj_id = obj_id
                
                if min_obj_id is not None:
                    # Update existing object
                    self.tracked_objects[min_obj_id].update(detections[det_idx])
                    matched_objects.add(min_obj_id)
                    matched_detections.add(det_idx)
        else:
            matched_detections = set()
        
        # Create new tracked objects for unmatched detections
        for det_idx, detection in enumerate(detections):
            if det_idx not in matched_detections:
                obj_id = self.next_id
                self.next_id += 1
                self.tracked_objects[obj_id] = TrackedObject(obj_id, detection)
        
        return self.tracked_objects


class IntrusionDetector:
    """Detects when objects enter restricted zones."""
    
    def __init__(self, zones: List[Zone]):
        """Initialize intrusion detector with zones."""
        self.zones = zones
        self.previous_states: Dict[int, Dict[str, bool]] = defaultdict(dict)  # {obj_id: {zone_id: was_in_zone}}
    
    def check(self, tracked_objects: Dict[int, TrackedObject]) -> List[Dict]:
        """
        Check for intrusions.
        
        Args:
            tracked_objects: Dictionary of tracked objects
        
        Returns:
            List of intrusion events
        """
        intrusions = []
        
        for obj_id, obj in tracked_objects.items():
            for zone in self.zones:
                # Get current position
                current_pos = obj.positions[-1]
                in_zone = zone.contains_point(current_pos)
                
                # Check if this is a new intrusion
                was_in_zone = self.previous_states[obj_id].get(zone.zone_id, False)
                
                if in_zone and not was_in_zone:
                    # New intrusion detected!
                    intrusions.append({
                        'obj_id': obj_id,
                        'zone_id': zone.zone_id,
                        'zone_name': zone.name,
                        'object_type': obj.class_name,
                        'position': current_pos,
                        'bbox': list(getattr(obj, 'last_bbox', [0, 0, 0, 0])),
                        'confidence': float(getattr(obj, 'last_confidence', 0.9)),
                        'timestamp': utcnow()
                    })
                    logger.info(f"Intrusion detected: {obj.class_name} entered {zone.name}")
                
                # Update state
                self.previous_states[obj_id][zone.zone_id] = in_zone
        
        # Clean up stale objects
        current_obj_ids = set(tracked_objects.keys())
        stale_obj_ids = set(self.previous_states.keys()) - current_obj_ids
        for obj_id in stale_obj_ids:
            del self.previous_states[obj_id]
        
        return intrusions


class LoiteringDetector:
    """Detects when objects loiter in zones for too long."""
    
    def __init__(self, zones: List[Zone], threshold_seconds: int = LOITERING_TIME_THRESHOLD):
        """
        Initialize loitering detector.
        
        Args:
            zones: List of zones to monitor
            threshold_seconds: Time threshold for loitering detection
        """
        self.zones = zones
        self.threshold_seconds = threshold_seconds
        self.alerted_objects: Dict[int, Dict[str, bool]] = defaultdict(dict)  # {obj_id: {zone_id: alerted}}
    
    def check(self, tracked_objects: Dict[int, TrackedObject]) -> List[Dict]:
        """
        Check for loitering.
        
        Args:
            tracked_objects: Dictionary of tracked objects
        
        Returns:
            List of loitering events
        """
        loiterings = []
        
        for obj_id, obj in tracked_objects.items():
            for zone in self.zones:
                current_pos = obj.positions[-1]
                in_zone = zone.contains_point(current_pos)
                
                if in_zone:
                    # Update object's zone tracking
                    obj.update_zone_status(in_zone=True, zone_id=zone.zone_id)
                    
                    # Check if loitering threshold exceeded
                    time_in_zone = obj.time_in_zone(zone.zone_id)
                    already_alerted = self.alerted_objects[obj_id].get(zone.zone_id, False)
                    
                    if time_in_zone >= self.threshold_seconds and not already_alerted:
                        # Loitering detected!
                        loiterings.append({
                            'obj_id': obj_id,
                            'zone_id': zone.zone_id,
                            'zone_name': zone.name,
                            'object_type': obj.class_name,
                            'position': current_pos,
                            'bbox': list(getattr(obj, 'last_bbox', [0, 0, 0, 0])),
                            'confidence': float(getattr(obj, 'last_confidence', 0.9)),
                            'duration': time_in_zone,
                            'timestamp': utcnow()
                        })
                        logger.info(f"Loitering detected: {obj.class_name} in {zone.name} for {time_in_zone:.1f}s")
                        
                        # Mark as alerted
                        self.alerted_objects[obj_id][zone.zone_id] = True
                else:
                    # Object left zone, update tracking and reset alert
                    obj.update_zone_status(in_zone=False, zone_id=zone.zone_id)
                    if obj_id in self.alerted_objects and zone.zone_id in self.alerted_objects[obj_id]:
                        del self.alerted_objects[obj_id][zone.zone_id]
        
        # Clean up stale objects
        current_obj_ids = set(tracked_objects.keys())
        stale_obj_ids = set(self.alerted_objects.keys()) - current_obj_ids
        for obj_id in stale_obj_ids:
            del self.alerted_objects[obj_id]
        
        return loiterings


def save_snapshot(frame: np.ndarray, camera_id: int, event_type: str, timestamp: datetime) -> str:
    """
    Save event snapshot to disk.
    
    Args:
        frame: Frame to save
        camera_id: Camera ID
        event_type: Type of event
        timestamp: Event timestamp
    
    Returns:
        Path to saved snapshot
    """
    if frame is None or frame.size == 0:
        return ""

    # Create camera-specific directory
    camera_dir = SNAPSHOTS_DIR / f"camera_{camera_id}"
    camera_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate filename
    filename = f"{event_type}_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    filepath = camera_dir / filename
    
    # Save image
    success = cv2.imwrite(str(filepath), frame)
    if not success:
        logger.warning(f"Failed to save snapshot: {filepath}")
    
    # Return relative POSIX path (forward slashes)
    try:
        return filepath.relative_to(SNAPSHOTS_DIR.parent).as_posix()
    except Exception:
        return f"snapshots/camera_{camera_id}/{filename}"


def draw_zones_on_frame(frame: np.ndarray, zones: List[Zone]) -> np.ndarray:
    """
    Draw zones on frame for visualization.
    
    Args:
        frame: Input frame
        zones: List of zones to draw
    
    Returns:
        Frame with zones drawn
    """
    annotated = frame.copy()
    
    for zone in zones:
        coords = zone.coordinates
        if len(coords) < 3:
            continue

        # Draw polygon
        pts = np.array(coords, np.int32)
        pts = pts.reshape((-1, 1, 2))
        
        # Draw filled polygon with transparency
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [pts], (0, 0, 255))
        cv2.addWeighted(overlay, 0.3, annotated, 0.7, 0, annotated)
        
        # Draw outline
        cv2.polylines(annotated, [pts], True, (0, 0, 255), 2)
        
        # Draw label
        centroid = np.mean(coords, axis=0).astype(int)
        cv2.putText(
            annotated,
            zone.name,
            tuple(centroid),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )
    
    return annotated
