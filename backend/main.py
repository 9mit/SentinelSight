"""Main application orchestrator for SentinelSight backend."""

import logging
import sys
import threading
import time
from datetime import datetime
from typing import Dict
import json
import cv2
import uvicorn

from backend.database import init_db, get_db
from backend.models import Camera, Event, utcnow
from backend.video_ingestion import VideoIngestionManager
from backend.ai_inference import get_inference_engine
from backend.rules_engine import (
    Zone, SimpleTracker, IntrusionDetector, LoiteringDetector,
    save_snapshot
)
from backend.config import API_HOST, API_PORT, LOG_LEVEL

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('sentinelsight.log')
    ]
)

logger = logging.getLogger(__name__)


class SentinelSightCore:
    """Core processing engine that coordinates video ingestion, AI inference, and rules."""
    
    def __init__(self):
        """Initialize the core engine."""
        self.video_manager = VideoIngestionManager()
        self.inference_engine = get_inference_engine()
        
        # Per-camera trackers and detectors
        self.trackers: Dict[int, SimpleTracker] = {}
        self.intrusion_detectors: Dict[int, IntrusionDetector] = {}
        self.loitering_detectors: Dict[int, LoiteringDetector] = {}
        self._last_status_update: Dict[int, float] = {}
        
        self.is_running = False
        self.processing_thread = None
        
        logger.info("SentinelSight core engine initialized")
    
    def start(self):
        """Start the core processing engine."""
        if self.is_running:
            logger.warning("Core engine is already running")
            return
        
        self.is_running = True
        
        # Load cameras from database
        self._load_cameras()
        
        # Start processing thread
        self.processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self.processing_thread.start()
        
        logger.info("Core engine started")
    
    def stop(self):
        """Stop the core processing engine."""
        self.is_running = False
        
        if self.processing_thread:
            self.processing_thread.join(timeout=10.0)
        
        # Stop all video streams
        self.video_manager.stop_all()
        
        logger.info("Core engine stopped")
    
    def _load_cameras(self):
        """Load cameras from database and start video ingestion."""
        with get_db() as db:
            cameras = db.query(Camera).all()
            
            logger.info(f"Loading {len(cameras)} cameras from database")
            
            for camera in cameras:
                try:
                    # Parse zones
                    zones = []
                    if camera.zones:
                        try:
                            zones_data = json.loads(camera.zones)
                            zones = [Zone.from_dict(z) for z in zones_data]
                        except Exception as e:
                            logger.error(f"Camera {camera.id}: Failed to parse zones: {e}")
                    
                    # Initialize tracker and detectors
                    self.trackers[camera.id] = SimpleTracker()
                    self.intrusion_detectors[camera.id] = IntrusionDetector(zones)
                    self.loitering_detectors[camera.id] = LoiteringDetector(zones)
                    
                    # Start video ingestion
                    self.video_manager.add_camera(camera.id, camera.rtsp_url)
                    
                    logger.info(f"Loaded camera: {camera.name} (ID: {camera.id})")
                    
                except Exception as e:
                    logger.error(f"Failed to load camera {camera.id}: {e}")
    
    def add_camera(self, camera_id: int, rtsp_url: str, zones: list = None):
        """
        Add a new camera to the system.
        
        Args:
            camera_id: Database ID of the camera
            rtsp_url: RTSP URL or local file path
            zones: List of zone dictionaries
        """
        try:
            # Parse zones
            zone_objects = []
            if zones:
                try:
                    zone_objects = [Zone.from_dict(z) for z in zones]
                except Exception as e:
                    logger.error(f"Camera {camera_id}: Failed to parse zones: {e}")
            
            # Initialize tracker and detectors
            self.trackers[camera_id] = SimpleTracker()
            self.intrusion_detectors[camera_id] = IntrusionDetector(zone_objects)
            self.loitering_detectors[camera_id] = LoiteringDetector(zone_objects)
            
            # Start video ingestion
            self.video_manager.add_camera(camera_id, rtsp_url)
            
            logger.info(f"Added camera {camera_id} to core engine")
            
        except Exception as e:
            logger.error(f"Failed to add camera {camera_id}: {e}")
    
    def remove_camera(self, camera_id: int):
        """Remove a camera from the system."""
        self.video_manager.remove_camera(camera_id)
        
        if camera_id in self.trackers:
            del self.trackers[camera_id]
        if camera_id in self.intrusion_detectors:
            del self.intrusion_detectors[camera_id]
        if camera_id in self.loitering_detectors:
            del self.loitering_detectors[camera_id]
        
        logger.info(f"Removed camera {camera_id} from core engine")
    
    def _processing_loop(self):
        """Main processing loop for all cameras."""
        logger.info("Processing loop started")
        
        while self.is_running:
            try:
                # Process each camera
                for camera_id, handler in list(self.video_manager.handlers.items()):
                    try:
                        # Update camera status in database (always, even if no frame)
                        status = handler.get_status()
                        self._update_camera_status(camera_id, status)
                        
                        # Get latest frame
                        frame = handler.get_latest_frame()
                        
                        if frame is None:
                            continue
                        
                        # Run AI inference
                        detections = self.inference_engine.detect(frame)
                        
                        if not detections:
                            continue
                        
                        # Update tracker
                        tracker = self.trackers.get(camera_id)
                        if tracker is None:
                            continue
                        
                        tracked_objects = tracker.update(detections)
                        
                        # Check for intrusions
                        intrusion_detector = self.intrusion_detectors.get(camera_id)
                        if intrusion_detector:
                            intrusions = intrusion_detector.check(tracked_objects)
                            for intrusion in intrusions:
                                self._handle_intrusion_event(camera_id, intrusion, frame, detections)
                        
                        # Check for loitering
                        loitering_detector = self.loitering_detectors.get(camera_id)
                        if loitering_detector:
                            loiterings = loitering_detector.check(tracked_objects)
                            for loitering in loiterings:
                                self._handle_loitering_event(camera_id, loitering, frame, detections)
                        
                    except Exception as e:
                        logger.error(f"Error processing camera {camera_id}: {e}")
                
                # Small sleep to prevent CPU spinning
                time.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Processing loop error: {e}")
                time.sleep(1)
        
        logger.info("Processing loop ended")
    
    def _update_camera_status(self, camera_id: int, status: Dict):
        """Update camera status in database (throttled to avoid SQLite write contention)."""
        now = time.time()
        last_time = self._last_status_update.get(camera_id, 0.0)
        should_update = (now - last_time >= 2.0)
        
        try:
            with get_db() as db:
                camera = db.query(Camera).filter(Camera.id == camera_id).first()
                if camera:
                    new_status = "online" if status['online'] else "offline"
                    status_changed = (camera.status != new_status)
                    if status_changed or should_update:
                        if status_changed:
                            logger.info(f"Camera {camera_id} status: {camera.status} -> {new_status}")
                        camera.status = new_status
                        camera.fps = status.get('fps', 0.0)
                        camera.last_frame_time = status.get('last_frame_time')
                        self._last_status_update[camera_id] = now
        except Exception as e:
            logger.error(f"Failed to update camera {camera_id} status: {e}")
    
    def _handle_intrusion_event(self, camera_id: int, intrusion: Dict, frame, detections):
        """Handle intrusion event."""
        try:
            # Find the detection for this object, or fallback to tracked data
            detection = None
            for det in detections:
                center = det.get_center()
                if center == intrusion['position']:
                    detection = det
                    break
            
            bbox = [int(x) for x in (detection.bbox if detection else intrusion.get('bbox', [0, 0, 0, 0]))]
            confidence = float(detection.confidence if detection else intrusion.get('confidence', 0.9))
            
            # Annotate frame if detection is available, otherwise save raw frame
            saved_frame = frame
            if detection:
                try:
                    saved_frame = self.inference_engine.annotate_frame(frame, [detection])
                except Exception:
                    saved_frame = frame

            # Save snapshot
            snapshot_path = save_snapshot(saved_frame, camera_id, "intrusion", utcnow())
            
            # Create event in database
            with get_db() as db:
                position = [int(x) for x in intrusion['position']]
                
                event = Event(
                    camera_id=camera_id,
                    timestamp=intrusion['timestamp'],
                    rule_type="intrusion",
                    object_type=intrusion['object_type'],
                    confidence=confidence,
                    bounding_box=json.dumps(bbox),
                    snapshot_path=snapshot_path,
                    event_metadata=json.dumps({
                        'zone_id': intrusion['zone_id'],
                        'zone_name': intrusion['zone_name'],
                        'position': position
                    })
                )
                db.add(event)
            
            logger.info(f"Intrusion event created for camera {camera_id}")
            
        except Exception as e:
            logger.error(f"Failed to handle intrusion event: {e}")
    
    def _handle_loitering_event(self, camera_id: int, loitering: Dict, frame, detections):
        """Handle loitering event."""
        try:
            # Find the detection for this object, or fallback to tracked data
            detection = None
            for det in detections:
                center = det.get_center()
                if center == loitering['position']:
                    detection = det
                    break
            
            bbox = [int(x) for x in (detection.bbox if detection else loitering.get('bbox', [0, 0, 0, 0]))]
            confidence = float(detection.confidence if detection else loitering.get('confidence', 0.9))
            
            # Annotate frame if detection is available
            saved_frame = frame
            if detection:
                try:
                    saved_frame = self.inference_engine.annotate_frame(frame, [detection])
                except Exception:
                    saved_frame = frame

            # Save snapshot
            snapshot_path = save_snapshot(saved_frame, camera_id, "loitering", utcnow())
            
            # Create event in database
            with get_db() as db:
                position = [int(x) for x in loitering['position']]
                
                event = Event(
                    camera_id=camera_id,
                    timestamp=loitering['timestamp'],
                    rule_type="loitering",
                    object_type=loitering['object_type'],
                    confidence=confidence,
                    bounding_box=json.dumps(bbox),
                    snapshot_path=snapshot_path,
                    event_metadata=json.dumps({
                        'zone_id': loitering['zone_id'],
                        'zone_name': loitering['zone_name'],
                        'position': position,
                        'duration': float(loitering['duration'])
                    })
                )
                db.add(event)
            
            logger.info(f"Loitering event created for camera {camera_id} (duration: {loitering['duration']:.1f}s)")
            
        except Exception as e:
            logger.error(f"Failed to handle loitering event: {e}")


# Global core engine instance
_core_engine: SentinelSightCore = None


def get_core_engine() -> SentinelSightCore:
    """Get the global core engine instance."""
    global _core_engine
    if _core_engine is None:
        _core_engine = SentinelSightCore()
    return _core_engine


def main():
    """Main entry point."""
    logger.info("=" * 60)
    logger.info("Starting SentinelSight - AI-Powered Video Analytics Platform")
    logger.info("=" * 60)
    
    # Initialize database
    init_db()
    
    # Start core engine
    core_engine = get_core_engine()
    core_engine.start()
    
    # Start FastAPI server
    logger.info(f"Starting FastAPI server on {API_HOST}:{API_PORT}")
    logger.info(f"API documentation available at http://{API_HOST}:{API_PORT}/docs")
    
    try:
        # Import API app
        from backend.api import app
        
        # Run server
        uvicorn.run(
            app,
            host=API_HOST,
            port=API_PORT,
            log_level=LOG_LEVEL.lower()
        )
    except KeyboardInterrupt:
        logger.info("Received shutdown signal")
    finally:
        # Cleanup
        core_engine.stop()
        logger.info("SentinelSight shutdown complete")


if __name__ == "__main__":
    main()
