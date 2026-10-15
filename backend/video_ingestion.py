"""Video ingestion service for RTSP streams and local video files."""

import cv2
import threading
import time
import logging
from datetime import datetime
from queue import Queue, Full
from typing import Optional, Dict
import numpy as np

from backend.config import DEFAULT_PROCESSING_FPS, RECONNECT_DELAY_SECONDS, MAX_RECONNECT_ATTEMPTS
from backend.models import utcnow

logger = logging.getLogger(__name__)


class RTSPStreamHandler:
    """Handles video stream ingestion from RTSP or local files with auto-reconnect."""
    
    def __init__(
        self,
        camera_id: int,
        stream_url: str,
        processing_fps: int = DEFAULT_PROCESSING_FPS,
        frame_buffer_size: int = 10
    ):
        """
        Initialize stream handler.
        
        Args:
            camera_id: Database ID of the camera
            stream_url: RTSP URL or local file path (use file:// prefix for local files)
            processing_fps: Target FPS for frame processing
            frame_buffer_size: Maximum frames to keep in buffer
        """
        self.camera_id = camera_id
        self.stream_url = stream_url
        self.processing_fps = processing_fps
        self.frame_interval = 1.0 / processing_fps
        
        # Thread-safe frame buffer
        self.frame_buffer = Queue(maxsize=frame_buffer_size)
        
        # Stream state
        self.is_running = False
        self.is_online = False
        self.capture: Optional[cv2.VideoCapture] = None
        self.thread: Optional[threading.Thread] = None
        
        # Statistics
        self.current_fps = 0.0
        self.last_frame_time: Optional[datetime] = None
        self.frame_count = 0
        self.reconnect_attempts = 0
        
        # Lock for thread safety
        self._lock = threading.Lock()
        
    def start(self):
        """Start the video stream ingestion thread."""
        if self.is_running:
            logger.warning(f"Stream {self.camera_id} is already running")
            return
            
        self.is_running = True
        self.thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.thread.start()
        logger.info(f"Started stream handler for camera {self.camera_id}")
        
    def stop(self):
        """Stop the video stream ingestion thread."""
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=5.0)
        self._release_capture()
        logger.info(f"Stopped stream handler for camera {self.camera_id}")
        
    def get_latest_frame(self) -> Optional[np.ndarray]:
        """
        Get the latest frame from the buffer (non-blocking).
        
        Returns:
            Frame as numpy array or None if buffer is empty
        """
        if self.frame_buffer.empty():
            return None
        
        # Clear old frames and get the latest one
        frame = None
        while not self.frame_buffer.empty():
            try:
                frame = self.frame_buffer.get_nowait()
            except Exception:
                break
        return frame
    
    def get_status(self) -> Dict:
        """Get current stream status."""
        with self._lock:
            return {
                "camera_id": self.camera_id,
                "online": self.is_online,
                "fps": round(self.current_fps, 2),
                "last_frame_time": self.last_frame_time,
                "frame_count": self.frame_count,
                "reconnect_attempts": self.reconnect_attempts
            }
    
    def _connect(self) -> bool:
        """
        Connect to video stream.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            # Handle local file paths with file:// prefix or regular paths
            url = self.stream_url.strip()
            if url.startswith("file://"):
                url = url[7:]  # Remove file:// prefix
                # On Windows, file:///C:/path leaves /C:/path which fails in OpenCV
                if len(url) >= 3 and url[0] == '/' and url[2] == ':':
                    url = url[1:]
                logger.info(f"Camera {self.camera_id}: Opening local file: {url}")
            else:
                logger.info(f"Camera {self.camera_id}: Connecting to stream: {url}")
            
            capture_target = int(url) if url.isdigit() else url
            self.capture = cv2.VideoCapture(capture_target)
            
            if not self.capture.isOpened():
                logger.error(f"Camera {self.camera_id}: Failed to open stream")
                return False
            
            # Try to read a test frame
            ret, frame = self.capture.read()
            if not ret or frame is None:
                logger.error(f"Camera {self.camera_id}: Failed to read test frame")
                self._release_capture()
                return False
            
            with self._lock:
                self.is_online = True
                self.reconnect_attempts = 0
                
            logger.info(f"Camera {self.camera_id}: Successfully connected")
            return True
            
        except Exception as e:
            logger.error(f"Camera {self.camera_id}: Connection error: {e}")
            self._release_capture()
            return False
    
    def _release_capture(self):
        """Release video capture object."""
        if self.capture:
            try:
                self.capture.release()
            except Exception:
                pass
            self.capture = None
        
        with self._lock:
            self.is_online = False
    
    def _stream_loop(self):
        """Main stream processing loop."""
        logger.info(f"Camera {self.camera_id}: Stream loop started")
        last_process_time = 0
        fps_start_time = time.time()
        fps_frame_count = 0
        
        while self.is_running:
            try:
                # Connect if not connected
                if not self.capture or not self.is_online:
                    if not self._connect():
                        with self._lock:
                            self.reconnect_attempts += 1
                        
                        if self.reconnect_attempts >= MAX_RECONNECT_ATTEMPTS:
                            logger.error(
                                f"Camera {self.camera_id}: Max reconnect attempts reached. "
                                f"Waiting {RECONNECT_DELAY_SECONDS * 10}s before retry..."
                            )
                            time.sleep(RECONNECT_DELAY_SECONDS * 10)
                            with self._lock:
                                self.reconnect_attempts = 0
                        else:
                            logger.warning(
                                f"Camera {self.camera_id}: Reconnect attempt {self.reconnect_attempts}. "
                                f"Waiting {RECONNECT_DELAY_SECONDS}s..."
                            )
                            time.sleep(RECONNECT_DELAY_SECONDS)
                        continue
                
                # Control processing rate
                current_time = time.time()
                if current_time - last_process_time < self.frame_interval:
                    time.sleep(0.01)  # Small sleep to prevent CPU spinning
                    continue
                
                # Read frame
                ret, frame = self.capture.read()
                
                if not ret or frame is None:
                    # Check if stream is a local file (to loop it)
                    is_local_file = (
                        self.stream_url.startswith("file://")
                        or not self.stream_url.startswith(("rtsp://", "http://", "https://", "rtsps://"))
                    )
                    
                    if is_local_file and self.capture.isOpened():
                        # Loop video: Reset to beginning
                        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = self.capture.read()
                        if not ret:
                            logger.warning(f"Camera {self.camera_id}: Failed to rewind local file, reconnecting...")
                            self._release_capture()
                            continue
                    else:
                        logger.warning(f"Camera {self.camera_id}: End of stream or error, reconnecting...")
                        self._release_capture()
                        continue
                
                # Update statistics
                last_process_time = current_time
                fps_frame_count += 1
                
                with self._lock:
                    self.frame_count += 1
                    self.last_frame_time = utcnow()
                
                # Calculate FPS every second
                if current_time - fps_start_time >= 1.0:
                    with self._lock:
                        self.current_fps = fps_frame_count / (current_time - fps_start_time)
                    fps_start_time = current_time
                    fps_frame_count = 0
                
                # Add frame to buffer (drop oldest if full)
                try:
                    self.frame_buffer.put_nowait(frame.copy())
                except Full:
                    # Buffer full, discard oldest frame
                    try:
                        self.frame_buffer.get_nowait()
                        self.frame_buffer.put_nowait(frame.copy())
                    except Exception:
                        pass
                
            except Exception as e:
                logger.error(f"Camera {self.camera_id}: Stream loop error: {e}")
                self._release_capture()
                time.sleep(RECONNECT_DELAY_SECONDS)
        
        self._release_capture()
        logger.info(f"Camera {self.camera_id}: Stream loop ended")


class VideoIngestionManager:
    """Manages multiple video stream handlers."""
    
    def __init__(self):
        """Initialize the video ingestion manager."""
        self.handlers: Dict[int, RTSPStreamHandler] = {}
        self._lock = threading.Lock()
    
    def add_camera(self, camera_id: int, stream_url: str, processing_fps: int = DEFAULT_PROCESSING_FPS):
        """
        Add and start a camera stream.
        
        Args:
            camera_id: Database ID of the camera
            stream_url: RTSP URL or local file path
            processing_fps: Target FPS for frame processing
        """
        with self._lock:
            old_handler = self.handlers.pop(camera_id, None)
        
        if old_handler:
            logger.warning(f"Camera {camera_id} already exists, stopping old handler")
            old_handler.stop()
        
        handler = RTSPStreamHandler(camera_id, stream_url, processing_fps)
        handler.start()
        
        with self._lock:
            self.handlers[camera_id] = handler
            logger.info(f"Added camera {camera_id}")
    
    def remove_camera(self, camera_id: int):
        """
        Stop and remove a camera stream.
        
        Args:
            camera_id: Database ID of the camera
        """
        with self._lock:
            handler = self.handlers.pop(camera_id, None)
        
        if handler:
            handler.stop()
            logger.info(f"Removed camera {camera_id}")
    
    def get_handler(self, camera_id: int) -> Optional[RTSPStreamHandler]:
        """Get handler for a specific camera."""
        return self.handlers.get(camera_id)
    
    def get_all_statuses(self) -> Dict[int, Dict]:
        """Get status for all camera streams."""
        with self._lock:
            return {
                camera_id: handler.get_status()
                for camera_id, handler in self.handlers.items()
            }
    
    def stop_all(self):
        """Stop all camera streams."""
        with self._lock:
            handlers_to_stop = list(self.handlers.values())
            self.handlers.clear()
        
        for handler in handlers_to_stop:
            handler.stop()
        logger.info("Stopped all camera streams")
