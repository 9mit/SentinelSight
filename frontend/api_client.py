"""API client for communicating with SentinelSight backend."""

import requests
import os
from typing import List, Dict, Optional, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class SentinelSightAPI:
    """Client for SentinelSight REST API."""
    
    def __init__(self, base_url: Optional[str] = None):
        """
        Initialize API client.
        
        Args:
            base_url: Base URL of the backend API (defaults to env var or localhost)
        """
        if base_url is None:
            # Use environment variable if available (Docker), otherwise localhost
            base_url = os.getenv("BACKEND_URL", "http://localhost:8000")
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
    
    def _request(self, method: str, endpoint: str, **kwargs) -> Any:
        """Make HTTP request to API."""
        url = f"{self.base_url}{endpoint}"
        if 'timeout' not in kwargs and not hasattr(self.session, 'app'):
            kwargs['timeout'] = 15
        try:
            response = self.session.request(method, url, **kwargs)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.ConnectionError:
            logger.error(f"Cannot connect to backend at {url}")
            raise ConnectionError(f"Cannot connect to backend server at {self.base_url}. Is it running?")
        except requests.exceptions.Timeout:
            logger.error(f"Request timed out: {url}")
            raise TimeoutError(f"Backend request timed out after 15 seconds")
        except requests.exceptions.HTTPError as e:
            # Try to extract detailed error from FastAPI
            try:
                detail = e.response.json().get('detail', str(e))
            except Exception:
                detail = str(e)
            logger.error(f"API error: {detail}")
            raise RuntimeError(f"API error: {detail}")
        except requests.exceptions.JSONDecodeError:
            logger.error(f"Invalid response from backend: {url}")
            raise RuntimeError("Backend returned an invalid response")
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            raise
    
    # Camera endpoints
    
    def list_cameras(self) -> List[Dict]:
        """Get list of all cameras."""
        return self._request("GET", "/cameras")
    
    def get_camera(self, camera_id: int) -> Dict:
        """Get camera by ID."""
        return self._request("GET", f"/cameras/{camera_id}")
    
    def create_camera(self, name: str, rtsp_url: str, location: str = "", zones: List[Dict] = None) -> Dict:
        """Create a new camera."""
        data = {
            "name": name,
            "rtsp_url": rtsp_url,
            "location": location,
            "zones": zones or []
        }
        return self._request("POST", "/cameras", json=data)
    
    def update_camera(self, camera_id: int, **kwargs) -> Dict:
        """Update camera."""
        return self._request("PUT", f"/cameras/{camera_id}", json=kwargs)
    
    def delete_camera(self, camera_id: int) -> Dict:
        """Delete camera."""
        return self._request("DELETE", f"/cameras/{camera_id}")
    
    def get_camera_status(self, camera_id: int) -> Dict:
        """Get camera status."""
        return self._request("GET", f"/cameras/{camera_id}/status")
    
    # Event endpoints
    
    def list_events(
        self,
        camera_id: Optional[int] = None,
        from_time: Optional[datetime] = None,
        to_time: Optional[datetime] = None,
        rule: Optional[str] = None,
        limit: int = 50,
        offset: int = 0
    ) -> Dict:
        """
        List events with filters.
        
        Returns dict with: {'total': int, 'limit': int, 'offset': int, 'events': List[Dict]}
        """
        params = {
            "limit": limit,
            "offset": offset
        }
        
        if camera_id is not None:
            params["camera_id"] = camera_id
        if from_time is not None:
            params["from"] = from_time.isoformat()
        if to_time is not None:
            params["to"] = to_time.isoformat()
        if rule is not None:
            params["rule"] = rule
        
        return self._request("GET", "/events", params=params)
    
    def get_event(self, event_id: int) -> Dict:
        """Get event by ID."""
        return self._request("GET", f"/events/{event_id}")
    
    # System endpoints
    
    def health_check(self) -> Dict:
        """Get system health."""
        return self._request("GET", "/health")
    
    def get_metrics(self) -> Dict:
        """Get system metrics."""
        return self._request("GET", "/metrics")
