"""FastAPI REST API for SentinelSight."""

from fastapi import FastAPI, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta, timezone
from sqlalchemy.orm import Session
from sqlalchemy import desc, and_
from contextlib import asynccontextmanager
import json
import logging
import os

from backend.database import get_db_session, init_db
from backend.models import Camera, Event, utcnow
from backend.config import SNAPSHOTS_DIR

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager to initialize database and manage core processing engine."""
    init_db()
    # Attempt to start core engine if not running
    try:
        from backend.main import get_core_engine
        core = get_core_engine()
        if not core.is_running:
            core.start()
    except Exception as e:
        logger.warning(f"Could not automatically start core engine in lifespan: {e}")
    yield
    # Shutdown core engine
    try:
        from backend.main import get_core_engine
        core = get_core_engine()
        if core.is_running:
            core.stop()
    except Exception:
        pass


# Create FastAPI app
app = FastAPI(
    title="SentinelSight API",
    description="AI-powered video analytics platform API",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount snapshots static directory
SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOTS_DIR)), name="snapshots")


# Pydantic models for request/response

class ZoneSchema(BaseModel):
    """Zone definition schema."""
    id: str
    type: str = Field(..., description="Zone type: 'polygon' or 'rectangle'")
    coordinates: List[List[int]] = Field(..., description="List of [x, y] coordinates")
    name: Optional[str] = None


class CameraCreate(BaseModel):
    """Camera creation request."""
    name: str = Field(..., min_length=1, max_length=255)
    location: Optional[str] = None
    rtsp_url: str = Field(..., min_length=1, max_length=512)
    zones: Optional[List[ZoneSchema]] = None


class CameraUpdate(BaseModel):
    """Camera update request."""
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    location: Optional[str] = None
    rtsp_url: Optional[str] = Field(None, min_length=1, max_length=512)
    zones: Optional[List[ZoneSchema]] = None


class CameraResponse(BaseModel):
    """Camera response."""
    id: int
    name: str
    location: Optional[str] = None
    rtsp_url: str
    status: str
    fps: float = 0.0
    last_frame_time: Optional[datetime] = None
    zones: Optional[List[Dict[str, Any]]] = None
    created_at: datetime
    updated_at: datetime
    
    model_config = ConfigDict(from_attributes=True)

    @field_validator("zones", mode="before")
    @classmethod
    def parse_zones(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return []
        return v or []


class EventResponse(BaseModel):
    """Event response."""
    id: int
    camera_id: int
    timestamp: datetime
    rule_type: str
    object_type: str
    confidence: float
    bounding_box: Optional[List[int]] = None
    snapshot_path: Optional[str] = None
    event_metadata: Optional[Dict[str, Any]] = None
    created_at: datetime
    
    model_config = ConfigDict(from_attributes=True)

    @field_validator("bounding_box", mode="before")
    @classmethod
    def parse_bbox(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return None
        return v

    @field_validator("event_metadata", mode="before")
    @classmethod
    def parse_metadata(cls, v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                return None
        return v


class EventListResponse(BaseModel):
    """Paginated event list response."""
    total: int
    limit: int
    offset: int
    events: List[EventResponse]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    cameras_online: int
    cameras_total: int
    timestamp: datetime


class MetricsResponse(BaseModel):
    """System metrics response."""
    total_events: int
    events_last_hour: int
    cameras: List[Dict[str, Any]]


# Camera endpoints

@app.get("/cameras", response_model=List[CameraResponse])
def list_cameras(db: Session = Depends(get_db_session)):
    """List all cameras."""
    return db.query(Camera).all()


@app.post("/cameras", response_model=CameraResponse, status_code=201)
def create_camera(camera_data: CameraCreate, db: Session = Depends(get_db_session)):
    """Create a new camera."""
    zones_json = None
    zones_list = []
    if camera_data.zones:
        zones_list = [z.model_dump() for z in camera_data.zones]
        zones_json = json.dumps(zones_list)
    
    camera = Camera(
        name=camera_data.name,
        location=camera_data.location,
        rtsp_url=camera_data.rtsp_url,
        zones=zones_json,
        status="offline"
    )
    
    db.add(camera)
    db.commit()
    db.refresh(camera)
    
    # Add camera to core engine for video processing
    try:
        from backend.main import get_core_engine
        core = get_core_engine()
        core.add_camera(camera.id, camera.rtsp_url, zones_list)
    except Exception as e:
        logger.warning(f"Could not add camera to core engine: {e}")
    
    logger.info(f"Created camera: {camera.name} (ID: {camera.id})")
    return camera


@app.get("/cameras/{camera_id}", response_model=CameraResponse)
def get_camera(camera_id: int, db: Session = Depends(get_db_session)):
    """Get camera by ID."""
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    return camera


@app.put("/cameras/{camera_id}", response_model=CameraResponse)
def update_camera(
    camera_id: int,
    camera_data: CameraUpdate,
    db: Session = Depends(get_db_session)
):
    """Update camera."""
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    # Update fields
    if camera_data.name is not None:
        camera.name = camera_data.name
    if camera_data.location is not None:
        camera.location = camera_data.location
    if camera_data.rtsp_url is not None:
        camera.rtsp_url = camera_data.rtsp_url
    if camera_data.zones is not None:
        camera.zones = json.dumps([z.model_dump() for z in camera_data.zones])
    
    camera.updated_at = utcnow()
    
    db.commit()
    db.refresh(camera)
    
    # Reload camera in core engine (restart stream with new settings)
    try:
        from backend.main import get_core_engine
        core = get_core_engine()
        zones_list = []
        if camera.zones:
            try:
                zones_list = json.loads(camera.zones)
            except Exception:
                pass
        core.add_camera(camera.id, camera.rtsp_url, zones_list)
        logger.info(f"Reloaded camera {camera.id} in core engine")
    except Exception as e:
        logger.warning(f"Could not reload camera in core engine: {e}")
    
    logger.info(f"Updated camera: {camera.name} (ID: {camera.id})")
    return camera


@app.delete("/cameras/{camera_id}")
def delete_camera(camera_id: int, db: Session = Depends(get_db_session)):
    """Delete camera."""
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    # Remove camera from core engine
    try:
        from backend.main import get_core_engine
        core = get_core_engine()
        core.remove_camera(camera_id)
    except Exception as e:
        logger.warning(f"Could not remove camera from core engine: {e}")
    
    db.delete(camera)
    db.commit()
    
    logger.info(f"Deleted camera: {camera.name} (ID: {camera.id})")
    return {"success": True, "message": f"Camera {camera_id} deleted"}


@app.get("/cameras/{camera_id}/status")
def get_camera_status(camera_id: int, db: Session = Depends(get_db_session)):
    """Get camera status."""
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    return {
        "id": camera.id,
        "name": camera.name,
        "status": camera.status,
        "fps": round(camera.fps or 0.0, 2),
        "last_frame_time": camera.last_frame_time
    }


# Event endpoints

@app.get("/events", response_model=EventListResponse)
def list_events(
    camera_id: Optional[int] = Query(None, description="Filter by camera ID"),
    from_time: Optional[datetime] = Query(None, alias="from", description="Start timestamp"),
    to_time: Optional[datetime] = Query(None, alias="to", description="End timestamp"),
    rule: Optional[str] = Query(None, description="Filter by rule type"),
    limit: int = Query(50, ge=1, le=1000, description="Maximum number of results"),
    offset: int = Query(0, ge=0, description="Number of results to skip"),
    db: Session = Depends(get_db_session)
):
    """
    List events with filters and pagination.
    
    Query parameters:
    - camera_id: Filter by camera ID
    - from: Start timestamp (ISO format)
    - to: End timestamp (ISO format)
    - rule: Filter by rule type (intrusion, loitering)
    - limit: Maximum results (default: 50, max: 1000)
    - offset: Skip N results (for pagination)
    """
    # Build query
    query = db.query(Event)
    
    # Apply filters
    filters = []
    if camera_id is not None:
        filters.append(Event.camera_id == camera_id)
    if from_time is not None:
        if from_time.tzinfo is not None:
            from_time = from_time.astimezone(timezone.utc).replace(tzinfo=None)
        filters.append(Event.timestamp >= from_time)
    if to_time is not None:
        if to_time.tzinfo is not None:
            to_time = to_time.astimezone(timezone.utc).replace(tzinfo=None)
        filters.append(Event.timestamp <= to_time)
    if rule is not None:
        filters.append(Event.rule_type == rule)
    
    if filters:
        query = query.filter(and_(*filters))
    
    # Get total count
    total = query.count()
    
    # Apply ordering and pagination
    events = query.order_by(desc(Event.timestamp)).limit(limit).offset(offset).all()
    
    return EventListResponse(
        total=total,
        limit=limit,
        offset=offset,
        events=events
    )


@app.get("/events/{event_id}", response_model=EventResponse)
def get_event(event_id: int, db: Session = Depends(get_db_session)):
    """Get event by ID."""
    event = db.query(Event).filter(Event.id == event_id).first()
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")
    return event


# System endpoints

@app.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db_session)):
    """Health check endpoint."""
    cameras = db.query(Camera).all()
    cameras_online = sum(1 for c in cameras if c.status == "online")
    
    return HealthResponse(
        status="healthy",
        cameras_online=cameras_online,
        cameras_total=len(cameras),
        timestamp=utcnow()
    )


@app.get("/metrics", response_model=MetricsResponse)
def get_metrics(db: Session = Depends(get_db_session)):
    """Get system metrics."""
    # Total events
    total_events = db.query(Event).count()
    
    # Events in last hour
    one_hour_ago = utcnow() - timedelta(hours=1)
    events_last_hour = db.query(Event).filter(Event.timestamp >= one_hour_ago).count()
    
    # Camera stats
    cameras = db.query(Camera).all()
    camera_stats = [
        {
            "id": c.id,
            "name": c.name,
            "status": c.status,
            "fps": round(c.fps or 0.0, 2),
            "last_frame_time": c.last_frame_time
        }
        for c in cameras
    ]
    
    return MetricsResponse(
        total_events=total_events,
        events_last_hour=events_last_hour,
        cameras=camera_stats
    )


@app.get("/")
def root():
    """Root endpoint."""
    return {
        "name": "SentinelSight API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }
