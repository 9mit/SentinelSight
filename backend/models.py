"""Database models for SentinelSight."""

from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, ForeignKey
from sqlalchemy.orm import declarative_base, relationship


def utcnow() -> datetime:
    """Return current UTC time without offset (compatible with SQLite)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


Base = declarative_base()


class Camera(Base):
    """Camera entity representing a video stream source."""
    
    __tablename__ = "cameras"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    location = Column(String(255))
    rtsp_url = Column(String(512), nullable=False)
    status = Column(String(50), default="offline")
    fps = Column(Float, default=0.0)
    last_frame_time = Column(DateTime)
    zones = Column(Text)
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)
    
    events = relationship("Event", back_populates="camera", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Camera(id={self.id}, name='{self.name}', status='{self.status}')>"


class Event(Base):
    """Event entity representing a detected rule violation."""
    
    __tablename__ = "events"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    camera_id = Column(Integer, ForeignKey("cameras.id"), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, default=utcnow, index=True)
    rule_type = Column(String(50), nullable=False, index=True)
    object_type = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    bounding_box = Column(Text)
    snapshot_path = Column(String(512))
    event_metadata = Column(Text)
    created_at = Column(DateTime, default=utcnow)
    
    camera = relationship("Camera", back_populates="events")
    
    def __repr__(self):
        return f"<Event(id={self.id}, camera_id={self.camera_id}, rule_type='{self.rule_type}', timestamp={self.timestamp})>"
