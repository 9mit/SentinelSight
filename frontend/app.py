"""SentinelSight Dashboard - Streamlit Web Interface."""

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from frontend.api_client import SentinelSightAPI

# Page configuration
st.set_page_config(
    page_title="SentinelSight Dashboard",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize API client
if 'api' not in st.session_state:
    st.session_state.api = SentinelSightAPI()

api = st.session_state.api

# Flash messages
if st.session_state.get('flash_success'):
    st.success(st.session_state.flash_success)
    st.session_state.flash_success = None

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        color: #1e1e1e;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .camera-card {
        background-color: #ffffff;
        color: #1e1e1e;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin-bottom: 1rem;
    }
    .status-online {
        color: #28a745;
        font-weight: bold;
    }
    .status-offline {
        color: #dc3545;
        font-weight: bold;
    }
    .event-intrusion, .camera-card.event-intrusion {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        color: #1e1e1e;
    }
    .event-loitering, .camera-card.event-loitering {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
        color: #1e1e1e;
    }
    @media (max-width: 768px) {
        .main-header {
            font-size: 1.8rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.markdown("## 🎥 SentinelSight")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["📊 Dashboard", "📹 Cameras", "🚨 Events", "⚙️ Settings"],
    label_visibility="collapsed"
)

# ------------------------
# Dashboard Page
# ------------------------

if page == "📊 Dashboard":
    st.markdown('<h1 class="main-header">📊 Dashboard</h1>', unsafe_allow_html=True)
    
    try:
        # Fetch metrics
        health = api.health_check()
        metrics = api.get_metrics()
        
        # Display key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Cameras Online",
                value=f"{health['cameras_online']} / {health['cameras_total']}",
                delta="Online" if health['cameras_online'] > 0 else "None"
            )
        
        with col2:
            st.metric(
                label="Total Events",
                value=metrics['total_events']
            )
        
        with col3:
            st.metric(
                label="Events (Last Hour)",
                value=metrics['events_last_hour']
            )
        
        with col4:
            st.metric(
                label="System Status",
                value=health['status'].upper()
            )
       
        st.markdown("---")
        
        # Camera status table
        st.subheader("📹 Camera Status")
        
        if metrics['cameras']:
            camera_df = pd.DataFrame(metrics['cameras'])
            camera_df['status'] = camera_df['status'].apply(
                lambda x: f'🟢 {x}' if x == 'online' else f'🔴 {x}'
            )
            camera_df['fps'] = camera_df['fps'].fillna(0).round(2)
            
            st.dataframe(
                camera_df[['id', 'name', 'status', 'fps', 'last_frame_time']],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No cameras configured. Add a camera from the Cameras page.")
        
        st.markdown("---")
        
        # Recent events
        st.subheader("🚨 Recent Events")
        
        events_response = api.list_events(limit=10)
        
        if events_response.get('events'):
            for event in events_response['events']:
                rule_class = f"event-{event['rule_type']}"
                icon = "⚠️" if event['rule_type'] == 'intrusion' else "⏱️"
                
                with st.container():
                    st.markdown(f"""
                    <div class="camera-card {rule_class}">
                        <strong>{icon} {event['rule_type'].upper()}</strong> - Camera {event['camera_id']}<br>
                        <small>Object: {event['object_type']} | Confidence: {f"{event['confidence']:.2%}" if event.get('confidence') is not None else 'N/A'} | 
                        Time: {event['timestamp']}</small>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("No events recorded yet.")
    
    except Exception as e:
        st.error(f"Failed to load dashboard: {str(e)}")
        st.info("Make sure the backend server is running on http://localhost:8000")

# ------------------------
# Cameras Page
# ------------------------

elif page == "📹 Cameras":
    st.markdown('<h1 class="main-header">📹 Camera Management</h1>', unsafe_allow_html=True)
    
    # Add camera section
    with st.expander("➕ Add New Camera", expanded=False):
        with st.form("add_camera_form"):
            st.subheader("Camera Details")
            
            col1, col2 = st.columns(2)
            
            with col1:
                cam_name = st.text_input("Camera Name*", placeholder="e.g., Front Entrance")
                cam_location = st.text_input("Location", placeholder="e.g., Building A")
            
            with col2:
                cam_url = st.text_input(
                    "RTSP URL / File Path*",
                    placeholder="rtsp://... or file://path/to/video.mp4"
                )
            
            st.subheader("Zones (JSON)")
            st.markdown("Define detection zones as JSON. Example:")
            st.code('''[
  {
    "id": "zone1",
    "name": "Restricted Area",
    "type": "polygon",
    "coordinates": [[100, 100], [200, 100], [200, 200], [100, 200]]
  }
]''', language="json")
            
            zones_json = st.text_area(
                "Zones JSON (optional)",
                height=150,
                placeholder="[]"
            )
            
            submitted = st.form_submit_button("Add Camera", type="primary")
            
            if submitted:
                if not cam_name or not cam_url:
                    st.error("Please fill in required fields (marked with *)")
                else:
                    try:
                        # Parse zones
                        zones = json.loads(zones_json) if zones_json.strip() else []
                        if isinstance(zones, dict):
                            zones = [zones]
                        if not isinstance(zones, list):
                            st.error("Zones must be a JSON array (list) of zone objects.")
                            st.stop()
                        
                        # Create camera
                        camera = api.create_camera(
                            name=cam_name,
                            rtsp_url=cam_url,
                            location=cam_location,
                            zones=zones
                        )
                        
                        st.session_state.flash_success = f"✅ Camera '{cam_name}' added successfully! (ID: {camera['id']})"
                        st.rerun()
                        
                    except json.JSONDecodeError:
                        st.error("Invalid JSON format for zones")
                    except Exception as e:
                        st.error(f"Failed to add camera: {str(e)}")
    
    st.markdown("---")
    
    # Edit camera section
    if st.session_state.get('editing_camera') is not None:
        edit_id = st.session_state.editing_camera
        try:
            edit_cam = api.get_camera(edit_id)
            st.subheader(f"✏️ Edit Camera: {edit_cam['name']}")
            
            with st.form(f"edit_camera_form_{edit_id}"):
                col1, col2 = st.columns(2)
                with col1:
                    edit_name = st.text_input("Camera Name", value=edit_cam['name'])
                    edit_location = st.text_input("Location", value=edit_cam.get('location') or '')
                with col2:
                    edit_url = st.text_input("RTSP URL", value=edit_cam['rtsp_url'])
                
                zones_str = json.dumps(edit_cam.get('zones') or [], indent=2)
                edit_zones = st.text_area("Zones JSON", value=zones_str, height=150)
                
                col1, col2 = st.columns(2)
                with col1:
                    if st.form_submit_button("💾 Save Changes", type="primary"):
                        if not edit_name or not edit_url:
                            st.error("Camera name and URL are required")
                            try:
                                zones = json.loads(edit_zones) if edit_zones.strip() else []
                                if isinstance(zones, dict):
                                    zones = [zones]
                                if not isinstance(zones, list):
                                    st.error("Zones must be a JSON array (list) of zone objects.")
                                    st.stop()
                                api.update_camera(edit_id, name=edit_name, location=edit_location, rtsp_url=edit_url, zones=zones)
                                st.session_state.flash_success = "✅ Camera updated successfully!"
                                st.session_state.editing_camera = None
                                st.rerun()
                            except json.JSONDecodeError:
                                st.error("Invalid JSON format for zones")
                            except Exception as e:
                                st.error(f"Failed: {str(e)}")
                with col2:
                    if st.form_submit_button("❌ Cancel"):
                        st.session_state.editing_camera = None
                        st.rerun()
        except Exception as e:
            st.error(f"Failed to load camera: {str(e)}")
            st.session_state.editing_camera = None
        st.markdown("---")
    
    # List cameras
    st.subheader("Existing Cameras")
    
    try:
        cameras = api.list_cameras()
        
        if not cameras:
            st.info("No cameras configured. Add your first camera above!")
        else:
            for camera in cameras:
                with st.container():
                    col1, col2, col3 = st.columns([3, 1, 1])
                    
                    with col1:
                        status_class = "status-online" if camera['status'] == 'online' else "status-offline"
                        st.markdown(f"""
                        <div class="camera-card">
                            <h3>📹 {camera['name']}</h3>
                            <p><strong>ID:</strong> {camera['id']}</p>
                            <p><strong>Location:</strong> {camera.get('location', 'N/A')}</p>
                            <p><strong>URL:</strong> <code>{camera['rtsp_url']}</code></p>
                            <p><strong>Status:</strong> <span class="{status_class}">{camera['status']}</span></p>
                            <p><strong>FPS:</strong> {(camera.get('fps') or 0):.2f}</p>
                            <p><strong>Zones:</strong> {len(camera.get('zones') or [])} configured</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        if st.button("📝 Edit", key=f"edit_{camera['id']}"):
                            st.session_state.editing_camera = camera['id']
                            st.rerun()
                    
                    with col3:
                        if st.button("🗑️ Delete", key=f"del_{camera['id']}"):
                            try:
                                api.delete_camera(camera['id'])
                                st.session_state.flash_success = f"✅ Deleted camera '{camera['name']}'"
                                st.rerun()
                            except Exception as e:
                                st.error(f"Failed to delete: {str(e)}")
                
                st.markdown("---")
    
    except Exception as e:
        st.error(f"Failed to load cameras: {str(e)}")

# ------------------------
# Events Page
# ------------------------

elif page == "🚨 Events":
    st.markdown('<h1 class="main-header">🚨 Event Feed</h1>', unsafe_allow_html=True)
    
    # Filters
    with st.expander("🔍 Filters", expanded=True):
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            try:
                cameras = api.list_cameras()
                camera_options = {"All": None}
                camera_options.update({f"{c['name']} (ID: {c['id']})": c['id'] for c in cameras})
                selected_camera = st.selectbox("Camera", options=list(camera_options.keys()))
                camera_id_filter = camera_options[selected_camera]
            except Exception:
                camera_id_filter = None
        
        with col2:
            rule_filter = st.selectbox("Rule Type", ["All", "intrusion", "loitering"])
            rule_filter = None if rule_filter == "All" else rule_filter
        
        with col3:
            from_date = st.date_input("From Date", value=datetime.now() - timedelta(days=7))
            from_time = datetime.combine(from_date, datetime.min.time())
        
        with col4:
            to_date = st.date_input("To Date", value=datetime.now())
            to_time = datetime.combine(to_date, datetime.max.time())
    
    # Pagination
    col1, col2, col3 = st.columns([1, 2, 1])
    with col1:
        page_size = st.selectbox("Events per page", [10, 25, 50, 100], index=1)
    
    # Build a key from current filters to detect changes
    current_filter_key = f"{camera_id_filter}_{rule_filter}_{from_date}_{to_date}_{page_size}"
    if st.session_state.get('last_filter_key') != current_filter_key:
        st.session_state.event_offset = 0
        st.session_state.last_filter_key = current_filter_key

    if 'event_offset' not in st.session_state:
        st.session_state.event_offset = 0
    
    # Fetch events
    try:
        events_response = api.list_events(
            camera_id=camera_id_filter,
            from_time=from_time,
            to_time=to_time,
            rule=rule_filter,
            limit=page_size,
            offset=st.session_state.event_offset
        )
        
        total_events = events_response['total']
        events = events_response['events']
        
        st.markdown(f"**Total Events:** {total_events}")
        
        if events:
            # Display events
            for event in events:
                icon = "⚠️" if event['rule_type'] == 'intrusion' else "⏱️"
                rule_class = f"event-{event['rule_type']}"
                
                with st.container():
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        metadata = event.get('event_metadata', {}) or {}
                        zone_name = metadata.get('zone_name', 'Unknown Zone')
                        
                        st.markdown(f"""
                        <div class="camera-card {rule_class}">
                            <h4>{icon} {event['rule_type'].upper()} - Event #{event['id']}</h4>
                            <p><strong>Camera ID:</strong> {event['camera_id']}</p>
                            <p><strong>Object:</strong> {event['object_type']}</p>
                            <p><strong>Zone:</strong> {zone_name}</p>
                            <p><strong>Confidence:</strong> {f"{event['confidence']:.2%}" if event.get('confidence') is not None else 'N/A'}</p>
                            <p><strong>Time:</strong> {event['timestamp']}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        if st.button("View Details", key=f"view_{event['id']}"):
                            st.session_state.selected_event = event['id']
                            st.session_state.show_event_modal = True
                
                st.markdown("")
            
            # Pagination controls
            st.markdown("---")
            col1, col2, col3, col4, col5 = st.columns([1, 1, 2, 1, 1])
            
            with col1:
                if st.button("⏮️ First") and st.session_state.event_offset > 0:
                    st.session_state.event_offset = 0
                    st.rerun()
            
            with col2:
                if st.button("◀️ Previous") and st.session_state.event_offset > 0:
                    st.session_state.event_offset = max(0, st.session_state.event_offset - page_size)
                    st.rerun()
            
            with col3:
                current_page = (st.session_state.event_offset // page_size) + 1
                total_pages = max(1, (total_events + page_size - 1) // page_size)
                st.markdown(f"<center>Page {current_page} of {total_pages}</center>", unsafe_allow_html=True)
            
            with col4:
                if st.button("Next ▶️") and st.session_state.event_offset + page_size < total_events:
                    st.session_state.event_offset += page_size
                    st.rerun()
            
            with col5:
                if st.button("Last ⏭️") and st.session_state.event_offset + page_size < total_events:
                    st.session_state.event_offset = ((total_events - 1) // page_size) * page_size
                    st.rerun()
        
        else:
            st.info("No events found matching the filters.")
            if st.session_state.event_offset > 0:
                if st.button("⏮️ Back to First Page"):
                    st.session_state.event_offset = 0
                    st.rerun()
    
    except Exception as e:
        st.error(f"Failed to load events: {str(e)}")
    
    # Event details modal
    if st.session_state.get('show_event_modal', False):
        try:
            event = api.get_event(st.session_state.selected_event)
            
            with st.expander(f"📋 Event #{event['id']} Details", expanded=True):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.json({
                        "Event ID": event['id'],
                        "Camera ID": event['camera_id'],
                        "Rule Type": event['rule_type'],
                        "Object Type": event['object_type'],
                        "Confidence": f"{event['confidence']:.2%}" if event.get('confidence') is not None else 'N/A',
                        "Timestamp": str(event['timestamp']),
                        "Bounding Box": event.get('bounding_box'),
                        "Metadata": event.get('event_metadata')
                    })
                
                with col2:
                    if event.get('snapshot_path'):
                        st.markdown("**Snapshot:**")
                        try:
                            raw_path = event['snapshot_path'] or ''
                            img_path = raw_path.replace('\\', '/')
                            if os.path.exists(img_path):
                                st.image(img_path, caption=f"Event Snapshot - {event['timestamp']}")
                            elif hasattr(st.session_state, 'api'):
                                img_url = f"{st.session_state.api.base_url}/{img_path.lstrip('/')}"
                                st.image(img_url, caption=f"Event Snapshot - {event['timestamp']}")
                            else:
                                st.warning("Snapshot file not found")
                        except Exception:
                            st.warning("Snapshot file not found")
                
                if st.button("Close"):
                    st.session_state.show_event_modal = False
                    st.rerun()
        
        except Exception as e:
            st.error(f"Failed to load event details: {str(e)}")
            st.session_state.show_event_modal = False

# ------------------------
# Settings Page
# ------------------------

elif page == "⚙️ Settings":
    st.markdown('<h1 class="main-header">⚙️ Settings</h1>', unsafe_allow_html=True)
    
    st.subheader("Backend Configuration")
    
    current_url = st.session_state.api.base_url
    new_url = st.text_input("Backend API URL", value=current_url)
    
    if st.button("Update API URL"):
        st.session_state.api = SentinelSightAPI(new_url)
        st.session_state.flash_success = f"✅ API URL updated to: {new_url}"
        st.rerun()
    
    st.markdown("---")
    
    st.subheader("System Information")
    
    try:
        health = st.session_state.api.health_check()
        st.json(health)
    except Exception as e:
        st.error(f"Cannot connect to backend: {str(e)}")
    
    st.markdown("---")
    
    st.subheader("About")
    st.markdown("""
    **SentinelSight** - AI-Powered Video Analytics Platform
    
    - Version: 1.0.0
    - Backend: FastAPI
    - AI Engine: YOLOv8n
    - Frontend: Streamlit
    
    © 2026 SentinelSight Project
    """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**SentinelSight v1.0.0**")
st.sidebar.markdown("AI-Powered Video Analytics")
