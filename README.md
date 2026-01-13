# SentinelSight 👁️
<img width="1885" height="969" alt="Screenshot 2026-01-13 200553" src="https://github.com/user-attachments/assets/888ac453-6120-40d2-afab-6e82db1475e4" />
<img width="1603" height="826" alt="Screenshot 2026-01-13 200608" src="https://github.com/user-attachments/assets/b027da9d-d01c-4653-a059-cc216ef5638a" />
<img width="1604" height="642" alt="Screenshot 2026-01-13 200626" src="https://github.com/user-attachments/assets/69266111-7e5e-43c2-a439-29448a79ad9e" />
<img width="1121" height="610" alt="Screenshot 2026-01-13 200648" src="https://github.com/user-attachments/assets/7a25e21f-3230-42f6-a99d-d14faeb7f068" />

**A Privacy-First, AI-Powered Video Analytics Platform**

SentinelSight is a secure, local-first video analytics solution that uses computer vision to detect intrusions and monitor loitering in real-time. Designed for privacy and ease of use, it processes all video streams locally using Docker, ensuring that **no data ever leaves your machine**.

---

## 🚀 Key Features

- **🛡️ Privacy First**: Fully local processing. No cloud dependencies, no telemetry.
- **🧠 Real-Time AI**: Uses **YOLOv8** for efficient object detection (People, Vehicles).
- **📹 Universal Compatibility**: Supports RTSP streams (IP Cameras) and local video files.
- **🚧 Smart Zoning**: Define custom polygon/rectangle zones for precise monitoring.
- **⚡ Rules Engine**:
  - **Intrusion Detection**: Instant alerts when objects enter restricted zones.
  - **Loitering Detection**: Track how long objects stay in a zone.
- **📊 Modern Dashboard**: User-friendly interface to manage cameras and view events.
- **🐳 Dockerized**: One-command deployment for the entire stack.

---

## 🛠️ Technology Stack

- **Backend**: Python 3.11, FastAPI, OpenCV, PyTorch, YOLOv8 (Ultralytics)
- **Frontend**: Streamlit (Python-based UI)
- **Database**: SQLite (with SQLAlchemy ORM)
- **Infrastructure**: Docker & Docker Compose
- **Architecture**: Microservices (Backend API + Frontend UI)

---

## 📥 Installation

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/SentinelSight.git
cd SentinelSight
```

### 2. Start the System
```bash
docker compose up -d
```
*Note: The first run will download necessary AI models and Docker images (approx. 500MB).*

### 3. Access the Dashboard
Open your browser and navigate to:
👉 **[http://localhost:8501](http://localhost:8501)**

---

## 📖 How to Use

### 1. Add a Camera
- Go to the **Cameras** page.
- Click **Add New Camera**.
- Enter a name and an **RTSP URL** (e.g., `rtsp://192.168.1.10:554/stream`).
- *For testing with a local file:*
  1. Mount your video file volume in `docker-compose.yml`.
  2. Use URL `file:///app/your_video.mp4`.

### 2. Configure Zones
- In the "Add Camera" form, define your detection zones using JSON.
- Example Full-Frame Zone:
  ```json
  [
    {
      "id": "zone1",
      "name": "Main Entrance",
      "type": "rectangle",
      "coordinates": [[0, 0], [1920, 1080]]
    }
  ]
  ```

### 3. Monitor Events
- Go to the **Events** page.
- View real-time alerts for Intrusion (entering zone) and Loitering (staying >10s).
- Filter events by camera, date, or type.

---

## 🔒 Security & Privacy

This project is hardened for security:
- **Localhost Only**: Services bind to `127.0.0.1`, preventing external network access.
- **No Root**: Containers run as non-privileged users where possible.
- **Data Isolation**: All database and image artifacts are stored in local Docker volumes.

---

## 📚 API Documentation

The backend exposes a full REST API.
---

## 🤝 Contributing

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

