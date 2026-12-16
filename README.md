# Traffic Context Representation System

Hệ thống nhận thức đa nhiệm (**Multi-Task Perception**) và biểu diễn ngữ cảnh giao thông thời gian thực (**Real-Time Traffic Context Representation**) trên video hành trình, tích hợp phát hiện – bám vết đa đối tượng, phân đoạn ngữ nghĩa mặt đường – vạch phân làn, nhận diện điều kiện thời tiết/ánh sáng và suy luận cảnh báo an toàn trên giao diện Web Dashboard tốc độ cao.

> **Đề tài:** *"Phát triển mô hình học sâu đa nhiệm nhận diện và biểu diễn ngữ cảnh các nhân tố ảnh hưởng đến hoạt động giao thông trong video hành trình"*.

---

## 1. Kiến Trúc Hệ Thống (System Architecture)

Hệ thống vận hành theo kiến trúc **Decoupled Multi-Task Perception** kết hợp điều phối đan xen khung hình (**Interleaved Frame Scheduling**) và luồng xử lý bất đồng bộ 3 luồng (**Async Reader / GPU Inference / H.264 Writer + Binary WebSocket**):

```text
Dashcam Video Stream (FullHD / 4K)
       │
       ├──► [YOLOv12-L + ByteTrack (FP16)] ──► Bounding Boxes, Class ID, Track ID
       │        (Vehicle, Pedestrian, Traffic Light + HSV Signal State)
       │
       ├──► [SegFormer-B2 (MiT-B2, FP16)]  ──► Drivable Area Mask & Lane Marking Mask
       │
       ├──► [Optical Environment Sensor]   ──► Weather, Lighting & Lens Clarity
       │
       ▼
[Spatio-Temporal Traffic Context Engine]
  • Ground-Contact Lane Localization (Ego / Left / Right / Off-Road)
  • Drivable Corridor Verification & EMA Trajectory Smoothing
  • Relative Distance (Near / Mid / Far) & Smoothed Relative TTC
  • Multi-Level Risk Assessment & Safety Alerts (FCW / PCW / Signal / Weather)
       │
       ▼
[FastAPI + Binary WebSocket Dashboard (Port 8501)]
  • 4-Color Semantic HUD Video Stream + Exported Annotated MP4
  • Real-Time Telemetry Gauges & Structured English Context JSON Inspector
```

---

## 2. Kết Quả Thực Nghiệm (Quantitative Benchmarks)

### 2.1. Phát hiện đối tượng — `YOLOv12-Large`
- **Tập dữ liệu huấn luyện:** Hợp nhất **BDD100K** + **nuScenes** + **MS COCO 2017 (*Traffic Subset*)**, chuẩn hóa đồng nhất về 3 lớp mục tiêu (`0: Vehicle`, `1: Pedestrian`, `2: Traffic Light`).
- **Tập kiểm định (Validation):** **10,000+ khung hình chuẩn** từ tập Validation chính thức của **BDD100K + nuScenes**.

| Giai đoạn huấn luyện | Cấu hình chính | Precision | Recall | mAP@50 | mAP@50:95 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 1** | Joint Fine-tuning (`800px`) | `74.10%` | `59.37%` | `65.84%` | `32.72%` |
| **Stage 2** | Full `/100k/` Priority + `2× Moto` (`800/960px`) | `77.70%` | `65.81%` | `72.57%` | `37.57%` |
| **Stage 3** | High-Res `960px` + Traffic Light Booster | `78.28%` | `67.01%` | `74.15%` | `38.66%` |
| **Stage 4 (Final)** | **HD No-Mosaic Polish (`1088px`, `51.15 MB`)** | **`78.31%`** | **`67.61%`** | **`74.54%`** | **`38.97%`** |

- **Độ chính xác chi tiết từng lớp (`AP@50`):** `Vehicle`: **`83.60%`** | `Traffic Light`: **`70.28%`** | `Pedestrian`: **`69.36%`**.
- **Lưu ý cấu hình triển khai thời gian thực:** Bảng trên đo độ chính xác đỉnh ngoại tuyến (*Offline Peak*) tại `1088px`; khi triển khai trực tuyến trên Web Dashboard, hệ thống suy luận ở lưới `832×480` FP16 (`conf=0.18`, `iou=0.62`) kết hợp `ByteTrack` để cân bằng tối ưu giữa độ chính xác và tốc độ thời gian thực.

<p align="center">
  <img src="results/yolo12l_joint_bdd_nuscenes/results.png" width="56%" alt="YOLOv12-L Training Curves" />
  <img src="results/yolo12l_joint_bdd_nuscenes/BoxPR_curve.png" width="41%" alt="YOLOv12-L PR Curve" />
</p>

---

### 2.2. Phân đoạn ngữ nghĩa — `SegFormer-B2 (MiT-B2)`
- **Tập dữ liệu huấn luyện:** **70,000 ảnh BDD100K** (khởi tạo từ trọng số `Cityscapes 1024×1024`, tối ưu bằng hàm mất mát kết hợp **Asymmetric Tversky + Lovász-Softmax IoU + Weighted Cross-Entropy + Model EMA** và hiệu chuẩn ngưỡng **Bayes Classifier-Bias Calibration**).
- **Tập kiểm định (Validation):** **2,000 ảnh BDD100K Validation** (mặt nạ vạch kẻ đường sử dụng `lane_dilate=2` để chuẩn hóa độ mảnh 1–2 px của nhãn gốc; hiệu chuẩn thiên vị đầu phân lớp *Classifier-Bias Calibration* cải thiện mIoU đơn tỷ lệ từ `75.05%` lên `76.30%`; khi triển khai Web thời gian thực chạy ở `768×432` FP16 không TTA):

| Giai đoạn huấn luyện | Độ phân giải | Pixel Acc (PA) | Drivable IoU / Dice | Lane IoU / Dice | Mean IoU (`mIoU`) | Mean Dice |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1** | `768×432` | `95.81%` | `83.33% / 90.91%` | `40.21% / 57.36%` | `73.23%` | `82.10%` |
| **Stage 2** | `896×504` | `96.34%` | `85.50% / 92.18%` | `40.91% / 58.06%` | `74.37%` | `82.86%` |
| **Stage 3 (Single-Scale)** | `960×544` | **`96.84%`** | **`86.58% / 92.81%`** | **`45.34% / 62.40%`** | **`76.30%`** | **`84.56%`** |
| **Stage 3 (+ Multi-Scale TTA)** | `960×544` | **`96.89%`** | **`86.74% / 92.90%`** | **`45.98% / 62.99%`** | **`76.58%`** | **`84.79%`** |

<p align="center">
  <img src="results/segformer_b2_bdd100k/training_curves.png" width="95%" alt="SegFormer-B2 Training Curves" />
</p>

---

### 2.3. Biểu diễn ngữ cảnh & Hiệu năng thời gian thực — `Traffic Context Engine`
- **Tập kiểm thử thực tế:** **11 video hành trình FullHD / 2K / 4K** (`1,650 khung hình`), bao phủ đủ 4 trạng thái thời tiết/ánh sáng thực tế (*Nắng ráo, Mưa bão / Đường ướt, Sương mù / Kính mờ, Ban đêm*), chạy End-to-End trên **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, FP16)** ở chế độ đan xen (`det_interval=2, seg_interval=6`):

| Thành phần trong Pipeline | Độ trễ TB phân bổ (ms/frame) | Ghi chú thực thi & suy luận đơn lẻ |
| :--- | :---: | :--- |
| **YOLOv12-L + ByteTrack** (`832×480` FP16) | `21.65 ms` *(AC)* | Cấu hình `bytetrack_dashcam.yaml`, chạy nhịp chẵn `det_interval=2` (~`43 ms`/lần suy luận đơn) |
| **SegFormer-B2 (MiT-B2)** (`768×432` FP16) | `7.87 ms` *(AC)* | Chạy nhịp lẻ `seg_interval=6` (~`47 ms`/lần suy luận đơn), không trùng nhịp YOLO |
| **Traffic Context Engine** | **`1.053 ms`** *(3.22%)* | Đồ thị không-thời gian $G_t=(V_t, E_t)$, TTC vật lý $w/(dw/dt)$, làn xe & thời tiết quang học |
| **HUD Visualizer** | `2.17 ms` *(6.63%)* | Kết xuất 4 màu ngữ nghĩa & khử răng cưa vạch phân làn |
| **Tổng Compute End-to-End** | **`32.74 ms`** (**`30.5 FPS`**) | Đạt đỉnh **`37.4 – 42.4 FPS`** khi cắm nguồn AC (chi tiết `per-inference`, `p50/p95`, `decode`, `interval=1` & ablation xem tại `results/context_representation/FINAL_METRICS_SUMMARY.txt`) |

- **Lưu ý phương pháp đo:** Độ trễ theo từng thành phần ở bảng trên là giá trị phân bổ trung bình trên mỗi khung hình nhờ cơ chế lập lịch đan xen (*Interleaved Scheduling*, `det_interval=2, seg_interval=6`); khi chạy trên nguồn pin hoặc tắt cache (`interval=1`), tốc độ giảm tương ứng theo công suất GPU và chi phí giải mã video 4K. Xem log đo chi tiết (`p50/p95`, `per-inference`, `decode_ms`, `interval=1` và *SegFormer Ablation*) tại `results/context_representation/FINAL_METRICS_SUMMARY.txt`.
- **Phân bố ngữ cảnh thực tế (11 video):** Bao phủ đủ 4 điều kiện thời tiết (*Nắng ráo: 7, Ban đêm: 2, Mưa bão/Đường ướt: 1, Sương mù/Kính mờ: 1*), tỷ lệ phân làn `31.4% Ego Lane / 68.6% Side Lanes`.

<p align="center">
  <img src="results/context_representation/context_benchmark_charts.png" width="98%" alt="Traffic Context Representation Benchmark Charts" />
</p>

---

## 3. Cấu Trúc Mã Nguồn (Repository Structure)

```text
traffic-context-representation/
├── Dockerfile                          # Đóng gói container chạy FastAPI Web Server
├── docker-compose.yml                  # Cấu hình triển khai nhanh bằng Docker Compose
├── README.md                           # Tài liệu kỹ thuật tổng quan dự án
├── results/                            # Bảng số liệu CSV, cấu hình & biểu đồ thực nghiệm
│   ├── yolo12l_joint_bdd_nuscenes/     # Kết quả huấn luyện & PR/F1/Confusion Matrix YOLOv12-L
│   ├── segformer_b2_bdd100k/           # Kết quả huấn luyện & đường cong hội tụ SegFormer-B2
│   └── context_representation/         # Kết quả đo độ trễ & phân bố ngữ cảnh trên 11 video thực tế
├── weights/                            # Thư mục đặt trọng số mô hình (.pt / .pth)
│   └── README.md                       # Thông tin chi tiết Model Zoo & hướng dẫn đặt weight
└── src/
    ├── web_server.py                   # Entry-point khởi chạy FastAPI Server (cổng 8501)
    ├── pipeline.py                     # Điều phối đa nhiệm YOLOv12-L + ByteTrack + SegFormer-B2
    ├── context_engine.py               # Bộ suy luận ngữ cảnh không-thời gian & thời tiết quang học
    ├── benchmark_context.py            # Script đo hiệu năng End-to-End & thống kê ngữ cảnh thực tế
    ├── bytetrack_dashcam.yaml          # Cấu hình ByteTrack tối ưu riêng cho camera hành trình 30/60fps
    ├── requirements.txt                # Danh sách thư viện Python phụ thuộc
    ├── configs/
    │   └── data.yaml                   # Cấu hình 3 lớp đối tượng chuẩn hóa
    ├── datasets/                       # Bộ công cụ chuẩn hóa dữ liệu BDD100K & nuScenes
    ├── training/                       # Notebooks huấn luyện đa giai đoạn trên GPU T4 × 2
    ├── utils/
    │   ├── label_mapper.py             # Ánh xạ không gian nhãn thống nhất
    │   ├── segformer_loader.py         # Bộ nạp trọng số & suy luận SegFormer FP16 trên GPU
    │   └── visualizer.py               # Kết xuất đồ họa HUD 4 màu ngữ nghĩa trực quan
    └── web/                            # Kiến trúc Modular Web Backend (FastAPI) & Frontend (ES6)
        ├── app_factory.py              # Khởi tạo ứng dụng FastAPI & định tuyến tĩnh
        ├── state.py                    # Quản lý trạng thái phiên làm việc an toàn đa luồng
        ├── telemetry_service.py        # Chuẩn hóa Telemetry & Context JSON tiếng Anh thời gian thực
        ├── video_processor.py          # Luồng đọc/suy luận GPU/ghi video MP4 & WebSocket nhị phân
        ├── routes/                     # REST API (/api/*) & WebSocket (/ws/analyze)
        └── static/                     # Giao diện HTML5, 6 module CSS3 & 10 module ES6 JavaScript
```

---

## 4. Cài Đặt & Vận Hành (Quickstart)

### 4.1. Yêu cầu hệ thống
- **Python:** `3.10+` (khuyến nghị chạy cùng GPU NVIDIA hỗ trợ CUDA để đạt tốc độ thời gian thực `~26–30 FPS`).
- Đặt 2 tệp trọng số đã huấn luyện vào thư mục `weights/`:
  - `weights/yolo_best.pt` (`YOLOv12-L`, `51.15 MB`)
  - `weights/segformer_best.pth` (`SegFormer-B2`, `104.48 MB`)

### 4.2. Cài đặt môi trường
```powershell
# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt các gói phụ thuộc
pip install -r src/requirements.txt
```

### 4.3. Khởi chạy Web Dashboard
```powershell
python src/web_server.py
```
Mở trình duyệt truy cập: **`http://localhost:8501`**
- Tải lên video hành trình (`.mp4`, `.avi`, `.mov`, `.mkv`), bật/tắt trực tiếp từng lớp nhận thức (*Bounding Boxes, Drivable Area, Lane Markings, Spatial Links*), theo dõi đồng hồ Telemetry, kiểm tra Context JSON từng khung hình và tải xuống video MP4 đã kết xuất.

### 4.4. Chạy bằng Docker
```bash
docker compose up --build
```

---

## 5. Đặc Tả Biểu Diễn Ngữ Cảnh Đầu Ra (Context JSON Schema)

Mỗi khung hình được chuẩn hóa thành đối tượng JSON có cấu trúc phục vụ trực tiếp cho các tác vụ giám sát và hỗ trợ lái xe:

```json
{
  "frame": 120,
  "weather": "Clear / Dry Road",
  "environment": {
    "weather": "Clear / Dry Road",
    "camera_status": "Clear & Sharp",
    "lighting": "Daytime",
    "safety_margin": "Relative TTC Threshold 1.8s"
  },
  "summary": {
    "total_vehicles": 4,
    "total_pedestrians": 1,
    "pedestrians_on_road": 0,
    "traffic_light_ahead": true,
    "traffic_light_color": "Green",
    "traffic_light_distance": "Mid",
    "lane_change_caution": false,
    "critical_alert": false,
    "risk_level": "SAFE",
    "active_warnings_count": 1
  },
  "scene_graph": {
    "nodes": [
      { "id": "ego", "type": "EgoVehicle", "weather": "Clear / Dry Road", "ttc_threshold": 1.8 },
      { "id": "vehicle_3", "track_id": 3, "type": "Vehicle", "lane_position": "EGO_LANE", "distance": "MID", "risk_level": "LOW" }
    ],
    "edges": [
      { "source": "ego", "target": "vehicle_3", "relation": "EGO_LANE", "distance": "MID", "in_drivable": true, "ttc": 4.2, "is_cut_in": false, "risk_level": "LOW" }
    ]
  },
  "warnings": [
    "🟢 GREEN SIGNAL: Clear passage ahead."
  ],
  "objects": [
    {
      "id": 3,
      "class": "Vehicle",
      "bbox": [540, 310, 720, 490],
      "lane_position": "Ego Lane",
      "distance": "Mid",
      "in_drivable": true,
      "lane_entering": false,
      "traffic_light_color": null,
      "relative_ttc": 4.2,
      "risk_level": "Low",
      "motion_state": "Steady Cruise",
      "description": "[Vehicle #3] | Lane: Ego Lane | Dist: Mid | On Road: Yes | Rel. TTC: 4.2s | Risk: Low"
    }
  ]
}
```
