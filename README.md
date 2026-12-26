# Traffic Context Representation System

Hệ thống nhận thức đa nhiệm (**Multi-Task Perception**) và biểu diễn ngữ cảnh giao thông thời gian thực (**Real-Time Traffic Context Representation**) trên video hành trình, tích hợp phát hiện – bám vết đa đối tượng, phân đoạn ngữ nghĩa mặt đường – vạch phân làn, nhận diện điều kiện thời tiết/ánh sáng và suy luận cảnh báo an toàn trên giao diện Web Dashboard tốc độ cao.

> **Đề tài:** *"Phát triển mô hình học sâu đa nhiệm nhận diện và biểu diễn ngữ cảnh các nhân tố ảnh hưởng đến hoạt động giao thông trong video hành trình"*.

---

## 1. Kiến Trúc Hệ Thống (System Architecture)

Hệ thống vận hành theo kiến trúc **Decoupled Multi-Task Perception** kết hợp điều phối đan xen khung hình (**Interleaved Frame Scheduling**) và luồng xử lý bất đồng bộ 3 luồng (**Async Reader / GPU Inference / H.264 Writer + Binary WebSocket**):

```text
Dashcam Video Stream (FullHD / 4K → 1280×720 HD)
       │
       ├──► [YOLOv12-L / YOLO26-L + ByteTrack (1088×608 FP16)] ──► Bounding Boxes, Class ID, Track ID
       │        (Vehicle, Pedestrian, Traffic Light + HSV Signal State)
       │
       ├──► [SegFormer MiT-B1 / B2 / B3 (1024×576 FP16)]       ──► Drivable Area Mask & Lane Marking Mask
       │
       ├──► [Optical Environment Sensor]                       ──► Weather, Lighting & Lens Clarity
       │
       ▼
[Spatio-Temporal Traffic Context Engine]
  • Ground-Contact Lane Localization (Ego / Left / Right / Off-Road)
  • Rider-on-Vehicle Separation & Multi-Traffic-Light Priority Arbitration
  • Drivable Corridor Verification & EMA Trajectory Smoothing
  • Relative Distance (Near / Mid / Far) & Smoothed Relative TTC
  • Multi-Level Risk Assessment & Safety Alerts (FCW / PCW / Signal / Weather)
       │
       ▼
[FastAPI + Binary WebSocket Dashboard (Port 8501)]
  • Live 5-Model Hot-Swap Selector (DET: YOLOv12-L / YOLO26-L | SEG: MiT-B1 / B2 / B3)
  • 4-Color Semantic HUD Video Stream + Exported Annotated MP4
  • Real-Time Telemetry Gauges & Structured English Context JSON Inspector
```

---

## 2. Kết Quả Thực Nghiệm (Quantitative Benchmarks)

### 2.1. Phát hiện đối tượng — So sánh `YOLOv12-L` vs `YOLO26-L` (`1088px`, 3 bộ dữ liệu)
- **Tập dữ liệu huấn luyện (công bằng tuyệt đối):** Hợp nhất **BDD100K (`/100k/`)** + **nuScenes** + **MS-COCO 2017 (*Street Traffic Subset*)**, chuẩn hóa đồng nhất về 3 lớp mục tiêu (`0: Vehicle`, `1: Pedestrian`, `2: Traffic Light`).
- **Tập kiểm định (Validation):** **10,058 khung hình chuẩn** từ tập Validation chính thức của **BDD100K + nuScenes**.

| Mô hình (`1088px`, 3 Data) | Tham số / Dung lượng | Precision | Recall | **mAP@50 (Peak)** | **mAP@50 (Native `1088`)** | **mAP@50–95** | Vehicle AP@50 | Pedestrian AP@50 | TrafficLight AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv12-L** *(Stage 4)* | `26.39M` / `51.15 MB` | `78.31%` | `67.61%` | **`74.54%`** | `74.41%` | `38.97%` | `83.60%` | `69.36%` | `70.28%` |
| **YOLO26-L** *(Stage 3, NMS-free)* | `26.18M` / `50.62 MB` | **`79.48%`** | **`71.83%`** | **`77.88%`** | **`77.74%`** | **`41.65%`** | **`85.41%`** | **`75.04%`** | **`72.77%`** |
| **Chênh lệch (`Δ`)** | `-0.21M` / `-0.53 MB` | **`+1.17%`** | **`+4.22%`** | **`+3.34%`** | **`+3.33%`** | **`+2.68%`** | **`+1.81%`** | **`+5.68%`** | **`+2.49%`** |

- **Triển khai trên Web Dashboard:** Suy luận trực tiếp ở độ phân giải cao **`1088×608` FP16** kết hợp `ByteTrack` (hỗ trợ đổi nóng giữa `YOLOv12-L` và `YOLO26-L`).

<p align="center">
  <img src="results/yolo12l_joint_bdd_nuscenes/results.png" width="48%" alt="YOLOv12-L Training Curves" />
  <img src="results/yolo26l_joint_bdd_nuscenes_coco/results.svg" width="48%" alt="YOLO26-L Training Curves" />
</p>

---

### 2.2. Phân đoạn ngữ nghĩa — So sánh `SegFormer MiT-B1 / B2 / B3` (`1024×576`, `STRICT PNG-MODE`)
- **Tập dữ liệu huấn luyện:** **70,000 ảnh BDD100K PNG chuẩn** (`sarthak0156/bdd100k-unified-yolop`), khởi tạo từ `Cityscapes 1024×1024`, huấn luyện Native DDP `2×T4` ở đúng chuẩn tỉ lệ vàng `16:9` **`1024×576`** với **Native-HD Multi-Scale Crop + Boundary-Boosted CE + Asymmetric Tversky + Full-Resolution Per-Image Lovász-Softmax + Differential Layer-wise AdamW + Model EMA + 2D Bayes Bias Calibration**.
- **Tập kiểm định (Validation):** **2,000 ảnh BDD100K PNG Validation cố định (`seed=42`)**, `lane_dilate=2` đồng nhất 100% giữa Train và Val:

| Mô hình (`1024×576` PNG) | Tham số / Dung lượng | Pixel Acc | **mIoU (Single)** | **mIoU (+TTA)** | Mean Dice | **Drivable IoU** | **Lane IoU** | **Lane Prec / Rec** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SegFormer-B1** *(Stage 3)* | `13.7M` / `52.3 MB` | `96.86%` | **`75.92%`** | **`76.15%`** | `84.24%` | `86.32%` | `44.55%` | `57.70% / 66.14%` |
| **SegFormer-B2** *(Stage 4)* | `27.4M` / `104.5 MB` | `97.05%` | **`76.90%`** | **`77.09%`** | `85.03%` | `87.18%` | `46.43%` | `59.60% / 67.76%` |
| **SegFormer-B3** *(Stage 3)* | `47.3M` / `180.4 MB` | `97.07%` | **`77.10%`** | **`77.31%`** | `85.21%` | `87.24%` | `46.99%` | `60.34% / 67.98%` |

<p align="center">
  <img src="results/segformer_b2_bdd100k/training_curves.png" width="95%" alt="SegFormer-B2 1024x576 Training Curves" />
</p>

### 2.3. So sánh 6 Tổ hợp Hệ thống (`DET 1088×608` + `SEG 1024×576` trên `RTX 4050 6 GB` FP16)

| Tổ hợp Hệ thống | Tổng Tham số / Trọng lượng | **mAP@50 (DET)** | **mIoU Single / +TTA (SEG)** | VRAM Đỉnh (`RTX 4050`) | Độ trễ Suy luận Kép (ms) | Định vị Cấu hình |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **YOLOv12-L + SegFormer-B1** | `40.1M` / `103.4 MB` | `74.54%` | `75.92% / 76.15%` | `510 MB` | `115.3 ms` | Baseline Nhẹ / Nhanh |
| **YOLOv12-L + SegFormer-B2** | `53.8M` / `155.6 MB` | `74.54%` | `76.90% / 77.09%` | `1,294 MB` | `156.7 ms` | Baseline Cân bằng |
| **YOLOv12-L + SegFormer-B3** | `73.7M` / `231.6 MB` | `74.54%` | `77.10% / 77.31%` | `1,332 MB` | `178.1 ms` | Baseline Phân đoạn cao |
| **YOLO26-L + SegFormer-B1** | `39.9M` / `102.9 MB` | **`77.88%`** | `75.92% / 76.15%` | `558 MB` | **`108.3 ms`** | Tối ưu Tốc độ + DET mạnh |
| **YOLO26-L + SegFormer-B2** | `53.6M` / `155.1 MB` | **`77.88%`** | `76.90% / 77.09%` | `1,340 MB` | `154.4 ms` | **Cân bằng Tối ưu (Khuyên dùng)** |
| **YOLO26-L + SegFormer-B3** | `73.5M` / `231.0 MB` | **`77.88%`** | **`77.10% / 77.31%`** | `1,326 MB` | `176.8 ms` | **Độ chính xác Cực đại (Ultra-Max)** |

---

### 2.4. Biểu diễn ngữ cảnh & Hiệu năng thời gian thực — `Traffic Context Engine` (`1280×720 HD`)
- **Tập kiểm thử thực tế:** **11 video hành trình FullHD / 2K / 4K** (`1,650 khung hình @ 1280×720 HD`), bao phủ đủ 4 trạng thái thời tiết/ánh sáng thực tế (*Nắng ráo, Mưa bão / Đường ướt, Sương mù / Kính mờ, Ban đêm*), chạy End-to-End với cấu hình chuẩn **`YOLO26-L (1088×608 FP16) + SegFormer-B2 (1024×576 FP16)`** trên **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)** ở chế độ đan xen (`det_interval=2, seg_interval=6`):

| Thành phần trong Pipeline (`1280×720 HD`) | Độ trễ TB phân bổ (ms/frame) | Ghi chú thực thi & suy luận đơn lẻ |
| :--- | :---: | :--- |
| **YOLO26-L + ByteTrack** (`1088×608` FP16) | `31.59 ms` | Kiến trúc NMS-free + `bytetrack_dashcam.yaml`, chạy nhịp chẵn `det_interval=2` (`63.15 ms`/lần suy luận đơn) |
| **SegFormer-B2 (MiT-B2)** (`1024×576` FP16) | `16.10 ms` | Chuẩn `16:9` độ phân giải cao, chạy nhịp lẻ `seg_interval=6` (`92.87 ms`/lần suy luận đơn), không trùng nhịp YOLO |
| **Traffic Context Engine** | **`3.375 ms`** *(5.70%)* | Đồ thị không-thời gian $G_t=(V_t, E_t)$, lọc `Rider`, TTC vật lý $w/(dw/dt)$, làn xe & thời tiết quang học |
| **HUD Visualizer** (`1280×720` HD) | `8.11 ms` *(13.70%)* | Kết xuất 4 màu ngữ nghĩa & khử răng cưa 2 tầng vạch phân làn trên khung HD |
| **Tổng Compute End-to-End** | **`59.18 ms`** (**`16.9 FPS`**) | Đạt **`18.9 – 21.6 FPS`** trên luồng cao tốc/ban đêm 4K; tăng tốc **`2.71×`** so với chế độ không đan xen `interval=1` (`160.48 ms / 6.2 FPS`) |

- **Đánh giá Ablation nhánh SegFormer (150 khung hình, `2,356` đối tượng):** Mặt nạ `SegFormer-B2 (1024×576)` tinh chỉnh lại vị trí làn đường cho **`24.1%` đối tượng (`568 / 2,356`)** so với hành lang hình học dự phòng và loại trừ chính xác **`87.7%` đối tượng ngoài lòng đường (`2,067 / 2,356`)** khỏi cảnh báo giả FCW/PCW.
- **Phân bố ngữ cảnh thực tế (11 video, `1,650` frames):** Trung bình **`8.26` phương tiện/frame** và **`2.24` người đi bộ thực/frame** (đã tách riêng `Rider` xe hai bánh); bao phủ đủ 4 điều kiện thời tiết (*Nắng ráo: 7, Ban đêm: 2, Mưa bão/Đường ướt: 1, Sương mù/Kính mờ: 1*), tỷ lệ phân làn `35.4% Ego Lane / 64.6% Side Lanes`, phân bố rủi ro `SAFE 45.7% | CAUTION 53.9% | DANGER 0.4%`. Chi tiết từng video xem tại [`results/context_representation/FINAL_METRICS_SUMMARY.txt`](results/context_representation/FINAL_METRICS_SUMMARY.txt).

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
│   ├── yolo12l_joint_bdd_nuscenes/     # Kết quả huấn luyện & biểu đồ YOLOv12-L (1088px)
│   ├── yolo26l_joint_bdd_nuscenes_coco/# Kết quả huấn luyện & biểu đồ YOLO26-L (1088px, 3 Data)
│   ├── segformer_b1_bdd100k/           # Kết quả huấn luyện & biểu đồ SegFormer-B1 (1024×576)
│   ├── segformer_b2_bdd100k/           # Kết quả huấn luyện & biểu đồ SegFormer-B2 (1024×576)
│   ├── segformer_b3_bdd100k/           # Kết quả huấn luyện & biểu đồ SegFormer-B3 (1024×576)
│   └── context_representation/         # Kết quả đo độ trễ & phân bố ngữ cảnh trên 11 video thực tế
├── weights/                            # Thư mục đặt trọng số mô hình (.pt / .pth)
│   └── README.md                       # Thông tin chi tiết Model Zoo & hướng dẫn đặt weight
└── src/
    ├── web_server.py                   # Entry-point khởi chạy FastAPI Server (cổng 8501)
    ├── pipeline.py                     # Điều phối đa nhiệm 5 mô hình (YOLOv12-L/YOLO26-L + ByteTrack + SegFormer B1/B2/B3)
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
- **Python:** `3.10+` (khuyến nghị chạy cùng GPU NVIDIA hỗ trợ CUDA để đạt tốc độ xử lý HD mượt mà `~17–22 FPS` ở cấu hình độ phân giải cực đại `1088×608` + `1024×576`).
- Đặt các tệp trọng số đã huấn luyện vào thư mục `weights/` (xem chi tiết tại [`weights/README.md`](weights/README.md)):
  - `weights/yolo_best.pt` (`YOLOv12-L`, `51.15 MB`) & `weights/yolo26l_best.pt` (`YOLO26-L`, `50.62 MB`)
  - `weights/segformer_b1_best.pth` (`SegFormer-B1`, `52.26 MB`), `weights/segformer_best.pth` (`SegFormer-B2`, `104.48 MB`) & `weights/segformer_b3_best.pth` (`SegFormer-B3`, `180.41 MB`)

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
    "camera_status": "Sharp (Clear)",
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
    "active_warnings_count": 1,
    "fps": 19.4
  },
  "scene_graph": {
    "nodes": [
      { "id": "ego", "type": "EgoVehicle", "weather": "Clear / Dry Road", "lighting": "Daytime", "ttc_threshold": 1.8 },
      { "id": "vehicle_3", "track_id": 3, "type": "Vehicle", "lane_position": "EGO_LANE", "distance": "MID", "in_drivable": true, "is_rider": false, "traffic_light_color": null, "risk_level": "LOW" }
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
      "is_rider": false,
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
