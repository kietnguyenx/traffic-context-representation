# Pre-trained Model Weights (Model Zoo)

Thư mục lưu trữ trọng số đã huấn luyện cho **5 mô hình AI chuẩn hóa** trên hai nhánh nhận thức của hệ thống **Traffic Context Representation** (hỗ trợ **đổi nóng trực tiếp trên Web Dashboard**):

| Nhánh | Tệp trọng số | Kiến trúc | Tham số / Dung lượng | Chỉ số kiểm định cuối cùng |
| :--- | :--- | :--- | :---: | :--- |
| **Object Detection** | `yolo_best.pt` | `YOLOv12-L` + `ByteTrack` (`1088px`) | `26.39M` / `51.15 MB` | **`74.54% mAP@50`** (`74.41%` Native) \| `38.97% mAP@50:95` \| `P: 78.31%` \| `R: 67.61%` |
| **Object Detection** | `yolo26l_best.pt` | `YOLO26-L` (NMS-free) + `ByteTrack` (`1088px`) | `26.18M` / `50.62 MB` | **`77.88% mAP@50`** (`77.74%` Native) \| `41.65% mAP@50:95` \| `P: 79.48%` \| `R: 71.83%` |
| **Semantic Segmentation** | `segformer_b1_best.pth` | `SegFormer-B1` (`MiT-B1`, `1024×576` PNG) | `13.7M` / `52.26 MB` | **`75.92% mIoU`** (`76.15%` +TTA) \| `84.24% Dice` \| `96.86% PA` |
| **Semantic Segmentation** | `segformer_best.pth` | `SegFormer-B2` (`MiT-B2`, `1024×576` PNG) | `27.4M` / `104.48 MB` | **`76.90% mIoU`** (`77.09%` +TTA) \| `85.03% Dice` \| `97.05% PA` |
| **Semantic Segmentation** | `segformer_b3_best.pth` | `SegFormer-B3` (`MiT-B3`, `1024×576` PNG) | `47.3M` / `180.41 MB` | **`77.10% mIoU`** (`77.31%` +TTA) \| `85.21% Dice` \| `97.07% PA` |

---

### Hướng Dẫn Đặt Tệp Trọng Số

1. Sao chép các tệp trọng số vào đúng thư mục `weights/`:
   - Nhánh phát hiện đối tượng: `weights/yolo_best.pt` (`YOLOv12-L`), `weights/yolo26l_best.pt` (`YOLO26-L`)
   - Nhánh phân đoạn ngữ nghĩa: `weights/segformer_b1_best.pth` (`MiT-B1`), `weights/segformer_best.pth` (`MiT-B2`), `weights/segformer_b3_best.pth` (`MiT-B3`)
2. Khởi chạy máy chủ Web Dashboard:
   ```powershell
   python src/web_server.py
   ```
   Module [`DrivingPerceptionPipeline`](../src/pipeline.py) sẽ tự động phát hiện GPU CUDA (chế độ `FP16`), quét danh mục trọng số trong `weights/`, và cho phép **chuyển đổi nóng (hot-swap)** giữa cả 5 mô hình ngay trên thanh tiêu đề Web Dashboard (tự động giải phóng VRAM cũ khi chuyển mô hình).
