# Pre-trained Model Weights (Model Zoo)

Thư mục lưu trữ trọng số đã huấn luyện cho hai nhánh nhận thức cốt lõi của hệ thống **Traffic Context Representation**:

| Mô hình | Tệp trọng số | Kiến trúc | Dung lượng | Chỉ số kiểm định chính |
| :--- | :--- | :--- | :---: | :--- |
| **Object Detection** | `yolo_best.pt` | `YOLOv12-L` + `ByteTrack` | `51.15 MB` | **`74.54% mAP@50`** \| `38.97% mAP@50:95` \| `P: 78.31%` \| `R: 67.61%` |
| **Semantic Segmentation** | `segformer_best.pth` | `SegFormer-B2` (`MiT-B2`) | `104.48 MB` | **`76.58% mIoU`** (`76.30%` single-scale) \| **`84.79% Dice`** \| **`96.89% PA`** |

---

### Hướng Dẫn Đặt Tệp Trọng Số

1. Sao chép 2 tệp trọng số vào đúng đường dẫn:
   - `weights/yolo_best.pt`
   - `weights/segformer_best.pth`
2. Khởi chạy máy chủ Web Dashboard:
   ```powershell
   python src/web_server.py
   ```
   Module [`DrivingPerceptionPipeline`](../src/pipeline.py) sẽ tự động phát hiện GPU CUDA (chế độ `FP16`) và nạp đồng thời cả hai mô hình khi khởi động.
