"""
Module Pipeline Nhận Thức Lái Xe Đa Nhiệm (Driving Perception Pipeline)
Tích hợp:
1. Object Detection & Tracking (YOLOv12 + ByteTrack)
2. Semantic Segmentation (SegFormer: Drivable Area & Lane Markings)
3. Suy luận ngữ cảnh giao thông (Traffic Context Representation Engine)
4. Trực quan hóa chuẩn HUD ADAS (Overlay Mask, Bounding Boxes, Alert Banners)

Tác giả: Thành viên 3 (Phụ trách Context Engine, Pipeline & Web Demo)
"""

import sys
import os
import gc
import time
import logging
from pathlib import Path
import cv2
import numpy as np

logger = logging.getLogger(__name__)

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Đảm bảo đường dẫn module luôn trỏ đúng
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

try:
    from src.context_engine import TrafficContextEngine
    from src.utils.segformer_loader import SegFormerWrapper
    from src.utils.visualizer import ADASVisualizer
except ImportError:
    from context_engine import TrafficContextEngine
    from utils.segformer_loader import SegFormerWrapper
    from utils.visualizer import ADASVisualizer


class DrivingPerceptionPipeline:
    def __init__(self, yolo_weights=None, segformer_weights=None, fps=30):
        """
        Khởi tạo Pipeline xử lý luồng nhận thức lái xe.
        
        Args:
            yolo_weights (str, optional): Đường dẫn tới file trọng số yolo_best.pt
            segformer_weights (str, optional): Đường dẫn tới file trọng số segformer_best.pth
            fps (int): Số khung hình trên giây của video
        """
        self.fps = fps
        self.engine = TrafficContextEngine(fps=fps)
        self.yolo_model = None
        self.yolo_weights_path = None
        self.segformer_wrapper = None
        self.segformer_weights_path = None
        self.use_mock_detection = False
        self.use_mock_segmentation = False
        self.last_masks = None
        self.last_detections = None
        self.last_det_was_fresh = False
        self.last_seg_was_fresh = False
        self._smooth_boxes = {}
        self.ema_fps = float(fps)
        self.visualizer = ADASVisualizer()
        self.tracker_cfg = str(Path(__file__).resolve().parent / "bytetrack_dashcam.yaml")
        try:
            import torch
            self.has_cuda = torch.cuda.is_available()
            if self.has_cuda:
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        except Exception:
            self.has_cuda = False
        self.device_target = 0 if self.has_cuda else "cpu"

        # Tự động quét tìm file trọng số mặc định (ưu tiên YOLO26-L 77.88% nếu có, tự động fallback về YOLOv12-L)
        resolved_yolo = yolo_weights or self._auto_find_weights(
            [
                "weights/yolo26l_best.pt", "src/weights/yolo26l_best.pt", "../weights/yolo26l_best.pt", "yolo26l_best.pt",
                "weights/yolo_best.pt", "src/weights/yolo_best.pt", "../weights/yolo_best.pt", "yolo_best.pt",
            ]
        )
        resolved_seg = segformer_weights or self._auto_find_weights(
            [
                "weights/segformer_best.pth", "weights/segformer_best.pt",
                "src/weights/segformer_best.pth", "src/weights/segformer_best.pt",
                "weights/segformer_model", "../weights/segformer_best.pth",
                "segformer_best.pth"
            ]
        )

        # 1. Nạp mô hình YOLO Detection & Tracking (Thành viên 1)
        self.load_yolo_weights(resolved_yolo)

        # 2. Nạp mô hình SegFormer Semantic Segmentation (Thành viên 2)
        self.load_segformer_weights(resolved_seg)

    @staticmethod
    def _auto_find_weights(candidate_paths):
        """Tự động tìm kiếm file trọng số theo danh sách ưu tiên"""
        project_root = Path(__file__).resolve().parent.parent
        for p in candidate_paths:
            # Kiểm tra đường dẫn tuyệt đối hoặc tương đối theo cwd
            if os.path.exists(p):
                return p
            # Kiểm tra theo thư mục gốc dự án
            root_p = project_root / p
            if root_p.exists():
                return str(root_p)
        return None

    def load_yolo_weights(self, weights_path):
        """Nạp hoặc đổi file trọng số YOLOv12"""
        if weights_path and os.path.exists(weights_path):
            try:
                from ultralytics import YOLO
                print(f"[Pipeline] Nạp trọng số YOLO từ: {weights_path}")
                self.yolo_model = YOLO(weights_path)
                try:
                    self.yolo_model.fuse()
                except Exception:
                    logger.debug("YOLO layer fusion skipped", exc_info=True)
                self.yolo_weights_path = weights_path
                self.use_mock_detection = False
                return True
            except Exception as e:
                logger.exception("Failed to load YOLO weights from %s", weights_path)
                print(f"[Pipeline] Lỗi nạp YOLO từ {weights_path}: {e}.")

        logger.warning(
            "YOLO weights not found (%s). Detection branch is inactive (returns empty detections).",
            weights_path,
        )
        print("[Pipeline] Chưa tìm thấy weights/yolo_best.pt -> Nhánh Detection chưa hoạt động (trả về rỗng).")
        self.yolo_model = None
        self.yolo_weights_path = None
        self.use_mock_detection = True
        return False

    def load_segformer_weights(self, weights_path):
        """Nạp hoặc đổi file trọng số SegFormer"""
        self.segformer_wrapper = SegFormerWrapper(weights_path=weights_path)
        if self.segformer_wrapper.is_loaded:
            self.segformer_weights_path = weights_path
            self.use_mock_segmentation = False
            print(f"[Pipeline] SegFormer đã kích hoạt từ: {weights_path}")
            return True
        else:
            self.segformer_weights_path = None
            self.use_mock_segmentation = True
            print("[Pipeline] Hoạt động ở chế độ Segmentation Synthetic Mock.")
            return False

    def _resolve_weights_dir(self):
        project_root = Path(__file__).resolve().parent.parent
        wdir = project_root / "weights"
        if wdir.is_dir():
            return wdir
        return Path("weights")

    def get_available_models(self):
        """Quét danh mục đầy đủ 5 mô hình chuẩn (YOLOv12-L, YOLO26-L, SegFormer B1/B2/B3) + trọng số mở rộng trong weights/."""
        wdir = self._resolve_weights_dir()
        existing_files = {}
        if wdir.is_dir():
            for p in sorted(wdir.iterdir()):
                if p.is_file() and p.suffix.lower() in (".pt", ".pth"):
                    existing_files[p.name.lower()] = str(p.resolve())

        cur_yolo_abs = str(Path(self.yolo_weights_path).resolve()) if self.yolo_weights_path and os.path.exists(self.yolo_weights_path) else None
        cur_seg_abs = str(Path(self.segformer_weights_path).resolve()) if self.segformer_weights_path and os.path.exists(self.segformer_weights_path) else None

        yolo_specs = [
            ("yolo12l", "YOLOv12-L", ["yolo_best.pt", "yolo12l_best.pt", "yolov12l_best.pt", "yolo12_best.pt"], "weights/yolo_best.pt"),
            ("yolo26l", "YOLO26-L", ["yolo26l_best.pt", "yolo26_best.pt", "yolov26l_best.pt"], "weights/yolo26l_best.pt"),
        ]
        seg_specs = [
            ("segformer_b1", "SegFormer MiT-B1", ["segformer_b1_best.pth", "segformer_b1.pth", "segformer_b1_best.pt"], "weights/segformer_b1_best.pth"),
            ("segformer_b2", "SegFormer MiT-B2", ["segformer_best.pth", "segformer_b2_best.pth", "segformer_b2.pth"], "weights/segformer_best.pth"),
            ("segformer_b3", "SegFormer MiT-B3", ["segformer_b3_best.pth", "segformer_b3.pth", "segformer_b3_best.pt"], "weights/segformer_b3_best.pth"),
        ]

        matched_files = set()
        yolo_options = []
        active_yolo_id = None
        for mid, label, cands, expected in yolo_specs:
            found_path = None
            for fname in cands:
                if fname.lower() in existing_files:
                    found_path = existing_files[fname.lower()]
                    matched_files.add(fname.lower())
                    break
            is_active = bool(found_path and cur_yolo_abs and os.path.normcase(found_path) == os.path.normcase(cur_yolo_abs))
            if is_active:
                active_yolo_id = mid
            yolo_options.append({
                "id": mid,
                "label": label,
                "available": found_path is not None,
                "expected_file": expected,
                "path": found_path,
                "active": is_active,
            })

        seg_options = []
        active_seg_id = None
        for mid, label, cands, expected in seg_specs:
            found_path = None
            for fname in cands:
                if fname.lower() in existing_files:
                    found_path = existing_files[fname.lower()]
                    matched_files.add(fname.lower())
                    break
            is_active = bool(found_path and cur_seg_abs and os.path.normcase(found_path) == os.path.normcase(cur_seg_abs))
            if is_active:
                active_seg_id = mid
            seg_options.append({
                "id": mid,
                "label": label,
                "available": found_path is not None,
                "expected_file": expected,
                "path": found_path,
                "active": is_active,
            })

        # Bổ sung tự động nếu có thêm file .pt / .pth tùy chỉnh khác trong weights/
        for low_name, full_path in existing_files.items():
            if low_name in matched_files:
                continue
            stem = Path(full_path).stem
            if low_name.endswith(".pt") and "segformer" not in low_name:
                mid = f"custom_yolo_{stem}"
                is_active = bool(cur_yolo_abs and os.path.normcase(full_path) == os.path.normcase(cur_yolo_abs))
                if is_active:
                    active_yolo_id = mid
                yolo_options.append({
                    "id": mid,
                    "label": stem,
                    "available": True,
                    "expected_file": f"weights/{Path(full_path).name}",
                    "path": full_path,
                    "active": is_active,
                })
            elif low_name.endswith(".pth") or "segformer" in low_name:
                mid = f"custom_seg_{stem}"
                is_active = bool(cur_seg_abs and os.path.normcase(full_path) == os.path.normcase(cur_seg_abs))
                if is_active:
                    active_seg_id = mid
                seg_options.append({
                    "id": mid,
                    "label": stem,
                    "available": True,
                    "expected_file": f"weights/{Path(full_path).name}",
                    "path": full_path,
                    "active": is_active,
                })

        return {
            "yolo_active_id": active_yolo_id,
            "yolo_options": yolo_options,
            "segformer_active_id": active_seg_id,
            "segformer_options": seg_options,
        }

    def _release_cuda_cache(self):
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def switch_yolo_model(self, model_id: str):
        """Đổi nóng mô hình YOLO trên GPU an toàn, tự động giải phóng VRAM cũ trước khi nạp mới."""
        catalog = self.get_available_models()
        target = next((o for o in catalog["yolo_options"] if o["id"] == model_id), None)
        if target is None:
            return False, f"Unknown YOLO model '{model_id}'."
        if not target["available"] or not target["path"]:
            return False, f"Weight file not found for {target['label']}. Place {target['expected_file']} in weights/."
        if target["active"]:
            return True, f"{target['label']} is already active."

        old_path = self.yolo_weights_path
        self.yolo_model = None
        self._release_cuda_cache()
        ok = self.load_yolo_weights(target["path"])
        if not ok and old_path and os.path.exists(old_path):
            self.load_yolo_weights(old_path)
            return False, f"Failed to load {target['label']}; reverted to previous weights."
        self.reset()
        return ok, f"Switched Detector to {target['label']}."

    def switch_segformer_model(self, model_id: str):
        """Đổi nóng mô hình SegFormer (MiT-B1/B2/B3) trên GPU an toàn, tự động giải phóng VRAM cũ."""
        catalog = self.get_available_models()
        target = next((o for o in catalog["segformer_options"] if o["id"] == model_id), None)
        if target is None:
            return False, f"Unknown SegFormer model '{model_id}'."
        if not target["available"] or not target["path"]:
            return False, f"Weight file not found for {target['label']}. Place {target['expected_file']} in weights/."
        if target["active"]:
            return True, f"{target['label']} is already active."

        old_path = self.segformer_weights_path
        self.segformer_wrapper = None
        self._release_cuda_cache()
        ok = self.load_segformer_weights(target["path"])
        if not ok and old_path and os.path.exists(old_path):
            self.load_segformer_weights(old_path)
            return False, f"Failed to load {target['label']}; reverted to previous weights."
        self.reset()
        return ok, f"Switched Segmenter to {target['label']}."

    def get_model_status(self):
        """Trả về tình trạng kết nối và danh mục đầy đủ của cả 2 nhánh mô hình AI"""
        yolo_live = (self.yolo_model is not None) and (not self.use_mock_detection)
        seg_live = (self.segformer_wrapper is not None) and self.segformer_wrapper.is_loaded
        seg_backbone = getattr(self.segformer_wrapper, "backbone_name", "SegFormer") if seg_live else "SegFormer"
        catalog = self.get_available_models()

        yolo_name = "YOLOv12-L"
        if catalog["yolo_active_id"]:
            active_opt = next((o for o in catalog["yolo_options"] if o["id"] == catalog["yolo_active_id"]), None)
            if active_opt:
                yolo_name = active_opt["label"]
        elif yolo_live and self.yolo_weights_path:
            wp_low = os.path.basename(self.yolo_weights_path).lower()
            if "26" in wp_low:
                yolo_name = "YOLO26-L"

        return {
            "yolo": {
                "loaded": yolo_live,
                "name": yolo_name,
                "active_id": catalog["yolo_active_id"],
                "options": [
                    {k: v for k, v in opt.items() if k != "path"}
                    for opt in catalog["yolo_options"]
                ],
                "weights": self.yolo_weights_path if yolo_live else "Chưa có trọng số",
                "mode": f"Live ({yolo_name} + ByteTrack)" if yolo_live else "Synthetic Mock (Giả lập BBox)"
            },
            "segformer": {
                "loaded": seg_live,
                "backbone": seg_backbone,
                "active_id": catalog["segformer_active_id"],
                "options": [
                    {k: v for k, v in opt.items() if k != "path"}
                    for opt in catalog["segformer_options"]
                ],
                "weights": self.segformer_weights_path if seg_live else "Chưa có trọng số",
                "mode": f"Live ({seg_backbone})" if seg_live else "Synthetic Mock (Mặt nạ hình học)"
            }
        }

    def reset(self):
        """Đặt lại trạng thái của pipeline khi bắt đầu video mới"""
        self.engine = TrafficContextEngine(fps=self.fps)
        self.last_masks = None
        self.last_detections = None
        self._smooth_boxes.clear()
        self.ema_fps = float(self.fps)
        self._buffer_shape = None
        if self.yolo_model is not None and getattr(self.yolo_model, "predictor", None) is not None:
            for trk in getattr(self.yolo_model.predictor, "trackers", []):
                if hasattr(trk, "reset"):
                    trk.reset()
        if self.segformer_wrapper and hasattr(self.segformer_wrapper, "reset"):
            self.segformer_wrapper.reset()

    def _detect_and_track(self, frame, frame_idx, det_interval=2):
        """Chạy YOLO + ByteTrack với Interleaved Caching (lịch trình đan xen không trùng nhịp SegFormer)"""
        # Tái sử dụng kết quả nhận diện ở frame lẻ nếu bật det_interval > 1
        if self.last_detections is not None and det_interval > 1 and (frame_idx % det_interval != 0):
            self.last_det_was_fresh = False
            return self.last_detections

        self.last_det_was_fresh = True
        detections = []

        if self.yolo_model and not self.use_mock_detection:
            try:
                h_orig, w_orig = frame.shape[:2]
                
                # Độ phân giải cao 16:9 chuẩn Stage-4 (1088x608, chia hết cho 32 + FP16 Tensor Cores) để bắt vật thể xa/nhỏ chuẩn sát tối đa
                det_w, det_h = 1088, 608
                f_det = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
                scale_x = w_orig / float(det_w)
                scale_y = h_orig / float(det_h)

                tracker_path = self.tracker_cfg if os.path.exists(self.tracker_cfg) else "bytetrack.yaml"
                track_kwargs = dict(
                    persist=True,
                    tracker=tracker_path,
                    conf=0.18,
                    iou=0.62,
                    agnostic_nms=False,
                    imgsz=(det_h, det_w),
                    verbose=False,
                    device=self.device_target,
                )
                if self.has_cuda:
                    # Ultralytics >= 8.4 dùng quantize=16 thay cho half=True; tự động fallback sang half=True nếu bản cũ hơn
                    track_kwargs["quantize"] = 16
                try:
                    results = self.yolo_model.track(f_det, **track_kwargs)[0]
                except (TypeError, SyntaxError, ValueError):
                    if "quantize" in track_kwargs:
                        track_kwargs.pop("quantize", None)
                        track_kwargs["half"] = True
                        results = self.yolo_model.track(f_det, **track_kwargs)[0]
                    else:
                        raise

                raw_candidates = []
                seen_tids = set()
                names = results.names

                if results.boxes is not None and len(results.boxes) > 0:
                    boxes = results.boxes.xyxy.cpu().numpy()
                    classes = results.boxes.cls.int().cpu().numpy()
                    confs = results.boxes.conf.cpu().numpy()
                    has_ids = results.boxes.id is not None
                    track_ids = (
                        results.boxes.id.int().cpu().numpy()
                        if has_ids
                        else np.arange(len(boxes))
                    )
                    for box, track_id, cls_id, conf_val in zip(boxes, track_ids, classes, confs):
                        tid_i = int(track_id)
                        seen_tids.add(tid_i)
                        raw_candidates.append((box, tid_i, int(cls_id), float(conf_val), has_ids))

                # Khôi phục tức thì các đối tượng RẤT RÕ (score >= 0.36) mới xuất hiện ở frame đầu tiên
                # (Tránh bị ByteTrack giấu ở trạng thái unconfirmed và mất dấu khi xe chạy nhanh trên dashcam 60fps)
                try:
                    trackers_list = getattr(getattr(self.yolo_model, "predictor", None), "trackers", None)
                    if trackers_list:
                        bt = trackers_list[0]
                        cur_fid = getattr(bt, "frame_id", -1)
                        for st in getattr(bt, "tracked_stracks", []):
                            if (not getattr(st, "is_activated", True)) and getattr(st, "frame_id", -2) == cur_fid:
                                st_score = float(getattr(st, "score", 0.0))
                                st_tid = int(getattr(st, "track_id", -1))
                                if st_score >= 0.36 and st_tid >= 0 and st_tid not in seen_tids:
                                    st.is_activated = True
                                    seen_tids.add(st_tid)
                                    raw_candidates.append((st.xyxy, st_tid, int(st.cls), st_score, False))
                except Exception:
                    logger.debug("ByteTrack unconfirmed strack activation skipped", exc_info=True)

                if raw_candidates:
                    for box, track_id, cls_id, conf_val, is_confirmed_track in raw_candidates:
                        raw_class_name = str(names.get(cls_id, cls_id))
                        raw_lower = raw_class_name.lower()
                        
                        # Chuẩn hóa tên lớp về đúng chuẩn đề tài: Vehicle, Pedestrian, Traffic Light
                        mapped_class = "Vehicle"
                        if any(k in raw_lower for k in ["pedestrian", "person", "rider", "walker", "bicycle", "bike"]):
                            mapped_class = "Pedestrian"
                        elif any(k in raw_lower for k in ["traffic light", "traffic_light", "light", "signal"]):
                            mapped_class = "Traffic Light"
                        elif any(k in raw_lower for k in ["car", "bus", "truck", "van", "motorcycle", "motor", "vehicle"]):
                            mapped_class = "Vehicle"
                        elif cls_id == 0:
                            mapped_class = "Vehicle"
                        elif cls_id == 1:
                            mapped_class = "Pedestrian"
                        elif cls_id == 2:
                            mapped_class = "Traffic Light"

                        # Giữ trọn các track đã được ByteTrack xác nhận bám vết (từ 0.14) để không chớp tắt hộp bao;
                        # với đối tượng mới chưa qua lịch sử bám vết thì giữ ngưỡng chuẩn (0.20 - 0.22) chống nhiễu
                        if is_confirmed_track:
                            min_conf = 0.14
                        else:
                            min_conf = 0.22 if mapped_class == "Vehicle" else 0.20
                        if float(conf_val) < min_conf:
                            continue

                        # Khôi phục tọa độ chính xác về độ phân giải gốc của video
                        bx1 = int(box[0] * scale_x)
                        by1 = int(box[1] * scale_y)
                        bx2 = int(box[2] * scale_x)
                        by2 = int(box[3] * scale_y)

                        # Lọc nhiễu hình học không gian (Plausibility Filter) hỗ trợ cả đèn cột đứng và đèn treo ngang (quốc tế & Việt Nam)
                        bw = bx2 - bx1
                        bh = by2 - by1
                        if mapped_class == "Traffic Light":
                            aspect = bw / max(1, bh)
                            if aspect < 0.20 or aspect > 3.40 or (bh > h_orig * 0.18) or (bw > w_orig * 0.14):
                                continue
                            if by1 > h_orig * 0.68 or by2 < h_orig * 0.03:
                                continue

                        # Làm mượt nhẹ 4 cạnh BBox theo track_id (EMA alpha=0.68) giúp khung bám xe êm ru, hết rung viền
                        tid_int = int(track_id)
                        if mapped_class != "Traffic Light":
                            prev_b = self._smooth_boxes.get(tid_int)
                            if prev_b is not None:
                                a = 0.68
                                bx1 = int(a * bx1 + (1.0 - a) * prev_b[0])
                                by1 = int(a * by1 + (1.0 - a) * prev_b[1])
                                bx2 = int(a * bx2 + (1.0 - a) * prev_b[2])
                                by2 = int(a * by2 + (1.0 - a) * prev_b[3])
                            self._smooth_boxes[tid_int] = (bx1, by1, bx2, by2)

                        detections.append({
                            "id": tid_int,
                            "class": mapped_class,
                            "bbox": [bx1, by1, bx2, by2],
                            "_conf": float(conf_val),
                        })

                    # Lọc bỏ bóng phản chiếu nhỏ bên trong cửa kính xe lớn ở cự ly gần (Containment Filter)
                    if len(detections) > 1:
                        filtered_dets = []
                        for i, d_in in enumerate(detections):
                            keep_d = True
                            if d_in["class"] == "Vehicle" and d_in.get("_conf", 1.0) < 0.48:
                                ax1, ay1, ax2, ay2 = d_in["bbox"]
                                a_area = max(1, (ax2 - ax1) * (ay2 - ay1))
                                for j, d_out in enumerate(detections):
                                    if i == j or d_out["class"] != "Vehicle":
                                        continue
                                    ox1, oy1, ox2, oy2 = d_out["bbox"]
                                    o_area = max(1, (ox2 - ox1) * (oy2 - oy1))
                                    if o_area >= a_area * 4.0:
                                        ix1, iy1 = max(ax1, ox1), max(ay1, oy1)
                                        ix2, iy2 = min(ax2, ox2), min(ay2, oy2)
                                        if ix2 > ix1 and iy2 > iy1:
                                            inter = (ix2 - ix1) * (iy2 - iy1)
                                            if (inter / float(a_area)) >= 0.88:
                                                keep_d = False
                                                break
                            if keep_d:
                                d_in.pop("_conf", None)
                                filtered_dets.append(d_in)
                        detections = filtered_dets
                    else:
                        for d_in in detections:
                            d_in.pop("_conf", None)

                    # Dọn bộ nhớ cache BBox cho các ID đã rời khỏi khung hình
                    if len(self._smooth_boxes) > 120:
                        active_ids = {d["id"] for d in detections}
                        self._smooth_boxes = {k: v for k, v in self._smooth_boxes.items() if k in active_ids}
            except Exception:
                logger.exception("YOLO detection & tracking failed on frame %d", frame_idx)
                detections = []

        self.last_detections = [dict(d) for d in detections]
        return detections

    def _segment_scene(self, frame, frame_idx=0, seg_interval=6):
        """Chạy SegFormer đan xen ở nhịp lẻ (frame_idx % seg_interval == 1) để không đụng độ YOLO ở nhịp chẵn"""
        h, w = frame.shape[:2]
        if self.segformer_wrapper and self.segformer_wrapper.is_loaded:
            # Đan xen: Chạy SegFormer ở frame 0 hoặc các frame lẻ (1, 5, 9...) để triệt tiêu độ trễ đỉnh (frame spike)
            if self.last_masks is None or (seg_interval <= 1) or (frame_idx % seg_interval == 1):
                self.last_seg_was_fresh = True
                self.last_masks = self.segformer_wrapper.predict(frame)
            else:
                self.last_seg_was_fresh = False
            return self.last_masks
        self.last_seg_was_fresh = False
        empty = np.zeros((h, w), dtype=np.uint8)
        return {"drivable": empty, "lane": empty, "lane_core": empty, "raw_pred": None}

    def draw_hud_visuals(self, frame, detections, masks, context_log, 
                         show_masks=True, show_lanes=True, show_boxes=True, 
                         show_graph=True, show_hud=True):
        """
        Ủy quyền trực quan hóa cho ADASVisualizer (Clean Architecture - View Layer).
        """
        return self.visualizer.draw_hud_visuals(
            frame=frame,
            detections=detections,
            masks=masks,
            context_log=context_log,
            show_masks=show_masks,
            show_lanes=show_lanes,
            show_boxes=show_boxes,
            show_graph=show_graph,
            show_hud=show_hud
        )

    def run_inference(self, frame, frame_idx=0, weather="Nang rao", 
                      show_masks=True, show_lanes=True, show_boxes=True, 
                      show_graph=True, show_hud=True,
                      seg_interval=6, det_interval=2):
        """
        Thực hiện toàn bộ luồng nhận thức trên 1 frame:
        Frame -> Detection & Tracking -> Segmentation -> Context Engine -> HUD Visualized Frame + JSON Log
        
        Args:
            frame (np.ndarray): Khung hình ảnh gốc (BGR từ OpenCV)
            frame_idx (int): Thứ tự frame trong video
            weather (str): Điều kiện thời tiết
            seg_interval (int): Khoảng cách frame cập nhật SegFormer (Mask Caching)
            det_interval (int): Khoảng cách frame cập nhật YOLO (Interleaved Scheduling)
            
        Returns:
            tuple: (annotated_frame, context_log)
        """
        start_time = time.time()
        h, w = frame.shape[:2]

        # 1. Phát hiện & Bám vết đối tượng (YOLO + ByteTrack ở nhịp chẵn)
        detections = self._detect_and_track(frame, frame_idx, det_interval=det_interval)

        # 2. Phân đoạn ngữ nghĩa làn đường & vùng di chuyển (SegFormer ở nhịp lẻ)
        masks = self._segment_scene(frame, frame_idx=frame_idx, seg_interval=seg_interval)

        # 3. Suy luận ngữ cảnh giao thông (Traffic Context Representation Engine)
        context_log = self.engine.process_frame(
            detections=detections,
            masks=masks,
            weather_label=weather,
            frame_idx=frame_idx,
            frame_shape=(h, w),
            raw_frame=frame,
            is_fresh_detection=self.last_det_was_fresh,
        )

        # 4. Trực quan hóa hình ảnh giao diện ADAS
        annotated_frame = self.draw_hud_visuals(
            frame=frame,
            detections=detections,
            masks=masks,
            context_log=context_log,
            show_masks=show_masks,
            show_lanes=show_lanes,
            show_boxes=show_boxes,
            show_graph=show_graph,
            show_hud=show_hud
        )

        elapsed = time.time() - start_time
        fps_realtime = 1.0 / elapsed if elapsed > 0 else self.fps
        self.ema_fps = 0.85 * self.ema_fps + 0.15 * min(fps_realtime, 120.0)
        context_log["summary"]["fps"] = round(self.ema_fps, 1)

        return annotated_frame, context_log
