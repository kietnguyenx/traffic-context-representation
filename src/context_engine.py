"""
Module Suy Luận Ngữ Cảnh Giao Thông (Traffic Context Representation Engine)

Nhận diện và biểu diễn ngữ cảnh các nhân tố ảnh hưởng đến hoạt động giao thông.

"""

import logging
from enum import Enum
import numpy as np
import cv2

logger = logging.getLogger(__name__)


class LanePosition(str, Enum):
    EGO_LANE = "EGO_LANE"
    LEFT_LANE = "LEFT_LANE"
    RIGHT_LANE = "RIGHT_LANE"
    OFF_ROAD = "OFF_ROAD"
    OUT_OF_FRAME = "OUT_OF_FRAME"


class DistanceTier(str, Enum):
    NEAR = "NEAR"
    MID = "MID"
    FAR = "FAR"


class ObjectRisk(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class OverallRisk(str, Enum):
    SAFE = "SAFE"
    CAUTION = "CAUTION"
    DANGER = "DANGER"


class VehicleTrajectoryTracker:
    """
    Bộ theo dõi chuyển động không-thời gian (Spatio-Temporal Tracker)
    - Quản lý lịch sử tọa độ và bề rộng BBox trên các khung hình detection mới (fresh frames)
    - Ước lượng vận tốc tương đối chuẩn hóa theo kích thước khung hình & dt
    - Tính TTC theo công thức vật lý chính xác TTC = w / (dw/dt) bằng hồi quy tuyến tính trượt (0.5s - 1.0s)
    - Phát hiện xe chuyển từ làn bên vào làn chính (Lane Change Detection)
    - Tự động dọn dẹp các ID xe đã rời khỏi khung hình
    """

    def __init__(self, fps=30, max_history=25):
        self.fps = max(1.0, float(fps))
        self.max_history = max_history
        self.tracks = {}

    def reset(self):
        """Xóa sạch bộ đệm theo dõi khi nạp video mới"""
        self.tracks.clear()

    def update(
        self,
        track_id,
        bottom_center,
        bbox_width,
        lane_pos,
        distance,
        frame_idx,
        frame_shape,
        is_fresh_detection=True,
    ):
        """
        Cập nhật vị trí mới của vật thể và tính toán quỹ đạo / vận tốc / TTC.
        Chỉ cập nhật lịch sử và hồi quy TTC trên khung hình có detection mới (tránh nhiễu từ detection cache).
        """
        if track_id is None or track_id == -1:
            return {
                "trajectory": [],
                "predicted_trajectory": [],
                "velocity": {"vx": 0.0, "vy": 0.0, "speed": 0.0, "vx_norm": 0.0, "vy_norm": 0.0},
                "motion_state": "UNKNOWN",
                "is_cut_in": False,
                "cut_in_reason": "",
                "ttc": float("inf"),
            }

        h_f, w_f = max(1, int(frame_shape[0])), max(1, int(frame_shape[1]))
        x_curr, y_curr = float(bottom_center[0]), float(bottom_center[1])
        w_curr = max(1.0, float(bbox_width))

        # Dọn dẹp các track đã biến mất quá 30 frames (Garbage Collection)
        dead_ids = [
            tid for tid, tdata in self.tracks.items()
            if frame_idx - tdata.get("last_frame", frame_idx) > 30
        ]
        for tid in dead_ids:
            del self.tracks[tid]

        if track_id not in self.tracks:
            self.tracks[track_id] = {
                "history": [(x_curr, y_curr, w_curr, frame_idx)],
                "vx": 0.0,
                "vy": 0.0,
                "vx_norm": 0.0,
                "vy_norm": 0.0,
                "last_frame": frame_idx,
                "last_lane": lane_pos,
                "motion_state": "TRACKING",
                "is_cut_in": False,
                "cut_in_reason": "",
                "ttc": float("inf"),
            }
            return {
                "trajectory": [(int(x_curr), int(y_curr))],
                "predicted_trajectory": [],
                "velocity": {"vx": 0.0, "vy": 0.0, "speed": 0.0, "vx_norm": 0.0, "vy_norm": 0.0},
                "motion_state": "TRACKING",
                "is_cut_in": False,
                "cut_in_reason": "",
                "ttc": float("inf"),
            }

        t_data = self.tracks[track_id]
        history = t_data["history"]

        # Nếu là khung hình tái sử dụng cache detection (det_interval > 1), giữ nguyên động học & TTC đã tính
        if not is_fresh_detection:
            t_data["last_frame"] = frame_idx
            return {
                "trajectory": [(int(pt[0]), int(pt[1])) for pt in history],
                "predicted_trajectory": [],
                "velocity": {
                    "vx": round(t_data["vx"], 1),
                    "vy": round(t_data["vy"], 1),
                    "speed": round(float(np.hypot(t_data["vx"], t_data["vy"])), 1),
                    "vx_norm": round(t_data["vx_norm"], 4),
                    "vy_norm": round(t_data["vy_norm"], 4),
                },
                "motion_state": t_data["motion_state"],
                "is_cut_in": t_data["is_cut_in"],
                "cut_in_reason": t_data["cut_in_reason"],
                "ttc": t_data["ttc"],
            }

        prev_x, prev_y, _prev_w, prev_f = history[-1]
        delta_f = max(1, frame_idx - prev_f)
        dt = delta_f / self.fps

        # 1. Tính toán vận tốc tức thời và làm mượt một tầng bằng EMA
        raw_vx = (x_curr - prev_x) / dt
        raw_vy = (y_curr - prev_y) / dt

        alpha_v = 0.35
        vx = alpha_v * raw_vx + (1.0 - alpha_v) * t_data["vx"]
        vy = alpha_v * raw_vy + (1.0 - alpha_v) * t_data["vy"]
        speed = float(np.hypot(vx, vy))
        vx_norm = vx / float(w_f)
        vy_norm = vy / float(h_f)

        t_data["vx"] = vx
        t_data["vy"] = vy
        t_data["vx_norm"] = vx_norm
        t_data["vy_norm"] = vy_norm
        t_data["last_frame"] = frame_idx

        history.append((x_curr, y_curr, w_curr, frame_idx))
        if len(history) > self.max_history:
            history.pop(0)

        # 2. Phân loại trạng thái động học với ngưỡng chuẩn hóa theo kích thước khung hình & dt
        if vy_norm > 0.075 and distance in (DistanceTier.NEAR, DistanceTier.MID):
            motion_state = "CLOSING_IN"
        elif vy_norm < -0.055:
            motion_state = "MOVING_AWAY"
        elif vx_norm > 0.035:
            motion_state = "SWERVING_RIGHT"
        elif vx_norm < -0.035:
            motion_state = "SWERVING_LEFT"
        else:
            motion_state = "CRUISING"
        t_data["motion_state"] = motion_state

        # 3. Phát hiện chuyển làn trực tiếp vào làn chính (Lane Change Detection)
        is_cut_in = False
        cut_in_reason = ""
        prev_lane = t_data.get("last_lane", lane_pos)
        if prev_lane in (LanePosition.LEFT_LANE, LanePosition.RIGHT_LANE) and lane_pos == LanePosition.EGO_LANE:
            if distance in (DistanceTier.NEAR, DistanceTier.MID):
                is_cut_in = True
                cut_in_reason = f"Vehicle #{track_id} entering ego lane from {prev_lane.value}"

        t_data["last_lane"] = lane_pos
        t_data["is_cut_in"] = is_cut_in
        t_data["cut_in_reason"] = cut_in_reason

        # 4. Ước lượng TTC vật lý bằng hồi quy tuyến tính chiều rộng BBox trên cửa sổ trượt 0.5s - 1.0s:
        #    Vì w ~ 1/Z => dw/dt = -w * (v_rel / Z) => TTC = w / (dw/dt) (tương đương 2*A / (dA/dt))
        ttc = float("inf")
        max_window_frames = max(6, int(round(1.0 * self.fps)))
        min_span_sec = 0.25
        win_pts = [pt for pt in history if (frame_idx - pt[3]) <= max_window_frames]
        if len(win_pts) >= 3:
            ts = np.array([(pt[3] - win_pts[0][3]) / self.fps for pt in win_pts], dtype=np.float64)
            ws = np.array([pt[2] for pt in win_pts], dtype=np.float64)
            span_sec = float(ts[-1] - ts[0])
            if span_sec >= min_span_sec:
                t_mean = float(np.mean(ts))
                w_mean = float(np.mean(ws))
                var_t = float(np.sum((ts - t_mean) ** 2))
                if var_t > 1e-6 and w_mean > 4.0:
                    dw_dt = float(np.sum((ts - t_mean) * (ws - w_mean)) / var_t)
                    rel_rate = dw_dt / w_curr
                    # Ngưỡng chống nhiễu: yêu cầu chiều rộng tăng ít nhất 4%/giây
                    if dw_dt > 0.0 and rel_rate >= 0.04:
                        ttc = float(w_curr / dw_dt)

        t_data["ttc"] = ttc
        trajectory_pts = [(int(pt[0]), int(pt[1])) for pt in history]

        return {
            "trajectory": trajectory_pts,
            "predicted_trajectory": [],
            "velocity": {
                "vx": round(vx, 1),
                "vy": round(vy, 1),
                "speed": round(speed, 1),
                "vx_norm": round(vx_norm, 4),
                "vy_norm": round(vy_norm, 4),
            },
            "motion_state": motion_state,
            "is_cut_in": is_cut_in,
            "cut_in_reason": cut_in_reason,
            "ttc": ttc,
        }


class TrafficContextEngine:
    """
    Bộ suy luận ngữ cảnh giao thông kết hợp đầu ra từ:
    - Object Detection + Tracking (YOLOv12 + ByteTrack): BBoxes, Class, Track ID
    - Semantic Segmentation (SegFormer): Mask Drivable Area & Lane Markings
    """

    def __init__(self, fps=30):
        self.fps = fps
        self.tracker = VehicleTrajectoryTracker(fps=fps, max_history=25)
        self._cached_env_info = None
        self._last_env_frame = -999
        self._cached_vp = (None, None)
        self._last_drivable_id = None

    def reset(self):
        """Đặt lại trạng thái các bộ đệm khi bắt đầu video mới"""
        self.tracker.reset()
        self._cached_env_info = None
        self._last_env_frame = -999
        self._cached_vp = (None, None)
        self._last_drivable_id = None

    def assess_environment_and_camera(self, frame=None, user_weather="Tu dong", frame_idx=0):
        """
        Đánh giá hoàn toàn tự động chất lượng thấu kính camera và điều kiện thời tiết/môi trường.
        Tối ưu hóa hiệu năng: Cache kết quả mỗi 30 frames (1 giây) và tính trên ảnh thu nhỏ 160x90.
        """
        if self._cached_env_info is not None and abs(frame_idx - self._last_env_frame) < 30:
            return self._cached_env_info

        blur_var = 180.0
        mean_bright = 128.0
        std_bright = 50.0
        is_rain = False
        is_fog = False

        if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
            try:
                small_f = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA) if frame.shape[1] > 200 else frame
                if len(small_f.shape) == 3:
                    gray = cv2.cvtColor(small_f, cv2.COLOR_BGR2GRAY)
                    hsv = cv2.cvtColor(small_f, cv2.COLOR_BGR2HSV)
                else:
                    gray = small_f
                    hsv = None

                gh, gw = gray.shape[:2]
                roi_center = gray[int(gh * 0.2):int(gh * 0.8), int(gw * 0.15):int(gw * 0.85)]
                blur_var = float(cv2.Laplacian(roi_center, cv2.CV_64F).var())
                mean_bright = float(np.mean(roi_center))
                std_bright = float(np.std(roi_center))

                # Phân tích mặt đường thực tế (loại trừ mũi xe/nắp capo ở 18% đáy khung hình) tìm phản xạ gương nước (Wet Road Specular)
                road_roi = gray[int(gh * 0.56):int(gh * 0.82), int(gw * 0.22):int(gw * 0.78)]
                road_p98 = float(np.percentile(road_roi, 98))
                road_p10 = float(np.percentile(road_roi, 10))
                road_std = float(np.std(road_roi))
                road_contrast = road_p98 - road_p10

                # Phân tích độ bão hòa màu vùng trời trung tâm & toàn cảnh (tránh tán cây hai bên rìa)
                if hsv is not None:
                    sky_roi_sat = hsv[0:int(gh * 0.35), int(gw * 0.25):int(gw * 0.75), 1]
                    scene_roi_sat = hsv[int(gh * 0.15):int(gh * 0.82), int(gw * 0.15):int(gw * 0.85), 1]
                    mean_sky_sat = float(np.mean(sky_roi_sat))
                    mean_scene_sat = float(np.mean(scene_roi_sat))
                else:
                    mean_sky_sat = 55.0
                    mean_scene_sat = 55.0

                # Nhận diện sương mù dày / mù quang học (tương phản toàn cục & độ bão hòa màu suy giảm mạnh do tán xạ khí quyển)
                if (std_bright < 36.0 and mean_scene_sat < 33.0 and mean_bright > 65.0) or \
                   (std_bright < 32.0 and blur_var < 70.0 and mean_bright > 65.0):
                    is_fog = True

                # Nhận diện mưa bão / đường ướt:
                # 1. Bầu trời âm u xám/trắng (sat thấp < 52) kèm mặt đường ướt phản chiếu ánh sáng mạnh (contrast > 145, std > 52)
                # 2. Hoặc bầu trời xám xịt âm u kèm giọt nước làm mờ kính chắn gió (blur_var < 95)
                if not is_fog and (
                    (mean_sky_sat < 52.0 and road_contrast > 145.0 and road_p98 > 195.0 and road_std > 52.0) or
                    (mean_sky_sat < 36.0 and 55.0 <= mean_bright <= 140.0 and blur_var < 95.0)
                ):
                    is_rain = True

            except Exception:
                logger.exception("Optical environment assessment failed on frame %d", frame_idx)

        # 1. Tình trạng vật lý của ống kính camera
        if blur_var < 55.0:
            camera_status = "Mo ro ret (Occlusion / Giot nuoc / Bui)"
            is_camera_compromised = True
        elif blur_var < 105.0:
            camera_status = "Hoi mo (Suong mu / Mua nho)"
            is_camera_compromised = True
        else:
            camera_status = "Sac net (Clear)"
            is_camera_compromised = False

        # 2. Điều kiện ánh sáng
        if mean_bright < 50.0:
            lighting_status = "Ban dem / Thieu sang"
        elif mean_bright > 215.0:
            lighting_status = "Choi sang / Nguoc nang"
        else:
            lighting_status = "Ban ngay"

        # 3. Phân định thời tiết: TỰ ĐỘNG HOÀN TOÀN TỪ CAMERA
        w_lower = str(user_weather).lower() if user_weather else "tu dong"
        if any(k in w_lower for k in ["tu dong", "tự động", "auto", "optical"]) or not user_weather:
            if lighting_status == "Ban dem / Thieu sang":
                weather_final = "Ban đêm"
            elif is_rain:
                weather_final = "Mưa bão / Đường ướt"
            elif is_camera_compromised or is_fog:
                weather_final = "Sương mù / Kính mờ"
            else:
                weather_final = "Nắng ráo"
        else:
            weather_final = user_weather

        # 4. Điều chỉnh ngưỡng cảnh báo tương đối theo điều kiện thời tiết (hỗ trợ cả tiếng Việt có dấu & không dấu)
        wf_lower = weather_final.lower()
        if any(k in wf_lower for k in ["mưa", "bão", "ướt", "mua", "bao", "rain", "storm", "wet"]):
            ttc_threshold = 3.2
            weather_advisory = "Thời tiết mưa / đường ướt - Tăng khoảng cách an toàn"
        elif any(k in wf_lower for k in ["sương", "kính mờ", "suong", "fog", "cam mo", "mist"]):
            ttc_threshold = 2.9
            weather_advisory = "Tầm nhìn hạn chế do sương mù/kính mờ - Giảm tốc độ"
        elif any(k in wf_lower for k in ["đêm", "tối", "dem", "night", "toi"]):
            ttc_threshold = 2.4
            weather_advisory = "Thiếu sáng ban đêm - Tăng cường quan sát"
        else:
            ttc_threshold = 1.8
            weather_advisory = "Điều kiện thời tiết bình thường"

        res_env = {
            "weather": weather_final,
            "camera_status": camera_status,
            "is_camera_compromised": is_camera_compromised,
            "blur_variance": round(blur_var, 1),
            "lighting": lighting_status,
            "brightness": round(mean_bright, 1),
            "ttc_threshold": ttc_threshold,
            "advisory": weather_advisory
        }
        self._cached_env_info = res_env
        self._last_env_frame = frame_idx
        return res_env

    def detect_traffic_light_color(self, frame, bbox):
        """
        Phân tích vùng quan tâm (ROI) của đèn giao thông trong không gian màu HSV
        để xác định trạng thái tín hiệu: RED (Dừng), YELLOW (Giảm tốc), GREEN (Được đi).
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return "Unknown"

        h_f, w_f = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, min(w_f - 1, x1))
        y1 = max(0, min(h_f - 1, y1))
        x2 = max(0, min(w_f, x2))
        y2 = max(0, min(h_f, y2))

        bw = x2 - x1
        bh = y2 - y1
        if bw < 3 or bh < 6:
            return "Unknown"

        roi = frame[y1:y2, x1:x2]
        try:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

            # Mặt nạ màu ĐỎ (bao phủ cả 2 đầu dải Hue 0-10 và 160-180)
            mask_r1 = cv2.inRange(hsv, np.array([0, 70, 70]), np.array([10, 255, 255]))
            mask_r2 = cv2.inRange(hsv, np.array([160, 70, 70]), np.array([180, 255, 255]))
            mask_red = cv2.bitwise_or(mask_r1, mask_r2)

            # Mặt nạ màu VÀNG
            mask_yellow = cv2.inRange(hsv, np.array([15, 75, 75]), np.array([36, 255, 255]))

            # Mặt nạ màu XANH LÁ
            mask_green = cv2.inRange(hsv, np.array([42, 60, 60]), np.array([92, 255, 255]))

            cnt_red = int(cv2.countNonZero(mask_red))
            cnt_yellow = int(cv2.countNonZero(mask_yellow))
            cnt_green = int(cv2.countNonZero(mask_green))

            max_cnt = max(cnt_red, cnt_yellow, cnt_green)
            min_pixels = max(4, int(bw * bh * 0.05))

            if max_cnt >= min_pixels:
                if max_cnt == cnt_red:
                    return "Red"
                elif max_cnt == cnt_yellow:
                    return "Yellow"
                elif max_cnt == cnt_green:
                    return "Green"
        except Exception:
            logger.exception("Traffic light HSV color classification failed")

        return "Unknown"

    def estimate_distance(self, bbox, frame_shape, obj_class="Vehicle"):
        """
        Ước lượng khoảng cách tương đối (NEAR / MID / FAR) dựa trên vị trí và kích thước BBox.
        - Với Vehicle và Pedestrian: Dựa trên tọa độ y của điểm tiếp xúc mặt đường (đáy BBox).
        - Với Traffic Light: Dựa trên chiều cao tương đối của hộp bao trong khung hình.
        """
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = bbox

        if obj_class == "Traffic Light":
            rel_height = (y2 - y1) / max(1, h)
            if rel_height >= 0.055:
                return DistanceTier.NEAR
            elif rel_height >= 0.022:
                return DistanceTier.MID
            else:
                return DistanceTier.FAR
        else:
            rel_y = y2 / max(1, h)
            rel_h = (y2 - y1) / max(1, h)
            if rel_y > 0.74 or rel_h > 0.30:
                return DistanceTier.NEAR
            elif rel_y > 0.56 or rel_h > 0.14:
                return DistanceTier.MID
            else:
                return DistanceTier.FAR

    def check_in_drivable(self, point, drivable_mask):
        """
        Kiểm tra điểm tiếp xúc mặt đường (chân BBox) có nằm trong vùng di chuyển (Drivable Area) không.
        Lấy mẫu vùng tiếp xúc lốp-mặt đường (mở rộng xuống dưới vài pixel để bù bóng gầm xe che khuất mặt đường).
        """
        if drivable_mask is None or drivable_mask.size == 0:
            return True  # Mặc định an toàn nếu chưa nạp mask

        h, w = drivable_mask.shape[:2]
        x = max(0, min(w - 1, int(point[0])))
        y = max(0, min(h - 1, int(point[1])))

        y_min = max(0, y - 3)
        y_max = min(h, y + 12)
        x_min = max(0, x - 6)
        x_max = min(w, x + 7)
        patch = drivable_mask[y_min:y_max, x_min:x_max]
        return bool(np.any(patch > 0))

    def determine_lane_position(self, bottom_point, lane_mask, drivable_mask=None, bbox=None, frame_shape=None):
        """
        Xác định vị trí làn xe tương đối so với xe Ego (EGO_LANE / LEFT_LANE / RIGHT_LANE).
        Ưu tiên dùng vạch kẻ làn từ SegFormer làm nguồn chính để định biên làn Ego;
        chỉ dùng hình thang phối cảnh thích ứng mặt đường làm dự phòng khi vạch làn bị mờ hoặc khuất.
        """
        ref_mask = lane_mask if (lane_mask is not None and lane_mask.size > 0) else drivable_mask
        if ref_mask is not None and ref_mask.size > 0:
            h, w = ref_mask.shape[:2]
        elif frame_shape is not None:
            h, w = int(frame_shape[0]), int(frame_shape[1])
        else:
            return LanePosition.EGO_LANE

        x = max(0, min(w - 1, int(bottom_point[0])))
        y = max(0, min(h - 1, int(bottom_point[1])))

        bw = float(bbox[2] - bbox[0]) if (bbox is not None and bbox[2] > bbox[0]) else (w * 0.06)
        x_bottom = w * 0.50

        # 1. Trích xuất hình học mặt đường từ drivable_mask (lát cắt ngang + điểm tụ dự phòng)
        road_center = None
        road_w = None
        vp_x = None
        vp_y = None

        if drivable_mask is not None and drivable_mask.size > 0:
            y_min = max(0, y - 7)
            y_max = min(h, y + 8)
            patch = drivable_mask[y_min:y_max:7, :]
            col_hits = np.any(patch > 0, axis=0)
            xs = np.where(col_hits)[0]
            if len(xs) > 10:
                road_left = float(xs[0])
                road_right = float(xs[-1])
                road_w = road_right - road_left
                road_center = (road_left + road_right) / 2.0

            if id(drivable_mask) == self._last_drivable_id:
                vp_x, vp_y = self._cached_vp
            else:
                left_pts = []
                right_pts = []
                step_y = max(16, int(h * 0.05))
                for y_samp in range(int(h * 0.50), int(h * 0.90), step_y):
                    row = np.where(drivable_mask[y_samp, :] > 0)[0]
                    if len(row) > int(w * 0.05):
                        left_pts.append((float(row[0]), float(y_samp)))
                        right_pts.append((float(row[-1]), float(y_samp)))

                if len(left_pts) >= 4 and len(right_pts) >= 4:
                    lx, ly = zip(*left_pts)
                    rx, ry = zip(*right_pts)
                    try:
                        ml, bl = np.polyfit(ly, lx, 1)
                        mr, br = np.polyfit(ry, rx, 1)
                        denom = ml - mr
                        if abs(denom) > 1e-4:
                            cand_vp_y = (br - bl) / denom
                            cand_vp_x = ml * cand_vp_y + bl
                            if -h * 0.2 <= cand_vp_y <= h * 0.65 and -w * 0.2 <= cand_vp_x <= w * 1.2:
                                if road_w is not None and road_w > w * 0.52:
                                    vp_x = max(w * 0.46, min(w * 0.56, cand_vp_x))
                                else:
                                    vp_x = max(w * 0.36, min(w * 0.64, cand_vp_x))
                                vp_y = max(h * 0.32, min(h * 0.58, cand_vp_y))
                    except Exception:
                        logger.debug("Vanishing point polyfit skipped due to degenerate edge geometry")
                self._last_drivable_id = id(drivable_mask)
                self._cached_vp = (vp_x, vp_y)

        # 2. Hành lang phối cảnh dự phòng (Fallback Corridor)
        y_ref = vp_y if vp_y is not None else (h * 0.40)
        t = max(0.0, min(1.0, (y - y_ref) / max(1.0, h - y_ref)))
        perspective_half_w = w * (0.024 + 0.146 * t)

        if vp_x is not None:
            ego_path_x = vp_x + (x_bottom - vp_x) * t
        elif road_center is not None and road_w is not None and road_w > 20:
            if road_w <= w * 0.45:
                ego_path_x = road_center
            else:
                ego_path_x = (w * 0.50) * 0.78 + road_center * 0.22
        else:
            ego_path_x = x_bottom

        half_ego_width = max(perspective_half_w, min(w * 0.14, bw * 0.52))
        ego_left_bound = ego_path_x - half_ego_width
        ego_right_bound = ego_path_x + half_ego_width

        # 3. Ưu tiên vạch kẻ làn SegFormer làm nguồn biên làn chính (khi có vạch kẹp hai bên hoặc một bên)
        if lane_mask is not None and lane_mask.size > 0:
            y_top = max(0, y - 12)
            y_bot = min(h, y + 13)
            band = lane_mask[y_top:y_bot:4, :]
            col_hits = np.any(band > 0, axis=0)
            lane_indices = np.where(col_hits)[0]

            if len(lane_indices) > 0:
                lanes_x = []
                cluster = [lane_indices[0]]
                cluster_gap = max(10, int(w * 0.012))
                for idx in lane_indices[1:]:
                    if idx - cluster[-1] <= cluster_gap:
                        cluster.append(idx)
                    else:
                        lanes_x.append(int(np.mean(cluster)))
                        cluster = [idx]
                lanes_x.append(int(np.mean(cluster)))

                min_d = half_ego_width * 0.30
                max_d = half_ego_width * 1.80
                left_lines = [lx for lx in lanes_x if (ego_path_x - max_d) <= lx <= (ego_path_x - min_d)]
                right_lines = [lx for lx in lanes_x if (ego_path_x + min_d) <= lx <= (ego_path_x + max_d)]
                if left_lines and right_lines:
                    ego_left_bound = float(max(left_lines))
                    ego_right_bound = float(min(right_lines))
                elif left_lines:
                    ego_left_bound = float(max(left_lines))
                    ego_right_bound = ego_left_bound + 2.0 * half_ego_width
                elif right_lines:
                    ego_right_bound = float(min(right_lines))
                    ego_left_bound = ego_right_bound - 2.0 * half_ego_width

        # 4. Kiểm tra tọa độ tâm chân xe và độ phủ ngang của Bounding Box với hành lang Ego
        if bbox is not None and bbox[2] > bbox[0]:
            bx1, bx2 = float(bbox[0]), float(bbox[2])
            overlap = max(0.0, min(bx2, ego_right_bound) - max(bx1, ego_left_bound))
            overlap_ratio = overlap / max(1.0, bx2 - bx1)
            if (ego_left_bound <= x <= ego_right_bound) or (overlap_ratio >= 0.48):
                return LanePosition.EGO_LANE

        if x < ego_left_bound:
            return LanePosition.LEFT_LANE
        elif x > ego_right_bound:
            return LanePosition.RIGHT_LANE
        return LanePosition.EGO_LANE

    @staticmethod
    def _is_rider_on_vehicle(ped_bbox, vehicle_bboxes):
        """
        Phát hiện người đi bộ thực chất là người điều khiển xe hai bánh (rider trên xe máy/xe đạp)
        dựa trên độ chồng lấp hình học với BBox phương tiện, giúp tránh báo động giả PCW ở giao thông Việt Nam.
        """
        px1, py1, px2, py2 = ped_bbox
        p_w = max(1.0, float(px2 - px1))
        p_h = max(1.0, float(py2 - py1))
        p_area = p_w * p_h
        p_cx = (px1 + px2) * 0.5

        for vx1, vy1, vx2, vy2 in vehicle_bboxes:
            v_h = max(1.0, float(vy2 - vy1))
            ix1, iy1 = max(px1, vx1), max(py1, vy1)
            ix2, iy2 = min(px2, vx2), min(py2, vy2)
            if ix2 > ix1 and iy2 > iy1:
                inter_area = float((ix2 - ix1) * (iy2 - iy1))
                horiz_overlap = float(ix2 - ix1) / p_w
                # BBox người chồng >= 25% lên xe hoặc ngồi trực tiếp phía trên thân xe hai bánh
                if (inter_area / p_area) >= 0.25:
                    return True
                if horiz_overlap >= 0.45 and (vx1 <= p_cx <= vx2) and (py2 <= vy2 + 0.15 * v_h):
                    return True
        return False

    def process_frame(
        self,
        detections,
        masks=None,
        weather_label="Nang rao",
        frame_idx=0,
        frame_shape=(384, 640),
        raw_frame=None,
        is_fresh_detection=True,
    ):
        """
        Hợp nhất đối tượng phát hiện (YOLO) và mặt nạ phân đoạn (SegFormer) thành đồ thị ngữ cảnh
        không gian – thời gian G_t = (V_t, E_t):
        - Nhận diện điều kiện thời tiết & ánh sáng quang học.
        - Xác định vị trí làn đường, lòng đường và khoảng cách tương đối.
        - Ước lượng TTC vật lý theo chiều rộng BBox trên khung hình detection mới.
        - Phân tích màu đèn tín hiệu giao thông (Đỏ, Vàng, Xanh).
        - Phát cảnh báo va chạm phía trước (FCW) và người đi bộ trên lòng đường (PCW, có lọc Rider).
        """
        h, w = frame_shape[:2]
        masks = masks or {}
        drivable_mask = masks.get('drivable', None)
        lane_mask = masks.get('lane', None)

        # 1. Đánh giá Thời tiết & Ánh sáng từ khung hình
        env_info = self.assess_environment_and_camera(frame=raw_frame, user_weather=weather_label, frame_idx=frame_idx)
        active_weather = env_info["weather"]
        ttc_threshold = env_info["ttc_threshold"]
        camera_status = env_info["camera_status"]

        graph_nodes = [
            {
                "id": "ego",
                "type": "EgoVehicle",
                "weather": active_weather,
                "lighting": env_info["lighting"],
                "ttc_threshold": ttc_threshold,
            }
        ]
        graph_edges = []

        context_data = {
            "frame": frame_idx,
            "weather": active_weather,
            "environment": {
                "weather": active_weather,
                "camera_status": camera_status,
                "blur_variance": env_info["blur_variance"],
                "lighting": env_info["lighting"],
                "safety_margin": f"Ngưỡng TTC tương đối {ttc_threshold}s"
            },
            "summary": {
                "total_vehicles": 0,
                "total_pedestrians": 0,
                "pedestrians_on_road": 0,
                "traffic_light_ahead": False,
                "traffic_light_color": "None",
                "traffic_light_distance": None,
                "cut_in_detected": False,
                "emergency_brake": False,
                "risk_level": OverallRisk.SAFE.value,
                "active_warnings_count": 0
            },
            "scene_graph": {
                "nodes": graph_nodes,
                "edges": graph_edges,
            },
            "warnings": [],
            "objects": []
        }

        if env_info["is_camera_compromised"]:
            context_data["warnings"].append(
                f"📹 CẢNH BÁO TẦM NHÌN: Ống kính camera {camera_status.lower()} - Đề nghị quan sát cẩn trọng!"
            )
        if any(k in active_weather.lower() for k in ["mưa", "mua", "rain"]):
            context_data["warnings"].append(
                f"🌧️ CẢNH BÁO THỜI TIẾT: {env_info['advisory']}"
            )

        vehicle_bboxes = [
            d.get("bbox", [0, 0, 0, 0]) for d in detections if d.get("class", "Vehicle") == "Vehicle"
        ]

        vehicles_count = 0
        pedestrians_count = 0
        pedestrians_on_road = 0
        traffic_light_found = False
        traffic_light_dist = None
        traffic_light_color_main = "None"
        best_tl_priority = None
        cut_in_any = False
        emergency_reasons = []

        for obj in detections:
            obj_id = obj.get('id', -1)
            obj_class = obj.get('class', 'Vehicle')
            bbox = obj.get('bbox', [0, 0, 0, 0])
            x1, y1, x2, y2 = bbox

            bottom_center = ((x1 + x2) / 2.0, float(y2))
            bbox_w = max(1.0, float(x2 - x1))

            distance = self.estimate_distance(bbox, (h, w), obj_class=obj_class)
            if obj_class == "Traffic Light":
                is_in_road = False
                lane_pos = LanePosition.OFF_ROAD
            elif obj_class == "Pedestrian":
                is_in_road = self.check_in_drivable(bottom_center, drivable_mask)
                lane_pos = (
                    self.determine_lane_position(bottom_center, lane_mask, drivable_mask=drivable_mask, bbox=bbox, frame_shape=(h, w))
                    if is_in_road else LanePosition.OFF_ROAD
                )
            else:
                is_in_road = self.check_in_drivable(bottom_center, drivable_mask)
                lane_pos = self.determine_lane_position(bottom_center, lane_mask, drivable_mask=drivable_mask, bbox=bbox, frame_shape=(h, w))

            # Cập nhật Spatio-Temporal Trajectory Tracker (chỉ hồi quy TTC trên detection mới)
            track_info = self.tracker.update(
                track_id=obj_id,
                bottom_center=bottom_center,
                bbox_width=bbox_w,
                lane_pos=lane_pos,
                distance=distance,
                frame_idx=frame_idx,
                frame_shape=(h, w),
                is_fresh_detection=is_fresh_detection,
            ) if obj_class == "Vehicle" else {
                "trajectory": [(int(bottom_center[0]), int(bottom_center[1]))],
                "predicted_trajectory": [],
                "velocity": {"vx": 0.0, "vy": 0.0, "speed": 0.0, "vx_norm": 0.0, "vy_norm": 0.0},
                "motion_state": "PEDESTRIAN" if obj_class == "Pedestrian" else "STATIC",
                "is_cut_in": False,
                "cut_in_reason": "",
                "ttc": float("inf"),
            }

            ttc = float("inf")
            if obj_class == "Vehicle" and obj_id != -1:
                ttc = track_info.get("ttc", float("inf"))
                # Chống nhiễu BBox ở cự ly Xa (> 35m): dao động vài pixel ở xa không thể gây TTC < 3.5s
                if distance == DistanceTier.FAR and ttc != float("inf"):
                    ttc = max(ttc, 3.5)
                elif distance == DistanceTier.MID and y2 < h * 0.58 and ttc != float("inf"):
                    ttc = max(ttc, 1.8)

            risk_level = ObjectRisk.LOW
            is_cut_in = False
            cut_in_msg = ""
            tl_color = "Unknown"
            is_rider = False

            # -------------------------------------------------------------
            # 1. Logic cho PHƯƠNG TIỆN (Vehicle) & Phát hiện TẠT ĐẦU (Cut-in)
            # -------------------------------------------------------------
            is_same_lane = (lane_pos == LanePosition.EGO_LANE)
            vy_norm = float(track_info.get("velocity", {}).get("vy_norm", 0.0))
            if obj_class == "Vehicle":
                vehicles_count += 1

                is_cut_in = track_info.get("is_cut_in", False)
                cut_in_msg = track_info.get("cut_in_reason", "")
                if is_cut_in:
                    cut_in_any = True
                    risk_level = ObjectRisk.HIGH
                    context_data["warnings"].append(f"⚠️ CẢNH BÁO XE TẠT ĐẦU: {cut_in_msg}!")

                # Phân cấp rủi ro va chạm phía trước (FCW):
                # Không kích hoạt CRITICAL chỉ vì y2 > 0.82h khi xe đang đứng yên/kẹt xe (phải có TTC hữu hạn hoặc đang áp sát)
                if is_in_road and is_same_lane:
                    is_close_range = (distance == DistanceTier.NEAR) or (distance == DistanceTier.MID and y2 > h * 0.62)
                    is_imminent_bumper = (y2 > h * 0.82) and (ttc < 2.2 or vy_norm > 0.04)
                    if (is_close_range and ttc < 1.3) or (distance == DistanceTier.NEAR and ttc < 1.6) or is_imminent_bumper:
                        risk_level = ObjectRisk.CRITICAL
                        emergency_reasons.append(f"Xe #{obj_id} cùng làn ở cự ly rất gần (TTC: {ttc:.1f}s)")
                        ttc_str = f"{ttc:.1f}s" if ttc != float("inf") else "K/c Gan"
                        context_data["warnings"].append(
                            f"CẢNH BÁO VA CHẠM MỨC CAO (FCW): Xe #{obj_id} nguy cơ cao (TTC: {ttc_str}, Làn: {lane_pos.value})"
                        )
                    elif distance == DistanceTier.NEAR or (distance == DistanceTier.MID and ttc < ttc_threshold):
                        risk_level = ObjectRisk.HIGH
                        ttc_str = f"{ttc:.1f}s" if ttc != float("inf") else "K/c Gan"
                        context_data["warnings"].append(
                            f"CẢNH BÁO VA CHẠM (FCW): Xe #{obj_id} nguy cơ cao (TTC: {ttc_str}, Làn: {lane_pos.value})"
                        )
                    elif distance == DistanceTier.MID:
                        risk_level = ObjectRisk.MEDIUM
                elif is_in_road and not is_same_lane:
                    if is_cut_in:
                        risk_level = ObjectRisk.HIGH
                    elif distance == DistanceTier.NEAR:
                        risk_level = ObjectRisk.MEDIUM

            # -------------------------------------------------------------
            # 2. Logic cho NGƯỜI ĐI BỘ (Pedestrian - PCW, có bộ lọc Rider xe máy)
            # -------------------------------------------------------------
            elif obj_class == "Pedestrian":
                is_rider = self._is_rider_on_vehicle(bbox, vehicle_bboxes)
                if not is_rider:
                    pedestrians_count += 1
                    if is_in_road:
                        pedestrians_on_road += 1
                        if distance == DistanceTier.NEAR or y2 > h * 0.65:
                            risk_level = ObjectRisk.CRITICAL
                            emergency_reasons.append(f"Người đi bộ #{obj_id} trên lòng đường ở cự ly GẦN")
                            context_data["warnings"].append(
                                f"NGUY HIỂM MỨC CAO (PCW): Người đi bộ trên lòng đường! (ID #{obj_id}, K/c: {distance.value})"
                            )
                        else:
                            risk_level = ObjectRisk.HIGH
                            context_data["warnings"].append(
                                f"NGUY HIỂM (PCW): Người đi bộ trên lòng đường! (ID #{obj_id}, K/c: {distance.value})"
                            )
                    elif distance == DistanceTier.NEAR:
                        risk_level = ObjectRisk.MEDIUM
                        context_data["warnings"].append(
                            f"CHÚ Ý: Người đi bộ sát mép vỉa hè (ID #{obj_id})"
                        )

            # -------------------------------------------------------------
            # 3. Logic cho ĐÈN GIAO THÔNG (Traffic Light: Đỏ / Vàng / Xanh)
            # -------------------------------------------------------------
            elif obj_class == "Traffic Light":
                traffic_light_found = True
                tl_color = self.detect_traffic_light_color(raw_frame, bbox)
                dist_rank = 3 if distance == DistanceTier.NEAR else (2 if distance == DistanceTier.MID else 1)
                color_rank = {"Red": 3, "Yellow": 2, "Green": 1}.get(tl_color, 0)
                tl_cx = (x1 + x2) * 0.5
                tl_priority = (1 if color_rank > 0 else 0, dist_rank, color_rank, -abs(tl_cx - w * 0.5))
                if best_tl_priority is None or tl_priority > best_tl_priority:
                    best_tl_priority = tl_priority
                    traffic_light_color_main = tl_color
                    traffic_light_dist = distance

                if tl_color == "Red":
                    if not any("ĐÈN ĐỎ" in w_msg for w_msg in context_data["warnings"]):
                        context_data["warnings"].append(
                            f"🛑 TÍN HIỆU ĐÈN ĐỎ: Phát hiện đèn ĐỎ phía trước ({distance.value}) - Chuẩn bị dừng xe an toàn!"
                        )
                    if distance in (DistanceTier.NEAR, DistanceTier.MID) and risk_level != ObjectRisk.CRITICAL:
                        risk_level = ObjectRisk.HIGH
                elif tl_color == "Yellow":
                    if not any("ĐÈN VÀNG" in w_msg for w_msg in context_data["warnings"]):
                        context_data["warnings"].append(
                            f"🟡 TÍN HIỆU ĐÈN VÀNG: Đèn tín hiệu chuyển VÀNG ({distance.value}) - Giảm tốc độ giao lộ!"
                        )
                    if risk_level != ObjectRisk.CRITICAL:
                        risk_level = ObjectRisk.MEDIUM
                elif tl_color == "Green":
                    if not any("ĐÈN XANH" in w_msg for w_msg in context_data["warnings"]):
                        context_data["warnings"].append("🟢 TÍN HIỆU ĐÈN XANH: Tuyến đường thông suốt.")
                else:
                    if distance in (DistanceTier.NEAR, DistanceTier.MID) and not any("giao thông" in w_msg for w_msg in context_data["warnings"]):
                        context_data["warnings"].append(f"TÍN HIỆU: Phát hiện đèn giao thông phía trước (Khoảng cách: {distance.value})")

            # Xây dựng nút V_t và cạnh quan hệ E_t cho đồ thị ngữ cảnh G_t = (V_t, E_t)
            node_id = f"{obj_class.lower().replace(' ', '_')}_{obj_id}"
            graph_nodes.append({
                "id": node_id,
                "track_id": obj_id,
                "type": obj_class,
                "lane_position": lane_pos.value,
                "distance": distance.value,
                "in_drivable": bool(is_in_road),
                "is_rider": bool(is_rider),
                "traffic_light_color": tl_color if obj_class == "Traffic Light" else None,
                "risk_level": risk_level.value,
            })
            edge_relation = "SIGNAL_AHEAD" if obj_class == "Traffic Light" else lane_pos.value
            graph_edges.append({
                "source": "ego",
                "target": node_id,
                "relation": edge_relation,
                "distance": distance.value,
                "in_drivable": bool(is_in_road),
                "ttc": round(ttc, 2) if ttc != float("inf") else None,
                "is_cut_in": bool(is_cut_in),
                "risk_level": risk_level.value,
            })

            desc_parts = [f"[{obj_class} #{obj_id}]", f"Lane: {lane_pos.value}", f"Dist: {distance.value}"]
            if is_cut_in:
                desc_parts.append("LANE_CHANGE")
            if is_in_road:
                desc_parts.append("OnRoad: Yes")
            if ttc != float("inf"):
                desc_parts.append(f"TTC: {ttc:.1f}s")
            desc_parts.append(f"Risk: {risk_level.value}")
            short_desc = " | ".join(desc_parts)

            context_data["objects"].append({
                "id": obj_id,
                "class": obj_class,
                "bbox": bbox,
                "lane_position": lane_pos.value,
                "distance": distance.value,
                "in_drivable": bool(is_in_road),
                "is_rider": bool(is_rider),
                "is_cut_in": bool(is_cut_in),
                "traffic_light_color": tl_color if obj_class == "Traffic Light" else None,
                "ttc": round(ttc, 2) if ttc != float("inf") else None,
                "risk_level": risk_level.value,
                "velocity": track_info.get("velocity", {"vx": 0.0, "vy": 0.0, "speed": 0.0}),
                "motion_state": track_info.get("motion_state", ""),
                "description": short_desc
            })

        # -------------------------------------------------------------
        # 4. ĐÁNH GIÁ TỔNG THỂ MỨC ĐỘ RỦI RO (RISK LEVEL)
        # -------------------------------------------------------------
        if len(emergency_reasons) > 0:
            final_risk = OverallRisk.DANGER.value
            context_data["summary"]["emergency_brake"] = True
            context_data["warnings"].insert(
                0, f"🚨 CẢNH BÁO NGUY HIỂM CẤP ĐỘ CAO: {'; '.join(emergency_reasons[:2])}!"
            )
        elif any(o["risk_level"] in (ObjectRisk.HIGH.value, ObjectRisk.CRITICAL.value) for o in context_data["objects"]) or cut_in_any:
            final_risk = OverallRisk.CAUTION.value
        elif any(o["risk_level"] == ObjectRisk.MEDIUM.value for o in context_data["objects"]):
            final_risk = OverallRisk.CAUTION.value
        else:
            final_risk = OverallRisk.SAFE.value

        context_data["summary"]["total_vehicles"] = vehicles_count
        context_data["summary"]["total_pedestrians"] = pedestrians_count
        context_data["summary"]["pedestrians_on_road"] = pedestrians_on_road
        context_data["summary"]["traffic_light_ahead"] = traffic_light_found
        context_data["summary"]["traffic_light_color"] = traffic_light_color_main
        context_data["summary"]["traffic_light_distance"] = traffic_light_dist.value if traffic_light_dist else None
        context_data["summary"]["cut_in_detected"] = cut_in_any
        context_data["summary"]["risk_level"] = final_risk
        context_data["summary"]["active_warnings_count"] = len(context_data["warnings"])

        return context_data