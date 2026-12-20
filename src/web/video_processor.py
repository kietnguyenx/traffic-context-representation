"""
Module Xử Lý Video Bất Đồng Bộ & Đẩy Luồng Thời Gian Thực (Async Video Processor)
Kiến trúc 3 luồng Producer - GPU Worker - Async Writer cho FPS tối đa:
- Reader Thread: Đọc & resize trước khung hình HD 1280x720 (giữ trọn chi tiết cho YOLO 1088x608)
- GPU Inference Worker: Chạy YOLOv12-L + SegFormer-B2 + ContextEngine + ADASVisualizer
- Writer Thread: Ghi nén H.264 MP4 chạy song song để phát lại mượt mà ngay sau khi phân tích xong
- Binary JPEG WebSocket Stream: Truyền thẳng byte ảnh xuống trình duyệt (không tốn chi phí Base64)
"""

import os
import time
import queue
import shutil
import logging
import subprocess
import tempfile
import threading
import asyncio
from typing import Callable, Awaitable, Dict, Any

import cv2
import numpy as np

from .state import AppStateManager
from .telemetry_service import TripTelemetryAccumulator, format_context_log_en

logger = logging.getLogger(__name__)


class _FFmpegH264Writer:
    """Fallback H.264 MP4 writer via ffmpeg pipe for Linux/Docker where OpenCV lacks CAP_MSMF/x264."""

    def __init__(self, out_path: str, fps: float, size: tuple):
        w, h = int(size[0]), int(size[1])
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}",
            "-r", f"{float(fps):.3f}",
            "-i", "-",
            "-an",
            "-vcodec", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            out_path,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def isOpened(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._proc.stdin is not None

    def write(self, frame: np.ndarray) -> None:
        if self.isOpened():
            try:
                self._proc.stdin.write(frame.tobytes())
            except BrokenPipeError:
                logger.warning("FFmpeg H.264 pipe closed unexpectedly while writing frame")

    def release(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30)
            except Exception:
                logger.exception("Error while closing FFmpeg H.264 writer")
            finally:
                self._proc = None


def _open_h264_writer(out_path: str, fps: float, size: tuple):
    """Mở VideoWriter ưu tiên codec H.264 tương thích trực tiếp thẻ <video> trên cả Windows và Linux/Docker"""
    if os.name == "nt":
        writer = cv2.VideoWriter(
            out_path,
            cv2.CAP_MSMF,
            cv2.VideoWriter_fourcc(*"H264"),
            float(fps),
            size,
        )
        if writer.isOpened():
            try:
                writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 90)
            except Exception:
                pass
            return writer
    elif shutil.which("ffmpeg"):
        try:
            ff_writer = _FFmpegH264Writer(out_path, fps, size)
            if ff_writer.isOpened():
                return ff_writer
        except Exception:
            logger.exception("FFmpeg H.264 writer initialization failed; falling back to OpenCV")

    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"avc1"),
        float(fps),
        size,
    )
    if not writer.isOpened():
        writer = cv2.VideoWriter(
            out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            size,
        )
    try:
        writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 90)
    except Exception:
        pass
    return writer


async def stream_video_analysis(
    state: AppStateManager,
    send_bytes: Callable[[bytes], Awaitable[None]],
    send_json: Callable[[Dict[str, Any]], Awaitable[None]],
) -> None:
    """
    Thực thi phân tích video toàn trình và đẩy đồng thời:
    - Binary JPEG frames (zero base64 overhead, tối đa FPS hiển thị)
    - JSON Telemetry & Context Log định kỳ
    - Gói Tổng Kết Hành Trình + URL phát lại video MP4 H.264 khi hoàn tất
    """
    if not state.uploaded_path or not os.path.exists(state.uploaded_path):
        await send_json({"type": "error", "message": "No dashcam video loaded."})
        return

    pipeline = state.pipeline
    if pipeline is None:
        await send_json({"type": "error", "message": "AI perception pipeline is not ready."})
        return

    loop = asyncio.get_running_loop()
    if state.is_analyzing:
        state.cancel_event.set()
    run_id = state.begin_analysis()

    input_video_path = state.uploaded_path
    cap = cv2.VideoCapture(input_video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_source = cap.get(cv2.CAP_PROP_FPS)
    if not fps_source or fps_source <= 0 or np.isnan(fps_source):
        fps_source = 24.0

    if total_frames <= 0:
        cap.release()
        state.end_analysis(run_id)
        await send_json({"type": "error", "message": "Unable to decode frames from the uploaded video."})
        return

    # Chuẩn hóa kích thước HD 1280x720 (16:9) để giữ trọn chi tiết đầu vào cho YOLO 1088x608 & SegFormer 896x504
    if orig_w > 1280 or orig_h > 720:
        scale = min(1280.0 / orig_w, 720.0 / orig_h)
        target_w = int(round(orig_w * scale / 2.0) * 2)
        target_h = int(round(orig_h * scale / 2.0) * 2)
    else:
        target_w = max(2, (orig_w // 2) * 2)
        target_h = max(2, (orig_h // 2) * 2)

    frame_stride = 2 if fps_source >= 45.0 else 1
    out_fps = fps_source / frame_stride
    effective_total = max(1, (total_frames + frame_stride - 1) // frame_stride)

    has_cuda = bool(getattr(pipeline, "has_cuda", False))
    # Nhịp chẵn (0, 2, 4...) cho YOLO + nhịp lẻ (1, 7, 13...) cho SegFormer -> KHÔNG BAO GIỜ đụng độ cùng frame, box mượt gấp đôi!
    det_step = 2 if has_cuda else 4
    seg_step = 6 if has_cuda else 8

    out_processed_path = os.path.join(
        tempfile.gettempdir(), f"adas_web_analyzed_{int(time.time() * 1000)}.mp4"
    )
    video_writer = _open_h264_writer(out_processed_path, out_fps, (target_w, target_h))

    raw_queue: queue.Queue = queue.Queue(maxsize=24)
    writer_queue: queue.Queue = queue.Queue(maxsize=48)
    encode_queue: queue.Queue = queue.Queue(maxsize=4)
    out_stream_queue: asyncio.Queue = asyncio.Queue(maxsize=6)

    def _enqueue_async(item: Any) -> None:
        """Đẩy gói dữ liệu từ worker thread sang asyncio loop an toàn (KHÔNG BAO GIỜ drop gói 'done' hoặc 'json')"""
        def _put():
            kind = item[0]
            if kind == "done":
                # Giữ lại các gói 'json' chưa gửi, chỉ dọn bỏ các frame ảnh JPEG tồn đọng
                kept_json = []
                while not out_stream_queue.empty():
                    try:
                        old_it = out_stream_queue.get_nowait()
                        if old_it[0] == "json":
                            kept_json.append(old_it)
                    except asyncio.QueueEmpty:
                        break
                for j_it in kept_json[-(out_stream_queue.maxsize - 1):]:
                    out_stream_queue.put_nowait(j_it)
                out_stream_queue.put_nowait(item)
                return

            if out_stream_queue.full():
                # Ưu tiên loại bỏ frame JPEG cũ nhất để giữ trọn vẹn mọi gói 'json' Telemetry & Context Log
                kept = []
                dropped_frame = False
                while not out_stream_queue.empty():
                    try:
                        old_it = out_stream_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if not dropped_frame and old_it[0] == "frame":
                        dropped_frame = True
                        continue
                    kept.append(old_it)
                if not dropped_frame:
                    if kind == "frame":
                        for k_it in kept:
                            out_stream_queue.put_nowait(k_it)
                        return
                    elif kept:
                        kept.pop(0)
                for k_it in kept:
                    out_stream_queue.put_nowait(k_it)

            try:
                out_stream_queue.put_nowait(item)
            except asyncio.QueueFull:
                pass
        loop.call_soon_threadsafe(_put)

    def _reader_thread():
        raw_idx = 0
        try:
            while capture_is_open := cap.isOpened():
                if state.cancel_event.is_set():
                    break
                if frame_stride > 1 and (raw_idx % frame_stride != 0):
                    if not cap.grab():
                        break
                    raw_idx += 1
                    continue
                ret_r, raw_f = cap.read()
                if not ret_r:
                    break
                raw_idx += 1
                if raw_f.shape[1] != target_w or raw_f.shape[0] != target_h:
                    raw_f = cv2.resize(raw_f, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                while not state.cancel_event.is_set():
                    try:
                        raw_queue.put(raw_f, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        finally:
            cap.release()
            try:
                raw_queue.put(None, timeout=1.0)
            except queue.Full:
                pass

    def _writer_thread():
        try:
            while True:
                item_f = writer_queue.get()
                if item_f is None:
                    break
                if video_writer.isOpened():
                    video_writer.write(item_f)
        finally:
            if video_writer.isOpened():
                video_writer.release()

    def _encoder_thread():
        """Luồng riêng nén JPEG chất lượng 72 để không bao giờ làm khựng luồng suy luận GPU"""
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 72]
        while True:
            frame_to_enc = encode_queue.get()
            if frame_to_enc is None:
                break
            ok_enc, jpeg_buf = cv2.imencode(".jpg", frame_to_enc, encode_params)
            if ok_enc:
                _enqueue_async(("frame", jpeg_buf.tobytes()))

    def _inference_worker():
        accumulator = TripTelemetryAccumulator(target_h=target_h, out_fps=out_fps)
        idx = 0
        selected_weather = "Tự động (AI Optical)"

        with state.analysis_lock:
            state.cancel_event.clear()
            reader_t.start()
            writer_t.start()
            encoder_t.start()
            pipeline.reset()
            pipeline.fps = out_fps
            pipeline.engine.fps = out_fps

            try:
                while not state.cancel_event.is_set():
                    try:
                        small_f = raw_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if small_f is None:
                        break

                    # Đọc trực tiếp trạng thái 4 công tắc LIVE (thay đổi ngay giữa lúc đang stream!)
                    toggles = state.get_toggles()

                    ann_f, log = pipeline.run_inference(
                        frame=small_f,
                        frame_idx=idx,
                        weather=selected_weather,
                        show_masks=toggles.show_drivable,
                        show_lanes=toggles.show_lanes,
                        show_boxes=toggles.show_boxes,
                        show_graph=toggles.show_graph,
                        seg_interval=seg_step,
                        det_interval=det_step,
                    )

                    while not state.cancel_event.is_set():
                        try:
                            writer_queue.put(ann_f, timeout=0.2)
                            break
                        except queue.Full:
                            continue

                    telemetry_pkt = accumulator.record_frame(log)

                    # Đẩy mọi khung hình sang luồng nén JPEG bất đồng bộ (không drop frame lẻ -> xem trực tiếp mượt gấp đôi!)
                    if encode_queue.full():
                        try:
                            encode_queue.get_nowait()
                        except queue.Empty:
                            pass
                    try:
                        encode_queue.put_nowait(ann_f)
                    except queue.Full:
                        pass

                    # Đẩy Telemetry mỗi 6 frames và JSON Log mỗi 18 frames (giảm tải DOM reflow trình duyệt)
                    if idx % 6 == 0 or (idx + 1 >= effective_total):
                        payload: Dict[str, Any] = {
                            "type": "telemetry",
                            "current_frame": idx + 1,
                            "total_frames": effective_total,
                            "out_fps": out_fps,
                            "telemetry": telemetry_pkt,
                        }
                        if idx % 18 == 0 or (idx + 1 >= effective_total):
                            payload["context_log"] = format_context_log_en(log)
                        _enqueue_async(("json", payload))

                    idx += 1
            finally:
                if state.cancel_event.is_set():
                    while not raw_queue.empty():
                        try:
                            raw_queue.get_nowait()
                        except queue.Empty:
                            break
                    while not writer_queue.empty():
                        try:
                            writer_queue.get_nowait()
                        except queue.Empty:
                            break
                writer_queue.put(None)
                while encode_queue.full():
                    try:
                        encode_queue.get_nowait()
                    except queue.Empty:
                        break
                encode_queue.put(None)
                reader_t.join(timeout=2.0)

        if state.cancel_event.is_set():
            writer_t.join(timeout=3.0)
            encoder_t.join(timeout=2.0)
            try:
                if os.path.exists(out_processed_path):
                    os.remove(out_processed_path)
            except OSError:
                pass
            _enqueue_async(("done", {"type": "cancelled"}))
            return

        writer_t.join(timeout=45.0)
        encoder_t.join(timeout=5.0)
        conclusion_payload = accumulator.build_conclusion(analyzed_count=idx)
        state.set_analyzed_video(out_processed_path, conclusion_payload)
        _enqueue_async(
            (
                "done",
                {
                    "type": "completed",
                    "video_url": f"/api/video/analyzed?t={int(time.time() * 1000)}",
                    "conclusion": conclusion_payload,
                },
            )
        )

    reader_t = threading.Thread(target=_reader_thread, daemon=True)
    writer_t = threading.Thread(target=_writer_thread, daemon=True)
    encoder_t = threading.Thread(target=_encoder_thread, daemon=True)
    worker_t = threading.Thread(target=_inference_worker, daemon=True)
    worker_t.start()

    try:
        while True:
            kind, data = await out_stream_queue.get()
            if kind == "frame":
                await send_bytes(data)
            elif kind == "json":
                await send_json(data)
            elif kind == "done":
                await send_json(data)
                break
    except Exception:
        state.cancel_event.set()
    finally:
        state.end_analysis(run_id)
