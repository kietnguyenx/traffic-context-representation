"""
Real-Video Benchmark Suite for Traffic Context Representation Engine & End-to-End Pipeline.
Measures per-module latency (YOLO, SegFormer, Context Engine, Visualizer), real End-to-End FPS,
and scene context statistics across real dashcam videos, exporting publication-ready CSVs & charts.
"""

import os
import sys
import csv
import gc
import glob
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import DrivingPerceptionPipeline


def benchmark_videos(video_paths, out_dir, max_frames_per_video=150):
    os.makedirs(out_dir, exist_ok=True)
    pipeline = DrivingPerceptionPipeline()

    # GPU Warmup (5 dummy frames at live 1280x720 HD resolution)
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    for i in range(5):
        pipeline.run_inference(dummy, frame_idx=i, det_interval=2, seg_interval=6)

    summary_rows = []
    best_timeline_rows = []
    best_timeline_score = -1.0

    for vpath in video_paths:
        vname = os.path.basename(vpath)
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            continue

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sample evenly across the video if long, or read sequentially from frame 30
        start_f = min(30, max(0, total_f - max_frames_per_video - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

        pipeline.reset()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        time.sleep(0.8)
        pipeline.fps = src_fps
        pipeline.engine.fps = src_fps

        t_dec, t_yolo, t_seg, t_ctx, t_vis, t_tot, t_tot_dec = [], [], [], [], [], [], []
        t_yolo_inf, t_seg_inf = [], []
        veh_cnts, ped_cnts, tl_cnts = [], [], []
        risk_counts = {"SAFE": 0, "CAUTION": 0, "DANGER": 0}
        weather_counts = {}
        ego_objs, side_objs = 0, 0
        fcw_frames, pcw_frames, lc_frames = 0, 0, 0
        timeline = []

        frames_done = 0
        while frames_done < max_frames_per_video:
            td0 = time.perf_counter()
            ok, raw = cap.read()
            if not ok:
                break
            frame = cv2.resize(raw, (1280, 720), interpolation=cv2.INTER_LINEAR)
            td1 = time.perf_counter()
            h, w = frame.shape[:2]

            t0 = time.perf_counter()
            detections = pipeline._detect_and_track(frame, frames_done, det_interval=2)
            t1 = time.perf_counter()
            masks = pipeline._segment_scene(frame, frame_idx=frames_done, seg_interval=6)
            t2 = time.perf_counter()
            ctx_log = pipeline.engine.process_frame(
                detections=detections,
                masks=masks,
                weather_label="Tự động (AI Optical)",
                frame_idx=frames_done,
                frame_shape=(h, w),
                raw_frame=frame,
                is_fresh_detection=pipeline.last_det_was_fresh,
            )
            t3 = time.perf_counter()
            _ = pipeline.draw_hud_visuals(frame=frame, detections=detections, masks=masks, context_log=ctx_log)
            t4 = time.perf_counter()

            ms_d = (td1 - td0) * 1000.0
            ms_y = (t1 - t0) * 1000.0
            ms_s = (t2 - t1) * 1000.0
            ms_c = (t3 - t2) * 1000.0
            ms_v = (t4 - t3) * 1000.0
            ms_all = (t4 - t0) * 1000.0
            ms_all_dec = ms_all + ms_d

            t_dec.append(ms_d)
            t_yolo.append(ms_y)
            t_seg.append(ms_s)
            if pipeline.last_det_was_fresh:
                t_yolo_inf.append(ms_y)
            if pipeline.last_seg_was_fresh:
                t_seg_inf.append(ms_s)
            t_ctx.append(ms_c)
            t_vis.append(ms_v)
            t_tot.append(ms_all)
            t_tot_dec.append(ms_all_dec)

            s = ctx_log.get("summary", {})
            veh_cnts.append(s.get("total_vehicles", 0))
            ped_cnts.append(s.get("total_pedestrians", 0))
            tl_cnts.append(1 if s.get("traffic_light_ahead") else 0)

            rk = str(s.get("risk_level", "SAFE")).upper()
            if rk not in risk_counts:
                rk = "SAFE"
            risk_counts[rk] += 1

            w_lbl = str(ctx_log.get("weather", "Nắng ráo"))
            weather_counts[w_lbl] = weather_counts.get(w_lbl, 0) + 1

            if s.get("emergency_brake") or any("FCW" in str(x) for x in ctx_log.get("warnings", [])):
                fcw_frames += 1
            if s.get("pedestrians_on_road", 0) > 0:
                pcw_frames += 1
            if s.get("cut_in_detected"):
                lc_frames += 1

            for o in ctx_log.get("objects", []):
                if o.get("class") == "Vehicle":
                    lp = str(o.get("lane_position", "")).lower()
                    if "ego" in lp or "cung lan" in lp:
                        ego_objs += 1
                    elif "left" in lp or "right" in lp or "trai" in lp or "phai" in lp:
                        side_objs += 1

            timeline.append({
                "frame": frames_done + 1,
                "weather": w_lbl,
                "vehicles": s.get("total_vehicles", 0),
                "pedestrians": s.get("total_pedestrians", 0),
                "traffic_light_color": s.get("traffic_light_color", "None"),
                "risk_level": rk,
                "context_ms": round(ms_c, 3),
                "total_ms": round(ms_all, 2),
                "fps": round(1000.0 / max(ms_all, 0.1), 1),
            })
            frames_done += 1

        cap.release()
        if frames_done == 0:
            continue

        dom_weather = max(weather_counts.items(), key=lambda kv: kv[1])[0]
        tot_lane_objs = max(1, ego_objs + side_objs)
        avg_tot_ms = float(np.mean(t_tot))
        row = {
            "video_name": vname,
            "resolution": f"{orig_w}x{orig_h}",
            "frames_tested": frames_done,
            "detected_weather": dom_weather,
            "avg_vehicles": round(float(np.mean(veh_cnts)), 2),
            "avg_pedestrians": round(float(np.mean(ped_cnts)), 2),
            "tl_presence_pct": round(float(np.mean(tl_cnts)) * 100.0, 1),
            "ego_lane_pct": round(ego_objs / tot_lane_objs * 100.0, 1),
            "side_lane_pct": round(side_objs / tot_lane_objs * 100.0, 1),
            "safe_pct": round(risk_counts["SAFE"] / frames_done * 100.0, 1),
            "caution_pct": round(risk_counts["CAUTION"] / frames_done * 100.0, 1),
            "danger_pct": round(risk_counts["DANGER"] / frames_done * 100.0, 1),
            "fcw_frames": fcw_frames,
            "pcw_frames": pcw_frames,
            "lane_change_frames": lc_frames,
            "decode_ms": round(float(np.mean(t_dec)), 2),
            "yolo_ms": round(float(np.mean(t_yolo)), 2),
            "yolo_per_inf_ms": round(float(np.mean(t_yolo_inf)) if t_yolo_inf else 0.0, 2),
            "segformer_ms": round(float(np.mean(t_seg)), 2),
            "seg_per_inf_ms": round(float(np.mean(t_seg_inf)) if t_seg_inf else 0.0, 2),
            "context_engine_ms": round(float(np.mean(t_ctx)), 3),
            "visualizer_ms": round(float(np.mean(t_vis)), 2),
            "total_ms": round(avg_tot_ms, 2),
            "total_with_decode_ms": round(float(np.mean(t_tot_dec)), 2),
            "p50_ms": round(float(np.percentile(t_tot, 50)), 2),
            "p95_ms": round(float(np.percentile(t_tot, 95)), 2),
            "end_to_end_fps": round(1000.0 / max(avg_tot_ms, 0.1), 1),
        }
        summary_rows.append(row)
        print(f"[Benchmark] {vname} ({orig_w}x{orig_h}) | FPS: {row['end_to_end_fps']} | Context: {row['context_engine_ms']}ms | Veh: {row['avg_vehicles']} | Weather: {dom_weather}")

        score = row["avg_vehicles"] + row["tl_presence_pct"] * 0.05
        if score > best_timeline_score:
            best_timeline_score = score
            best_timeline_rows = timeline

    if not summary_rows:
        print("No valid videos found for benchmarking.")
        return

    # Append OVERALL AVERAGE row
    avg_row = {
        "video_name": "OVERALL_AVERAGE",
        "resolution": "Multi (1080p/4K -> 1280x720)",
        "frames_tested": sum(r["frames_tested"] for r in summary_rows),
        "detected_weather": "Auto (Optical)",
        "avg_vehicles": round(float(np.mean([r["avg_vehicles"] for r in summary_rows])), 2),
        "avg_pedestrians": round(float(np.mean([r["avg_pedestrians"] for r in summary_rows])), 2),
        "tl_presence_pct": round(float(np.mean([r["tl_presence_pct"] for r in summary_rows])), 1),
        "ego_lane_pct": round(float(np.mean([r["ego_lane_pct"] for r in summary_rows])), 1),
        "side_lane_pct": round(float(np.mean([r["side_lane_pct"] for r in summary_rows])), 1),
        "safe_pct": round(float(np.mean([r["safe_pct"] for r in summary_rows])), 1),
        "caution_pct": round(float(np.mean([r["caution_pct"] for r in summary_rows])), 1),
        "danger_pct": round(float(np.mean([r["danger_pct"] for r in summary_rows])), 1),
        "fcw_frames": sum(r["fcw_frames"] for r in summary_rows),
        "pcw_frames": sum(r["pcw_frames"] for r in summary_rows),
        "lane_change_frames": sum(r["lane_change_frames"] for r in summary_rows),
        "decode_ms": round(float(np.mean([r["decode_ms"] for r in summary_rows])), 2),
        "yolo_ms": round(float(np.mean([r["yolo_ms"] for r in summary_rows])), 2),
        "yolo_per_inf_ms": round(float(np.mean([r["yolo_per_inf_ms"] for r in summary_rows])), 2),
        "segformer_ms": round(float(np.mean([r["segformer_ms"] for r in summary_rows])), 2),
        "seg_per_inf_ms": round(float(np.mean([r["seg_per_inf_ms"] for r in summary_rows])), 2),
        "context_engine_ms": round(float(np.mean([r["context_engine_ms"] for r in summary_rows])), 3),
        "visualizer_ms": round(float(np.mean([r["visualizer_ms"] for r in summary_rows])), 2),
        "total_ms": round(float(np.mean([r["total_ms"] for r in summary_rows])), 2),
        "total_with_decode_ms": round(float(np.mean([r["total_with_decode_ms"] for r in summary_rows])), 2),
        "p50_ms": round(float(np.mean([r["p50_ms"] for r in summary_rows])), 2),
        "p95_ms": round(float(np.mean([r["p95_ms"] for r in summary_rows])), 2),
        "end_to_end_fps": round(1000.0 / max(float(np.mean([r["total_ms"] for r in summary_rows])), 0.1), 1),
    }
    all_rows = summary_rows + [avg_row]

    # 1b. Non-cached (interval=1) + SegFormer Ablation on first 3 videos (50 frames each)
    ablation_vids = video_paths[:3]
    int1_tot_ms, int1_dec_ms = [], []
    ablation_total_objs = 0
    ablation_lane_changed = 0
    ablation_drivable_filtered = 0
    for vp in ablation_vids:
        cap_a = cv2.VideoCapture(vp)
        if not cap_a.isOpened():
            continue
        pipeline.reset()
        for fi in range(50):
            td0 = time.perf_counter()
            ok_a, raw_a = cap_a.read()
            if not ok_a:
                break
            fr_a = cv2.resize(raw_a, (1280, 720), interpolation=cv2.INTER_LINEAR)
            td1 = time.perf_counter()
            ta0 = time.perf_counter()
            dets_a = pipeline._detect_and_track(fr_a, fi, det_interval=1)
            masks_a = pipeline._segment_scene(fr_a, frame_idx=fi, seg_interval=1)
            log_with = pipeline.engine.process_frame(
                detections=dets_a, masks=masks_a, weather_label="Tự động (AI Optical)",
                frame_idx=fi, frame_shape=(720, 1280), raw_frame=fr_a, is_fresh_detection=True,
            )
            _ = pipeline.draw_hud_visuals(frame=fr_a, detections=dets_a, masks=masks_a, context_log=log_with)
            ta1 = time.perf_counter()
            int1_tot_ms.append((ta1 - ta0) * 1000.0)
            int1_dec_ms.append((td1 - td0) * 1000.0)

            # Ablation: compare lane & drivable assignment with vs without SegFormer masks
            for o_w in log_with.get("objects", []):
                if o_w.get("class") in ("Vehicle", "Pedestrian"):
                    ablation_total_objs += 1
                    bx1, by1, bx2, by2 = o_w["bbox"]
                    bc = ((bx1 + bx2) / 2.0, float(by2))
                    lane_no_seg = pipeline.engine.determine_lane_position(
                        bc, None, drivable_mask=None, bbox=o_w["bbox"], frame_shape=(720, 1280)
                    ).value
                    if lane_no_seg != o_w["lane_position"]:
                        ablation_lane_changed += 1
                    if not o_w["in_drivable"]:
                        ablation_drivable_filtered += 1
        cap_a.release()

    int1_avg_ms = float(np.mean(int1_tot_ms)) if int1_tot_ms else 0.0
    int1_p95_ms = float(np.percentile(int1_tot_ms, 95)) if int1_tot_ms else 0.0
    int1_fps = 1000.0 / max(int1_avg_ms, 0.1) if int1_avg_ms > 0 else 0.0
    ablation_lane_pct = (ablation_lane_changed / max(1, ablation_total_objs)) * 100.0
    ablation_driv_pct = (ablation_drivable_filtered / max(1, ablation_total_objs)) * 100.0

    # 1. Save summary CSV
    sum_csv = os.path.join(out_dir, "context_benchmark_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # 2. Save timeline CSV
    tl_csv = os.path.join(out_dir, "context_timeline_sample.csv")
    if best_timeline_rows:
        with open(tl_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(best_timeline_rows[0].keys()))
            writer.writeheader()
            writer.writerows(best_timeline_rows)

    # 3. Save FINAL_METRICS_SUMMARY.txt
    sum_txt = os.path.join(out_dir, "FINAL_METRICS_SUMMARY.txt")
    ctx_share = avg_row["context_engine_ms"] / max(avg_row["total_ms"], 0.1) * 100.0
    weathers_dist = {}
    for r in summary_rows:
        w_k = r["detected_weather"]
        weathers_dist[w_k] = weathers_dist.get(w_k, 0) + 1
    weather_summary_str = " | ".join(f"{k}: {v} video(s)" for k, v in weathers_dist.items())

    m_status = pipeline.get_model_status()
    yolo_active_name = m_status.get("yolo", {}).get("name", "YOLO26-L")
    seg_active_name = m_status.get("segformer", {}).get("backbone", "SegFormer-B2 (MiT-B2)")

    txt_content = (
        "========================================================================\n"
        "TRAFFIC CONTEXT REPRESENTATION - REAL-VIDEO BENCHMARK SUMMARY\n"
        "========================================================================\n"
        f"Videos Evaluated      : {len(summary_rows)} real dashcam videos ({avg_row['frames_tested']} frames total @ 1280x720 HD)\n"
        f"Models Active         : {yolo_active_name} (1088x608 FP16) + {seg_active_name} (1024x576 FP16)\n"
        f"Scheduling Mode       : Interleaved (det_interval=2, seg_interval=6)\n"
        f"Weather Conditions    : {weather_summary_str}\n"
        "------------------------------------------------------------------------\n"
        "1. END-TO-END LATENCY BREAKDOWN (Interleaved Amortized vs True Per-Inference):\n"
        f"  - Video Decode + Resize : {avg_row['decode_ms']:.2f} ms\n"
        f"  - {yolo_active_name:9s} + ByteTrack : {avg_row['yolo_ms']:.2f} ms amortized ({avg_row['yolo_per_inf_ms']:.2f} ms / single inference)\n"
        f"  - {seg_active_name:21s} : {avg_row['segformer_ms']:.2f} ms amortized ({avg_row['seg_per_inf_ms']:.2f} ms / single inference)\n"
        f"  - Context Engine        : {avg_row['context_engine_ms']:.3f} ms ({ctx_share:.2f}% of compute latency)\n"
        f"  - HUD Visualizer        : {avg_row['visualizer_ms']:.2f} ms\n"
        f"  - Compute End-to-End    : {avg_row['total_ms']:.2f} ms avg | p50={avg_row['p50_ms']:.2f} ms | p95={avg_row['p95_ms']:.2f} ms ({avg_row['end_to_end_fps']:.1f} FPS)\n"
        f"  - Full incl. Decode     : {avg_row['total_with_decode_ms']:.2f} ms ({1000.0 / max(avg_row['total_with_decode_ms'], 0.1):.1f} FPS)\n"
        f"  - Non-Cached (int=1)    : {int1_avg_ms:.2f} ms avg | p95={int1_p95_ms:.2f} ms ({int1_fps:.1f} FPS, 150 frames)\n"
        "------------------------------------------------------------------------\n"
        "2. SEGFORMER ABLATION (With vs Without Segmentation Masks, 150 frames):\n"
        f"  - Objects Evaluated     : {ablation_total_objs}\n"
        f"  - Lane Assignment Delta : {ablation_lane_changed} ({ablation_lane_pct:.1f}% objects refined by SegFormer lane/road masks)\n"
        f"  - Off-Road Filtered     : {ablation_drivable_filtered} ({ablation_driv_pct:.1f}% off-road objects excluded from FCW/PCW)\n"
        "------------------------------------------------------------------------\n"
        "3. REAL-WORLD CONTEXT DISTRIBUTION (Average across videos):\n"
        f"  - Avg Vehicles / Frame  : {avg_row['avg_vehicles']:.2f}\n"
        f"  - Avg Pedestrians/Frame : {avg_row['avg_pedestrians']:.2f}\n"
        f"  - Ego vs Side Lane      : {avg_row['ego_lane_pct']:.1f}% Ego / {avg_row['side_lane_pct']:.1f}% Side\n"
        f"  - Risk Distribution     : SAFE {avg_row['safe_pct']:.1f}% | CAUTION {avg_row['caution_pct']:.1f}% | DANGER {avg_row['danger_pct']:.1f}%\n"
        f"  - Safety Events Logged  : FCW={avg_row['fcw_frames']} | PCW={avg_row['pcw_frames']} | LaneChange={avg_row['lane_change_frames']}\n"
        "========================================================================\n"
    )
    with open(sum_txt, "w", encoding="utf-8") as f:
        f.write(txt_content)
    print("\n" + txt_content)

    # 4. Generate 3-panel publication chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    labels = [f"V{i+1}" for i in range(len(summary_rows))]

    # Panel 1: Latency Breakdown (Avg)
    seg_short = seg_active_name.split(" ")[0]
    comps = [f"{yolo_active_name}\n+ByteTrack", seg_short, "Context\nEngine", "HUD\nVisualizer"]
    vals = [avg_row["yolo_ms"], avg_row["segformer_ms"], avg_row["context_engine_ms"], avg_row["visualizer_ms"]]
    colors = ["#2563eb", "#7c3aed", "#10b981", "#f59e0b"]
    bars = axes[0].bar(comps, vals, color=colors, width=0.58)
    axes[0].set_ylim(0, max(vals) * 1.18)
    axes[0].set_title(f"Pipeline Latency Breakdown\n(Total: {avg_row['total_ms']:.1f} ms | {avg_row['end_to_end_fps']:.1f} FPS)", fontweight="bold")
    axes[0].set_ylabel("Latency (ms / frame)")
    axes[0].grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2.0, v + 0.4, f"{v:.2f}ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel 2: Risk Distribution across Real Videos
    safe_v = [r["safe_pct"] for r in summary_rows]
    caut_v = [r["caution_pct"] for r in summary_rows]
    dang_v = [r["danger_pct"] for r in summary_rows]
    x = np.arange(len(labels))
    axes[1].bar(x, safe_v, label="SAFE", color="#10b981")
    axes[1].bar(x, caut_v, bottom=safe_v, label="CAUTION", color="#f59e0b")
    axes[1].bar(x, dang_v, bottom=np.array(safe_v) + np.array(caut_v), label="DANGER", color="#ef4444")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Frame Ratio (%)")
    axes[1].set_title("Risk Level Distribution\nAcross Real Dashcam Videos", fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Context Engine Timeline (Sample Video)
    if best_timeline_rows:
        fx = [r["frame"] for r in best_timeline_rows]
        fv = [r["vehicles"] for r in best_timeline_rows]
        fc = [r["context_ms"] for r in best_timeline_rows]
        ax3 = axes[2]
        l1 = ax3.plot(fx, fv, color="#2563eb", linewidth=1.6, label="Vehicles / Frame")
        ax3.set_xlabel("Frame Index")
        ax3.set_ylabel("Detected Vehicles", color="#2563eb")
        ax3.set_title("Real-Time Context Density &\nContext Engine Latency", fontweight="bold")
        ax3.grid(True, alpha=0.3)
        ax3_r = ax3.twinx()
        l2 = ax3_r.plot(fx, fc, color="#10b981", linewidth=1.2, alpha=0.85, label="Context Engine (ms)")
        ax3_r.set_ylabel("Context Engine Latency (ms)", color="#10b981")
        lines = l1 + l2
        ax3.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8)

    plt.tight_layout()
    chart_p = os.path.join(out_dir, "context_benchmark_charts.png")
    plt.savefig(chart_p, dpi=180)
    print(f"Saved CSVs & chart to: {out_dir}")


if __name__ == "__main__":
    cand_dirs = [r"D:\Download\Workspace\DoAn\*.mp4", r"D:\Download\*.mp4"]
    seen_names = set()
    default_vids = []
    for pat in cand_dirs:
        for vp in sorted(glob.glob(pat)):
            bn = os.path.basename(vp)
            if bn not in seen_names:
                seen_names.add(bn)
                default_vids.append(vp)
    out_folder = str(REPO_DIR / "results" / "context_representation")
    benchmark_videos(default_vids, out_folder, max_frames_per_video=150)
