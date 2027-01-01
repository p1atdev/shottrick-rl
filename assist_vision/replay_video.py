"""Offline gameplay video replay runner for verifying PGST perception + State Tracker accuracy."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2

from assist_vision.ocr import macos_autorelease_pool
from assist_vision.perception import FramePerception
from assist_vision.tracker import GameStateTracker, write_atomic_json


def _parse_crop(spec: str | None) -> tuple[int, int, int, int] | None:
    if not spec:
        return None
    parts = [int(p.strip()) for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--crop must be 'x,y,w,h', got {spec!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def replay_video(
    video_path: str | Path,
    *,
    sample_fps: float = 1.0,
    preset: str = "stage3_full_battle",
    explicit_crop: tuple[int, int, int, int] | None = None,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    out_timeline: Path | None = None,
    emit_live_json: Path | None = None,
    use_apple_vision: bool = True,
    card_detector: str = "auto",
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"failed to open video: {video_path}")

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = total_frames / max(1.0, native_fps)
        stop_sec = min(duration_sec, end_sec) if end_sec is not None else duration_sec

        perception = FramePerception(
            use_apple_vision=use_apple_vision,
            explicit_crop=explicit_crop,
            card_detector=card_detector,
        )
        tracker = GameStateTracker(preset=preset, debounce_frames=1)

        screen_counts: Counter[str] = Counter()
        validation_errors: list[dict[str, Any]] = []
        timeline: list[dict[str, Any]] = []

        t_wall_0 = time.perf_counter()
        step_frames = max(1, int(round(native_fps / max(0.1, sample_fps))))
        start_frame = max(0, int(round(max(0.0, start_sec) * native_fps)))
        stop_frame = int(round(stop_sec * native_fps))
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        cur_frame = start_frame
        processed = 0
        published = emit_live_json is not None and emit_live_json.exists()

        while cur_frame <= stop_frame:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            cur_sec = cur_frame / max(1.0, native_fps)
            with macos_autorelease_pool():
                reading = perception.analyze(frame, ts_sec=cur_sec, rack_hint=tracker.rack_hint,
                                             hand_limit=tracker.hand_limit)
            screen_counts[reading.screen_type] += 1
            out = tracker.update(reading)
            processed += 1
            if emit_live_json is not None and published and out.withdraw:
                write_atomic_json(emit_live_json, None)
                published = False

            if not out.valid:
                validation_errors.append(
                    {
                        "ts_sec": round(cur_sec, 2),
                        "screen_type": reading.screen_type,
                        "error": out.validation_error,
                    }
                )
            elif out.state_changed or out.phase_changed:
                st = out.state
                entry = {
                    "ts_sec": round(cur_sec, 2),
                    "screen": reading.screen_type,
                    "phase": st["phase"],
                    "turn": st["turn"],
                    "lives": st["lives"],
                    "femme": f"{st['femme_intox']}/{st['femme_limit']}",
                    "player": f"{st['player_intox']}/{st['player_limit']}",
                    "coins": st["coins"],
                    "ft_active": st["active_femme_tricks"],
                    "ft_proposed": st["proposed_femme_tricks"],
                    "restricted_trick": st["restricted_trick"],
                    "bottles": st["offered_bottles"],
                    "glasses": [
                        (
                            f"{g['current_revealed']}({'PUB' if g['publicly_revealed'] else 'CHK'})x{g['blessing_mult']}"
                            if g["current_revealed"]
                            else f"???x{g['blessing_mult']}"
                        )
                        for g in st["glasses"]
                    ],
                    "hand_total": sum(st["active_hand"]),
                    "note": out.event_note,
                }
                timeline.append(entry)
            if emit_live_json is not None and out.ready_to_publish and (out.state_changed or not published):
                write_atomic_json(emit_live_json, out.state)
                published = True

            # Advance sequentially via grab() instead of random keyframe seeking per sample.
            cur_frame += 1
            # Once a result appears, sample the rolling digits at live speed
            # even on a low-FPS timeline. Never trust a single sample.
            step = min(step_frames, max(1, round(native_fps / 8))) if tracker.has_pending_result else step_frames
            for _ in range(step - 1):
                if cur_frame > stop_frame or not cap.grab():
                    cur_frame = stop_frame + 1
                    break
                cur_frame += 1
    finally:
        cap.release()
    elapsed = time.perf_counter() - t_wall_0

    report = {
        "video": str(video_path),
        "duration_sec": round(duration_sec, 2),
        "processed_frames": processed,
        "elapsed_sec": round(elapsed, 2),
        "ms_per_frame": round((elapsed / max(1, processed)) * 1000.0, 1),
        "screen_counts": dict(screen_counts),
        "timeline_events": len(timeline),
        "validation_error_count": len(validation_errors),
        "validation_errors": validation_errors[:20],
        "final_state": tracker.last_valid_state,
        "timeline": timeline,
    }

    if out_timeline is not None:
        out_timeline.parent.mkdir(parents=True, exist_ok=True)
        out_timeline.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay a PGST gameplay recording through assist_vision.")
    parser.add_argument("--video", type=Path, required=True, help="Path to .mov/.mp4 recording.")
    parser.add_argument("--fps", type=float, default=1.0, help="Sampling FPS (default: 1.0).")
    parser.add_argument("--preset", type=str, default="stage3_full_battle", help="GameConfig preset.")
    parser.add_argument("--crop", type=str, default=None, help="Optional explicit crop 'x,y,w,h'.")
    parser.add_argument("--start", type=float, default=0.0, help="Start timestamp in seconds.")
    parser.add_argument("--end", type=float, default=None, help="Optional end timestamp in seconds.")
    parser.add_argument("--out", type=Path, default=None, help="Write full JSON timeline report here.")
    parser.add_argument(
        "--emit-live-json",
        type=Path,
        default=None,
        help="Optionally write each updated PublicState to this file (for testing shottrick-assist).",
    )
    parser.add_argument("--no-apple-vision", action="store_true", help="Disable macOS Apple Vision OCR.")
    parser.add_argument(
        "--card-detector",
        type=str,
        default="auto",
        choices=("auto", "onnx", "template"),
        help="Hand card detector backend (default: auto).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = replay_video(
        args.video,
        sample_fps=args.fps,
        preset=args.preset,
        explicit_crop=_parse_crop(args.crop),
        start_sec=args.start,
        end_sec=args.end,
        out_timeline=args.out,
        emit_live_json=args.emit_live_json,
        use_apple_vision=not args.no_apple_vision,
        card_detector=args.card_detector,
    )
    summary = {k: v for k, v in report.items() if k != "timeline"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
