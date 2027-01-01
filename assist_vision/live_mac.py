"""Live macOS Wine window capture -> perception -> State Tracker -> atomic `live_state.json`."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import cv2
import numpy as np

from assist_vision.ocr import macos_autorelease_pool
from assist_vision.perception import FramePerception
from assist_vision.rois import detect_canvas_crop
from assist_vision.tracker import GameStateTracker, write_atomic_json


def find_macos_window_id(
    owner_contains: str = "wine",
    title_contains: str | None = "PUKEY",
) -> tuple[int, str, str] | None:
    """Find the largest matching on-screen macOS window via CoreGraphics `CGWindowListCopyWindowInfo`."""
    if sys.platform != "darwin":
        raise RuntimeError("live_mac capture is only supported on macOS")

    import Quartz

    with macos_autorelease_pool():
        options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
        win_list = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
        if not win_list:
            return None

        my_pid = os.getpid()
        owner_needle = owner_contains.strip().lower() if owner_contains else ""
        title_needle = title_contains.strip().lower() if title_contains else ""

        best: tuple[float, int, str, str] | None = None
        for info in win_list:
            if int(info.get("kCGWindowOwnerPID", -1)) == my_pid:
                continue
            if int(info.get("kCGWindowLayer", -1)) != 0:
                continue
            if float(info.get("kCGWindowAlpha", 1.0)) <= 0.01:
                continue
            bounds = info.get("kCGWindowBounds") or {}
            w = float(bounds.get("Width", 0.0))
            h = float(bounds.get("Height", 0.0))
            if w < 240.0 or h < 180.0:
                continue
            owner = str(info.get("kCGWindowOwnerName", "") or "")
            title = str(info.get("kCGWindowName", "") or "")
            if owner_needle and owner_needle not in owner.lower():
                continue
            if title_needle and title_needle not in title.lower():
                continue
            area = w * h
            wid = int(info["kCGWindowNumber"])
            if best is None or area > best[0]:
                best = (area, wid, owner, title)

        if best is None:
            return None
        return (best[1], best[2], best[3])


def _owner_window_has_redacted_title(owner_contains: str) -> bool:
    """Return True if an on-screen window matches `owner_contains` but has an empty title (permission hint)."""
    if sys.platform != "darwin" or not owner_contains:
        return False
    import Quartz

    with macos_autorelease_pool():
        options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
        win_list = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
        if not win_list:
            return False
        my_pid = os.getpid()
        needle = owner_contains.strip().lower()
        for info in win_list:
            if int(info.get("kCGWindowOwnerPID", -1)) == my_pid:
                continue
            if int(info.get("kCGWindowLayer", -1)) != 0:
                continue
            owner = str(info.get("kCGWindowOwnerName", "") or "")
            title = str(info.get("kCGWindowName", "") or "")
            if needle in owner.lower() and not title:
                return True
        return False


def capture_window_bgr(window_id: int) -> np.ndarray | None:
    """Capture a single macOS window by `CGWindowID` (excludes overlays sitting above it!)."""
    import Quartz

    with macos_autorelease_pool():
        cg_img = Quartz.CGWindowListCreateImage(
            Quartz.CGRectNull,
            Quartz.kCGWindowListOptionIncludingWindow,
            window_id,
            Quartz.kCGWindowImageBoundsIgnoreFraming | Quartz.kCGWindowImageBestResolution,
        )
        if cg_img is None:
            return None

        width = int(Quartz.CGImageGetWidth(cg_img))
        height = int(Quartz.CGImageGetHeight(cg_img))
        bpr = int(Quartz.CGImageGetBytesPerRow(cg_img))
        bpp = int(Quartz.CGImageGetBitsPerPixel(cg_img))
        if width <= 0 or height <= 0 or bpp != 32 or bpr < width * 4:
            return None

        provider = Quartz.CGImageGetDataProvider(cg_img)
        cf_data = Quartz.CGDataProviderCopyData(provider)
        if cf_data is None:
            return None
        buf = np.frombuffer(cf_data, dtype=np.uint8)
        min_needed = (height - 1) * bpr + width * 4
        if buf.size < min_needed:
            return None

        # Safe row-stride slicing handles backing stores that omit trailing padding on the last row.
        if buf.size >= height * bpr:
            bgra = buf[: height * bpr].reshape((height, bpr))[:, : width * 4].reshape((height, width, 4))
        else:
            bgra = np.empty((height, width, 4), dtype=np.uint8)
            for row in range(height):
                start = row * bpr
                bgra[row] = buf[start : start + width * 4].reshape((width, 4))
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)


def _capture_with_screencapture(window_id: int) -> np.ndarray | None:
    """Bounded fallback for stalled Quartz captures. Target the game window only."""
    with tempfile.TemporaryDirectory(prefix="pgst-") as tmp:
        png = Path(tmp) / "window.png"
        try:
            subprocess.run(
                ["/usr/sbin/screencapture", "-x", "-o", f"-l{window_id}", "-t", "png", str(png)],
                check=True, timeout=2.0, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return cv2.imread(str(png)) if png.is_file() else None


class _WindowCapture:
    """Keep at most one outstanding Quartz call and never replay a late frame."""

    def __init__(self) -> None:
        self.pending: Future[np.ndarray | None] | None = None

    def grab(self, window_id: int) -> np.ndarray | None:
        if self.pending is not None and not self.pending.done():
            return _capture_with_screencapture(window_id)

        result: Future[np.ndarray | None] = Future()

        def capture() -> None:
            try:
                result.set_result(capture_window_bgr(window_id))
            except Exception as exc:
                result.set_exception(exc)

        self.pending = result
        threading.Thread(target=capture, daemon=True).start()
        try:
            frame = result.result(timeout=1.0)
        except TimeoutError:
            frame = None
        return frame if frame is not None else _capture_with_screencapture(window_id)


def _compute_frame_motion(
    cur_frame_bgr: np.ndarray,
    prev_small_gray: np.ndarray | None,
) -> tuple[np.ndarray, float, float]:
    """Return `(small_gray, global_mad, max_tile_mad)` to catch subtle hand/glass/hover edits."""
    small = cv2.resize(
        cv2.cvtColor(cur_frame_bgr, cv2.COLOR_BGR2GRAY),
        (160, 90),
        interpolation=cv2.INTER_AREA,
    )
    if prev_small_gray is None or prev_small_gray.shape != small.shape:
        return small, 255.0, 255.0
    diff = np.abs(small.astype(np.float32) - prev_small_gray.astype(np.float32))
    global_mad = float(diff.mean())
    # A single digit is only a few pixels wide on this thumbnail.
    max_tile_mad = float(diff.reshape(9, 10, 16, 10).mean(axis=(1, 3)).max())
    return small, global_mad, max_tile_mad


def _format_hand_summary(active_hand: list[int]) -> str:
    from assist_vision.cards import ACTIVE_TRICK_NAMES

    parts = [
        f"{name}x{cnt}"
        for name, cnt in zip(ACTIVE_TRICK_NAMES, active_hand)
        if cnt > 0
    ]
    return ",".join(parts) if parts else "empty"


def run_live_loop(
    out_json: Path,
    *,
    owner_contains: str = "wine",
    title_contains: str | None = "PUKEY",
    preset: str = "stage3_full_battle",
    poll_hz: float = 8.0,
    card_detector: str = "auto",
) -> None:
    perception = FramePerception(use_apple_vision=True, card_detector=card_detector)
    tracker = GameStateTracker(preset=preset, debounce_frames=1)
    capture = _WindowCapture()

    interval = 1.0 / max(0.5, poll_hz)
    last_wid: int | None = None
    tracker_wid: int | None = None
    published: bool | None = None
    last_analysis = 0.0
    last_small_gray: np.ndarray | None = None
    locked_crop_key: tuple[int, int, int] | None = None
    static_streak: int = 0
    permission_hint_printed: bool = False

    print(
        f"[assist_vision] watching macOS window (owner~={owner_contains!r}, title~={title_contains!r}, hz={poll_hz:.1f}) -> {out_json}",
        flush=True,
    )

    try:
        while True:
            t0 = time.perf_counter()
            with macos_autorelease_pool():
                found = find_macos_window_id(owner_contains=owner_contains, title_contains=title_contains)
                if found is None:
                    if last_wid is not None:
                        print("[assist_vision] target window lost; waiting...", flush=True)
                        last_wid = None
                        locked_crop_key = None
                        perception.explicit_crop = None
                    if (
                        not permission_hint_printed
                        and title_contains
                        and _owner_window_has_redacted_title(owner_contains)
                    ):
                        print(
                            "[assist_vision] hint: matching owner window has an empty title — "
                            "grant macOS Screen Recording permission to your terminal (or pass --window-title '').",
                            flush=True,
                        )
                        permission_hint_printed = True
                    time.sleep(max(0.5, interval))
                    continue

                permission_hint_printed = False
                wid, owner, title = found
                if wid != last_wid:
                    print(f"[assist_vision] attached window id={wid} owner={owner!r} title={title!r}", flush=True)
                    if tracker_wid is not None and tracker_wid != wid:
                        tracker = GameStateTracker(preset=preset, debounce_frames=1)
                    tracker_wid = wid
                    published = None
                    last_wid = wid
                    locked_crop_key = None

                frame = capture.grab(wid)
                if frame is None:
                    time.sleep(interval)
                    continue

                # Lock 16:9 canvas crop per (window_id, w, h) on a non-dark frame so dark scenes never zoom in.
                crop_key = (wid, frame.shape[1], frame.shape[0])
                if locked_crop_key != crop_key:
                    if float(frame.mean()) < 16.0:
                        time.sleep(interval)
                        continue
                    perception.reset_cache()
                    last_small_gray = None
                    perception.explicit_crop = detect_canvas_crop(frame)
                    locked_crop_key = crop_key

                # Motion gate: allow 2 consecutive static frames after motion so multi-frame convergence
                # (_empty_hand_streak, bottle EMA crossover) completes before sleeping on static screens.
                small, global_mad, max_tile_mad = _compute_frame_motion(frame, last_small_gray)
                if global_mad < 0.45 and max_tile_mad < 1.2:
                    static_streak += 1
                    if static_streak > 2 and t0 - last_analysis < 1.0 and not tracker.has_pending_result and published is not False:
                        dt = time.perf_counter() - t0
                        if dt < interval:
                            time.sleep(interval - dt)
                        continue
                else:
                    static_streak = 0
                last_small_gray = small
                last_analysis = t0

                reading = perception.analyze(frame, ts_sec=t0, rack_hint=tracker.rack_hint, hand_limit=tracker.hand_limit)
                out = tracker.update(reading)
                if out.withdraw and published is not False:
                    # Explicit withdrawal differs from transient OCR failures.
                    if published or out_json.exists():
                        write_atomic_json(out_json, None)
                    print(
                        f"[assist_vision] waiting ({reading.screen_type} / {out.state['phase']}): "
                        f"{out.event_note or 'awaiting confirmed state'}",
                        flush=True,
                    )
                    published = False
                if out.valid and out.ready_to_publish and (not published or out.state_changed or not out_json.exists()):
                    write_atomic_json(out_json, out.state)
                    published = True
                    st = out.state
                    print(
                        f"[assist_vision] {st['phase']} T{st['turn']} | "
                        f"YOU {st['player_intox']}/{st['player_limit']} "
                        f"FEMME {st['femme_intox']}/{st['femme_limit']} "
                        f"Coins {st['coins']} | Hand: {_format_hand_summary(st['active_hand'])} | "
                        f"{out.event_note}",
                        flush=True,
                    )
                elif not out.valid:
                    print(f"[assist_vision] skipped invalid update: {out.validation_error}", flush=True)

            dt = time.perf_counter() - t0
            if dt < interval:
                time.sleep(interval - dt)
    except KeyboardInterrupt:
        print("\n[assist_vision] stopped.", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live macOS Wine capture & PublicState JSON emitter for shottrick-assist."
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        required=True,
        help="Path to write live PublicState JSON (pass same path to `shottrick-assist --state-json`).",
    )
    parser.add_argument("--window-owner", type=str, default="wine", help="Owner substring (default: wine).")
    parser.add_argument(
        "--window-title",
        type=str,
        default="PUKEY",
        help="Window title substring (pass '' to match any Wine window).",
    )
    parser.add_argument("--preset", type=str, default="stage3_full_battle", help="GameConfig preset.")
    parser.add_argument("--hz", type=float, default=8.0, help="Max capture/perception polling rate (Hz).")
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
    title = args.window_title if args.window_title else None
    run_live_loop(
        args.out_json,
        owner_contains=args.window_owner,
        title_contains=title,
        preset=args.preset,
        poll_hz=args.hz,
        card_detector=args.card_detector,
    )


if __name__ == "__main__":
    main()
