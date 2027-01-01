"""Extract real PGST backgrounds, tooltips, card rose-frame, and passive artwork from screenshot dumps."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np

from assist_vision.rois import ROI_WIDE_HAND_CARDS, normalize_frame_to_1080p

BG_SCREENS = frozenset({"BottleDecision", "PickGlass", "TableView", "FemmeTrickDecision", "TrickTarget", "Menu"})


def _is_distinct(thumbs: list[np.ndarray], cand: np.ndarray, min_mad: float) -> bool:
    for prev in thumbs:
        if float(np.abs(prev.astype(np.float32) - cand.astype(np.float32)).mean()) < min_mad:
            return False
    return True


def extract_assets(
    pgm_dir: Path,
    out_dir: Path,
    *,
    max_backgrounds: int = 240,
    max_tooltips: int = 40,
) -> dict[str, int]:
    bg_dir = out_dir / "backgrounds"
    tt_dir = out_dir / "tooltips"
    frame_dir = out_dir / "card_frame"
    passive_dir = out_dir / "passive_arts"
    for d in (bg_dir, tt_dir, frame_dir, passive_dir):
        d.mkdir(parents=True, exist_ok=True)

    bg_thumbs: list[np.ndarray] = []
    tt_thumbs: list[np.ndarray] = []
    n_bg = 0
    n_tt = 0
    n_passive = 0
    frame_extracted = False
    saved_passives: set[str] = set()

    for rp in sorted(pgm_dir.glob("*.reading")):
        png = rp.with_suffix(".png")
        if not png.is_file():
            continue
        r = pickle.loads(rp.read_bytes())

        # 1. Non-hand real backgrounds (bottles, glasses, table, menus, dark borders)
        if r.screen_type in BG_SCREENS and n_bg < max_backgrounds:
            raw = cv2.imread(str(png), cv2.IMREAD_COLOR)
            if raw is None:
                continue
            frame = normalize_frame_to_1080p(raw)
            crop = ROI_WIDE_HAND_CARDS.crop(frame)
            thumb = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (96, 24), interpolation=cv2.INTER_AREA)
            if _is_distinct(bg_thumbs, thumb, min_mad=3.0):
                cv2.imwrite(str(bg_dir / f"bg_{n_bg:04d}_{r.screen_type}_{png.stem}.jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                bg_thumbs.append(thumb)
                n_bg += 1
            continue

        # 2. Real tooltips (x=456..1456, y=826..960 in 1080p)
        if r.screen_type in ("TrickPhase", "HandView", "DiscardExcess") and r.hovered_card is not None and n_tt < max_tooltips:
            raw = cv2.imread(str(png), cv2.IMREAD_COLOR)
            if raw is None:
                continue
            frame = normalize_frame_to_1080p(raw)
            tt = frame[826:960, 456:1456]
            thumb = cv2.resize(cv2.cvtColor(tt, cv2.COLOR_BGR2GRAY), (96, 16), interpolation=cv2.INTER_AREA)
            if _is_distinct(tt_thumbs, thumb, min_mad=2.5):
                cv2.imwrite(str(tt_dir / f"tt_{n_tt:03d}_{r.hovered_card}_{png.stem}.png"), tt)
                tt_thumbs.append(thumb)
                n_tt += 1

        # 3. Extract rose frame header & side border from clean upright dark-art card (h18.png Check)
        if not frame_extracted and png.name == "h18.png":
            frame = normalize_frame_to_1080p(cv2.imread(str(png), cv2.IMREAD_COLOR))
            # Central Check card in h18.png: outer left=718, art=(741..893, 738..879), rose header y=662..738
            # Left 2 roses sit in x=718..814 (96px), y=666..734 (68px, no top bg or bottom flame).
            left_hdr = frame[666:734, 718:814]  # 68 x 96
            right_hdr = cv2.flip(left_hdr, 1)   # 68 x 96
            rose_hdr = np.hstack([left_hdr, right_hdr])  # 68 x 192
            cv2.imwrite(str(frame_dir / "rose_header.png"), rose_hdr)

            # Left border strip (alongside artwork y=738..930, x=718..741 -> 192 x 23)
            left_border = frame[738:930, 718:741]
            cv2.imwrite(str(frame_dir / "left_border.png"), left_border)
            frame_extracted = True

        # 4. Extract real passive artwork (BadBuzz from clean m16.png, DevilLiver from n6.png)
        if png.name == "m16.png" and "BadBuzz" not in saved_passives:
            frame = normalize_frame_to_1080p(cv2.imread(str(png), cv2.IMREAD_COLOR))
            # BadBuzz is rightmost card in m16.png (no tooltip), tilted clockwise (~-16 deg) -> rotate -16? wait: cv2 +angle is CCW!
            # Right-tilted card needs +18 deg CCW rotation to stand upright.
            patch = frame[755:935, 1185:1385]
            mat = cv2.getRotationMatrix2D((patch.shape[1] * 0.5, patch.shape[0] * 0.5), 18.0, 1.0)
            rot = cv2.warpAffine(patch, mat, (patch.shape[1], patch.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            art = rot[30:152, 32:162]
            cv2.imwrite(str(passive_dir / "BadBuzz.png"), art)
            saved_passives.add("BadBuzz")
            n_passive += 1

        if png.name == "n6.png" and "DevilLiver" not in saved_passives:
            frame = normalize_frame_to_1080p(cv2.imread(str(png), cv2.IMREAD_COLOR))
            patch = frame[700:855, 1055:1245]
            mat = cv2.getRotationMatrix2D((patch.shape[1] * 0.5, patch.shape[0] * 0.5), 16.0, 1.0)
            rot = cv2.warpAffine(patch, mat, (patch.shape[1], patch.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            art = rot[24:138, 30:158]
            cv2.imwrite(str(passive_dir / "DevilLiver.png"), art)
            saved_passives.add("DevilLiver")
            n_passive += 1

    return {"backgrounds": n_bg, "tooltips": n_tt, "frame": int(frame_extracted), "passives": n_passive}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract real PGST assets for synthetic card dataset.")
    parser.add_argument("--pgm-dir", type=Path, required=True, help="Directory containing .png and .reading files.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output raw_assets directory.")
    parser.add_argument("--max-bg", type=int, default=240)
    parser.add_argument("--max-tt", type=int, default=40)
    args = parser.parse_args()
    counts = extract_assets(args.pgm_dir, args.out_dir, max_backgrounds=args.max_bg, max_tooltips=args.max_tt)
    print(f"[extract_assets] extracted: {counts} -> {args.out_dir}")


if __name__ == "__main__":
    main()
