"""Synthetic fanned-hand dataset generator (v2) for PGST trick card detection (YOLO format).

Uses real game assets when provided (`--assets-dir`, produced by `extract_assets.py`):
  - `backgrounds/`: real non-hand PGST frames (bottles, glasses, table, menus)
  - `tooltips/`: real PGST hover tooltip overlays (`x=456..1456, y=826..960`)
  - `card_frame/`: real 4-rose top header (`rose_header.png`) & side gold-thorn border (`left_border.png`)
  - `passive_arts/`: real `BadBuzz` / `DevilLiver` artwork rendered as unlabeled distractors

Models real PGST hand geometry across HandView, TrickPhase, and dense 8..10-card DiscardExcess,
including heavily occluded outer-edge cards (only top 15..35px of artwork above tooltip) and
dimmed Restriction / selected-for-discard cards.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from training.vision import (
    ACTIVE_TRICK_CLASS_NAMES,
    CARD_CLASS_NAMES,
    PASSIVE_CARD_CLASS_NAMES,
)

ROI_W: int = 1480
ROI_H: int = 380
ROI_ORIGIN_Y: int = 580  # Canonical 1080p top of ROI_WIDE_HAND_CARDS
BASE_TEMPLATE_SCALE: float = 0.5  # card_templates.npz was captured at 0.5x canonical 1080p


@dataclass(frozen=True)
class PlacedCard:
    class_id: int  # -1 for passive distractor
    name: str
    art_quad: np.ndarray  # (4, 2) float32 corners of artwork inside canvas
    cx: float
    cy: float
    bright: bool


@dataclass
class SynthAssets:
    backgrounds: list[np.ndarray]
    tooltips: list[np.ndarray]
    rose_header: np.ndarray | None
    left_border: np.ndarray | None
    passive_arts: list[np.ndarray]


def _load_templates(template_path: Path) -> dict[str, np.ndarray]:
    data = np.load(template_path)
    out: dict[str, np.ndarray] = {}
    for name in ACTIVE_TRICK_CLASS_NAMES:
        if name not in data.files:
            raise KeyError(f"missing template {name!r} in {template_path}")
        out[name] = data[name].astype(np.uint8)
    passive_path = template_path.parent / "passive_templates.npz"
    if passive_path.is_file():
        pdata = np.load(passive_path)
        for name in PASSIVE_CARD_CLASS_NAMES:
            if name in pdata.files:
                out[name] = pdata[name].astype(np.uint8)
    for name in PASSIVE_CARD_CLASS_NAMES:
        if name not in out:
            if name in data.files:
                out[name] = data[name].astype(np.uint8)
            else:
                raise KeyError(f"missing passive template {name!r} in {passive_path} or {template_path}")
    return out


def _load_images_in_dir(directory: Path | None) -> list[np.ndarray]:
    if directory is None or not directory.is_dir():
        return []
    imgs: list[np.ndarray] = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        for p in sorted(directory.glob(ext)):
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is not None and im.size > 0:
                imgs.append(im)
    return imgs


def load_synth_assets(
    assets_dir: Path | None = None,
    bg_dir: Path | None = None,
) -> SynthAssets:
    bgs = _load_images_in_dir(bg_dir)
    tts: list[np.ndarray] = []
    rose_header: np.ndarray | None = None
    left_border: np.ndarray | None = None
    passives: list[np.ndarray] = []

    if assets_dir is not None and assets_dir.is_dir():
        if not bgs:
            bgs = _load_images_in_dir(assets_dir / "backgrounds")
        tts = _load_images_in_dir(assets_dir / "tooltips")
        passives = _load_images_in_dir(assets_dir / "passive_arts")
        rh_path = assets_dir / "card_frame" / "rose_header.png"
        lb_path = assets_dir / "card_frame" / "left_border.png"
        if rh_path.is_file():
            rose_header = cv2.imread(str(rh_path), cv2.IMREAD_COLOR)
        if lb_path.is_file():
            left_border = cv2.imread(str(lb_path), cv2.IMREAD_COLOR)

    return SynthAssets(
        backgrounds=bgs,
        tooltips=tts,
        rose_header=rose_header,
        left_border=left_border,
        passive_arts=passives,
    )


def _make_background(
    rng: np.random.Generator,
    w: int,
    h: int,
    assets: SynthAssets,
) -> np.ndarray:
    if assets.backgrounds and rng.random() < 0.85:
        src = assets.backgrounds[int(rng.integers(0, len(assets.backgrounds)))]
        sh, sw = src.shape[:2]
        if sw == w and sh == h:
            bg = src.copy()
        elif sw >= w and sh >= h:
            x0 = int(rng.integers(0, sw - w + 1))
            y0 = int(rng.integers(0, sh - h + 1))
            bg = src[y0 : y0 + h, x0 : x0 + w].copy()
        else:
            bg = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)
        # Mild photometric jitter on real backgrounds (TrickPhase dims table vs HandView)
        if rng.random() < 0.65:
            scale = float(rng.uniform(0.35, 1.15))
            bg = np.clip(bg.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        return bg

    # Synthetic fallback dark bar table gradient
    y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_grad = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    top_col = rng.uniform([10, 8, 12], [58, 42, 68]).astype(np.float32)
    bot_col = rng.uniform([4, 4, 6], [28, 22, 36]).astype(np.float32)
    bg = top_col * (1.0 - y_grad[:, :, None]) + bot_col * y_grad[:, :, None]
    wave = np.sin((x_grad * rng.uniform(2.0, 8.0) + rng.uniform(0, 6.28))) * rng.uniform(2.0, 10.0)
    bg = bg + wave[:, :, None]
    return np.clip(bg, 0, 255).astype(np.uint8)


def _style_rose_header(
    rose_hdr: np.ndarray,
    target_w: int,
    target_h: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resize real 4-rose header and optionally dim trailing roses to simulate Lv.1..Lv.4."""
    hdr = cv2.resize(rose_hdr, (target_w, target_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    lv = int(rng.integers(1, 5))
    if lv < 4:
        # Four roses sit across ~[0.08..0.92] width; dim inactive roses on the right
        dim_x = int(round(target_w * (0.08 + 0.21 * lv)))
        hdr[int(target_h * 0.22) :, dim_x : int(target_w * 0.92)] *= float(rng.uniform(0.32, 0.55))
    return np.clip(hdr, 0, 255).astype(np.uint8)


def _build_card_sprite(
    art_bgr: np.ndarray | None,
    scale: float,
    rng: np.random.Generator,
    assets: SynthAssets,
    *,
    dim_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Build a realistic PGST framed vertical card sprite matching real 4-rose header + gold borders."""
    k = scale / BASE_TEMPLATE_SCALE
    if art_bgr is not None:
        aw = max(32, int(round(art_bgr.shape[1] * k)))
        ah = max(32, int(round(art_bgr.shape[0] * k)))
        interp = cv2.INTER_CUBIC if k > 1.0 else cv2.INTER_AREA
        art = cv2.resize(art_bgr, (aw, ah), interpolation=interp)
    elif assets.passive_arts and rng.random() < 0.85:
        src = assets.passive_arts[int(rng.integers(0, len(assets.passive_arts)))]
        aw = max(32, int(round(56 * k)))
        ah = max(32, int(round(52 * k)))
        art = cv2.resize(src, (aw, ah), interpolation=cv2.INTER_LINEAR)
    else:
        aw = max(32, int(round(56 * k)))
        ah = max(32, int(round(52 * k)))
        base_col = rng.integers(15, 55, size=(1, 1, 3), dtype=np.uint8)
        art = np.broadcast_to(base_col, (ah, aw, 3)).copy()
        accent = (int(rng.integers(30, 110)), int(rng.integers(15, 60)), int(rng.integers(60, 140)))
        cv2.circle(art, (aw // 2, ah // 2), min(aw, ah) // 3, accent, -1)

    # Exact PGST proportions measured on 1080p frames:
    # art ~ 153x142, rose header ~ 72px tall above art, side borders ~ 22px each, lower art ~ 85px below art
    border_w = max(8, int(round(aw * rng.uniform(0.13, 0.16))))
    header_h = max(24, int(round(ah * rng.uniform(0.46, 0.54))))
    lower_h = max(30, int(round(ah * rng.uniform(0.55, 0.72))))
    cw = aw + 2 * border_w
    ch = header_h + ah + lower_h

    sprite = np.zeros((ch, cw, 3), dtype=np.uint8)

    # 1. Top 4-rose header
    if assets.rose_header is not None:
        sprite[:header_h, :] = _style_rose_header(assets.rose_header, cw, header_h, rng)
    else:
        sprite[:header_h, :] = (18, 16, 48)
        cv2.rectangle(sprite, (1, 1), (cw - 2, header_h - 1), (40, 110, 150), 2)

    # 2. Artwork + plausible lower artwork continuation (mirrored/faded bottom strip so full card looks natural)
    sprite[header_h : header_h + ah, border_w : border_w + aw] = art
    tail_src = cv2.flip(art[max(0, ah - lower_h) :, :], 0)
    tail = cv2.resize(tail_src, (aw, lower_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    fade = np.linspace(0.85, 0.40, lower_h, dtype=np.float32)[:, None, None]
    sprite[header_h + ah :, border_w : border_w + aw] = np.clip(tail * fade, 0, 255).astype(np.uint8)

    # 3. Left & right gold-thorn borders alongside artwork + lower strip
    side_h = ah + lower_h
    if assets.left_border is not None:
        lb = cv2.resize(assets.left_border, (border_w, side_h), interpolation=cv2.INTER_AREA)
        sprite[header_h:, :border_w] = lb
        sprite[header_h:, cw - border_w :] = cv2.flip(lb, 1)
    else:
        sprite[header_h:, :border_w] = (20, 22, 55)
        sprite[header_h:, cw - border_w :] = (20, 22, 55)

    # Per-card photometric variation (brightness/contrast/color tint + Restriction/discard dimming)
    alpha_c = float(rng.uniform(0.86, 1.14)) * dim_factor
    beta_c = float(rng.uniform(-8.0, 8.0)) * dim_factor
    tint = rng.uniform(0.93, 1.07, size=(1, 1, 3)).astype(np.float32)
    sprite = np.clip(sprite.astype(np.float32) * alpha_c * tint + beta_c, 0, 255).astype(np.uint8)

    mask = np.full((ch, cw), 255, dtype=np.uint8)
    return sprite, mask, (border_w, header_h, border_w + aw, header_h + ah)


def _paste_rotated_card(
    canvas: np.ndarray,
    occluder_id_map: np.ndarray,
    sprite: np.ndarray,
    mask: np.ndarray,
    art_rect: tuple[int, int, int, int],
    cx_art: float,
    cy_art: float,
    angle_deg: float,
    layer_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate and alpha-blend a card onto `canvas` so its artwork center lands at `(cx_art, cy_art)`."""
    sh, sw = sprite.shape[:2]
    ax1, ay1, ax2, ay2 = art_rect
    art_cx_local = 0.5 * (ax1 + ax2)
    art_cy_local = 0.5 * (ay1 + ay2)

    rad = np.deg2rad(angle_deg)
    cos_a = float(np.cos(rad))
    sin_a = float(np.sin(rad))
    m = np.array(
        [
            [cos_a, sin_a, cx_art - (cos_a * art_cx_local + sin_a * art_cy_local)],
            [-sin_a, cos_a, cy_art - (-sin_a * art_cx_local + cos_a * art_cy_local)],
        ],
        dtype=np.float32,
    )

    h, w = canvas.shape[:2]
    warped_bgr = cv2.warpAffine(
        sprite, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    warped_mask = cv2.warpAffine(
        mask, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )

    fg = warped_mask > 127
    alpha = (warped_mask.astype(np.float32) / 255.0)[:, :, None]
    canvas[:] = np.clip(
        canvas.astype(np.float32) * (1.0 - alpha) + warped_bgr.astype(np.float32) * alpha,
        0,
        255,
    ).astype(np.uint8)
    occluder_id_map[fg] = layer_id

    art_corners = np.array(
        [[ax1, ay1, 1.0], [ax2, ay1, 1.0], [ax2, ay2, 1.0], [ax1, ay2, 1.0]],
        dtype=np.float32,
    )
    art_quad = (art_corners @ m.T).astype(np.float32)

    art_local_mask = np.zeros((sh, sw), dtype=np.uint8)
    art_local_mask[ay1:ay2, ax1:ax2] = 255
    art_warped_mask = cv2.warpAffine(
        art_local_mask, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return art_quad, art_warped_mask > 127


def _draw_tooltip_occlusion(
    canvas: np.ndarray,
    occluder_id_map: np.ndarray,
    rng: np.random.Generator,
    assets: SynthAssets,
) -> None:
    """Overlay a real (or synthetic) PGST hover tooltip panel at its exact 1080p position."""
    h, w = canvas.shape[:2]
    # Real PGST tooltip sits at x=456..1456, y=826..960 -> in ROI (y0=580): y=246..380
    if assets.tooltips and rng.random() < 0.92:
        tt = assets.tooltips[int(rng.integers(0, len(assets.tooltips)))]
        th, tw = tt.shape[:2]
        x1 = int(np.clip(456 + rng.integers(-16, 17), 0, max(0, w - tw)))
        # Slight vertical jitter (y_roi = 238..258) to cover HandView / TrickPhase / DiscardExcess variations
        y1 = int(np.clip(246 + rng.integers(-8, 12), 0, h - 20))
        paste_h = min(th, h - y1)
        paste_w = min(tw, w - x1)
        canvas[y1 : y1 + paste_h, x1 : x1 + paste_w] = tt[:paste_h, :paste_w]
        occluder_id_map[y1 : y1 + paste_h, x1 : x1 + paste_w] = 999
        return

    # Synthetic fallback
    x1 = int(rng.integers(450, 520))
    x2 = min(w, int(rng.integers(1420, 1465)))
    y1 = int(rng.integers(240, 258))
    canvas[y1:h, x1:x2] = (18, 16, 20)
    cv2.rectangle(canvas, (x1 + 210, y1 + 42), (x2 - 220, min(h - 4, y1 + 92)), (55, 220, 80), -1)
    occluder_id_map[y1:h, x1:x2] = 999


def _draw_pink_discard_check(
    canvas: np.ndarray,
    occluder_id_map: np.ndarray,
    cx: float,
    cy: float,
    rng: np.random.Generator,
) -> None:
    """Draw a DiscardExcess bright pink/red check mark near the upper-right of a selected card."""
    px = int(round(cx + rng.uniform(55, 118)))
    py = int(round(cy - rng.uniform(85, 145)))
    col = (int(rng.integers(55, 120)), int(rng.integers(15, 70)), int(rng.integers(205, 255)))
    pts = np.array([[px - 22, py + 4], [px - 6, py + 20], [px + 28, py - 18]], dtype=np.int32)
    cv2.polylines(canvas, [pts], isClosed=False, color=col, thickness=int(rng.integers(7, 13)), lineType=cv2.LINE_AA)
    cv2.polylines(occluder_id_map, [pts], isClosed=False, color=998, thickness=10)


def _apply_global_degradation(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate Wine 540p upscaling, pink scene glow, color/gamma shifts, and compression."""
    out = img.copy()
    h, w = out.shape[:2]

    if rng.random() < 0.38:
        tint = np.array(
            [rng.uniform(0.94, 1.12), rng.uniform(0.84, 1.05), rng.uniform(0.97, 1.20)],
            dtype=np.float32,
        )
        out = np.clip(out.astype(np.float32) * tint[None, None, :], 0, 255).astype(np.uint8)

    if rng.random() < 0.50:
        gamma = float(rng.uniform(0.80, 1.22))
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)

    if rng.random() < 0.35:
        down = float(rng.choice([0.5, 0.667, 0.75]))
        small = cv2.resize(out, (max(32, int(round(w * down))), max(32, int(round(h * down)))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    if rng.random() < 0.20:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=float(rng.uniform(0.4, 1.0)))
    if rng.random() < 0.30:
        noise = rng.normal(0.0, float(rng.uniform(1.2, 5.0)), size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.40:
        quality = int(rng.integers(62, 96))
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec

    return out


def generate_synthetic_sample(
    templates: dict[str, np.ndarray],
    rng: np.random.Generator,
    assets: SynthAssets | list[np.ndarray],
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]], list[PlacedCard]]:
    """Generate one synthetic `1480x380` hand-ROI BGR image and YOLO labels `(cls, xc, yc, bw, bh)`."""
    if isinstance(assets, list):
        assets = SynthAssets(backgrounds=assets, tooltips=[], rose_header=None, left_border=None, passive_arts=[])

    canvas = _make_background(rng, ROI_W, ROI_H, assets)
    occluder_id_map = np.zeros((ROI_H, ROI_W), dtype=np.int32)

    # Layout regimes calibrated directly against real PGST 1080p screenshots
    mode_p = float(rng.random())
    if mode_p < 0.10:
        mode = "empty"
        n_cards = 0
    elif mode_p < 0.35:
        mode = "hand_view"  # Slightly higher fan, 1..7 cards
        n_cards = int(rng.integers(1, 8))
    elif mode_p < 0.68:
        mode = "trick_phase"  # Lower fan where tooltip covers bottom half + right-edge card heavily!
        n_cards = int(rng.integers(1, 8))
    else:
        mode = "discard_dense"  # Tightly fanned 8..10 cards (DiscardExcess)
        n_cards = int(rng.integers(8, 11))

    # Optional Restriction mode: only 1 active trick type stays bright (passives are always dimmed).
    n_active = len(ACTIVE_TRICK_CLASS_NAMES)
    restriction_mode = n_cards >= 2 and rng.random() < 0.22
    allowed_cls = int(rng.integers(0, n_active)) if restriction_mode else -1

    card_specs: list[tuple[int, str]] = []
    for _ in range(n_cards):
        if card_specs and rng.random() < 0.25:
            card_specs.append(card_specs[int(rng.integers(0, len(card_specs)))])
            continue
        cid = int(rng.integers(0, len(CARD_CLASS_NAMES)))
        card_specs.append((cid, CARD_CLASS_NAMES[cid]))

    # Compute real PGST fan coordinates (art center in ROI y = 1080p y - 580)
    positions: list[tuple[float, float, float, float]] = []
    if n_cards > 0:
        if mode == "discard_dense":
            # Measured on 8..10 card DiscardExcess (h4, h9, i7, o4, s10, z78):
            # span ~ 980..1240px, center ~ 740..800, center art cy ~ 215..275, arch ~ 45..80
            dx = float(rng.uniform(118, 148))
            span_w = min(dx * (n_cards - 1), 1240.0)
            center_x = float(rng.uniform(730, 810))
            base_y = float(rng.uniform(215, 272))
            arch = float(rng.uniform(42, 78))
            max_ang = float(rng.uniform(14.0, 22.0))
            base_scale = float(rng.uniform(1.24, 1.40))
        elif mode == "hand_view":
            # Measured on m16/m17/h18: center art cy ~ 200..240, arch ~ 45..70, scale ~ 1.32..1.42
            dx = float(rng.uniform(145, 200))
            span_w = min(dx * max(0, n_cards - 1), 1080.0)
            center_x = float(rng.uniform(780, 855))
            base_y = float(rng.uniform(200, 245))
            arch = float(rng.uniform(35, 70)) if n_cards >= 3 else float(rng.uniform(5, 20))
            max_ang = float(rng.uniform(10.0, 19.0)) if n_cards >= 3 else float(rng.uniform(0.0, 6.0))
            base_scale = float(rng.uniform(1.28, 1.42))
        else:
            # TrickPhase (g6, h25, i12, e6b15): fan sits LOWER (base_y ~ 225..295)!
            # When tooltip sits at y=246, outer cards have only top 15..40px of artwork visible!
            dx = float(rng.uniform(142, 195))
            span_w = min(dx * max(0, n_cards - 1), 1120.0)
            center_x = float(rng.uniform(760, 855))
            base_y = float(rng.uniform(225, 295))
            arch = float(rng.uniform(38, 76)) if n_cards >= 3 else float(rng.uniform(5, 25))
            max_ang = float(rng.uniform(10.0, 20.0)) if n_cards >= 3 else float(rng.uniform(0.0, 7.0))
            base_scale = float(rng.uniform(1.26, 1.42))

        for i in range(n_cards):
            t = 0.0 if n_cards == 1 else (2.0 * i / (n_cards - 1) - 1.0)
            cx = center_x + 0.5 * span_w * t + float(rng.uniform(-10, 10))
            cx = float(np.clip(cx, 90.0, ROI_W - 85.0))
            cy = base_y + arch * (t * t) + float(rng.uniform(-8, 8))
            cy = float(np.clip(cy, 155.0, ROI_H - 25.0))
            ang = -max_ang * t + float(rng.uniform(-2.0, 2.0))
            sc = base_scale * float(rng.uniform(0.97, 1.03))
            positions.append((cx, cy, sc, ang))

    # Optional hovered/raised card drawn on top (matches real hover lift ~30..55px)
    hovered_idx = int(rng.integers(0, n_cards)) if (n_cards > 0 and rng.random() < 0.55) else -1
    if hovered_idx >= 0:
        hx, hy, hsc, hang = positions[hovered_idx]
        positions[hovered_idx] = (
            hx,
            max(135.0, hy - float(rng.uniform(25.0, 55.0))),
            hsc * float(rng.uniform(1.02, 1.08)),
            hang * 0.85,
        )

    order = [i for i in range(n_cards) if i != hovered_idx]
    if hovered_idx >= 0:
        order.append(hovered_idx)

    # Discard selection check marks & dimming
    discard_selected: set[int] = set()
    if mode == "discard_dense" and rng.random() < 0.55:
        n_sel = int(rng.integers(1, min(4, n_cards + 1)))
        discard_selected = set(int(x) for x in rng.choice(n_cards, size=n_sel, replace=False))

    art_masks: list[tuple[int, PlacedCard, np.ndarray]] = []
    for layer_id, idx in enumerate(order, start=1):
        cid, cname = card_specs[idx]
        cx, cy, sc, ang = positions[idx]
        is_passive = cid >= n_active
        is_dim = False
        dim_factor = 1.0
        if restriction_mode and cid != allowed_cls:
            is_dim = True
            dim_factor = float(rng.uniform(0.24, 0.54))
        elif idx in discard_selected:
            is_dim = True
            dim_factor = float(rng.uniform(0.38, 0.66))
        elif is_passive and mode in ("hand_view", "trick_phase") and rng.random() < 0.90:
            # Passive cards (DevilLiver / BadBuzz) are unplayable and rendered dimmed outside DiscardExcess.
            is_dim = True
            dim_factor = float(rng.uniform(0.36, 0.56))

        tpl = templates[cname] if cid >= 0 else None
        sprite, mask, art_rect = _build_card_sprite(tpl, sc, rng, assets, dim_factor=dim_factor)
        art_quad, art_mask = _paste_rotated_card(
            canvas, occluder_id_map, sprite, mask, art_rect, cx, cy, ang, layer_id
        )
        placed = PlacedCard(
            class_id=cid,
            name=cname,
            art_quad=art_quad,
            cx=cx,
            cy=cy,
            bright=not is_dim,
        )
        art_masks.append((layer_id, placed, art_mask))

    for idx in discard_selected:
        cx, cy, _, _ = positions[idx]
        _draw_pink_discard_check(canvas, occluder_id_map, cx, cy, rng)

    # Real PGST screenshots have tooltip open ~65% of the time in TrickPhase/DiscardExcess!
    tt_prob = 0.72 if mode in ("trick_phase", "discard_dense") else 0.45
    if n_cards > 0 and rng.random() < tt_prob:
        _draw_tooltip_occlusion(canvas, occluder_id_map, rng, assets)

    out_h, out_w = canvas.shape[:2]
    labels: list[tuple[int, float, float, float, float]] = []
    kept_cards: list[PlacedCard] = []
    for layer_id, placed, art_mask in art_masks:
        if placed.class_id < 0:
            continue
        full_pixels = int(art_mask.sum())
        if full_pixels == 0:
            continue
        visible = art_mask & (occluder_id_map == layer_id)
        vis_px = int(visible.sum())
        vis_ratio = float(vis_px) / float(full_pixels)
        if vis_ratio < 0.08:
            continue
        ys, xs = np.where(visible)
        if (int(xs.max()) - int(xs.min()) + 1) < 22 or (int(ys.max()) - int(ys.min()) + 1) < 12:
            continue

        qx = placed.art_quad[:, 0]
        qy = placed.art_quad[:, 1]
        bx1 = float(np.clip(qx.min(), 0.0, out_w - 1.0))
        by1 = float(np.clip(qy.min(), 0.0, out_h - 1.0))
        bx2 = float(np.clip(qx.max(), 0.0, out_w - 1.0))
        by2 = float(np.clip(qy.max(), 0.0, out_h - 1.0))
        bw = bx2 - bx1
        bh = by2 - by1
        if bw < 20.0 or bh < 20.0:
            continue

        xc = (bx1 + bx2) * 0.5 / out_w
        yc = (by1 + by2) * 0.5 / out_h
        wn = bw / out_w
        hn = bh / out_h
        labels.append((placed.class_id, xc, yc, wn, hn))
        kept_cards.append(placed)

    out_img = _apply_global_degradation(canvas, rng)
    return out_img, labels, kept_cards


def _generate_chunk(args: tuple[Any, ...]) -> int:
    template_path, assets_dir, bg_dir, split_img_dir, split_lbl_dir, start_idx, count, seed, ext = args
    templates = _load_templates(Path(template_path))
    assets = load_synth_assets(
        Path(assets_dir) if assets_dir else None,
        Path(bg_dir) if bg_dir else None,
    )
    rng = np.random.default_rng(seed)

    for offset in range(count):
        idx = start_idx + offset
        img, labels, _ = generate_synthetic_sample(templates, rng, assets)
        stem = f"hand_{idx:06d}"
        img_path = Path(split_img_dir) / f"{stem}.{ext}"
        lbl_path = Path(split_lbl_dir) / f"{stem}.txt"
        if ext == "jpg":
            cv2.imwrite(str(img_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        else:
            cv2.imwrite(str(img_path), img)
        lines = [f"{cid} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}" for cid, xc, yc, wn, hn in labels]
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return count


def generate_dataset(
    out_dir: Path,
    *,
    template_path: Path | None = None,
    assets_dir: Path | None = None,
    bg_dir: Path | None = None,
    num_train: int = 10000,
    num_val: int = 1000,
    seed: int = 42,
    workers: int = 8,
    ext: str = "jpg",
) -> Path:
    """Generate YOLO-format `images/{train,val}`, `labels/{train,val}`, and `dataset.yaml`."""
    if template_path is None:
        template_path = Path(__file__).resolve().parents[2] / "assist_vision" / "data" / "card_templates.npz"
    out_dir = out_dir.resolve()

    for split, total, split_seed in (("train", num_train, seed), ("val", num_val, seed + 100_000)):
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        n_workers = max(1, min(workers, total))
        chunk = (total + n_workers - 1) // n_workers
        tasks = []
        for w_idx in range(n_workers):
            s = w_idx * chunk
            c = min(chunk, total - s)
            if c <= 0:
                continue
            tasks.append(
                (
                    str(template_path),
                    str(assets_dir) if assets_dir else None,
                    str(bg_dir) if bg_dir else None,
                    str(img_dir),
                    str(lbl_dir),
                    s,
                    c,
                    split_seed + w_idx * 997,
                    ext,
                )
            )
        if n_workers == 1:
            for t in tasks:
                _generate_chunk(t)
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                list(pool.map(_generate_chunk, tasks))

    yaml_path = out_dir / "dataset.yaml"
    cfg = {
        "path": str(out_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CARD_CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CARD_CLASS_NAMES)},
    }
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return yaml_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic PGST hand-card YOLO dataset.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dataset root directory.")
    parser.add_argument("--templates", type=Path, default=None, help="Path to card_templates.npz.")
    parser.add_argument("--assets-dir", type=Path, default=None, help="Extracted real PGST raw_assets directory.")
    parser.add_argument("--bg-dir", type=Path, default=None, help="Optional real background images directory.")
    parser.add_argument("--train", type=int, default=10000, help="Number of training images.")
    parser.add_argument("--val", type=int, default=1000, help="Number of validation images.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--ext", type=str, default="jpg", choices=("jpg", "png"), help="Image format.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    yaml_path = generate_dataset(
        args.out_dir,
        template_path=args.templates,
        assets_dir=args.assets_dir,
        bg_dir=args.bg_dir,
        num_train=args.train,
        num_val=args.val,
        seed=args.seed,
        workers=args.workers,
        ext=args.ext,
    )
    print(f"[synth] dataset ready: {yaml_path} (train={args.train}, val={args.val})")


if __name__ == "__main__":
    main()
