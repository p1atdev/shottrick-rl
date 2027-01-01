"""ABV-constrained bottle species classifier (`11` base bottles + dynamic `Astaquila`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from assist_vision.rois import BOTTLE_BODY_ROIS

ABV_TO_CANDIDATES: dict[int, tuple[str, ...]] = {
    5: ("Hellquila", "SataVodka", "Mamontlow", "Belzebabon", "Leviavitt"),
    1: ("Hellmoth", "Belphemide", "Luciferbuxan", "Asmolet"),
}

BOTTLE_BASE_ABV: dict[str, int] = {
    "Hellquila": 5,
    "SataVodka": 5,
    "Mamontlow": 5,
    "Belzebabon": 5,
    "Leviavitt": 5,
    "Hellmoth": 1,
    "Belphemide": 1,
    "Luciferbuxan": 1,
    "Asmolet": 1,
    "Water": -3,
    "HellSpirytus": 9,
}

# Slot geometry used when building `bottle_templates.npz`:
# Full search ROI is 122x248, inner template crop has 10px margin (102x228 -> 48x96).
_TPL_W: int = 48
_TPL_H: int = 96
_INNER_W: float = 102.0
_INNER_H: float = 228.0


@dataclass(frozen=True)
class BottleClassification:
    kind: str
    score: float
    margin: float = 1.0


def _compute_hs_hist(bgr: np.ndarray) -> np.ndarray:
    """Compute an L1-normalized foreground Hue-Saturation 2D histogram for bottle color matching."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 55)).astype(np.uint8) * 255
    hist = cv2.calcHist([hsv], [0, 1], mask, [18, 6], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def _edges(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))


class BottleClassifier:
    """Classifies the 3 offered bottles on the hanging rack into exact `BottleKind` names."""

    _HIST_WEIGHT: float = 0.28

    def __init__(self, template_path: str | Path | None = None) -> None:
        if template_path is None:
            template_path = Path(__file__).resolve().parent / "data" / "bottle_templates.npz"
        path = Path(template_path)
        if not path.is_file():
            raise FileNotFoundError(f"bottle template archive not found: {path}")

        data = np.load(path)
        self._templates: dict[str, np.ndarray] = {
            k: data[k].astype(np.uint8) for k in data.files
        }
        self._hists: dict[str, np.ndarray] = {
            k: _compute_hs_hist(v) for k, v in self._templates.items()
        }
        # The glowing rack can tint the whole scene pink. Match the central
        # bottle silhouette as well, excluding background near template edges.
        self._edges = {k: _edges(v)[6:-6, 8:-8] for k, v in self._templates.items()}

    def classify_slot(
        self,
        frame_1080p: np.ndarray,
        slot_idx: int,
        abv: int | None,
        *,
        astaquila_active: bool = False,
        astaquila_abv: int = 0,
    ) -> BottleClassification:
        """Classify bottle slot `slot_idx` (`0..2`) using ABV constraint + 3-ch BGR NCC + HSV H-S hist."""
        if abv == -3:
            return BottleClassification("Water", 1.0, 1.0)
        is_asta_match = astaquila_active and abv is not None and abv == astaquila_abv
        if is_asta_match and abv not in (-3, 1, 5, 9):
            return BottleClassification("Astaquila", 1.0, 1.0)
        if abv == 9 and not (is_asta_match and "Astaquila" in self._templates):
            return BottleClassification("HellSpirytus", 1.0, 1.0)

        roi = BOTTLE_BODY_ROIS[slot_idx]
        search = roi.crop(frame_1080p)
        if search.size == 0:
            fallback = "Hellquila" if (abv is None or abv >= 5) else "Belphemide"
            return BottleClassification(fallback, 0.0, 0.0)

        sw = max(_TPL_W, int(round(search.shape[1] * (_TPL_W / _INNER_W))))
        sh = max(_TPL_H, int(round(search.shape[0] * (_TPL_H / _INNER_H))))
        search_scaled = cv2.resize(search, (sw, sh), interpolation=cv2.INTER_AREA)
        edges = _edges(search_scaled)

        base_candidates: tuple[str, ...] = (
            ABV_TO_CANDIDATES[abv]
            if abv in ABV_TO_CANDIDATES
            else (("HellSpirytus",) if abv == 9 else tuple(self._templates.keys()))
        )
        candidates = (
            base_candidates + ("Astaquila",)
            if (is_asta_match and "Astaquila" in self._templates and "Astaquila" not in base_candidates)
            else base_candidates
        )

        scored: list[tuple[float, str]] = []
        w_hist = self._HIST_WEIGHT
        for name in candidates:
            tpl = self._templates.get(name)
            if tpl is None:
                continue
            th, tw = tpl.shape[:2]
            if th > search_scaled.shape[0] or tw > search_scaled.shape[1]:
                continue
            res = cv2.matchTemplate(search_scaled, tpl, cv2.TM_CCOEFF_NORMED)
            _, ncc, _, (mx, my) = cv2.minMaxLoc(res)
            patch = search_scaled[my : my + th, mx : mx + tw]
            h_sim = float(
                cv2.compareHist(_compute_hs_hist(patch), self._hists[name], cv2.HISTCMP_INTERSECT)
            )
            combined = (1.0 - w_hist) * float(ncc) + w_hist * h_sim
            shape = cv2.matchTemplate(edges, self._edges[name], cv2.TM_CCOEFF_NORMED)
            combined = 0.55 * combined + 0.45 * float(shape[6:6+res.shape[0], 8:8+res.shape[1]].max())
            scored.append((combined, name))

        if not scored:
            fallback = "Hellquila" if (abv is None or abv >= 5) else "Belphemide"
            return BottleClassification(fallback, 0.0, 0.0)

        scored.sort(key=lambda t: t[0], reverse=True)
        best_score, best_name = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        margin = max(0.0, best_score - second_score)
        return BottleClassification(best_name, best_score, margin)

    def classify_rack(
        self,
        frame_1080p: np.ndarray,
        abvs: list[int | None],
        *,
        astaquila_active: bool = False,
        astaquila_abv: int = 0,
    ) -> list[BottleClassification]:
        out: list[BottleClassification] = []
        for idx in range(3):
            abv = abvs[idx] if idx < len(abvs) else None
            out.append(
                self.classify_slot(
                    frame_1080p,
                    idx,
                    abv,
                    astaquila_active=astaquila_active,
                    astaquila_abv=astaquila_abv,
                )
            )
        return out
