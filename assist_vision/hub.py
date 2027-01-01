"""Hugging Face Hub model download & caching helpers for `assist_vision`."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path

DEFAULT_HF_REPO_ID = "shottrick/card-detector"
DEFAULT_HF_REVISION = "main"
CARD_DETECTOR_HF_FILENAME = "card_detector.onnx"
CARD_DETECTOR_META_HF_FILENAME = "card_detector.meta.json"


def _local_card_detector_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "card_detector.onnx"


def _cache_root() -> Path:
    env_cache = os.environ.get("SHOTTRICK_CACHE_DIR")
    if env_cache:
        return Path(env_cache).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "shottrick" / "hf"


def _download_via_urllib(
    repo_id: str,
    filename: str,
    *,
    revision: str,
    token: str | None = None,
) -> Path:
    """Fallback downloader using stdlib `urllib` with atomic local caching."""
    safe_repo = repo_id.replace("/", "--")
    dest = _cache_root() / safe_repo / revision / filename
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
    headers = {"User-Agent": "pgstrl-assist-vision/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    tmp_path: str | None = None
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as resp:
            with tempfile.NamedTemporaryFile(
                dir=dest.parent,
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return dest


def download_hf_file(
    filename: str,
    *,
    repo_id: str | None = None,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Download a file from Hugging Face Hub and return its local cached path."""
    repo = (
        repo_id
        or os.environ.get("SHOTTRICK_CARD_DETECTOR_HF_REPO")
        or os.environ.get("SHOTTRICK_HF_REPO")
        or DEFAULT_HF_REPO_ID
    )
    rev = revision or os.environ.get("SHOTTRICK_HF_REVISION") or DEFAULT_HF_REVISION
    tok = token or os.environ.get("HF_TOKEN") or None

    try:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(
            repo_id=repo,
            filename=filename,
            revision=rev,
            token=tok,
        )
        return Path(local)
    except ImportError:
        return _download_via_urllib(repo, filename, revision=rev, token=tok)


def resolve_card_detector_onnx_path(
    model_path: str | Path | None = None,
    *,
    download: bool = True,
    repo_id: str | None = None,
    revision: str | None = None,
) -> Path:
    """Resolve `card_detector.onnx` via explicit path -> env override -> local data -> HF Hub.

    When fetched from Hugging Face, also downloads the sibling `.meta.json` if present so
    `OnnxCardDetector` loads its preprocessing & threshold metadata alongside the ONNX file.
    """
    if model_path is not None:
        return Path(model_path)

    env_path = os.environ.get("SHOTTRICK_CARD_DETECTOR_PATH")
    if env_path:
        return Path(env_path).expanduser()

    local_path = _local_card_detector_path()
    if local_path.is_file():
        return local_path

    if not download:
        return local_path

    onnx_path = download_hf_file(
        CARD_DETECTOR_HF_FILENAME,
        repo_id=repo_id,
        revision=revision,
    )
    # Fetch sibling metadata so `onnx_path.with_suffix(".meta.json")` is available in the same snapshot dir.
    try:
        download_hf_file(
            CARD_DETECTOR_META_HF_FILENAME,
            repo_id=repo_id,
            revision=revision,
        )
    except Exception:
        pass
    return onnx_path
