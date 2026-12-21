"""Download and verify the optional CWA 2-Minute Single-Site Radar Release Asset for Dec20_Winter.

This archive contains 100% public CWA Open Data (RCSL / RCNT / RCLY 1000px PNGs for
2026-12-20 09:00-13:48 CST, strictly causal) hosted as a GitHub Release asset to keep
the main Git repository lightweight (~5 MB).

Usage:
    python scripts/fetch_dec20_2m_radar.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
ASSET_NAME = "dec20_cwa_2m_radar_open.tar"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & verify Dec20 CWA 2-minute open radar archive.")
    parser.add_argument("--dest", type=Path, default=DATA_DIR, help="Target directory for extraction.")
    parser.add_argument("--keep-tar", action="store_true", help="Keep downloaded .tar after extraction.")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text())
    info = manifest["optional_release_assets"][ASSET_NAME]
    repo = info["repo"]
    tag = info["release_tag"]
    expected_sha = info["sha256"]
    url = f"https://github.com/{repo}/releases/download/{tag}/{ASSET_NAME}"

    args.dest.mkdir(parents=True, exist_ok=True)
    tar_path = args.dest / ASSET_NAME
    if not tar_path.exists():
        print(f"Downloading {url} ({info['size_bytes'] / 1e6:.1f} MB)...")
        urllib.request.urlretrieve(url, tar_path)

    print("Verifying SHA256 checksum...")
    actual_sha = sha256_file(tar_path)
    if actual_sha != expected_sha:
        raise SystemExit(
            f"SHA256 mismatch!\n  expected: {expected_sha}\n  actual  : {actual_sha}\n"
            "Remove the corrupted archive and retry."
        )
    print(f"SHA256 OK: {actual_sha}")

    print(f"Extracting into {args.dest} ...")
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(path=args.dest)

    if not args.keep_tar:
        tar_path.unlink()
    print(f"Ready! Extracted files at {args.dest / 'dec20_cwa_2m_radar'}")


if __name__ == "__main__":
    main()
