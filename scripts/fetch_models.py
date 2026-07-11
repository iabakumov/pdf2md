#!/usr/bin/env python3
"""
Download Tesseract's highest-accuracy models into ./tessdata_best/.

The models (https://github.com/tesseract-ocr/tessdata_best) are the float
LSTM weights -- measurably more accurate than the speed-optimized ones that
Homebrew/apt install, at ~2x the OCR time. ocr_pdfs.py picks the folder up
automatically when it sits next to the script (see its --tessdata flag).
Without it the tool falls back to the system models: still good, just weaker
on difficult scans.

    python scripts/fetch_models.py            # deu + eng + osd (the defaults)
    python scripts/fetch_models.py fra osd    # choose languages explicitly

Re-running is safe: present-and-plausible files are skipped.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://github.com/tesseract-ocr/tessdata_best/raw/main/{}.traineddata"
DEST = Path(__file__).resolve().parent / "tessdata_best"
MIN_PLAUSIBLE_SIZE = 1_000_000   # real .traineddata models are several MB


def fetch(lang: str) -> None:
    dest = DEST / f"{lang}.traineddata"
    if dest.exists() and dest.stat().st_size >= MIN_PLAUSIBLE_SIZE:
        print(f"  {lang}: already present ({dest.stat().st_size:,} bytes), skipping")
        return
    url = BASE_URL.format(lang)
    print(f"  {lang}: downloading {url}")
    tmp = dest.with_suffix(".tmp")
    try:
        with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh:
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        sys.exit(f"ERROR: download failed for {lang!r}: {exc}\n"
                 "Offline? ocr_pdfs.py still works with the system models.")
    if tmp.stat().st_size < MIN_PLAUSIBLE_SIZE:
        tmp.unlink()
        sys.exit(f"ERROR: suspiciously small download for {lang!r} -- aborted")
    tmp.replace(dest)   # atomic: never leave a half-written model behind
    print(f"  {lang}: ok ({dest.stat().st_size:,} bytes)")


def main() -> int:
    langs = sys.argv[1:] or ["deu", "eng", "osd"]
    if any(l.startswith("-") for l in langs):
        print(__doc__.strip())
        return 0
    DEST.mkdir(exist_ok=True)
    print(f"Fetching best models into {DEST}/")
    for lang in langs:
        fetch(lang)
    print("Done. ocr_pdfs.py uses these automatically (--tessdata auto).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
