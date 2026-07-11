#!/usr/bin/env python3
"""
Self-test for ocr_pdfs.py -- no real PDFs needed.

Synthesizes German pages degraded like real bad scans (sensor noise, low
contrast, skew, uneven illumination), runs ocr_pdfs.py on them, and scores the
OCR output against the known ground-truth text (difflib similarity, 0..1).
The fixtures are German on purpose -- umlauts and sharp-s make a demanding
test case -- so the German (deu) Tesseract language data must be installed.

    .venv/bin/python scripts/selftest.py           # quality mode (the default)
    .venv/bin/python scripts/selftest.py --fast    # single-pass mode, for comparison
    .venv/bin/python scripts/selftest.py --keep    # keep ._selftest/ for inspection

Exits 0 and prints "SELFTEST: PASS" when every fixture clears its threshold.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "._selftest"

TRUTH = """Sehr geehrte Damen und Herren,

hiermit bestätigen wir den Eingang Ihres Antrags auf Leistungen zur
medizinischen Rehabilitation vom 12. Mai 2026. Die Prüfung Ihrer
Versicherungszeiten hat ergeben, dass die versicherungsrechtlichen
Voraussetzungen erfüllt sind.

Bitte übersenden Sie uns die ausgefüllten Formulare innerhalb von
vierzehn Tagen nach Erhalt dieses Schreibens. Beachten Sie außerdem,
dass zusätzliche Unterlagen über Ihre Beschäftigungszeiten im Ausland
erforderlich sein können.

Für Rückfragen stehen wir Ihnen gerne zur Verfügung. Unsere
Servicezeiten sind Montag bis Freitag von acht bis achtzehn Uhr.

Mit freundlichen Grüßen

Deutsche Rentenversicherung Bund
Hauptverwaltung Berlin"""

# Per-fixture pass thresholds (difflib ratio against ground truth).
# Quality mode comfortably exceeds these; they catch real regressions while
# tolerating normal OCR jitter.
THRESHOLDS = {
    "clean": 0.97,
    "noisy": 0.90,
    "skewed": 0.90,
    "shadow": 0.90,
}

W, H = 2480, 3508  # A4 at 300 dpi


def _font(size: int) -> "ImageFont.FreeTypeFont":
    """
    Best-effort probe for a real document font (more representative of scans),
    falling back to Pillow's bundled scalable font. No absolute path is
    required to exist -- the probe list is optional, per-OS sugar.
    """
    patterns = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",        # macOS
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/**/DejaVuSans.ttf",                  # Linux
        "/usr/share/fonts/**/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",                          # Windows
    ]
    for pat in patterns:
        for path in sorted(glob.glob(pat, recursive=True)):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)   # bundled font (Pillow >= 10.1)


def render_clean(gray_text: int = 0, gray_bg: int = 255) -> Image.Image:
    img = Image.new("L", (W, H), gray_bg)
    draw = ImageDraw.Draw(img)
    draw.multiline_text((260, 360), TRUTH, font=_font(52), fill=gray_text,
                        spacing=30)
    return img


def degrade_noisy(rng: np.random.Generator) -> Image.Image:
    """Low contrast + sensor noise + salt-and-pepper + soft focus."""
    img = render_clean()
    arr = np.asarray(img, np.float32)
    arr = arr / 255.0 * 75.0 + 115.0            # text ~115, background ~190
    arr += rng.normal(0.0, 16.0, arr.shape)     # gaussian sensor noise
    sp = rng.random(arr.shape)
    arr[sp < 0.004] = 0.0                       # pepper
    arr[sp > 0.996] = 255.0                     # salt
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    return out.filter(ImageFilter.GaussianBlur(1.1))


def degrade_skewed(rng: np.random.Generator) -> Image.Image:
    """Page fed crooked into the scanner: 3.2 degrees of skew + mild noise."""
    img = render_clean().rotate(-3.2, resample=Image.BICUBIC, expand=True,
                                fillcolor=245)
    arr = np.asarray(img, np.float32) + rng.normal(0.0, 8.0, (img.height,
                                                              img.width))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")


def degrade_shadow(rng: np.random.Generator) -> Image.Image:
    """
    Uneven illumination: one side of the page in shadow, so no single global
    threshold separates text from background everywhere.
    """
    img = render_clean(gray_text=90)
    arr = np.asarray(img, np.float32)
    gradient = np.linspace(0.45, 1.0, W, dtype=np.float32)[None, :]
    arr = arr * gradient
    arr += rng.normal(0.0, 10.0, arr.shape)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    return out.filter(ImageFilter.GaussianBlur(0.6))


def build_fixtures(in_dir: Path) -> None:
    rng = np.random.default_rng(42)
    fixtures = {
        "clean": render_clean(),
        "noisy": degrade_noisy(rng),
        "skewed": degrade_skewed(rng),
        "shadow": degrade_shadow(rng),
    }
    # nest one fixture to also exercise hierarchy mirroring
    paths = {
        "clean": in_dir / "clean.pdf",
        "noisy": in_dir / "noisy.pdf",
        "skewed": in_dir / "sub" / "skewed.pdf",
        "shadow": in_dir / "sub" / "shadow.pdf",
    }
    for name, img in fixtures.items():
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        img.save(paths[name], "PDF", resolution=300.0)


def md_text(md_path: Path) -> str:
    lines = [l for l in md_path.read_text(encoding="utf-8").splitlines()
             if not l.startswith("<!--")]
    return "\n".join(lines)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast", action="store_true",
                    help="run ocr_pdfs.py in --fast mode (A/B comparison)")
    ap.add_argument("--keep", action="store_true",
                    help="keep ._selftest/ working dir")
    args, extra = ap.parse_known_args()  # unknown flags pass through to the tool

    shutil.rmtree(WORK, ignore_errors=True)
    in_dir, out_dir = WORK / "in", WORK / "out"
    print("Building degraded German scan fixtures ...")
    build_fixtures(in_dir)

    cmd = [sys.executable, str(ROOT / "ocr_pdfs.py"), str(in_dir),
           "--out", str(out_dir), "--overwrite", "--force-ocr",
           "--lang", "deu"]
    if args.fast:
        cmd.append("--fast")
    cmd += extra
    print("Running:", " ".join(cmd), "\n")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print("\nSELFTEST: FAIL (ocr_pdfs.py exited non-zero)")
        return 1

    outputs = {
        "clean": out_dir / "clean.md",
        "noisy": out_dir / "noisy.md",
        "skewed": out_dir / "sub" / "skewed.md",
        "shadow": out_dir / "sub" / "shadow.md",
    }
    print(f"\n{'fixture':<10} {'similarity':>10} {'threshold':>10}   verdict")
    ok = True
    for name, path in outputs.items():
        if not path.exists():
            print(f"{name:<10} {'missing':>10} {THRESHOLDS[name]:>10.2f}   FAIL")
            ok = False
            continue
        sim = similarity(TRUTH, md_text(path))
        passed = sim >= THRESHOLDS[name]
        ok &= passed
        print(f"{name:<10} {sim:>10.3f} {THRESHOLDS[name]:>10.2f}   "
              f"{'ok' if passed else 'FAIL'}")

    if not args.keep:
        shutil.rmtree(WORK, ignore_errors=True)
    print(f"\nSELFTEST: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
