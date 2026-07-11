#!/usr/bin/env python3
"""
Batch OCR of PDFs to Markdown -- quality-first.

For every ``*.pdf`` under an input folder (recursively), extract the text and
write a matching ``*.md`` file under an output folder, mirroring the directory
hierarchy.

Per page the pipeline is *hybrid*:

  1. Try the embedded text layer (PyMuPDF) -- instant and lossless for digital
     PDFs, and free for scans that already carry an OCR layer.
  2. Otherwise render the page and OCR it. The OCR path is designed for
     *poorly scanned* documents and prioritises accuracy over speed:

       a. blank-page short-circuit (uniform pages skip OCR entirely)
       b. orientation fix -- Tesseract OSD detects 90/180/270-degree rotation
       c. deskew -- projection-profile estimate, applied only if it clearly
          improves alignment
       d. first pass on the gently-enhanced grayscale page; if Tesseract's own
          word confidences are high the page is accepted immediately (so clean
          scans stay fast)
       e. low-confidence pages escalate through a ladder of variants --
          denoised + Sauvola adaptive binarization (handles low contrast and
          uneven lighting), alternative page-segmentation modes, and a
          higher-DPI re-render -- and the highest-confidence result wins
       f. if a ``tessdata_best/`` folder with the needed languages sits next
          to this script it is used automatically: those are Tesseract's
          highest-accuracy (slower) models

Per-page confidence is recorded in the output Markdown, and pages that stay
below ``--conf-floor`` are listed in ``<out>/_review.log`` for human review.

Built for large batches (10k+ files): file-level parallelism, resumable
(existing .md files are skipped), per-file error isolation, live progress.

Usage (see --help for all flags):

    python scripts/ocr_pdfs.py scans/ --out mdfiles
    python scripts/ocr_pdfs.py scans/ --out mdfiles --fast     # single-pass mode
    python scripts/ocr_pdfs.py scans/ --out mdfiles --lang deu+eng
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

# Tesseract parallelises internally via OpenMP. Since we already run one process
# per core, let each Tesseract instance stay single-threaded -- otherwise the
# cores get badly oversubscribed and throughput drops. Must be set before the
# first OCR call; with the "spawn" start method each worker re-imports this
# module, so setting it here covers the workers too.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import fitz  # PyMuPDF -- PDF rendering + text extraction
import numpy as np
from PIL import Image, ImageFilter, ImageOps

# Scanned pages can be large; don't trip Pillow's decompression-bomb guard on
# legitimate high-DPI scans from a trusted local folder.
Image.MAX_IMAGE_PIXELS = None


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Config:
    lang: str              # Tesseract lang spec, e.g. "deu" or "deu+eng"
    dpi: int               # base render resolution for OCR
    dpi_hi: int            # escalation re-render resolution (0 = off)
    min_chars: int         # >= this many embedded chars on a page => skip OCR
    force_ocr: bool        # ignore the embedded text layer, always OCR
    overwrite: bool        # re-process even if the .md already exists
    fast: bool             # single-pass mode: no OSD/deskew/escalation
    conf_accept: float     # mean word confidence at which a page is accepted
    conf_floor: float      # below this, the page is flagged for human review
    psm: int               # Tesseract page-segmentation mode (first attempt)
    oem: int               # Tesseract OCR engine mode (1 = LSTM)
    tesseract_cmd: str     # explicit path to the tesseract binary ("" = auto)
    tessdata: str          # dir with .traineddata models ("" = system default)


@dataclass
class FileResult:
    path: str
    status: str                 # "ok" | "skipped" | "empty" | "failed"
    pages: int = 0
    ocr_pages: int = 0
    text_pages: int = 0
    chars: int = 0
    seconds: float = 0.0
    error: str = ""
    conf_sum: float = 0.0       # sum of per-page mean confidences (OCR pages)
    conf_n: int = 0             # pages contributing to conf_sum
    low_pages: tuple = ()       # ((page_no, conf), ...) pages below conf_floor


# --------------------------------------------------------------------------- #
# Worker side
# --------------------------------------------------------------------------- #

_CFG: Config | None = None          # populated per worker by _init_worker


def _init_worker(cfg: Config) -> None:
    """Runs once in each pool worker."""
    global _CFG
    _CFG = cfg
    os.environ["OMP_THREAD_LIMIT"] = "1"
    if cfg.tesseract_cmd:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = cfg.tesseract_cmd


def _tidy(text: str) -> str:
    """Light, non-destructive cleanup of OCR / extracted text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)   # strip trailing whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)   # collapse runs of blank lines
    return text.strip()


def _page_to_image(page: "fitz.Page", dpi: int) -> "Image.Image":
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


# ---------- image preprocessing (the poor-scan toolkit) ---------------------- #

def _otsu_threshold(arr: np.ndarray) -> int:
    """Classic Otsu global threshold on a uint8 grayscale array."""
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    total = arr.size
    sum_all = float(np.dot(np.arange(256), hist))
    w_b = sum_b = 0.0
    best_t, best_var = 127, -1.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def _detect_orientation(img: "Image.Image", cfg: Config) -> int:
    """Return 0/90/180/270: degrees the page must be rotated clockwise."""
    import pytesseract
    config = "--psm 0"
    if cfg.tessdata:
        config += f" --tessdata-dir {shlex.quote(cfg.tessdata)}"
    try:
        osd = pytesseract.image_to_osd(img, config=config)
    except Exception:           # sparse page, missing osd model, ... -> skip
        return 0
    rot = re.search(r"Rotate:\s*(\d+)", osd)
    conf = re.search(r"Orientation confidence:\s*([\d.]+)", osd)
    if rot and conf and float(conf.group(1)) >= 1.5:
        return int(rot.group(1)) % 360
    return 0


def _estimate_skew(img: "Image.Image", max_angle: float = 4.0) -> float:
    """
    Estimate small skew (degrees, CCW-positive) via projection profiles:
    text rows produce maximal row-sum variance when the page is level.
    Returns 0.0 unless rotating clearly sharpens the profile.
    """
    small = img.copy()
    small.thumbnail((1000, 1000), Image.BILINEAR)
    arr = np.asarray(small, np.uint8)
    # Build the ink mask with LOCAL (Sauvola) thresholding: a global threshold
    # turns a shadowed page half into one giant "ink" blob and the estimator
    # would then chase the shadow edge instead of the text lines.
    ink_mask = _sauvola_binarize(arr, window=25) == 0
    ink = float(ink_mask.mean())
    if not 0.001 <= ink <= 0.5:     # blank page or photo -- don't guess
        return 0.0
    bw_img = Image.fromarray(np.where(ink_mask, 0, 255).astype(np.uint8), "L")

    def score(angle: float) -> float:
        rot = bw_img.rotate(angle, resample=Image.BILINEAR, fillcolor=255)
        bw = (np.asarray(rot, np.uint8) < 128).astype(np.float32)
        rows = bw.sum(axis=1)
        return float(((rows - rows.mean()) ** 2).mean())

    base = score(0.0)
    best_a, best_s = 0.0, base
    for a in np.arange(-max_angle, max_angle + 0.01, 0.8):
        s = score(float(a))
        if s > best_s:
            best_a, best_s = float(a), s
    for a in np.arange(best_a - 0.6, best_a + 0.61, 0.2):
        s = score(float(a))
        if s > best_s:
            best_a, best_s = float(a), s
    # Apply only when confident: a real skew fix improves the profile a lot.
    if abs(best_a) < 0.25 or best_s < 1.15 * base:
        return 0.0
    return best_a


def _sauvola_binarize(arr: np.ndarray, window: int = 35, k: float = 0.2) -> np.ndarray:
    """
    Sauvola adaptive binarization (strip-wise integral images, bounded memory).
    Local thresholding rescues low-contrast text and uneven illumination where
    a single global threshold (Tesseract's default) fails.
    """
    h, w = arr.shape
    r = window // 2
    out = np.empty((h, w), np.uint8)
    step = 512
    xs = np.arange(w)
    x_lo = np.clip(xs - r, 0, w)
    x_hi = np.clip(xs + r + 1, 0, w)
    for y0 in range(0, h, step):
        y1 = min(h, y0 + step)
        ya, yb = max(0, y0 - r), min(h, y1 + r)
        sub = arr[ya:yb].astype(np.float64)
        ii = np.pad(sub, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        ii2 = np.pad(sub * sub, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        hh = yb - ya
        ys = np.arange(y0 - ya, y1 - ya)
        y_lo = np.clip(ys - r, 0, hh)
        y_hi = np.clip(ys + r + 1, 0, hh)
        ylo, yhi = y_lo[:, None], y_hi[:, None]
        xlo, xhi = x_lo[None, :], x_hi[None, :]
        area = ((y_hi - y_lo)[:, None] * (x_hi - x_lo)[None, :]).astype(np.float64)
        mean = (ii[yhi, xhi] - ii[ylo, xhi] - ii[yhi, xlo] + ii[ylo, xlo]) / area
        sq = (ii2[yhi, xhi] - ii2[ylo, xhi] - ii2[yhi, xlo] + ii2[ylo, xlo]) / area
        std = np.sqrt(np.clip(sq - mean * mean, 0.0, None))
        thr = mean * (1.0 + k * (std / 128.0 - 1.0))
        out[y0:y1] = np.where(arr[y0:y1] > thr, 255, 0)
    return out


def _prep_soft(img: "Image.Image") -> "Image.Image":
    """Gentle enhancement: keep grayscale, just normalize contrast."""
    return ImageOps.autocontrast(img, cutoff=1)


def _prep_binary(img: "Image.Image") -> "Image.Image":
    """Aggressive cleanup: denoise, then Sauvola adaptive binarization."""
    den = img.filter(ImageFilter.MedianFilter(3))
    return Image.fromarray(_sauvola_binarize(np.asarray(den, np.uint8)), "L")


def _uneven_illumination(img: "Image.Image") -> bool:
    """
    Detect lighting that defeats a single global threshold (shadows, scanner
    gradients): if local Sauvola binarization reveals appreciably more ink
    than global Otsu, whole regions of the page are invisible to a global
    cut. A high-confidence first pass can NOT be trusted on such a page --
    Tesseract's confidence is measured only on the words it found, and says
    nothing about the text it never saw.
    """
    small = img.copy()
    small.thumbnail((800, 800), Image.BILINEAR)
    arr = np.asarray(small, np.uint8)
    otsu_ink = float((arr < _otsu_threshold(arr)).mean())
    sauv_ink = float((_sauvola_binarize(arr, window=25) == 0).mean())
    # Global and local thresholding disagreeing IN EITHER DIRECTION means a
    # global cut is unreliable here: shadows make Otsu see far too much ink,
    # faint regions make it see far too little.
    lo, hi = sorted((otsu_ink, sauv_ink))
    return hi > 1.5 * lo + 0.002


def _pick(cands: list[tuple[float, str, str, int]]) -> tuple[float, str, str, int]:
    """
    Choose among OCR attempts: within 5 confidence points of the best, the
    longest text wins -- a complete read of the page beats a slightly more
    confident read of half of it.
    """
    cmax = max(c[0] for c in cands)
    near = [c for c in cands if c[0] >= cmax - 5.0]
    return max(near, key=lambda c: len(c[1]))


# ---------- Tesseract OCR with confidence ----------------------------------- #

def _tess_ocr(img: "Image.Image", cfg: Config, psm: int, dpi: int) -> tuple[str, float]:
    """
    One Tesseract pass. Returns (text, confidence) where confidence is the
    length-weighted mean of Tesseract's per-word confidences (0..100).
    Text is reconstructed from the word boxes, preserving line/paragraph breaks.
    """
    import pytesseract
    config = f"--oem {cfg.oem} --psm {psm} --dpi {dpi}"
    if cfg.tessdata:
        config += f" --tessdata-dir {shlex.quote(cfg.tessdata)}"
    d = pytesseract.image_to_data(img, lang=cfg.lang, config=config,
                                  output_type=pytesseract.Output.DICT)
    lines: list[str] = []
    cur_words: list[str] = []
    cur_line = cur_par = None
    wsum = wtot = 0.0
    for i in range(len(d["text"])):
        word = d["text"][i].strip()
        conf = float(d["conf"][i])
        if not word or conf < 0:
            continue
        line_key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        par_key = line_key[:2]
        if line_key != cur_line:
            if cur_words:
                lines.append(" ".join(cur_words))
                cur_words = []
            if cur_par is not None and par_key != cur_par:
                lines.append("")            # paragraph break
            cur_line, cur_par = line_key, par_key
        cur_words.append(word)
        wsum += conf * len(word)
        wtot += len(word)
    if cur_words:
        lines.append(" ".join(cur_words))
    if wtot == 0:
        return "", 0.0
    return "\n".join(lines), wsum / wtot


def _ocr_page_tesseract(page: "fitz.Page", cfg: Config) -> tuple[str, float]:
    """
    Quality-first OCR of one page.

    Fast path: orientation/deskew fixes, one pass on the enhanced grayscale --
    accepted immediately if confidence is high. Low-confidence pages escalate
    through preprocessing/PSM variants and a high-DPI re-render; the variant
    with the best confidence wins.
    """
    img = _page_to_image(page, cfg.dpi)
    arr = np.asarray(img, np.uint8)
    if float(arr.std()) < 1.0:          # visually uniform => blank page
        return "", 0.0

    rot, angle = 0, 0.0
    if not cfg.fast:
        rot = _detect_orientation(img, cfg)
        if rot:
            img = img.rotate(-rot, expand=True, fillcolor=255)
        angle = _estimate_skew(img)
        if angle:
            img = img.rotate(angle, resample=Image.BICUBIC, expand=True,
                             fillcolor=255)

    soft = _prep_soft(img)
    text, conf = _tess_ocr(soft, cfg, cfg.psm, cfg.dpi)
    if cfg.fast:
        return text, conf
    # Early accept only when confidence is high AND the lighting is sane --
    # on an unevenly lit page the first pass may have read only the visible
    # half, with great confidence about it.
    if text and conf >= cfg.conf_accept and not _uneven_illumination(soft):
        return text, conf

    # --- escalation ladder: try harder, keep the best overall result ------- #
    cands: list[tuple[float, str, str, int]] = [(conf, text, "soft", cfg.psm)]
    binary = _prep_binary(img)
    plan = [
        (binary, "bin", cfg.psm),   # adaptive binarization (contrast/lighting)
        (soft, "soft", 6),          # assume a uniform text block
        (binary, "bin", 6),
    ]
    # No early exit here: a variant can look confident while having read only
    # part of the page (confidence says nothing about unseen text), so every
    # variant gets its chance and _pick judges them all together. Only pages
    # that already failed the first pass pay this cost.
    for vimg, kind, psm in plan:
        if any(c[2] == kind and c[3] == psm for c in cands):
            continue
        t, c = _tess_ocr(vimg, cfg, psm, cfg.dpi)
        cands.append((c, t, kind, psm))

    best = _pick(cands)

    if best[0] < cfg.conf_accept and cfg.dpi_hi > cfg.dpi:
        # Last resort: re-render sharper, reuse the winning preprocessing/PSM.
        img2 = _page_to_image(page, cfg.dpi_hi)
        if rot:
            img2 = img2.rotate(-rot, expand=True, fillcolor=255)
        if angle:
            img2 = img2.rotate(angle, resample=Image.BICUBIC, expand=True,
                               fillcolor=255)
        vimg2 = _prep_binary(img2) if best[2] == "bin" else _prep_soft(img2)
        t, c = _tess_ocr(vimg2, cfg, best[3], cfg.dpi_hi)
        cands.append((c, t, best[2], best[3]))
        best = _pick(cands)

    return best[1], best[0]


# ---------- per-file driver --------------------------------------------------#

def _extract_page(page: "fitz.Page", cfg: Config) -> tuple[str, str, float | None]:
    """Return (text, method, confidence) for one page."""
    if not cfg.force_ocr:
        embedded = page.get_text("text").strip()
        if len(embedded) >= cfg.min_chars:
            return _tidy(embedded), "text", None
    raw, conf = _ocr_page_tesseract(page, cfg)
    return _tidy(raw), "ocr", conf


def _build_markdown(pdf_path: str,
                    pages: list[tuple[str, str, float | None]]) -> str:
    """Assemble per-page text into one Markdown document."""
    header = (
        f"<!-- source: {os.path.basename(pdf_path)} -->\n"
        f"<!-- pages: {len(pages)} -->\n"
    )
    blocks = [header]
    for i, (text, method, conf) in enumerate(pages, 1):
        tag = f"page {i} ({method}" + (
            f", conf {conf:.0f}%)" if conf is not None else ")")
        marker = f"<!-- {tag} -->"
        blocks.append(f"{marker}\n\n{text}" if text else marker)
    return "\n\n".join(blocks).strip() + "\n"


def process_pdf(pdf_path: str, out_path: str) -> FileResult:
    """Convert one PDF to one Markdown file. Never raises."""
    cfg = _CFG
    t0 = time.perf_counter()
    out = Path(out_path)

    if not cfg.overwrite and out.exists() and out.stat().st_size > 0:
        return FileResult(pdf_path, "skipped")

    try:
        doc = fitz.open(pdf_path)
        if doc.needs_pass and not doc.authenticate(""):
            doc.close()
            return FileResult(pdf_path, "failed", error="password-protected")

        pages: list[tuple[str, str, float | None]] = []
        ocr_pages = text_pages = chars = 0
        conf_sum, conf_n = 0.0, 0
        low: list[tuple[int, float]] = []
        for pno, page in enumerate(doc, 1):
            text, method, conf = _extract_page(page, cfg)
            pages.append((text, method, conf))
            chars += len(text)
            if method == "ocr":
                ocr_pages += 1
                if text and conf is not None:
                    conf_sum += conf
                    conf_n += 1
                    if conf < cfg.conf_floor:
                        low.append((pno, round(conf, 1)))
            else:
                text_pages += 1
        n_pages = doc.page_count
        doc.close()

        md = _build_markdown(pdf_path, pages)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: a crash mid-write must not leave a half-file that the
        # resume logic would later treat as "already done".
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(md, encoding="utf-8")
        tmp.replace(out)

        status = "ok" if chars > 0 else "empty"
        return FileResult(pdf_path, status, n_pages, ocr_pages, text_pages,
                          chars, time.perf_counter() - t0,
                          conf_sum=conf_sum, conf_n=conf_n,
                          low_pages=tuple(low))
    except Exception as exc:  # noqa: BLE001 -- isolate every per-file failure
        return FileResult(pdf_path, "failed",
                          seconds=time.perf_counter() - t0,
                          error=f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# Driver side
# --------------------------------------------------------------------------- #

@dataclass
class Totals:
    ok: int = 0
    skipped: int = 0
    empty: int = 0
    failed: int = 0
    pages: int = 0
    ocr_pages: int = 0
    text_pages: int = 0
    chars: int = 0
    conf_sum: float = 0.0
    conf_n: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)
    review: list[tuple[str, int, float]] = field(default_factory=list)

    def add(self, r: FileResult) -> None:
        setattr(self, r.status, getattr(self, r.status) + 1)
        self.pages += r.pages
        self.ocr_pages += r.ocr_pages
        self.text_pages += r.text_pages
        self.chars += r.chars
        self.conf_sum += r.conf_sum
        self.conf_n += r.conf_n
        for pno, conf in r.low_pages:
            self.review.append((r.path, pno, conf))
        if r.status == "failed":
            self.errors.append((r.path, r.error))

    @property
    def mean_conf(self) -> float:
        return self.conf_sum / self.conf_n if self.conf_n else 0.0


def discover_jobs(input_root: Path, out_root: Path) -> list[tuple[Path, Path]]:
    """Find every PDF and compute its mirrored .md output path."""
    jobs: list[tuple[Path, Path]] = []
    for p in input_root.rglob("*"):
        if p.suffix.lower() != ".pdf" or not p.is_file():
            continue
        if out_root == p or out_root in p.parents:
            continue  # never treat our own output tree as input
        rel = p.relative_to(input_root).with_suffix(".md")
        jobs.append((p, out_root / rel))
    return sorted(jobs)


def preflight(cfg: Config) -> None:
    """Fail fast with an actionable message instead of 10k identical errors."""
    binary = cfg.tesseract_cmd or shutil.which("tesseract")
    if not binary:
        sys.exit(
            "ERROR: tesseract not found on PATH.\n"
            "  macOS:  brew install tesseract tesseract-lang\n"
            "  Ubuntu: sudo apt-get install tesseract-ocr tesseract-ocr-<lang>\n"
            "Or pass --tesseract-cmd /path/to/tesseract"
        )
    needed = cfg.lang.split("+")
    if cfg.tessdata:
        missing = [l for l in needed
                   if not (Path(cfg.tessdata) / f"{l}.traineddata").exists()]
        if missing:
            sys.exit(
                f"ERROR: missing in --tessdata dir {cfg.tessdata}: "
                f"{', '.join(f'{l}.traineddata' for l in missing)}\n"
                "Download from https://github.com/tesseract-ocr/tessdata_best"
            )
    else:
        try:
            langs = subprocess.run([binary, "--list-langs"],
                                   capture_output=True, text=True,
                                   check=True).stdout.split()
        except Exception as exc:  # noqa: BLE001
            sys.exit(f"ERROR: could not run tesseract --list-langs: {exc}")
        missing = [l for l in needed if l not in langs]
        if missing:
            sys.exit(
                f"ERROR: tesseract language data missing: "
                f"{', '.join(missing)}\n"
                f"  installed: {', '.join(sorted(langs)) or '(none)'}\n"
                "  macOS:  brew install tesseract-lang\n"
                "  Ubuntu: sudo apt-get install tesseract-ocr-<lang> "
                "(e.g. tesseract-ocr-deu)"
            )


def human_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"


def run(jobs: list[tuple[Path, Path]], cfg: Config, workers: int,
        out_root: Path) -> Totals:
    totals = Totals()
    n = len(jobs)
    start = time.time()

    try:
        from tqdm import tqdm
        bar = tqdm(total=n, unit="pdf", smoothing=0.05,
                   bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} "
                              "[{elapsed}<{remaining}, {rate_fmt}{postfix}]")
    except ImportError:
        bar = None  # fall back to periodic prints

    def postfix() -> str:
        s = (f"ok={totals.ok} skip={totals.skipped} fail={totals.failed} "
             f"ocr_pg={totals.ocr_pages}")
        if totals.conf_n:
            s += f" conf={totals.mean_conf:.0f}%"
        if totals.review:
            s += f" review={len(totals.review)}"
        return s

    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_init_worker,
                             initargs=(cfg,)) as ex:
        futures = {ex.submit(process_pdf, str(p), str(o)): p for p, o in jobs}
        done = 0
        for fut in as_completed(futures):
            totals.add(fut.result())
            done += 1
            if bar is not None:
                bar.update(1)
                bar.set_postfix_str(postfix())
            elif done % 50 == 0 or done == n:
                rate = done / max(time.time() - start, 1e-9)
                eta = (n - done) / max(rate, 1e-9)
                print(f"[{done}/{n}] {rate:5.1f} pdf/s  ETA {human_time(eta)}  "
                      f"{postfix()}", flush=True)
    if bar is not None:
        bar.close()

    _report(totals, n, time.time() - start, out_root, cfg)
    return totals


def _report(totals: Totals, n: int, elapsed: float, out_root: Path,
            cfg: Config) -> None:
    rate = n / max(elapsed, 1e-9)
    pg_rate = totals.pages / max(elapsed, 1e-9)
    print("\n" + "=" * 60)
    print(f"Done: {n} PDF(s) in {human_time(elapsed)} "
          f"({rate:.1f} pdf/s, {pg_rate:.1f} pages/s)")
    print(f"  ok={totals.ok}  skipped={totals.skipped}  "
          f"empty={totals.empty}  failed={totals.failed}")
    print(f"  pages: {totals.pages}  "
          f"(ocr={totals.ocr_pages}, text-layer={totals.text_pages})")
    if totals.conf_n:
        print(f"  mean OCR confidence: {totals.mean_conf:.1f}%")
    print(f"  characters written: {totals.chars:,}")

    if totals.review:
        log = out_root / "_review.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            "\n".join(f"{p}\tpage {pg}\tconf {c}" for p, pg, c in
                      sorted(totals.review, key=lambda r: r[2])),
            encoding="utf-8")
        print(f"\n  {len(totals.review)} page(s) below {cfg.conf_floor:.0f}% "
              f"confidence -> review manually: {log}")

    if totals.errors:
        log = out_root / "_errors.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("\n".join(f"{p}\t{e}" for p, e in totals.errors),
                       encoding="utf-8")
        print(f"\n  {len(totals.errors)} failure(s) -> {log}")
        for p, e in totals.errors[:5]:
            print(f"    - {os.path.basename(p)}: {e}")
        if len(totals.errors) > 5:
            print(f"    ... and {len(totals.errors) - 5} more (see log)")
    print("=" * 60)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Recursively OCR PDFs to Markdown (quality-first), "
                    "mirroring the folder hierarchy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", help="folder containing PDFs (searched recursively)")
    p.add_argument("--out", default="mdfiles",
                   help="output folder for the mirrored .md tree")
    p.add_argument("--lang", default="eng",
                   help="language(s) of the documents, as Tesseract codes: "
                        "e.g. 'eng', 'deu', or 'deu+eng' for mixed documents")
    p.add_argument("--dpi", type=int, default=300,
                   help="base render DPI for OCR")
    p.add_argument("--dpi-hi", type=int, default=450,
                   help="re-render DPI for low-confidence pages (0 = off)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4,
                   help="parallel worker processes")
    p.add_argument("--min-chars", type=int, default=20,
                   help="if a page already has >= this many embedded chars, "
                        "use them instead of OCR")
    p.add_argument("--force-ocr", action="store_true",
                   help="ignore embedded text; OCR every page")
    p.add_argument("--overwrite", action="store_true",
                   help="re-process files whose .md already exists "
                        "(default: skip, i.e. resume)")
    p.add_argument("--fast", action="store_true",
                   help="single-pass mode: skip orientation/deskew/escalation "
                        "(faster, lower quality on poor scans)")
    p.add_argument("--conf-accept", type=float, default=90.0,
                   help="accept a page immediately at this mean confidence")
    p.add_argument("--conf-floor", type=float, default=75.0,
                   help="flag pages below this confidence in _review.log")
    p.add_argument("--psm", type=int, default=3, help="Tesseract --psm")
    p.add_argument("--oem", type=int, default=1, help="Tesseract --oem (1=LSTM)")
    p.add_argument("--tesseract-cmd", default="",
                   help="explicit path to the tesseract binary")
    p.add_argument("--tessdata", default="auto",
                   help="dir with .traineddata models; 'auto' uses a local "
                        "tessdata_best/ next to this script if present; "
                        "'' forces the system default")
    p.add_argument("--limit", type=int, default=0,
                   help="process at most N PDFs (0 = no limit; for testing)")
    p.add_argument("--dry-run", action="store_true",
                   help="only list how many PDFs would be processed")
    return p.parse_args(argv)


def resolve_tessdata(arg: str, lang: str) -> str:
    """'auto' -> use ./tessdata_best if it has every needed language."""
    if arg == "auto":
        cand = Path(__file__).resolve().parent / "tessdata_best"
        langs = lang.split("+")
        if cand.is_dir() and all((cand / f"{l}.traineddata").exists()
                                 for l in langs):
            return str(cand)
        return ""
    if arg:
        return str(Path(arg).expanduser().resolve())
    return ""


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    input_root = Path(args.input).expanduser().resolve()
    if not input_root.is_dir():
        sys.exit(f"ERROR: not a folder: {input_root}")
    out_root = Path(args.out).expanduser().resolve()

    tessdata = resolve_tessdata(args.tessdata, args.lang)
    cfg = Config(lang=args.lang, dpi=args.dpi,
                 dpi_hi=args.dpi_hi, min_chars=args.min_chars,
                 force_ocr=args.force_ocr, overwrite=args.overwrite,
                 fast=args.fast, conf_accept=args.conf_accept,
                 conf_floor=args.conf_floor, psm=args.psm, oem=args.oem,
                 tesseract_cmd=args.tesseract_cmd, tessdata=tessdata)

    mode = "fast (single-pass)" if cfg.fast else "quality (escalating)"
    models = "best (local tessdata_best/)" if tessdata else "system default"
    print(f"Input : {input_root}")
    print(f"Output: {out_root}")
    print(f"Engine: tesseract (lang={cfg.lang}, dpi={cfg.dpi}"
          f"{f'->{cfg.dpi_hi}' if cfg.dpi_hi > cfg.dpi and not cfg.fast else ''}"
          f")  mode={mode}  models={models}  workers={args.workers}")

    print("Scanning for PDFs ...", flush=True)
    jobs = discover_jobs(input_root, out_root)
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"Found {len(jobs)} PDF(s).")

    if args.dry_run:
        for src, dst in jobs[:20]:
            print(f"  {src}  ->  {dst}")
        if len(jobs) > 20:
            print(f"  ... and {len(jobs) - 20} more")
        return 0
    if not jobs:
        return 0

    preflight(cfg)
    run(jobs, cfg, args.workers, out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
