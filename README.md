# pdf2md — PDF → Markdown OCR, quality-first

Recursively OCRs every PDF under a folder and writes a matching `.md` file
under an output folder, mirroring the directory structure. Designed for
**poorly scanned documents** (quality over speed), for **batches of 10k+
files**, and for **any Tesseract-supported language** — with particularly
strong results on German (umlauts, ß).

Runs **fully local**: no cloud APIs, no data leaves the machine.

It ships in two forms:

- a **plain CLI tool** you run yourself (this page), and
- an **agent skill** ([`SKILL.md`](SKILL.md)) that AI agents like Claude and
  ChatGPT/Codex follow as a step-by-step runbook — check prerequisites →
  self-test → ask for paths → convert → report.

## Use it with an AI agent

The repository follows the [Agent Skills](https://agentskills.io) layout: the
runbook lives in [`SKILL.md`](SKILL.md), and `CLAUDE.md` / `AGENTS.md` point
agents at it automatically.

**Claude Code** — either of:

```bash
# as an installed skill, available in every project
git clone https://github.com/iabakumov/pdf2md ~/.claude/skills/pdf2md

# or just work inside a clone; CLAUDE.md routes Claude to the runbook
git clone https://github.com/iabakumov/pdf2md && cd pdf2md && claude
```

Then ask, e.g.: *"Convert all the PDFs in ~/scans to Markdown."*

**ChatGPT / OpenAI Codex** — open a clone of this repository with Codex;
`AGENTS.md` is picked up automatically and routes the agent to the same
runbook. Agents from other vendors that support the Agent Skills format can
load `SKILL.md` directly.

## How it works

Per page, a **hybrid** pipeline:

1. **Embedded text first** — if the page already has a text layer (digital PDF,
   or a scan that was OCR'd before), that text is used directly.
2. **Quality-first OCR** for image pages, built for bad scans:
   - **orientation fix** — Tesseract OSD detects pages scanned rotated
     (90°/180°/270°) and rights them;
   - **deskew** — small tilts from crooked feeding are measured
     (projection-profile method) and corrected, but only when the fix clearly
     improves line alignment;
   - **first pass** on the contrast-normalized grayscale page with Tesseract 5
     LSTM models. If Tesseract's own word confidences are high, the page is
     accepted — clean scans stay fast;
   - **escalation ladder** for low-confidence pages: denoising + **Sauvola
     adaptive binarization** (rescues low contrast and uneven lighting, where
     a global threshold fails), alternative page-segmentation modes, and a
     **450 DPI re-render**. The highest-confidence variant wins;
   - **best models** — fetch Tesseract's highest-accuracy float models once
     with `python scripts/fetch_models.py` (~35 MB into `scripts/tessdata_best/`,
     not checked in); when present they are used automatically instead of the
     speed-optimized ones Homebrew/apt install. Everything works without them
     too — the self-test passes either way.

Every OCR'd page records its confidence in the output Markdown
(`<!-- page 3 (ocr, conf 92%) -->`), and pages below `--conf-floor` (default
75%) are listed in `<out>/_review.log` so a human knows exactly what to check.

`--fast` disables the geometric fixes and the ladder (one pass per page) if you
ever need throughput over accuracy.

Scales via file-level multiprocessing (one worker per core), is **resumable**
(already-converted files are skipped), isolates per-file errors, and prints live
throughput / ETA / running confidence plus a final summary.

## Install

System dependency — Tesseract plus the language data for your documents:

```bash
# macOS (tesseract-lang carries all extra languages, incl. German)
brew install tesseract tesseract-lang

# Ubuntu/Debian (one package per language)
sudo apt-get install tesseract-ocr tesseract-ocr-deu
```

Python dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Best-accuracy OCR models (recommended, ~35 MB, one-time — pass the codes your
documents need):

```bash
.venv/bin/python scripts/fetch_models.py deu eng osd
```

## Self-test (no PDFs needed)

```bash
.venv/bin/python scripts/selftest.py
```

Synthesizes pages degraded like real bad scans (noise, low contrast, 3.2°
skew, uneven illumination), OCRs them, and scores the result against the known
ground truth. The fixtures are German on purpose — umlauts make a demanding
test case — so the `deu` language data must be installed. Expect
`SELFTEST: PASS`. Run with `--fast` to see how much the quality pipeline gains
over a single pass (the shadowed page drops from ~0.99 similarity to zero).

## Usage

```bash
# Convert folder/  ->  mdfiles/  (mirrored hierarchy)
python scripts/ocr_pdfs.py folder

# German documents
python scripts/ocr_pdfs.py folder --lang deu

# Mixed German/English documents
python scripts/ocr_pdfs.py folder --lang deu+eng

# Custom output dir
python scripts/ocr_pdfs.py /path/to/pdfs --out /path/to/mdfiles

# Just see what would run
python scripts/ocr_pdfs.py folder --dry-run

# Test on the first 20 files
python scripts/ocr_pdfs.py folder --limit 20

# Throughput mode (single pass, skip the quality ladder)
python scripts/ocr_pdfs.py folder --fast
```

Re-running resumes: existing `.md` files are skipped. Use `--overwrite` to redo.

## Useful flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--out` | `mdfiles` | output root for the mirrored `.md` tree |
| `--lang` | `eng` | Tesseract code(s), e.g. `deu` or `deu+eng` |
| `--dpi` | `300` | base render resolution |
| `--dpi-hi` | `450` | re-render resolution for stubborn pages (0 = off) |
| `--fast` | off | single-pass mode: no OSD/deskew/escalation |
| `--conf-accept` | `90` | accept a page immediately at this confidence |
| `--conf-floor` | `75` | below this, the page lands in `_review.log` |
| `--tessdata` | `auto` | model dir; auto-uses local `tessdata_best/` |
| `--workers` | #CPU cores | parallel processes |
| `--min-chars` | `20` | embedded chars/page above which OCR is skipped |
| `--force-ocr` | off | OCR every page, ignore text layer |
| `--overwrite` | off | re-process instead of resuming |
| `--limit` / `--dry-run` | — | testing helpers |

## Scaling to 10k files

- **Throughput**: clean pages take one OCR pass (~2–4 s on a core with the
  best models); only low-confidence pages pay for the ladder (up to ~6 passes
  plus a high-DPI render, tens of seconds). With N cores, divide by N.
  Pages with an existing text layer cost milliseconds.
- **Resume**: kill it any time (Ctrl-C) and re-run — it continues where it
  stopped. Output is written atomically, so no half-files are left behind.
- **Failures** are logged to `<out>/_errors.log` (one `path<TAB>reason` per
  line) and never abort the batch.
- **Quality control at scale**: you can't proofread 10k files — read
  `<out>/_review.log` instead; it lists every page whose confidence stayed
  below the floor, worst first.

## Output format

One `.md` per PDF, with HTML-comment markers per page (invisible when rendered):

```markdown
<!-- source: Scan2026-05-12_083942.pdf -->
<!-- pages: 3 -->

<!-- page 1 (ocr, conf 92%) -->

Sehr geehrte Damen und Herren, ...
```

## License

[Apache License 2.0](LICENSE).
