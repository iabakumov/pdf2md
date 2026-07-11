# pdf2md — instructions for AI agents

This repository is a batch PDF → Markdown OCR tool (Tesseract-based,
quality-first, fully local) packaged as an agent skill.

**Read [`SKILL.md`](SKILL.md) and follow it as your runbook.** It walks you
through the whole job in order: check prerequisites → run the built-in
self-test → ask the user for the input folder, output folder, and document
language(s) → dry-run and confirm scope → convert → report results. It is
written to be agent-agnostic; `$SKILL` in its commands is the directory
containing `SKILL.md` (for a repository checkout, the repository root).

Key facts:

- The tool only ever **writes** `.md` files (plus `_errors.log` /
  `_review.log`) under the output folder the user picks. It never modifies
  the input PDFs.
- All scripts live in `scripts/` and run with the local `.venv` Python
  (see SKILL.md section 2). Never install into the system Python.
- Do not skip the self-test (`scripts/selftest.py`) before touching the
  user's real files.
