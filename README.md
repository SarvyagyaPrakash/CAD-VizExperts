# CAD-to-Real Part Presence Verification

Automated visual inspection pipeline that verifies whether CAD-modeled parts are **PRESENT** or **ABSENT** in real-world photographs.

> Status: Project skeleton initialized (Phase 0).

## Quickstart

```bash
source .venv/bin/activate
python verify.py --case <folder> --real <photo>
```

## Project Structure

- `src/` — modular computer-vision pipeline
- `docs/` — architecture & documentation
- `outputs/` — generated audit, alignment, and verification visualizations
- `verify.py` — main CLI entry point (to be implemented)
- `evaluate.py` — validation & ablation script (to be implemented)
