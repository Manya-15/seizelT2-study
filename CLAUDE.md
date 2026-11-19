# Instructions for Claude Code in this repository

Start with [HANDOVER.md](HANDOVER.md): it says where the work stands and the exact next steps.

- The protocol for the current stage is [STAGE2_SPEC.md](STAGE2_SPEC.md). Its pass bars, features,
  windows, models and decision rules are fixed; anything added after seeing results is labelled post hoc.
- The test split sub-097..125 is locked. Evaluate by held-out patient (`src/folds.py`), resample
  patients for intervals, seed 20261118.
- Report what was measured, nulls included. Never tune until something passes.
- Work and push on `main` only; no new branches. Commit after each step that produces results.
- Windows PowerShell 5.1 (no `&&`), at most 3 worker processes, about 2.5 GB RAM per process, no GPU.
  Use the project's `.venv` and keep `pandas<3`.
- Raw signals (`data/raw`) and feature tables (`data/feat`) never go into git.
