# Instructions for Claude Code in this repository

Start with [PROJECT_LOG.md](PROJECT_LOG.md) (what was proposed, found and decided, in order) and
[HANDOVER.md](HANDOVER.md). Open decisions are at the end of [DECISIONS.md](DECISIONS.md).

- Each stage's protocol ([STAGE2_SPEC.md](STAGE2_SPEC.md), [STAGE3_SPEC.md](STAGE3_SPEC.md)) fixes its pass
  bars, features, windows, models and decision rules before it runs; anything added after seeing results
  is labelled post hoc. A new stage gets its own spec, pushed before any test runs.
- The test split sub-097..125 is locked. Evaluate by held-out patient (`src/folds.py`), resample
  patients for intervals, seed 20261118.
- Report what was measured, nulls included. Never tune until something passes.
- Work and push on `main` only; no new branches. Commit after each step that produces results.
- Windows PowerShell 5.1 (no `&&`), at most 3 worker processes, about 2.5 GB RAM per process, no GPU.
  Use the project's `.venv` and keep `pandas<3`.
- Raw signals (`data/raw`) and feature tables (`data/feat`) never go into git.
