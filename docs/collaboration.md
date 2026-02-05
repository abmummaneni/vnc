# Collaboration Guide (Codex + Git)

## Shared setup

1. Both collaborators clone the same repository.
2. Create a local virtual environment and install dependencies.
3. Use the same baseline command:

```bash
python -m ml_frontier_lab.experiments.run_lab --mode smoke
```

## Branch strategy

1. Create short-lived branches prefixed with `codex/`, for example:

```bash
git checkout -b codex/meta-lr-sweep
```

2. Keep one research idea per branch.
3. Commit both code and resulting `outputs/evolution_results.json`.

## Suggested PR template

- Hypothesis:
- Change made:
- Command used:
- Best score before:
- Best score after:
- Notes on failure modes:

## Sync rhythm

1. Pull `main` before starting new work.
2. Open small PRs often.
3. Resolve conflicts quickly, then re-run smoke mode.
