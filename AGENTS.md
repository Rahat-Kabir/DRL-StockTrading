# AGENTS.md

## Project Summary

This repository is a course project on stock trading using:

- Deep Reinforcement Learning: PPO and DQN
- Classical supervised-learning baselines: Logistic Regression, SVM, Random Forest

The project compares sequential trading agents against standard ML baselines on stock-market features.

## Main Goal

Help extend, debug, evaluate, and document the project without breaking:

- reproducibility
- time-series correctness
- evaluation integrity
- faculty-facing clarity

## Important Directories

- `configs/`: experiment configs
- `scripts/`: runnable entry points
- `src/data/`: data loading and preprocessing
- `src/envs/`: Gymnasium trading environment
- `src/agents/`: PPO and DQN agent builders
- `src/evaluation/`: DRL evaluation utilities
- `src/classical/`: classical supervised-learning baselines
- `src/visualization/`: plotting utilities
- `README.md`: user-facing documentation
- `result_note.md`: public results/project notes

## Entry Points

### DRL training
```bash
python scripts/train.py --config configs/ppo_goog.yaml
python scripts/train.py --config configs/dqn_goog.yaml
```

### DRL evaluation
```bash
python scripts/evaluate.py --config configs/ppo_goog.yaml --checkpoint checkpoints/ppo/best_model.zip
```

### Visualization
```bash
python scripts/visualize.py --results outputs/ppo/PPO_GOOG_results.pkl outputs/dqn/DQN_GOOG_results.pkl --output figures/
```

### Classical baseline
```bash
python scripts/classical_baseline.py --config configs/ppo_goog.yaml --ticker GOOG
```

## Source of Truth

- Configuration should come from `configs/default.yaml` plus experiment YAML overrides.
- Reuse existing preprocessing and feature-generation logic whenever possible.
- Prefer extending current modules over adding isolated ad hoc scripts.

## Modeling Rules

### DRL
- PPO and DQN are the main models for the full trading task.
- DRL should be evaluated using financial metrics, not only classification metrics.
- Key DRL metrics:
  - annual return
  - Sharpe ratio
  - Sortino ratio
  - max drawdown
  - volatility
  - confidence intervals

### Classical supervised baseline
- Classical baseline is a simplified comparison task.
- Current default task:
  - binary classification
  - label `1` if next-day open-to-open return is positive
  - label `0` otherwise
- Standard models:
  - Logistic Regression
  - SVM
  - Random Forest
- Standard metrics:
  - accuracy
  - precision
  - recall
  - F1-score
  - confusion matrix

## Time-Series Guardrails

- Never randomly shuffle train/test data for market prediction tasks.
- Always preserve chronological train/test splitting.
- Do not leak future information into features.
- Targets created with `shift(-1)` must not appear in feature columns.
- Avoid any preprocessing that fits on the full dataset before splitting unless explicitly justified.

## Data and Feature Rules

- Keep classical baselines and DRL aligned on feature families where possible.
- Reuse normalized technical features already produced by the project.
- Prefer the same ticker/date split conventions already used in configs.

## Output Rules

Generated artifacts are not source of truth. Treat them as reproducible outputs:

- `data/`
- `checkpoints/`
- `figures/`
- `logs/`
- `outputs/`
- `wandb/`

Do not hardcode generated output into the codebase.

## Secrets and Safety

- Never commit `.env` or real API keys.
- Use `.env.example` only as a template.
- If touching anything related to tracking or external APIs, assume secrets must remain local.

## Documentation Rules

If adding or changing a script, model, or experiment:

- update `README.md`
- explain what it does in short form
- include the run command
- include the output location if relevant

Documentation should remain short, practical, and course-project friendly.

## Style Expectations

- Keep changes minimal and consistent with the existing code style.
- Prefer small focused functions over large monolithic code.
- Reuse shared helpers from `src/utils/`.
- Avoid introducing unnecessary dependencies.
- Save new experiment outputs under `outputs/`.


## Team Context

This repo is meant to be understandable by teammates and faculty.

Priorities:

1. correctness
2. reproducibility
3. explainability
4. clean structure
5. minimal unnecessary complexity
