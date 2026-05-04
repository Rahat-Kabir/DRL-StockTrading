# DeepRL Stock Trading — Project Notes

## What is this project?

We train AI agents to trade stocks using **Deep Reinforcement Learning**. Instead of hand-written rules, the agent learns by trial and error — it tries actions, sees profit/loss, and improves.

We compare two algorithms (**PPO** and **DQN**) against a Buy & Hold baseline on multiple stocks.

---

## Setup

| Item | Value |
|---|---|
| **Stocks tested** | GOOG, META, AAPL |
| **Date range** | 2016-01-01 → 2025-12-01 |
| **Data source** | yfinance |
| **Train / Test split** | 80% / 20% |
| **Starting cash** | $1,000,000 |
| **Commission** | 0.5% per trade |
| **Observation window** | 30 days |
| **Reward** | Differential Sharpe Ratio (DSR) |
| **Actions** | Long (+1) / Cash (0) / Short (−1) |

**PPO**: 300k steps, lr=1e-4, hidden=512, dropout=0.1
**DQN**: 500k steps, lr=1e-4, buffer=1M, batch=1024, eps 1.0→0.02

Tracking: **Weights & Biases** (`deeprl-trade` project)

---

## Settings Explained (Plain Language)

### What is the agent?
A **neural network** that looks at the last 30 days of stock data and picks one of three actions each day: **Buy (Long)**, **Hold cash**, or **Sell short**. It learns by trial and error — trying millions of decisions on historical data and keeping what earns profit.

### Starting Cash — $1,000,000
Virtual money given to the agent at the start of each simulated run. It's **not real money** — just a reference number inside the simulation. We use $1M because it makes percentages easy to read ($50,000 profit = 5% return). All metrics are percentages, so the starting amount doesn't affect the results.

### Commission — 0.5% per trade
A fee charged every time the agent buys or sells, simulating what a real broker would charge. Example: if the agent buys $100,000 of stock, it pays $500 in commission. This **stops the agent from overtrading** — if it flips its position every day, fees eat all the profit. 0.5% is conservative (higher than most real brokers), so if the agent is profitable here, it would likely be more profitable in the real world.

### Observation Window — 30 days
Each day, the agent sees the last 30 days of price and indicator data to make its decision — like a trader checking the monthly chart before acting.

### Reward — Differential Sharpe Ratio (DSR)
Instead of just rewarding raw profit, we reward **risk-adjusted profit**. The agent gets a higher score for steady, low-risk gains and a lower score for wild, high-risk gains — even if the total profit is the same. This pushes the agent toward safer strategies.

### Train / Test Split — 80% / 20%
The agent **learns** on the first 80% of the historical data and is **tested** on the last 20% (data it has never seen). This prevents cheating — the agent can't just memorize the answers.

### 500 Random-Start Episodes
During testing, we run the agent **500 times** starting from random dates in the test set, then average the results. This gives us confidence intervals instead of a single lucky (or unlucky) run.

---

## Results (500 random-start eval episodes)

### GOOG

| Metric | PPO | DQN |
|---|---|---|
| Annual Return | **+4.98%** ✅ | −9.34% |
| Sharpe Ratio | **+0.45** ✅ | −1.42 |
| Sortino | +0.82 | −1.43 |
| Max Drawdown | −10.97% | −7.20% |
| Calmar | 1.34 | — |
| Volatility | 17.43% | 7.27% |

**Winner: PPO** — clearly profitable, positive Sharpe.

### META

| Metric | PPO | DQN |
|---|---|---|
| Annual Return | −15.31% | **−6.20%** |
| Sharpe Ratio | −0.85 | **−0.50** |
| Sortino | −0.72 | −0.62 |
| Max Drawdown | −18.58% | **−10.33%** |
| Volatility | 23.29% | 13.47% |
| Kurtosis | 42.80 | 22.45 |

**Winner: DQN** (less bad) — but **both agents lost money** on META.

### AAPL

| Metric | PPO | DQN |
|---|---|---|
| Annual Return | **+45.44%** ✅ | −8.22% |
| Sharpe Ratio | **+1.68** ✅ | −0.93 |
| Sortino | **+3.10** | −1.06 |
| Max Drawdown | −13.78% | **−8.47%** |
| Calmar | **+7.18** | −0.95 |
| Volatility | 26.27% | 9.94% |
| Skew | +0.97 (positive — gains tail) | −1.76 (losses tail) |
| Kurtosis | 6.16 | 33.77 |

**Winner: PPO** — strongest run of the project. Sharpe +1.68 is above the
industry "good" threshold (>1.0). DQN learned a degenerate policy again
(very fat tails, kurtosis ≈ 34). One caveat: AAPL's test window was a
strong bull period, so part of PPO's edge is favourable market conditions.

---

## Classical ML Baseline Results

Same features as DRL (7 technical indicators), same chronological 80/20 split,
**rolling z-score normalization with `shift(1)`** to prevent look-ahead.

### Setup

| Item | Value |
|---|---|
| **Task** | Binary classification — `1` if next-day open-to-open return > 0 |
| **Features** | adjvolume, ret_5, ret_10, ret_21, stoch-RSI(14), MACD signal, ATR(14) |
| **Models** | LogReg (max_iter=2000), SVM (RBF kernel), RandomForest (300 trees) |
| **Preprocessing** | `StandardScaler` inside sklearn pipeline (on top of rolling z-score) |
| **Train / Test split** | 1792 train rows / 313 test rows (80/20 chronological, no shuffle) |
| **Strategy** | Long-or-cash: long when prediction=1, cash when prediction=0 |
| **Commission** | **0.0%** ⚠ (DRL uses 0.5% — not directly comparable on raw return) |
| **Seed** | 42 |

### Reproducibility

```bash
python scripts/classical_baseline.py --config configs/ppo_goog.yaml --ticker GOOG
python scripts/classical_baseline.py --config configs/ppo_meta.yaml --ticker META
python scripts/classical_baseline.py --config configs/ppo_aapl.yaml --ticker AAPL
```

> **Note:** the `--config` only supplies the data window and seed; the
> baseline is the same regardless of whether you pass `ppo_*.yaml` or
> `dqn_*.yaml`. Use the matching ticker config to keep the data window aligned.

Outputs:
- `outputs/classical/GOOG_classification_metrics.csv`
- `outputs/classical/GOOG_classification_details.json`
- `outputs/classical/META_classification_metrics.csv`
- `outputs/classical/META_classification_details.json`
- `outputs/classical/AAPL_classification_metrics.csv`
- `outputs/classical/AAPL_classification_details.json`

### GOOG (test set: 312 days)

| Model | Accuracy | Precision | Recall | F1 | Strategy Return | B&H Return |
|---|---|---|---|---|---|---|
| **SVM (RBF)** | **56.7%** | 0.590 | **0.749** | **0.660** | +130.7% | +98.1% |
| LogReg | 55.4% | 0.587 | 0.691 | 0.635 | **+156.5%** | +98.1% |
| Random Forest | 55.4% | 0.588 | 0.686 | 0.633 | +126.5% | +98.1% |

**Confusion Matrix — SVM (GOOG):**

|  | Pred Down | Pred Up |
|---|---|---|
| **Actual Down** | 46 | 91 |
| **Actual Up** | 44 | 131 |

### META (test set: 312 days)

| Model | Accuracy | Precision | Recall | F1 | Strategy Return | B&H Return |
|---|---|---|---|---|---|---|
| **SVM (RBF)** | **58.0%** | 0.580 | 0.656 | **0.616** | **+117.6%** | +22.5% |
| LogReg | 56.7% | 0.572 | 0.619 | 0.595 | +91.0% | +22.5% |
| Random Forest | 54.8% | 0.556 | 0.588 | 0.571 | +69.0% | +22.5% |

**Confusion Matrix — SVM (META):**

|  | Pred Down | Pred Up |
|---|---|---|
| **Actual Down** | 76 | 76 |
| **Actual Up** | 55 | 105 |

### AAPL (test set: 312 days)

| Model | Accuracy | Precision | Recall | F1 | Strategy Return | B&H Return |
|---|---|---|---|---|---|---|
| LogReg | **62.5%** | 0.627 | 0.798 | 0.702 | +106.8% | +21.1% |
| **SVM (RBF)** | 62.2% | 0.618 | **0.832** | **0.709** | **+119.1%** | +21.1% |
| Random Forest | 62.2% | **0.635** | 0.746 | 0.686 | +49.9% | +21.1% |

**Confusion Matrix — SVM (AAPL):**

|  | Pred Down | Pred Up |
|---|---|---|
| **Actual Down** | 50 | 89 |
| **Actual Up** | 29 | 144 |

AAPL has the highest classical-ML accuracy (~62%) of the three tickers.

### Classical vs DRL — How to read the comparison

⚠ **Not directly comparable on raw return** because:
- Classical strategy assumes **zero commission**
- DRL pays **0.5% commission per trade** and reports risk-adjusted metrics
- Classical reports only **total return**; DRL reports Sharpe / Sortino / MDD

What *is* comparable:
- Same features, same train/test window, same seed → **fair feature-set comparison**
- Classification accuracy 55–58% on both tickers → features carry real signal
- SVM is the strongest classical model on both tickers

---

## Key Findings

### 1. PPO performance is highly ticker-dependent

| Stock | PPO Sharpe | PPO Annual Return | Verdict |
|---|---|---|---|
| AAPL | **+1.68** | **+45.4%** | Strong profit |
| GOOG | +0.45 | +4.98% | Modest profit |
| META | −0.85 | −15.31% | Loss |

Same algorithm, same hyperparameters, same features → wildly different
outcomes. PPO learned **ticker-specific price patterns**, not a general
trading strategy. A well-known challenge in DRL finance.

### 2. DQN failed on every ticker (3/3 negative Sharpe)

| Stock | DQN Sharpe | DQN Annual Return |
|---|---|---|
| GOOG | −1.42 | −9.34% |
| META | −0.50 | −6.20% |
| AAPL | −0.93 | −8.22% |

DQN consistently learned **degenerate policies** in this setup — mostly
sitting in cash with occasional bad trades (very high kurtosis on every
ticker). ε-greedy exploration with experience replay does not seem suited
to non-stationary financial data without much heavier tuning.

### 3. Training reward ≠ real performance

A recurring theme: DQN's training-time reward looked fine
(`rollout/ep_rew_mean` peaked at 253 on GOOG, 60 on AAPL) but pyfolio
financial metrics were negative. **Always evaluate trading agents with
financial metrics — episode reward alone is misleading.**

### 4. Market difficulty differs

- **AAPL** (test ≈ 2024–2025): strong bull period, low volatility (10%
  for DQN, 26% for PPO), classical ML accuracy 62% — easiest market
- **GOOG**: moderate volatility (17%), classical accuracy 56% — medium
- **META**: highest volatility (23%), fattest tails (kurtosis 42),
  weakest test-window B&H return (+22%) — hardest

PPO's AAPL Sharpe of 1.68 is partly skill, partly favourable market
conditions. The clean takeaway is **the algorithm is not robust to market
regime changes**.

### 5. Classical ML beats DRL on direction prediction

Classical ML accuracy: 55–62% across all three tickers, with strategy
returns that beat Buy & Hold (caveat: zero commission). DRL only beats
classical on AAPL because AAPL's window has very strong directional
trend that suits "long most of the time" behaviour.

---

## Main Conclusion

> **Across three tickers (AAPL, GOOG, META), PPO's performance varied
> dramatically — Sharpe +1.68 on AAPL, +0.45 on GOOG, −0.85 on META —
> while DQN failed on all three. Classical ML baselines (LogReg, SVM, RF)
> achieved 55–62% direction-prediction accuracy on the same features and
> consistently beat Buy & Hold. The headline lesson: with shared features
> and a fair time-series split, classical supervised methods are a strong,
> stable baseline; DRL can outperform when conditions are favourable
> (AAPL) but does not generalize across stocks. This confirms a known
> limitation of DRL trading — agents tend to overfit to the training
> asset's specific price dynamics.**

---

## Figures

Per-ticker figures live under `figures/<ticker>/`:

- [figures/aapl/](figures/aapl/) — PPO + DQN cumulative return, daily-return KDE/hist/boxplot, strategies comparison
- [figures/](figures/) — original GOOG figures (legacy, top-level)

Each ticker folder contains:
1. `strategies_comparison.png` — PPO vs DQN vs Buy&Hold
2. `PPO_cumulative_return.png`
3. `DQN_cumulative_return.png`
4. `daily_returns_kde.png`
5. `daily_returns_hist.png`
6. `daily_returns_boxplot.png`

---

## Next Steps

- [x] Train PPO + DQN on **AAPL** ✅ (PPO Sharpe +1.68 on AAPL!)
- [ ] Run **3 random seeds** per config → report mean ± std
- [ ] Regenerate META/GOOG figures under per-ticker subfolders
- [ ] **Discuss with faculty**: extend to multi-ticker portfolio (MultiDiscrete action space, PPO vs RecurrentPPO)?

## Limitations

- Three tickers tested (GOOG, META, AAPL) — still small for generalization claims
- Single seed (42) — need multiple seeds for statistical confidence
- 0.5% commission fixed — no stress test
- AAPL test window (≈ 2024–2025) is a strong bull period — PPO's +45% return is partly market tailwind
- DQN never works in this setup — likely needs separate hyperparameter search or different exploration scheme

---

## Reproducibility

> **Note:** [scripts/train.py](scripts/train.py) saves checkpoints / logs / outputs
> per-ticker (`checkpoints/<agent>/<ticker>/...`) so re-training a different
> ticker never overwrites earlier runs.

```bash
# GOOG
python scripts/train.py --config configs/ppo_goog.yaml
python scripts/train.py --config configs/dqn_goog.yaml

# META
python scripts/train.py --config configs/ppo_meta.yaml
python scripts/train.py --config configs/dqn_meta.yaml

# AAPL
python scripts/train.py --config configs/ppo_aapl.yaml
python scripts/train.py --config configs/dqn_aapl.yaml

# Classical baselines
python scripts/classical_baseline.py --config configs/ppo_goog.yaml --ticker GOOG
python scripts/classical_baseline.py --config configs/ppo_meta.yaml --ticker META
python scripts/classical_baseline.py --config configs/ppo_aapl.yaml --ticker AAPL

# Visualize (per ticker)
python scripts/visualize.py --results outputs/ppo/AAPL/PPO_AAPL_results.pkl outputs/dqn/AAPL/DQN_AAPL_results.pkl --labels PPO DQN --output figures/aapl/ --symbol AAPL
```

**Seed**: 42 | **W&B project**: deeprl-trade
