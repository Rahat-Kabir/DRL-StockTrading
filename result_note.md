# DeepRL Stock Trading — Project Notes

## What is this project?

We train AI agents to trade stocks using **Deep Reinforcement Learning**. Instead of hand-written rules, the agent learns by trial and error — it tries actions, sees profit/loss, and improves.

We compare two algorithms (**PPO** and **DQN**) against a Buy & Hold baseline on multiple stocks.

---

## Setup

| Item | Value |
|---|---|
| **Stocks tested** | GOOG, META (AAPL next) |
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

---

## Key Findings

### 1. The winner flipped between stocks

| Stock | PPO Return | DQN Return | Winner |
|---|---|---|---|
| GOOG | **+4.98%** | −9.34% | **PPO** |
| META | −15.31% | −6.20% | **DQN** |

Neither algorithm is a universal winner. **Results are ticker-dependent.**

### 2. Neither agent generalizes

PPO's GOOG success did NOT transfer to META. This suggests the agent learned **ticker-specific price patterns**, not a general trading strategy. A well-known challenge in DRL finance.

### 3. META is a harder market

- Higher volatility (23% vs 17%)
- Much fatter tails (kurtosis 42 vs 10)
- More skewed losses (skew −3.2 vs −0.25)
- Both agents failed → may be that META during 2016–2025 is inherently hard, or the 20% test split fell in an unfavourable period.

### 4. Training reward ≠ real performance (DQN GOOG lesson)

DQN's training reward looked great (`rollout/ep_rew_mean = 253`) but pyfolio showed Sharpe −1.42 and −9.34% annual return. It learned a **degenerate policy** — mostly sitting in cash with occasional bad trades (kurtosis 114). Always evaluate with financial metrics, not raw episode reward.

---

## Main Conclusion

> **On GOOG, PPO profitably learned to trade (Sharpe +0.45). On META, both PPO and DQN lost money, with DQN losing less. The winner depends on the stock — neither algorithm generalizes across tickers. This confirms a known limitation of DRL trading: agents tend to overfit to the training asset's specific price dynamics.**

---

## Figures

All in [figures/](figures/) (currently GOOG only — regenerate after META/AAPL):

1. [strategies_comparison.png](figures/strategies_comparison.png) — PPO vs DQN vs Buy&Hold
2. [PPO_cumulative_return.png](figures/PPO_cumulative_return.png)
3. [DQN_cumulative_return.png](figures/DQN_cumulative_return.png)
4. [daily_returns_kde.png](figures/daily_returns_kde.png)
5. [daily_returns_hist.png](figures/daily_returns_hist.png)
6. [daily_returns_boxplot.png](figures/daily_returns_boxplot.png)

---

## Next Steps

- [ ] Train PPO + DQN on **AAPL** (third ticker — tie-breaker)
- [ ] Run **3 random seeds** per config → report mean ± std
- [ ] Regenerate figures with all 3 tickers
- [ ] **Discuss with faculty**: extend to multi-ticker portfolio (MultiDiscrete action space, PPO vs RecurrentPPO)?

## Limitations

- Only 2 tickers tested so far (GOOG, META)
- Single seed (42) — need multiple seeds for statistical confidence
- 0.5% commission fixed — no stress test
- PPO Sharpe 0.45 is below the industry standard (>1.0)

---

## Reproducibility

```bash
# GOOG
python scripts/train.py --config configs/ppo_goog.yaml
python scripts/train.py --config configs/dqn_goog.yaml

# META
python scripts/train.py --config configs/ppo_meta.yaml
python scripts/train.py --config configs/dqn_meta.yaml

# AAPL (pending)
python scripts/train.py --config configs/ppo_aapl.yaml
python scripts/train.py --config configs/dqn_aapl.yaml

# Visualize
python scripts/visualize.py --results outputs/ppo_goog/PPO_GOOG_results.pkl outputs/dqn_goog/DQN_GOOG_results.pkl --labels PPO DQN --output figures/goog/
```

**Seed**: 42 | **W&B project**: deeprl-trade
