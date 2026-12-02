# Gambler's Ruin: from Markov chains to financial risk

A study of the **gambler's ruin** problem that combines exact Markov-chain theory with
**Monte Carlo simulation**, and extends it toward **financial risk modelling**
(probability of ruin, drawdown, VaR).

Every result is computed two ways (an exact formula or matrix computation, and a simulation of
thousands of games) and the two are compared in a table and a plot.

## The model

A player starts with capital `i` and bets 1 unit per round, winning with probability `p` and
losing with probability `q = 1 - p`. The game stops at `0` (ruin) or at the goal `N`.
This is a Markov chain on `{0, 1, ..., N}` with two absorbing states.

| Quantity | Fair game (p = 1/2) | Unfair game (p ≠ 1/2), r = q/p |
|---|---|---|
| P(reach N before 0) | `h_i = i / N` | `h_i = (1 - r^i) / (1 - r^N)` |
| Expected rounds | `t_i = i (N - i)` | `t_i = i/(q-p) - (N/(q-p)) h_i` |

The matrix approach uses the fundamental matrix `F = (I - Q)^-1`:
absorption probabilities `B = F R`, expected durations `t = F 1`.

## Results

**1. Fair game.** With N = 10 and 10,000 games per starting capital, Monte Carlo is within
0.007 of `i/N` everywhere.

![Fair game](figures/part1_fair_game.png)

**2. Unfair game (American roulette, p = 18/38 ≈ 0.474).** A small edge per round compounds:
starting halfway to the goal, the probability of reaching it is

| Goal N | Fair game | Roulette |
|---|---|---|
| 10 | 0.50 | 0.37 |
| 20 | 0.50 | 0.26 |
| 50 | 0.50 | 0.07 |
| 100 | 0.50 | 0.005 |

![Unfair game](figures/part2_unfair_game.png)

**3. Expected duration.** `(I - Q)^-1 1` reproduces the closed forms exactly (checked in tests),
and the simulated averages agree within their confidence intervals.

![Duration](figures/part3_duration.png)

**Monte Carlo convergence.** The error shrinks like `1/sqrt(n)`: about 0.08 after 100 games,
0.002 after 10,000.

![Convergence](figures/convergence.png)

**4. Financial risk (in progress).** A trader with a stop-loss (ruin) and a profit target (goal),
random returns instead of ±1, position sizing (including the Kelly fraction), and risk metrics:
probability of ruin, maximum drawdown, VaR and CVaR.

## Repository structure

```
Ruina_del_Jugador/
├── gambler_ruin/                  # Python package
│   ├── mathematical_model/
│   │   ├── gambler_ruin.py        # closed-form h_i and t_i
│   │   ├── transition_matrix.py   # P and n-step distributions pi_0 P^n
│   │   └── absorption_analysis.py # Q, R, F = (I-Q)^-1, B = F R, t = F 1
│   ├── monte_carlo/
│   │   ├── simulation.py          # vectorized simulation of many games
│   │   ├── trajectory_generation.py
│   │   └── convergence_analysis.py
│   ├── financial_risk/
│   │   └── risk_metrics.py        # ruin probability, max drawdown, VaR, CVaR
│   └── analysis/
│       ├── sensitivity_analysis.py
│       └── results_visualization.py
├── scripts/                       # reproduce every table and figure
├── tests/                         # 33 tests (pytest)
├── data/
└── figures/
```

## How to run

```bash
pip install -r requirements.txt
python scripts/part1_fair_game.py
python scripts/part2_unfair_game.py
python scripts/part3_duration.py
python scripts/convergence.py
pytest
```

All simulations use a fixed seed, so results are reproducible.

## Tests

- **Formulas:** boundary values, `h + ruin = 1`, the hand-worked case N = 3, i = 1 → 1/3.
- **Mathematical properties:** rows of P sum to 1, `F R` and `F 1` match the closed forms for
  several p, `P^n` converges to the absorbing distribution, F is symmetric for p = 1/2.
- **Simulation:** Monte Carlo estimates fall within 4 standard errors of theory, seeds make runs
  reproducible, and absorbed paths stay absorbed.
