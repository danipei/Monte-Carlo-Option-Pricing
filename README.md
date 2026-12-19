# Monte Carlo Option Pricing vs. Black-Scholes
#### Video Demo: https://youtu.be/LZ1XlI2z88w
#### Description:

A European call option is priced two independent ways and cross-checked
against each other:

1. **Monte Carlo simulation** — simulate thousands of random price paths
   for the underlying asset using Geometric Brownian Motion (GBM), compute
   the option's payoff at maturity along each path, average the payoffs,
   and discount back to today.
2. **Black-Scholes closed-form formula** — the analytical solution for a
   European call under the same assumptions (constant volatility, constant
   risk-free rate, no dividends, lognormal returns).

If both methods are implemented correctly, they should agree — and as the
number of simulated paths grows, the Monte Carlo estimate converges to the
Black-Scholes price. That convergence is the core check this project runs.

## Why this project

Black-Scholes gives an exact answer for a plain European call, but most
real-world derivatives (path-dependent payoffs, American exercise, exotic
options) don't have a closed-form solution — Monte Carlo does. Building
both side by side on a case where the "right answer" is known analytically
is a way to validate that the simulation logic (drift, diffusion, discretization,
payoff, discounting) is correct before trusting it on problems that don't
have a closed-form check.

## How it works

- `simulate_path` — simulates `n_simulations` independent GBM price paths
  over `n_steps` time steps, using the discretized SDE:

  `S(t+dt) = S(t) * exp[(r - 1/2 * sigma^2) * dt + sigma * sqrt(dt) * Z]`

  where `Z` is a standard normal random draw.
- `call_payoff` — computes `max(S_T - K, 0)` for each simulated path.
- `monte_carlo_price` — averages the payoffs and discounts at the
  risk-free rate: `e^(-rT) * mean(payoff)`.
- `black_scholes_call` — the closed-form Black-Scholes price, computed
  from `d1` and `d2`.
- `comprobation` — checks that the Monte Carlo and Black-Scholes prices
  agree within a relative tolerance (1% by default).
- `plot_convergence` — runs Monte Carlo at increasing simulation counts
  and plots how the estimate converges toward the Black-Scholes price.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python project.py
```

This prices a call option (`S0=100, K=100, r=4%, sigma=20%, T=1 year`),
prints a comparison across several strike prices, and saves a convergence
chart to `convergence.png`.

Example output:

```
Monte Carlo price:   9.9092
Black-Scholes price: 9.9251
Relative difference: 0.1602%
Within 1% tolerance: True

Comparison across strikes:
  Strike    Monte Carlo    Black-Scholes    Rel. diff     OK
      80        23.9455          23.9062       0.16%   True
      90        16.0066          16.0604       0.33%   True
     100         9.8849           9.9251       0.40%   True
     110         5.6293           5.6588       0.52%   True
     120         2.9898           2.9999       0.34%   True
```

![Monte Carlo convergence to Black-Scholes](convergence.png)

## Possible extensions

- Price options with no closed-form solution (American, Asian, barrier)
  where Monte Carlo is the only practical method.
- Add variance-reduction techniques (antithetic variates, control variates)
  to see how much fewer simulations are needed for the same accuracy.
- Extend to put options and verify put-call parity numerically.

## Requirements

See `requirements.txt` (NumPy, SciPy, Matplotlib).


## CS50P final project files

- `project.py` contains `main` and the pricing, simulation, payoff, discounting, comparison and plotting functions.
- `test_project.py` contains pytest tests for the Black-Scholes formula, payoff, discounted Monte Carlo price, simulated path shape and tolerance check.
- `requirements.txt` lists NumPy, SciPy and Matplotlib.
