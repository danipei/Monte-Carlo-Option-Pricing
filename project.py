"""
monte_carlo_options.py

Prices a European call option two ways and cross-checks them against
each other:

1. Monte Carlo simulation: simulate many Geometric Brownian Motion (GBM)
   price paths for the underlying asset, compute the option payoff at
   maturity for each path, and discount the average payoff back to
   today.
2. Black-Scholes closed-form formula: the analytical solution for a
   European call under the same assumptions (constant volatility,
   constant risk-free rate, no dividends, lognormal returns).

If both methods are implemented correctly, their prices should converge
to the same value as the number of simulated paths grows. That
convergence is the core sanity check for this project, and it's what
`plot_convergence` visualizes.
"""

import numpy as np
import scipy.stats
import matplotlib.pyplot as plt


def simulate_path(S0, r, sigma, T, n_steps, n_simulations):
    """
    Simulate `n_simulations` GBM price paths for the underlying asset.

    Parameters
    ----------
    S0 : float
        Initial asset price.
    r : float
        Annualized risk-free interest rate (e.g. 0.04 for 4%).
    sigma : float
        Annualized volatility of the underlying asset (e.g. 0.2 for 20%).
    T : float
        Time to maturity, in years.
    n_steps : int
        Number of time steps per simulated path.
    n_simulations : int
        Number of independent paths to simulate.

    Returns
    -------
    np.ndarray of shape (n_simulations, n_steps + 1)
        Simulated price paths, including the initial price S0 as the
        first column.
    """
    random_normal_matrix = np.random.normal(0, 1, size=(n_simulations, n_steps))
    dt = T / n_steps
    increment_matrix = (r - (1 / 2) * (sigma ** 2)) * dt + sigma * np.sqrt(dt) * random_normal_matrix
    accumulated_returns = np.cumsum(increment_matrix, axis=1)
    prices = S0 * np.exp(accumulated_returns)
    first_column = np.full((n_simulations, 1), S0)
    prices = np.hstack((first_column, prices))
    return prices


def call_payoff(prices, K):
    """
    Compute the terminal payoff of a European call for each simulated path.

    Parameters
    ----------
    prices : np.ndarray of shape (n_simulations, n_steps + 1)
        Simulated price paths, as returned by `simulate_path`.
    K : float
        Strike price.

    Returns
    -------
    np.ndarray of shape (n_simulations,)
        max(S_T - K, 0) for each path.
    """
    final_prices = prices[:, -1]
    diff = final_prices - K
    payoff = np.maximum(diff, 0)
    return payoff


def monte_carlo_price(payoffs, r, T):
    """
    Discount the average simulated payoff back to present value.

    Parameters
    ----------
    payoffs : np.ndarray
        Terminal payoffs, as returned by `call_payoff`.
    r : float
        Annualized risk-free interest rate.
    T : float
        Time to maturity, in years.

    Returns
    -------
    float
        Monte Carlo estimate of the option's present value.
    """
    mean_payoff = np.mean(payoffs)
    discounted_value = mean_payoff * np.exp(-r * T)
    return discounted_value


def black_scholes_call(S0, K, r, sigma, T):
    """
    Closed-form Black-Scholes price of a European call option.

    Parameters
    ----------
    S0 : float
        Initial asset price.
    K : float
        Strike price.
    r : float
        Annualized risk-free interest rate.
    sigma : float
        Annualized volatility of the underlying asset.
    T : float
        Time to maturity, in years.

    Returns
    -------
    float
        Black-Scholes present value of the call option.
    """
    d1 = (np.log(S0 / K) + (r + (1 / 2) * (sigma ** 2)) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    black_scholes_value = S0 * scipy.stats.norm.cdf(d1) - K * np.exp(-r * T) * scipy.stats.norm.cdf(d2)
    return black_scholes_value


def comprobation(monte_carlo, real_value, tol=0.01):
    """
    Check whether the Monte Carlo estimate is within `tol` relative
    distance of the analytical (Black-Scholes) value.

    Parameters
    ----------
    monte_carlo : float
        Monte Carlo price estimate.
    real_value : float
        Black-Scholes analytical price.
    tol : float, optional
        Maximum acceptable relative difference (default 0.01, i.e. 1%).

    Returns
    -------
    bool
        True if the relative difference is within tolerance.
    """
    return abs(monte_carlo - real_value) / real_value < tol


def price_with_monte_carlo(S0, K, r, sigma, T, n_steps, n_simulations):
    """Convenience wrapper: simulate paths and return the MC price directly."""
    prices = simulate_path(S0, r, sigma, T, n_steps, n_simulations)
    payoffs = call_payoff(prices, K)
    return monte_carlo_price(payoffs, r, T)


def plot_convergence(S0, K, r, sigma, T, n_steps, sim_counts, output_path="convergence.png"):
    """
    Plot how the Monte Carlo price converges to the Black-Scholes price
    as the number of simulated paths increases, and save the figure.

    Parameters
    ----------
    S0, K, r, sigma, T, n_steps : see other functions.
    sim_counts : list of int
        Number of simulations to test at each point on the x-axis.
    output_path : str
        File path to save the resulting PNG chart.
    """
    bs_price = black_scholes_call(S0, K, r, sigma, T)
    mc_prices = [
        price_with_monte_carlo(S0, K, r, sigma, T, n_steps, n)
        for n in sim_counts
    ]

    plt.figure(figsize=(8, 5))
    plt.plot(sim_counts, mc_prices, marker="o", label="Monte Carlo price")
    plt.axhline(bs_price, color="red", linestyle="--", label=f"Black-Scholes price ({bs_price:.4f})")
    plt.xscale("log")
    plt.xlabel("Number of simulations (log scale)")
    plt.ylabel("Option price")
    plt.title("Monte Carlo convergence to Black-Scholes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def strike_comparison_table(S0, r, sigma, T, n_steps, n_simulations, strikes):
    """
    Build a comparison table of Monte Carlo vs. Black-Scholes prices
    across several strike prices.

    Returns
    -------
    list of dict
        One row per strike with keys: strike, monte_carlo, black_scholes,
        relative_diff, passes_check.
    """
    rows = []
    for K in strikes:
        prices = simulate_path(S0, r, sigma, T, n_steps, n_simulations)
        payoffs = call_payoff(prices, K)
        mc_price = monte_carlo_price(payoffs, r, T)
        bs_price = black_scholes_call(S0, K, r, sigma, T)
        rel_diff = abs(mc_price - bs_price) / bs_price
        rows.append({
            "strike": K,
            "monte_carlo": mc_price,
            "black_scholes": bs_price,
            "relative_diff": rel_diff,
            "passes_check": comprobation(mc_price, bs_price),
        })
    return rows


def main():
    # Fixed parameters for a single European call
    S0 = 100
    K = 100
    r = 0.04
    sigma = 0.2
    T = 1
    n_steps = 252
    n_simulations = 100_000

    prices = simulate_path(S0, r, sigma, T, n_steps, n_simulations)
    payoffs = call_payoff(prices, K)
    mc_price = monte_carlo_price(payoffs, r, T)
    bs_price = black_scholes_call(S0, K, r, sigma, T)

    print(f"Monte Carlo price:   {mc_price:.4f}")
    print(f"Black-Scholes price: {bs_price:.4f}")
    print(f"Relative difference: {abs(mc_price - bs_price) / bs_price:.4%}")
    print(f"Within 1% tolerance: {comprobation(mc_price, bs_price)}")

    print("\nComparison across strikes:")
    strikes = [80, 90, 100, 110, 120]
    table = strike_comparison_table(S0, r, sigma, T, n_steps, n_simulations, strikes)
    print(f"{'Strike':>8} {'Monte Carlo':>14} {'Black-Scholes':>16} {'Rel. diff':>12} {'OK':>6}")
    for row in table:
        print(
            f"{row['strike']:>8} {row['monte_carlo']:>14.4f} {row['black_scholes']:>16.4f} "
            f"{row['relative_diff']:>11.2%} {str(row['passes_check']):>6}"
        )

    print("\nGenerating convergence plot...")
    sim_counts = [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 500_000]
    output_path = plot_convergence(S0, K, r, sigma, T, n_steps, sim_counts)
    print(f"Saved convergence plot to {output_path}")


if __name__ == "__main__":
    main()
