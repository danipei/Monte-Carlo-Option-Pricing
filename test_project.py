import numpy as np
import pytest
from project import black_scholes_call, call_payoff, comprobation, monte_carlo_price, simulate_path


def test_black_scholes_call():
    assert black_scholes_call(100, 100, 0.04, 0.2, 1) == pytest.approx(9.9251, abs=0.001)
    assert black_scholes_call(100, 80, 0.04, 0.2, 1) > black_scholes_call(100, 120, 0.04, 0.2, 1)


def test_call_payoff():
    prices = np.array([[100, 90], [100, 110], [100, 100]])
    assert list(call_payoff(prices, 100)) == [0, 10, 0]


def test_monte_carlo_price():
    assert monte_carlo_price(np.array([0, 10]), 0, 1) == pytest.approx(5)
    assert monte_carlo_price(np.array([10, 10]), 0.04, 1) == pytest.approx(10 * np.exp(-0.04))


def test_simulate_path_shape():
    prices = simulate_path(100, 0.04, 0.2, 1, 10, 5)
    assert prices.shape == (5, 11)
    assert all(prices[:, 0] == 100)


def test_comprobation():
    assert comprobation(10.05, 10)
    assert not comprobation(11, 10)
