"""
Validation suite for the three pricing methods.

Three kinds of check, each with a DIFFERENT notion of "correct":
  1. Put-call parity      -- an exact algebraic identity   -> tol 1e-10
  2. Binomial vs BS       -- finite-N convergence          -> tol 1e-2
  3. Monte Carlo vs BS    -- a random estimate             -> BS must lie in
                             the 95% confidence interval (seeded for repeatability)

Each check runs across a parameter sweep so a bug that only shows up in one
regime (e.g. deep in/out of the money) cannot hide behind a single test case.
"""

import numpy as np
import pytest

from black_scholes import bs_call, bs_put
from binomial_tree import binomial_price
from monte_carlo import monte_carlo_price


# Parameter sweep: (S, K, r, sigma, T) covering ATM, ITM, OTM, high-vol, long-T.
CASES = [
    (100, 100, 0.05, 0.20, 1.0),   # at the money
    (100,  90, 0.05, 0.20, 1.0),   # in the money (call)
    (100, 110, 0.05, 0.20, 1.0),   # out of the money (call)
    (100, 100, 0.05, 0.50, 1.0),   # high volatility
    (100, 100, 0.01, 0.20, 2.0),   # low rate, long expiry
]


# ---- Check 1: put-call parity (exact identity) ----
@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_put_call_parity(S, K, r, sigma, T):
    call = bs_call(S, K, r, sigma, T)
    put = bs_put(S, K, r, sigma, T)
    lhs = call - put
    rhs = S - K * np.exp(-r * T)
    assert abs(lhs - rhs) < 1e-10        # exact: holds to machine precision


# ---- Check 2: binomial converges to BS (finite-N tolerance) ----
@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_binomial_vs_bs_call(S, K, r, sigma, T):
    assert abs(binomial_price(S, K, r, sigma, T, N=1000, option='call')
               - bs_call(S, K, r, sigma, T)) < 1e-2

@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_binomial_vs_bs_put(S, K, r, sigma, T):
    assert abs(binomial_price(S, K, r, sigma, T, N=1000, option='put')
               - bs_put(S, K, r, sigma, T)) < 1e-2


# ---- Check 3: Monte Carlo -- BS must fall inside the 95% CI (seeded) ----
@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_mc_vs_bs_call(S, K, r, sigma, T):
    np.random.seed(0)                    # fixed seed -> reproducible test
    price, se, lo, hi = monte_carlo_price(S, K, r, sigma, T, M=1_000_000, option='call')
    bs = bs_call(S, K, r, sigma, T)
    assert lo <= bs <= hi, f"BS {bs:.4f} outside MC 95% CI [{lo:.4f}, {hi:.4f}]"

@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_mc_vs_bs_put(S, K, r, sigma, T):
    np.random.seed(0)
    price, se, lo, hi = monte_carlo_price(S, K, r, sigma, T, M=1_000_000, option='put')
    bs = bs_put(S, K, r, sigma, T)
    assert lo <= bs <= hi, f"BS {bs:.4f} outside MC 95% CI [{lo:.4f}, {hi:.4f}]"


# ---- A sanity check that does NOT depend on BS (independent of the oracle) ----
@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_binomial_satisfies_parity(S, K, r, sigma, T):
    # The binomial tree should itself satisfy put-call parity at any N.
    c = binomial_price(S, K, r, sigma, T, N=500, option='call')
    p = binomial_price(S, K, r, sigma, T, N=500, option='put')
    assert abs((c - p) - (S - K * np.exp(-r * T))) < 1e-9