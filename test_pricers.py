"""
Validation suite: three pricing methods plus two extensions.

There is no single notion of "correct" here -- each check uses the tolerance
regime that matches what it is testing. Using one blunt tolerance everywhere
would be wrong. The four regimes:

  1. Exact algebraic identity   -> tol 1e-10   (put-call parity: holds to
                                                machine precision)
  2. Finite-N convergence       -> tol 1e-2    (binomial / American call vs BS:
                                                a real, shrinking, non-monotonic gap)
  3. Statistical (random)       -> 95% CI, seeded  (Monte Carlo / Asian vs a
                                                known value: CI membership, not
                                                a fixed tolerance)
  4. Inequalities / brackets    -> strict >, or ~0, per the property
                                                (American premium; Asian < European)

Most checks run across a parameter sweep (or a deliberately chosen regime) so a
bug that only shows in one corner cannot hide behind a single case. The two
extensions (American put, Asian) have NO closed-form oracle, so they are
validated against theory-derived properties rather than a known price.
"""

import numpy as np
import pytest

from black_scholes import bs_call, bs_put
from binomial_tree import binomial_price
from monte_carlo import monte_carlo_price
from asian_monte_carlo import asian_monte_carlo_price


# Parameter sweep: (S, K, r, sigma, T) covering ATM, ITM, OTM, high-vol, long-T.
CASES = [
    (100, 100, 0.05, 0.20, 1.0),   # at the money
    (100,  90, 0.05, 0.20, 1.0),   # in the money (call)
    (100, 110, 0.05, 0.20, 1.0),   # out of the money (call)
    (100, 100, 0.05, 0.50, 1.0),   # high volatility
    (100, 100, 0.01, 0.20, 2.0),   # low rate, long expiry
]


# =====================================================================
#  EUROPEAN OPTIONS  (Black-Scholes, binomial, Monte Carlo)
# =====================================================================

# ---- Check 1: put-call parity (exact identity, tol 1e-10) ----
# C - P = S - K e^(-rT) is an algebraic identity given the two BS formulas
# and N(x) + N(-x) = 1, so it holds to machine precision.
@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_put_call_parity(S, K, r, sigma, T):
    call = bs_call(S, K, r, sigma, T)
    put = bs_put(S, K, r, sigma, T)
    lhs = call - put
    rhs = S - K * np.exp(-r * T)
    assert abs(lhs - rhs) < 1e-10


# ---- Check 2: binomial converges to BS (finite-N convergence, tol 1e-2) ----
# A real, shrinking-but-nonzero gap (and non-monotonic), so the tolerance is
# far looser than the exact-identity 1e-10.
@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_binomial_vs_bs_call(S, K, r, sigma, T):
    assert abs(binomial_price(S, K, r, sigma, T, N=1000, option='call')
               - bs_call(S, K, r, sigma, T)) < 1e-2

@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_binomial_vs_bs_put(S, K, r, sigma, T):
    assert abs(binomial_price(S, K, r, sigma, T, N=1000, option='put')
               - bs_put(S, K, r, sigma, T)) < 1e-2


# ---- Check 3: Monte Carlo -- BS must fall inside the 95% CI (statistical, seeded) ----
# A random estimator, so the correct test is CI membership, not a fixed
# tolerance. Seeded so the "random" draw is reproducible across runs.
@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_mc_vs_bs_call(S, K, r, sigma, T):
    np.random.seed(0)
    price, se, lo, hi = monte_carlo_price(S, K, r, sigma, T, M=1_000_000, option='call')
    bs = bs_call(S, K, r, sigma, T)
    assert lo <= bs <= hi, f"BS {bs:.4f} outside MC 95% CI [{lo:.4f}, {hi:.4f}]"

@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_mc_vs_bs_put(S, K, r, sigma, T):
    np.random.seed(0)
    price, se, lo, hi = monte_carlo_price(S, K, r, sigma, T, M=1_000_000, option='put')
    bs = bs_put(S, K, r, sigma, T)
    assert lo <= bs <= hi, f"BS {bs:.4f} outside MC 95% CI [{lo:.4f}, {hi:.4f}]"


# ---- Check 4: binomial tree satisfies parity itself (oracle-independent, tol 1e-9) ----
# Validates the tree against an internal consistency property WITHOUT trusting
# Black-Scholes -- a different kind of evidence from the BS-oracle checks above.
@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_binomial_satisfies_parity(S, K, r, sigma, T):
    c = binomial_price(S, K, r, sigma, T, N=500, option='call')
    p = binomial_price(S, K, r, sigma, T, N=500, option='put')
    assert abs((c - p) - (S - K * np.exp(-r * T))) < 1e-9


# =====================================================================
#  AMERICAN OPTIONS  (binomial early-exercise extension)
#
#  No closed-form oracle exists for the American put, so these validate
#  against theory-derived properties, not a known price:
#    - the American CALL collapses to the European price (no dividends);
#    - the American PUT premium is BRACKETED -- zero at r=0 (Check 6) and
#      large at deep-ITM / high-r (Check 5);
#    - the universal American >= European no-arbitrage bound (Check 8).
#  Together these pin down the early-exercise logic without an oracle.
# =====================================================================

# ---- Check 5: American put has a strict early-exercise premium (deep ITM, high r) ----
# Collecting K early and earning interest on it is worth a LARGE premium in this
# regime (measured ~10), so the American put strictly exceeds the European put by
# a meaningful margin. Strict > with a real margin, NOT >= -- a broken no-op
# early-exercise check would pass >=, so >= would test almost nothing.
def test_american_put_premium_large_when_deep_itm_high_r():
    S, K, r, sigma, T = 100, 130, 0.10, 0.20, 1.0
    amer = binomial_price(S, K, r, sigma, T, N=1000, option='put', american=True)
    euro = binomial_price(S, K, r, sigma, T, N=1000, option='put', american=False)
    assert amer > euro + 0.5, f"premium too small: {amer - euro:.4f}"


# ---- Check 6: American put premium VANISHES at r=0 (the bracket, ~0) ----
# The premium is purely interest earned on the strike, so at r=0 there is none:
# American put = European put to machine precision. With Check 5 this brackets
# the premium -- off when it should be, on when it should be.
def test_american_put_no_premium_at_zero_rate():
    S, K, r, sigma, T = 100, 130, 0.0, 0.20, 1.0
    amer = binomial_price(S, K, r, sigma, T, N=1000, option='put', american=True)
    euro = binomial_price(S, K, r, sigma, T, N=1000, option='put', american=False)
    assert abs(amer - euro) < 1e-6


# ---- Check 7: American call = European call, no dividends (convergence tol vs BS) ----
# Early call exercise is never optimal without dividends (paying K later beats
# paying now), so the American call reduces to the European price. Convergence
# tolerance because it is still binomial-vs-BS, not an exact identity.
def test_american_call_equals_european_call():
    S, K, r, sigma, T = 100, 100, 0.05, 0.20, 1.0
    amer = binomial_price(S, K, r, sigma, T, N=1000, option='call', american=True)
    assert abs(amer - bs_call(S, K, r, sigma, T)) < 1e-2


# ---- Check 8: American >= European everywhere (universal no-arbitrage bound) ----
# Extra rights (exercise any time) can never make an option worth less, so this
# must hold at every parameter set, for both calls and puts.
@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_american_geq_european(S, K, r, sigma, T):
    for opt in ['call', 'put']:
        a = binomial_price(S, K, r, sigma, T, N=500, option=opt, american=True)
        e = binomial_price(S, K, r, sigma, T, N=500, option=opt, american=False)
        assert a >= e - 1e-9


# =====================================================================
#  ASIAN OPTIONS  (Monte-Carlo path-simulation extension)
#
#  No closed-form oracle exists (the payoff depends on the average price, and
#  an average of lognormals is not lognormal), so these validate against
#  theory-derived properties:
#    - Asian < European, because averaging reduces volatility (Check 9);
#    - as n -> 1 the average IS the endpoint, so the Asian collapses to the
#      European price -- checked against BS, and the bracket that confirms the
#      path machinery is correct (Check 11).
#  Parameters: n = 252 (daily monitoring over a trading year); M = 200,000
#  (more paths -> tighter CI; the ~2-4 gap dwarfs the ~0.1 CI, so the
#  inequality checks pass robustly).
# =====================================================================

# ---- Check 9: Asian < European (both call and put) ----
# A European option's value rises with volatility. The Asian pays off on the
# AVERAGE price, and averaging smooths the path, reducing volatility -- so the
# Asian is worth less than the otherwise-identical European. (Not because the
# stock trends up; under the risk-neutral measure it does not. Purely variance.)
def test_asian_less_than_european():
    S, K, r, sigma, T = 100, 100, 0.05, 0.20, 1.0
    M, n = 200000, 252
    np.random.seed(0)
    asian_c, se_c, lo_c, hi_c = asian_monte_carlo_price(S, K, r, sigma, T, M, n, option='call')
    np.random.seed(0)
    asian_p, se_p, lo_p, hi_p = asian_monte_carlo_price(S, K, r, sigma, T, M, n, option='put')
    euro_c = binomial_price(S, K, r, sigma, T, N=1000, option='call', american=False)
    euro_p = binomial_price(S, K, r, sigma, T, N=1000, option='put', american=False)
    assert asian_c < euro_c - 0.1, f"Asian call not < European call: {asian_c:.4f} vs {euro_c:.4f}"
    assert asian_p < euro_p - 0.1, f"Asian put not < European put: {asian_p:.4f} vs {euro_p:.4f}"


# ---- Check 10: Asian prices are non-negative (basic sanity) ----
# An option is a right, never an obligation, so its price cannot be negative.
def test_asian_not_negative():
    S, K, r, sigma, T = 100, 100, 0.05, 0.20, 1.0
    M, n = 200000, 252
    np.random.seed(0)
    asian_c, se_c, lo_c, hi_c = asian_monte_carlo_price(S, K, r, sigma, T, M, n, option='call')
    np.random.seed(0)
    asian_p, se_p, lo_p, hi_p = asian_monte_carlo_price(S, K, r, sigma, T, M, n, option='put')
    assert asian_c > 0, f"Asian call negative: {asian_c:.4f}"
    assert asian_p > 0, f"Asian put negative: {asian_p:.4f}"


# ---- Check 11: n=1 Asian collapses to European (the bracket, 95% CI vs BS) ----
# With one time step the "average" IS the single endpoint, so the Asian reduces
# to a European option. Checking BS lies in the n=1 CI validates the whole
# path-simulation machinery against a known price.
def test_asian_n1_collapses_to_european():
    S, K, r, sigma, T = 100, 100, 0.05, 0.20, 1.0
    M, n = 1000000, 1
    np.random.seed(0)
    asian_c, _, lo, hi = asian_monte_carlo_price(S, K, r, sigma, T, M, n, option='call')
    bs = bs_call(S, K, r, sigma, T)
    assert lo <= bs <= hi, f"n=1 Asian call should match European BS {bs:.4f}, CI [{lo:.4f}, {hi:.4f}]"