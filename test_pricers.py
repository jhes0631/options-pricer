"""
Validation suite for the four pricing capabilities.

FOUR tolerance regimes appear below, each matched to what "correct" means for
that check -- using one blunt tolerance for all of them would be wrong:

  1. Exact algebraic identity      -> tol 1e-10   (put-call parity)
  2. Finite-N convergence          -> tol 1e-2    (binomial / American call vs BS)
  3. Statistical (random estimate) -> BS must lie in the 95% CI, seeded
                                                  (Monte Carlo vs BS)
  4. Inequalities / brackets       -> strict >, or ~0, per the property
                                                  (American early-exercise premium)

Every check runs across a parameter sweep (or a deliberately chosen regime)
so a bug that only shows up in one corner cannot hide behind a single case.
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


# ---- Check 1: put-call parity (exact identity, tol 1e-10) ----
# C - P = S - K e^(-rT) is an algebraic identity given the two BS formulas
# and N(x)+N(-x)=1, so it holds to machine precision.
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


# ---- Check 4: binomial tree satisfies parity itself (oracle-independent) ----
# Validates the tree against an internal consistency property WITHOUT trusting
# Black-Scholes -- different kind of evidence from the BS-oracle checks above.
@pytest.mark.parametrize("S,K,r,sigma,T", CASES)
def test_binomial_satisfies_parity(S, K, r, sigma, T):
    c = binomial_price(S, K, r, sigma, T, N=500, option='call')
    p = binomial_price(S, K, r, sigma, T, N=500, option='put')
    assert abs((c - p) - (S - K * np.exp(-r * T))) < 1e-9


# =====================================================================
#  AMERICAN OPTIONS  (binomial early-exercise extension)
#
#  There is NO closed-form oracle for the American put, so these do not
#  compare against a known value. Instead they validate against
#  theory-derived properties:
#    - the American CALL collapses to the European price (no dividends);
#    - the American PUT premium is BRACKETED: zero at r=0 (Check 6) and
#      large at deep-ITM/high-r (Check 5);
#    - the universal American >= European no-arbitrage bound (Check 7).
#  Together these pin down the early-exercise logic without an oracle.
# =====================================================================

# ---- Check 5: American put has a strict early-exercise premium (deep ITM, high r) ----
# Collecting K early and earning interest on it is worth a LARGE premium in
# this regime (measured ~10), so American strictly exceeds European by a
# meaningful margin. (Strict > with a real margin, NOT >=, which a broken
# no-op early-exercise check would also pass.)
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