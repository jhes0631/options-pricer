"""
Black-Scholes closed-form pricing for European call and put options.

This is the analytical benchmark: the exact price under the Black-Scholes
model assumptions (geometric Brownian motion, constant volatility, constant
risk-free rate, no dividends, European exercise). The binomial-tree and
Monte-Carlo pricers are validated against the prices produced here.

Parameter convention used throughout:
    S : current stock price        (S_0)
    K : strike price
    r : risk-free rate             (annual, continuously compounded)
    sigma : volatility             (annual, the std dev of log-returns)
    T : time to expiry in years

Preconditions: S, K > 0, sigma > 0, T > 0. At sigma=0 or T=0 the d1/d2
terms divide by zero; the boundary value there is the option's intrinsic
value, max(S-K, 0) for a call, which this benchmark does not special-case.

bs_call and bs_put are transcribed independently from their own formulas.
check_put_call_parity then verifies they satisfy put-call parity, 
which is a non-trivial check precisely because neither is derived from the other.
"""

import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, r, sigma, T):
    """
    Compute the d1 and d2 terms shared by the call and put formulas.

    d1 = [ln(S/K) + (r + 0.5*sigma^2) * T] / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    d2 is the z-score (in log-space) for the threshold ln(K): it measures
    how many standard deviations the strike sits below the risk-neutral
    expected log-price. d1 is the same idea shifted up by sigma*sqrt(T),
    arising from the expectation of S_T over the in-the-money region.
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def bs_call(S, K, r, sigma, T):
    """European call price: C = S*N(d1) - K*e^(-rT)*N(d2)."""
    d1, d2 = _d1_d2(S, K, r, sigma, T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, r, sigma, T):
    """European put price: P = K*e^(-rT)*N(-d2) - S*N(-d1)."""
    d1, d2 = _d1_d2(S, K, r, sigma, T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def check_put_call_parity(S, K, r, sigma, T, tol=1e-10):
    """
    Verify C - P == S - K*e^(-rT) for European options (no dividends).

    This is an algebraic identity given the two BS formulas and the
    symmetry N(x) + N(-x) = 1, so it holds to floating-point precision --
    hence the tight tolerance. It catches transcription errors in either
    formula (a wrong sign or misplaced discount factor breaks it), but it
    does NOT catch errors that preserve parity, so it is necessary, not
    sufficient. The real correctness anchor is cross-method agreement with
    the binomial tree and Monte Carlo.
    """
    call = bs_call(S, K, r, sigma, T)
    put = bs_put(S, K, r, sigma, T)
    lhs = call - put
    rhs = S - K * np.exp(-r * T)
    assert abs(lhs - rhs) < tol, f"Parity violated: {lhs} != {rhs}"
    return lhs, rhs