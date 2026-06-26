import numpy as np


def monte_carlo_price(S, K, r, sigma, T, M, option='call'):
    """
    Price a European option by Monte Carlo simulation of GBM paths.

    Returns (price, standard_error, ci_low, ci_high) -- the estimate plus
    a 95% confidence interval, because an MC price is a random estimate
    and is meaningless without quantified uncertainty.

    M : number of simulated paths.
    """
    Z = np.random.standard_normal(M)
    ST = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)

    if option == 'call':
        payoffs = np.maximum(ST - K, 0.0)
    else:
        payoffs = np.maximum(K - ST, 0.0)

    disc = np.exp(-r * T)
    disc_payoffs = disc * payoffs          # discount each payoff

    price = np.mean(disc_payoffs)          # the estimate
    se = np.std(disc_payoffs, ddof=1) / np.sqrt(M)   # standard error
    ci_low = price - 1.96 * se
    ci_high = price + 1.96 * se
    return price, se, ci_low, ci_high

from black_scholes import bs_call, bs_put


def check_mc_vs_bs(S, K, r, sigma, T, M=1_000_000, option='call', seed=0):
    """
    Validate the MC pricer against Black-Scholes by checking that the BS
    price falls within the MC 95% confidence interval. This is the correct
    test for a *random* estimator -- a fixed tolerance would pass or fail
    at random on identical code.
    """
    np.random.seed(seed)   # fix the random draw for a reproducible test
    price, se, lo, hi = monte_carlo_price(S, K, r, sigma, T, M, option)
    bs = bs_call(S, K, r, sigma, T) if option == 'call' else bs_put(S, K, r, sigma, T)
    assert lo <= bs <= hi, f"BS {bs:.4f} outside MC 95% CI [{lo:.4f}, {hi:.4f}]"
    return price, se, lo, hi, bs