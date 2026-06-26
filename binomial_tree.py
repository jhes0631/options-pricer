import numpy as np


def binomial_price(S, K, r, sigma, T, N, option='call'):
    """
    Price a European option via a Cox-Ross-Rubinstein binomial tree.

    S, K, r, sigma, T : as in the Black-Scholes module.
    N      : number of time steps in the tree.
    option : 'call' or 'put'.
    """
    # --- Phase 1: setup ---
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    disc = np.exp(-r * dt)

    # --- Phase 2: terminal layer ---
    j = np.arange(N + 1)
    ST = S * u**j * d**(N - j)
    if option == 'call':
        values = np.maximum(ST - K, 0.0)
    else:
        values = np.maximum(K - ST, 0.0)

    # --- Phase 3: backward induction ---
    for _ in range(N):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])

    return values[0]

from black_scholes import bs_call, bs_put


def check_binomial_vs_bs(S, K, r, sigma, T, N=1000, tol=0.01):
    """
    Validate the binomial pricer against the Black-Scholes closed form.

    For vanilla European options the CRR binomial price converges to the
    Black-Scholes price as N grows. This checks they agree within `tol`
    at N steps. The tolerance is far looser than the parity check's 1e-10
    because this is finite-N *convergence* (a real, shrinking-but-nonzero
    gap), not an exact identity -- and the convergence is non-monotonic,
    so `tol` carries headroom for the oscillation at this N.
    """
    bin_call = binomial_price(S, K, r, sigma, T, N, 'call')
    bin_put = binomial_price(S, K, r, sigma, T, N, 'put')
    bs_c = bs_call(S, K, r, sigma, T)
    bs_p = bs_put(S, K, r, sigma, T)

    assert abs(bin_call - bs_c) < tol, f"Call mismatch: {bin_call} vs {bs_c}"
    assert abs(bin_put - bs_p) < tol, f"Put mismatch: {bin_put} vs {bs_p}"
    return bin_call, bs_c, bin_put, bs_p