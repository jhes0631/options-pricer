import numpy as np


def binomial_price(S, K, r, sigma, T, N, option='call', american=False):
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
    for i in range(N - 1, -1, -1):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])
        if american:
            j = np.arange(i + 1)
            S_layer = S * u**j * d**(i - j)
            if option == 'call':
                exercise = np.maximum(S_layer - K, 0.0)
            else:
                exercise = np.maximum(K - S_layer, 0.0)
            values = np.maximum(values, exercise)
    return values[0]
