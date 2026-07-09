import numpy as np


def asian_monte_carlo_price(S, K, r, sigma, T, M, n, option='call'):
    """
    Price an arithmetic-average Asian option by Monte Carlo path simulation.

    Unlike the European MC (which jumps straight to the endpoint S_T), an Asian
    payoff depends on the AVERAGE price along the path, so we must simulate the
    full path: M independent paths, each stepped through n time points.

    S, K, r, sigma, T : as elsewhere.
    M : number of simulated paths.
    n : number of time steps per path (the average is taken over these n prices).
    option : 'call' or 'put'.

    Returns (price, standard_error, ci_low, ci_high) -- like the European MC,
    because this is still a random estimate and needs quantified uncertainty.

    No closed-form benchmark exists: the payoff depends on an average of
    lognormals, which is not lognormal, so E[max(A - K, 0)] has no analytic
    form. MC sidesteps this by sampling.
    """
    dt = T / n

    # --- Step 1: all randomness at once, as an M x n grid ---
    Z = np.random.standard_normal((M, n))

    # --- Step 2: per-step log-increments ---
    increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

    # --- Step 3: build the paths (multiplicative -> additive via cumsum) ---
    log_paths = np.cumsum(increments, axis=1)      # running total of exponents
    paths = S * np.exp(log_paths)                  # M x n array of prices along each path

    # --- Step 4: average along each path, then payoff ---
    A = np.mean(paths, axis=1)                      # length-M array: one average per path
    if option == 'call':
        payoffs = np.maximum(A - K, 0.0)
    else:
        payoffs = np.maximum(K - A, 0.0)

    # --- Step 5: discount, average over paths, quantify uncertainty ---
    disc = np.exp(-r * T)
    disc_payoffs = disc * payoffs
    price = np.mean(disc_payoffs)
    se = np.std(disc_payoffs, ddof=1) / np.sqrt(M)
    return price, se, price - 1.96 * se, price + 1.96 * se