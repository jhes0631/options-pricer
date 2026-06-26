import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

from black_scholes import bs_call
from binomial_tree import binomial_price
from monte_carlo import monte_carlo_price

INK    = "#1b2a4a"   # deep ink-blue  : primary method
AMBER  = "#c8841a"   # warm amber     : secondary method
BENCH  = "#b3242b"   # muted red      : BS benchmark (the reference, everywhere)
GREY   = "#8a8f99"   # neutral grey   : reference / annotation
FAINT  = "#dfe2e7"   # faint grid

plt.rcParams.update({
    "figure.figsize":   (9, 5.2),
    "figure.dpi":       130,
    "savefig.dpi":      130,
    "font.size":        12,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   15,
    "axes.titleweight": "semibold",
    "axes.titlepad":    14,
    "axes.labelsize":   12.5,
    "axes.labelcolor":  "#2b2f36",
    "axes.edgecolor":   "#cfd3da",
    "axes.linewidth":   1.0,
    "axes.spines.top":   False,   # open look: drop top/right spines
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.color":        FAINT,
    "grid.linewidth":    0.8,
    "xtick.color":       "#5a5f68",
    "ytick.color":       "#5a5f68",
    "xtick.labelsize":   11,
    "ytick.labelsize":   11,
    "legend.frameon":    False,
    "legend.fontsize":   11,
    "axes.titlelocation": "left",   # left-aligned titles read as report headings
})

S, K, r, sigma, T = 100, 100, 0.05, 0.2, 1.0
bs = bs_call(S, K, r, sigma, T)


# =================  Plot 1: Binomial convergence  =================
Ns = np.arange(1, 161)
bin_prices = [binomial_price(S, K, r, sigma, T, N, 'call') for N in Ns]

fig, ax = plt.subplots()
ax.axhline(bs, color=BENCH, ls=(0, (5, 3)), lw=1.6, zorder=2)
ax.plot(Ns, bin_prices, color=INK, lw=1.4, zorder=3)
# annotate benchmark on the line itself, right side
ax.text(Ns[-1], bs, f"  Black–Scholes = {bs:.3f}", color=BENCH,
        va="center", ha="left", fontsize=11, fontweight="medium")
ax.annotate("price oscillates around the\nbenchmark, damping as N grows",
            xy=(14, bin_prices[13]), xytext=(46, 11.4),
            color="#3a3f47", fontsize=10.5,
            arrowprops=dict(arrowstyle="-", color=GREY, lw=1))
ax.set_xlim(0, Ns[-1] + 14)
ax.set_xlabel("Steps in tree  (N)")
ax.set_ylabel("Call price")
ax.set_title("Binomial price converges to Black–Scholes")
fig.tight_layout()
fig.savefig("fig_binomial_convergence.png", bbox_inches="tight", facecolor="white")
plt.close(fig)


# =================  Plot 2: MC convergence + CI band  =================
Ms = np.array([1000, 2000, 5000, 10000, 20000, 50000,
               100000, 200000, 500000, 1000000])
np.random.seed(1)
mc_p, mc_lo, mc_hi = [], [], []
for M in Ms:
    price, se, lo, hi = monte_carlo_price(S, K, r, sigma, T, M, 'call')
    mc_p.append(price); mc_lo.append(lo); mc_hi.append(hi)

fig, ax = plt.subplots()
ax.fill_between(Ms, mc_lo, mc_hi, color=INK, alpha=0.13, lw=0, zorder=1,
                label="95% confidence interval")
ax.axhline(bs, color=BENCH, ls=(0, (5, 3)), lw=1.6, zorder=2,
           label=f"Black–Scholes = {bs:.3f}")
ax.plot(Ms, mc_p, color=INK, marker="o", ms=5, lw=1.4, zorder=3,
        markerfacecolor="white", markeredgewidth=1.4, label="Monte Carlo estimate")
ax.set_xscale("log")
ax.annotate("interval narrows ∝ 1/√M",
            xy=(Ms[2], mc_hi[2]), xytext=(2600, 11.15),
            color="#3a3f47", fontsize=10.5,
            arrowprops=dict(arrowstyle="-", color=GREY, lw=1))
ax.set_xlabel("Simulated paths  (M, log scale)")
ax.set_ylabel("Call price")
ax.set_title("Monte Carlo estimate converges as paths increase")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig("fig_mc_convergence.png", bbox_inches="tight", facecolor="white")
plt.close(fig)


# =================  Plot 3: convergence-rate comparison (log-log)  =================
bin_err = [abs(binomial_price(S, K, r, sigma, T, N, 'call') - bs) for N in Ns]
np.random.seed(2)
mc_err = []
for M in Ms:
    errs = [abs(monte_carlo_price(S, K, r, sigma, T, M, 'call')[0] - bs)
            for _ in range(30)]
    mc_err.append(np.mean(errs))

fig, ax = plt.subplots()
ax.loglog(Ns, bin_err, color=INK, lw=1.7, zorder=3)
ax.loglog(Ms, mc_err, color=AMBER, marker="o", ms=5, lw=1.7, zorder=3,
          markerfacecolor="white", markeredgewidth=1.5)
# slope labels placed directly on each line
ax.text(Ns[40], bin_err[40] * 1.9, "Binomial\nerror ∝ 1/N   (slope −1)",
        color=INK, fontsize=11, fontweight="medium", ha="left", va="bottom")
ax.text(Ms[5], mc_err[5] * 1.7, "Monte Carlo\nerror ∝ 1/√M   (slope −½)",
        color=AMBER, fontsize=11, fontweight="medium", ha="left", va="bottom")
ax.set_xlabel("Computational work   (tree steps N,  or paths M)   — log scale")
ax.set_ylabel("Absolute error vs Black–Scholes — log scale")
ax.set_title("Convergence rate: the steeper line converges faster")
ax.grid(True, which="both", color=FAINT, linewidth=0.7)
fig.tight_layout()
fig.savefig("fig_convergence_rates.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

print("Saved styled figures.")
