import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .dupire import local_vol_grid
from .features import X_GRID


def smile_fit(quotes_day, surface, path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for s in surface.slices[:5]:
        q = quotes_day[np.isclose(quotes_day["T"], s.T)]
        k = np.log(q["K"] / s.F)
        ax.scatter(k, q["iv"] * 100, s=12)
        kk = np.linspace(k.min(), k.max(), 200)
        ax.plot(kk, s.vol(kk) * 100, label=f"{s.T * 365:.0f}d  rmse {s.rmse * 100:.2f}")
    ax.set_xlabel("log-moneyness ln(K/F)")
    ax.set_ylabel("implied vol (%)")
    ax.set_title("SABR fit per expiry (dots = market, lines = model)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def density_shift(dens, d0, d1, path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    m = (X_GRID > -0.8) & (X_GRID < 0.8)
    ax.plot(X_GRID[m], dens[d0][m], label=f"{d0:%Y-%m-%d}")
    ax.plot(X_GRID[m], dens[d1][m], label=f"{d1:%Y-%m-%d}")
    ax.set_xlabel("30-day log return")
    ax.set_ylabel("risk-neutral density")
    ax.set_title("Largest one-day shift in the implied distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def signal_vs_rv(panel, path):
    fig, ax1 = plt.subplots(figsize=(9, 4.2))
    ax1.plot(panel.index, panel["rv_fwd"] * 100, color="tab:gray", lw=1, label="next-7d realised vol")
    ax1.plot(panel.index, panel["atm_iv"] * 100, color="tab:blue", lw=1, label="30d ATM implied vol")
    ax1.set_ylabel("vol (%)")
    ax2 = ax1.twinx()
    ax2.plot(panel.index, panel["w2_1d"], color="tab:red", lw=0.8, alpha=0.7, label="W2 (1-day)")
    ax2.set_ylabel("W2 distance")
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(lines, labels, fontsize=8, loc="upper left")
    ax1.set_title("W2 signal vs implied and realised volatility")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def equity_curves(strat, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in ("always_short", "w2_filtered"):
        ax.plot(strat.index, strat[c].cumsum(), label=c)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("cumulative P&L (variance points)")
    ax.set_title("Short-variance proxy, with and without the W2 filter (after costs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def local_vol_heatmap(surface, path):
    k = np.linspace(-0.5, 0.5, 81)
    T = np.linspace(max(surface.slices[0].T, 7 / 365), surface.slices[-1].T, 60)
    lv = local_vol_grid(surface, k, T)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    im = ax.pcolormesh(k, T * 365, lv * 100, shading="auto")
    fig.colorbar(im, ax=ax, label="local vol (%)")
    ax.set_xlabel("log-moneyness")
    ax.set_ylabel("maturity (days)")
    ax.set_title("Dupire local volatility (blank = arbitrage in the surface)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
