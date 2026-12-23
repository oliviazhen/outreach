"""Stage 7: which forecasts are best, and do they hold up under stress?

Usage
  python evaluate.py
      Reads data/clean/forecasts.csv and writes results/eval_overall.csv,
      results/eval_by_regime.csv and figures/fig3_qlike_by_regime.png.

Every model is scored on exactly the same days, so the comparison is fair. Each test is
run on the whole sample and then again for calm, normal and stressed periods, because a
model can look good overall just by doing well in calm times, which are most days.

Tests

How far off was each model on average? (QLIKE, MSE)
Is the best model really better, or just lucky? (Diebold–Mariano)
Is the model consistently too high or too low? (Mincer–Zarnowitz)
Does it get the important things right? (premium sign, under-prediction)


All t-stats use Newey-West with 21 lags, because each 21-day outcome overlaps the next
day's by 20 days, and ordinary t-stats would overstate confidence.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecast import MODELS
from vol_tools import COLOURS, GREY, diebold_mariano, mincer_zarnowitz, mse, qlike, style_axes

CLEAN_DIR = Path("data/clean")
RESULTS_DIR = Path("results")
FIG_DIR = Path("figures")
BASE = "har"
REGIMES = ["calm", "normal", "stressed"]


def evaluate(g: pd.DataFrame, label: dict) -> list[dict]:
    """Run every test above for each model on one set of days (a layer, or one regime
    within a layer). Returns one row per model."""
    rows = []
    base_q = qlike(g["y"], g[f"f_{BASE}"])
    actual_vrp = g["iv2"] - g["y"]
    for m in MODELS:
        f = g[f"f_{m}"]
        q = qlike(g["y"], f)
        dm_mean, dm_t, dm_p = (np.nan, np.nan, np.nan) if m == BASE else diebold_mariano(q, base_q)
        mz = mincer_zarnowitz(g["y"], f)
        sign_ok = np.sign(g[f"vrp_hat_{m}"]) == np.sign(actual_vrp)
        rows.append({**label, "model": m, "days": len(g),
                     "qlike": q.mean(), "mse_x1e4": mse(g["y"], f).mean() * 1e4,
                     "dm_vs_har_t": dm_t, "dm_vs_har_p": dm_p,
                     "mz_alpha": mz["alpha"], "mz_beta": mz["beta"], "mz_r2": mz["r2"],
                     "mz_p_unbiased": mz["p_unbiased"],
                     "under_predict_share": (g["y"] > f).mean(),
                     "premium_sign_right": sign_ok.mean() if m != "implied" else np.nan})
    return rows


# note - in this model the msw is a cross check on qlike since the latter is very sensitive to huge crashes

# takes the model's QLIKE minus HAR's QLIKE



def plot(by_reg: pd.DataFrame, path: Path) -> None:
    """Figure 3. Average QLIKE by regime for each model, one panel per layer.
    Shorter bars are better. The stressed group shows which model holds up when it counts."""
    layers = list(by_reg["layer"].unique())
    fig, axes = plt.subplots(1, len(layers), figsize=(6 * len(layers), 4), squeeze=False)
    models = list(MODELS)
    width = 0.8 / len(models)
    for ax, layer in zip(axes[0], layers):
        r = by_reg[by_reg["layer"] == layer]
        xs = np.arange(len(REGIMES))
        for i, m in enumerate(models):
            v = r[r["model"] == m].set_index("regime").reindex(REGIMES)["qlike"]
            ax.bar(xs + i * width - 0.4 + width / 2, v, width * 0.9,
                   color=COLOURS[i % len(COLOURS)], label=m)
        ax.set_xticks(xs, [x.capitalize() for x in REGIMES])
        ax.set_title(f"{layer.capitalize()} layer", fontsize=11, loc="left")
        ax.set_ylabel("Average QLIKE loss (lower is better)", fontsize=9)
        style_axes(ax)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Forecast errors by market regime", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    """Score every model overall and by regime, save the tables and Figure 3,
    and name the best model for each layer."""
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    fc = pd.read_csv(CLEAN_DIR / "forecasts.csv", parse_dates=["date"])
    fcols = [f"f_{m}" for m in MODELS]

    overall, regimes = [], []
    for layer, g in fc.groupby("layer"):
        g = g.dropna(subset=fcols + ["y"])
        if len(g) < 60:
            print(f"{layer}: only {len(g)} usable days, skipped")
            continue
        overall += evaluate(g, {"layer": layer})
        for regime, r in g.groupby("regime"):
            if len(r) >= 30:
                regimes += evaluate(r, {"layer": layer, "regime": regime})

    overall = pd.DataFrame(overall)
    by_reg = pd.DataFrame(regimes)
    overall.to_csv(RESULTS_DIR / "eval_overall.csv", index=False, float_format="%.4f")
    by_reg.to_csv(RESULTS_DIR / "eval_by_regime.csv", index=False, float_format="%.4f")
    if not by_reg.empty:
        plot(by_reg, FIG_DIR / "fig3_qlike_by_regime.png")

    pd.set_option("display.width", 160)
    cols = ["layer", "model", "days", "qlike", "mse_x1e4", "dm_vs_har_t", "mz_alpha", "mz_beta",
            "mz_r2", "mz_p_unbiased", "under_predict_share", "premium_sign_right"]
    print("Out-of-sample results (DM t below -2 means significantly better than HAR)")
    print(overall[cols].round(3).to_string(index=False))
    if not by_reg.empty:
        print("\nQLIKE by regime")
        print(by_reg.pivot_table(index=["layer", "regime"], columns="model", values="qlike")
              [list(MODELS)].round(3).to_string())
        print("\nDiebold-Mariano t vs HAR by regime")
        print(by_reg.pivot_table(index=["layer", "regime"], columns="model", values="dm_vs_har_t")
              .reindex(columns=[m for m in MODELS if m != BASE]).round(2).to_string())
    for layer, r in overall.groupby("layer"):
        best = r.loc[r["qlike"].idxmin()]
        print(f"\nBest model on QLIKE, {layer} layer: {best['model']} ({best['qlike']:.3f})")
    print(f"Saved tables in {RESULTS_DIR}/ and figure in {FIG_DIR}/")


if __name__ == "__main__":
    main()
