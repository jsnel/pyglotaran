"""Recreate the comparison of fits at 630 nm with matplotlib and pyglotaran 0.8.0."""

from __future__ import annotations

import runpy
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).parent
example = runpy.run_path(str(here.parent / "examples" / "fit_outcome.py"))
data = example["dataset"]["data"].sel(spectral=630)
ink = "#172e44"
plt.rcParams.update(
    {
        "font.size": 12,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#93a5b6",
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, (signal, residual) = plt.subplots(2, 1, figsize=(8, 5.3), sharex=True, layout="constrained")
for ax in (signal, residual):
    ax.grid(axis="y", color="#dce4ec")
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
signal.set(ylabel="Signal at 630 nm", yticks=[0, 0.25, 0.5, 0.75, 1])
signal.scatter(data.time, data, s=12, color=ink, alpha=0.6, edgecolors="none", label="Data")
residual.set(xlabel="Time after pulse (ps)", ylabel="Data − fit", yticks=[-0.2, 0, 0.2, 0.4, 0.6])
residual.axhline(0, color=ink, linewidth=1)

for key, label, colour, style in (
    ("one", "One decay", "#ab4106", "--"),
    ("two", "Two decays", "#006582", "-"),
):
    fit = example[key].optimization_results["my_data"]
    trace = fit.fitted_data.sel(spectral=630)
    difference = fit.residuals.sel(spectral=630)
    signal.plot(trace.time, trace, style, color=colour, linewidth=2.2, label=label)
    residual.plot(difference.time, difference, style, color=colour, linewidth=1.6)
signal.legend(loc="upper right", frameon=False, ncol=3, handlelength=2.2, columnspacing=1.5)
fig.savefig(here / "png" / "fit_one_or_two.png", dpi=180)
plt.close(fig)
