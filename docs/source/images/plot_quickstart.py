"""Recreate the Quickstart figures from the saved 0.8.0 example.

With matplotlib installed, run this script in the folder containing
``quickstart_result``. The figures go next to the documentation images.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from glotaran.io import load_result

output = Path(__file__).parent / "png"
fit = load_result("quickstart_result").optimization_results["my_data"]
data = fit.input_data["data"]
residual = fit.residuals["residual"]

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

# Two columns from the same measurement. Label each curve directly.
fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
ax.set(xlabel="Time after pulse (ps)", ylabel="Signal (arbitrary units)", xlim=(0, 20))
ax.set_xticks([0, 5, 10, 15, 20])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.grid(axis="y", color="#dce4ec")
ax.axvline(5, color="#93a5b6", linestyle="--", linewidth=1)
for wavelength, color, offset in [(630, "#9d3e09", 0.13), (670, "#006582", 0.08)]:
    trace = data.sel(spectral=wavelength)
    ax.scatter(trace.time, trace, s=8, color=color, alpha=0.56, edgecolors="none")
    ax.plot(trace.time, fit.fitted_data.sel(spectral=wavelength), color=color, linewidth=2)
    point = float(trace.sel(time=5))
    ax.scatter(5, point, s=54, color=color, edgecolors="white", zorder=3)
    ax.text(5.35, point + offset, f"{wavelength} nm", color=color, weight="bold")
fig.savefig(output / "quickstart_traces.png", dpi=180)
plt.close(fig)

# Use the same colour scale for data and fit, then magnify the residuals.
fig, axes = plt.subplots(1, 3, figsize=(9, 4.7), sharey=True)
fig.subplots_adjust(left=0.085, right=0.98, bottom=0.32, top=0.89, wspace=0.12)
for ax, title, array in zip(
    axes, ["Simulated data", "Fit", "Residuals"], [data, fit.fitted_data, residual], strict=True
):
    options = (
        {"cmap": "BrBG", "vmin": -0.04, "vmax": 0.04}
        if array is residual
        else {"cmap": "viridis", "vmin": -0.04, "vmax": 1.04}
    )
    mesh = ax.pcolormesh(data.spectral, data.time, array, **options)
    ax.set_title(title, weight="bold", pad=10)
    ax.set_xticks([630, 670])
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Wavelength (nm)")
    if array is data:
        bar = fig.colorbar(
            mesh, cax=fig.add_axes((0.1, 0.145, 0.54, 0.03)), orientation="horizontal"
        )
        bar.set_label("Signal (arbitrary units)")
    elif array is residual:
        bar = fig.colorbar(
            mesh,
            cax=fig.add_axes((0.72, 0.145, 0.23, 0.03)),
            orientation="horizontal",
            ticks=[-0.04, 0, 0.04],
        )
        bar.set_label("Data − fit")
axes[0].set_ylabel("Time after pulse (ps)")
fig.savefig(output / "quickstart_maps.png", dpi=180)
plt.close(fig)
