# /// script
# requires-python = ">=3.13,<3.15"
# dependencies = ["pyglotaran==0.8.0"]
# ///
"""Constrain the spectra of a fit: a zero constraint, a relation and an equal area penalty."""

from __future__ import annotations

import numpy as np
import xarray as xr

from glotaran.io import load_parameters
from glotaran.io import load_scheme

# Two species with the rates 0.6 and 0.1. The spectrum of s1 is zero above 660,
# and up to 612 the spectrum of s2 is half the spectrum of s1.
time = np.linspace(0, 20, 201)
spectral = np.linspace(600, 700, 51)
spectrum_s1 = np.exp(-(((spectral - 630) / 12) ** 2)) * (spectral <= 660)
spectrum_s2 = np.exp(-(((spectral - 670) / 12) ** 2)) + 0.5 * spectrum_s1 * (spectral <= 612)
signal = np.outer(np.exp(-0.6 * time), spectrum_s1) + np.outer(np.exp(-0.1 * time), spectrum_s2)
noise = np.random.default_rng(seed=0).normal(scale=0.01, size=signal.shape)
dataset = xr.Dataset(
    {"data": (("time", "spectral"), signal + noise)},
    coords={"time": time, "spectral": spectral},
)
area_ratio = spectrum_s1.sum() / spectrum_s2.sum()

SCHEME = """
library:
  decay:
    type: kinetic
    rates:
      (s1, s1): rates.1
      (s2, s2): rates.2
{clp_constraints}
experiments:
  my_experiment:
    datasets:
      my_data:
        elements: [decay]
        activations:
          excitation:
            type: instant
            compartments: {{s1: 1, s2: 1}}
{experiment_fields}
"""
parameters = load_parameters("rates: [1.0, 0.05]", format_name="yml_str")


def fit(clp_constraints: str = "", experiment_fields: str = "") -> xr.DataArray:
    """Fit the dataset and return the spectra of the two species."""
    scheme = load_scheme(
        SCHEME.format(clp_constraints=clp_constraints, experiment_fields=experiment_fields),
        format_name="yml_str",
    )
    result = scheme.optimize(parameters, {"my_data": dataset}, verbose=False)
    return result.optimization_results["my_data"].elements["decay"].amplitudes


# Fit the same noisy data four times. Change just one assumption at a time.
free = fit()
zero = fit(
    clp_constraints="""
    clp_constraints:
      - type: zero
        target: s1
        interval: [661, 700]
"""
)
related = fit(
    experiment_fields="""
    clp_relations:
      - source: s1
        target: s2
        parameter: 0.5
        interval: [600, 612]
"""
)
penalized = fit(
    experiment_fields=f"""
    clp_penalties:
      - type: equal_area
        source: s1
        target: s2
        parameter: {area_ratio:.4f}
        weight: 0.1
"""
)

print("Largest absolute s1 amplitude above 660 nm")
for label, spectra in [("free", free), ("zero", zero)]:
    tail = spectra.sel(compartment="s1", spectral=slice(661, 700))
    print(f"  {label}: {float(abs(tail).max()):.4f}")

print("Range of s2 / s1 from 600 to 612 nm")
for label, spectra in [("free", free), ("relation", related)]:
    band = spectra.sel(spectral=slice(600, 612))
    ratio = band.sel(compartment="s2") / band.sel(compartment="s1")
    print(f"  {label}: {float(ratio.min()):.3f} to {float(ratio.max()):.3f}")

print(f"Area of s1 / area of s2 (target {area_ratio:.4f})")
for label, spectra in [("free", free), ("penalty", penalized)]:
    areas = spectra.sum("spectral")
    ratio = areas.sel(compartment="s1") / areas.sel(compartment="s2")
    print(f"  {label}: {float(ratio):.5f}")
