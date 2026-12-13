# /// script
# requires-python = ">=3.13,<3.15"
# dependencies = ["pyglotaran==0.8.0"]
# ///
"""Fit the same measurement with two models and check why each fit stopped."""

from __future__ import annotations

import warnings

import numpy as np
import xarray as xr

from glotaran.io import load_parameters
from glotaran.io import load_scheme
from glotaran.project import Result

# Simulate two decays, just as in fit_and_reload.py.
time = np.linspace(0, 20, 201)
spectral = np.linspace(600, 700, 31)
decays = [np.exp(-rate * time) for rate in (0.6, 0.1)]
spectra = [np.exp(-(((spectral - center) / 15) ** 2)) for center in (630, 670)]
signal = sum(np.outer(decay, spectrum) for decay, spectrum in zip(decays, spectra, strict=True))
noise = np.random.default_rng(seed=0).normal(scale=0.01, size=signal.shape)
dataset = xr.Dataset(
    {"data": (("time", "spectral"), signal + noise)},
    coords={"time": time, "spectral": spectral},
)

# Two independent decays. Both are present at time zero.
scheme = load_scheme(
    """
library:
  decay:
    type: kinetic
    rates:
      (s1, s1): rates.1
      (s2, s2): rates.2

experiments:
  my_experiment:
    datasets:
      my_data:
        elements: [decay]
        activations:
          excitation:
            type: instant
            compartments: {s1: 1, s2: 1}
""",
    format_name="yml_str",
)
parameters = load_parameters("rates: [1.0, 0.05]", format_name="yml_str")

# A simpler model. Can one decay explain both bands?
one_decay = load_scheme(
    """
library:
  decay:
    type: kinetic
    rates:
      (s1, s1): rates.1
experiments:
  my_experiment:
    datasets:
      my_data:
        elements: [decay]
        activations:
          excitation:
            type: instant
            compartments: {s1: 1}
""",
    format_name="yml_str",
)
one_rate = load_parameters("rates: [1.0]", format_name="yml_str")


def outcome(result: Result) -> str:
    """Classify the outcome of a fit from its optimization info."""
    info = result.optimization_info
    if not info.success:
        return "evaluated only" if info.termination_reason == "Dry run." else "failed"
    if "maximum number of function evaluations" in info.termination_reason:
        return "stopped at the evaluation limit"
    if info.termination_reason == "No free parameters to optimize.":
        return "evaluated only, all rates fixed"
    return "converged"


def report(label: str, result: Result) -> None:
    info = result.optimization_info
    rmse = "none" if info.root_mean_square_error is None else f"{info.root_mean_square_error:.4f}"
    print(f"{label}: {outcome(result)}")
    count = info.number_of_function_evaluations
    print(f"  success={info.success}, evaluations={count}, RMSE={rmse}")
    print(f"  {info.termination_reason}")


# Fit the same dataset twice. Compare the residuals as well as the numbers.
datasets = {"my_data": dataset}
two = scheme.optimize(parameters, datasets, verbose=False)
one = one_decay.optimize(one_rate, datasets, verbose=False)
report("Two decays", two)
report("One decay", one)

# A fit can return a result before it has converged.
limited = scheme.optimize(
    parameters, datasets, verbose=False, maximum_number_function_evaluations=2
)
report("Two evaluations", limited)

# Evaluate the starting model without adjusting the rates.
trial = scheme.optimize(parameters, datasets, verbose=False, dry_run=True)
report("Dry run", trial)

fixed = load_parameters("rates: [1.0, 0.05, {vary: false}]", format_name="yml_str")
report("Fixed rates", scheme.optimize(fixed, datasets, verbose=False))

# A starting value outside its bounds is an error of the optimizer.
outside = load_parameters("rates: [[1.0, {max: 0.5}], 0.05]", format_name="yml_str")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result = scheme.optimize(outside, datasets, verbose=False)
report("Start outside the bounds", result)
print("  warnings:", [str(warning.message).splitlines()[0] for warning in caught])

try:
    scheme.optimize(outside, datasets, verbose=False, raise_exception=True)
except ValueError as error:
    print("  with raise_exception=True:", type(error).__name__)
