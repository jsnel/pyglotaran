# /// script
# requires-python = ">=3.13,<3.15"
# dependencies = ["pyglotaran==0.8.0"]
# ///
"""Read the result of a fit, save it, and read the saved files with and without pyglotaran."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from glotaran.io import SAVING_OPTIONS_MINIMAL
from glotaran.io import load_parameters
from glotaran.io import load_result
from glotaran.io import load_scheme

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
result = scheme.optimize(parameters, {"my_data": dataset}, verbose=False)

# Parameters: a table with values and standard errors.
table = result.optimized_parameters.to_dataframe()
print(table[["label", "value", "standard_error"]].round(4).to_string(index=False))

# Follow one population and find the peak of its spectrum.
fit = result.optimization_results["my_data"]
decay = fit.elements["decay"]
fast = decay.concentrations.sel(compartment="s1")
spectrum = decay.amplitudes.sel(compartment="s1")
print("s1 at 0 and 5 ps:", fast.sel(time=[0, 5]).to_numpy().round(4))
print("s1 spectrum peaks at", float(spectrum.idxmax("spectral")), "nm")

# Add the contributions of the two states to reconstruct the signal.
signal_from_states = (decay.concentrations * decay.amplitudes).sum("compartment")
print("matches the fit:", np.allclose(signal_from_states, fit.fitted_data))

# Use the covariance matrix while the fit is still in memory.
info = result.optimization_info
scale = np.sqrt(np.diag(info.covariance_matrix))
correlation = info.covariance_matrix / np.outer(scale, scale)
print("free parameters:", info.free_parameter_labels)
print("correlation of the two rates:", round(float(correlation[0, 1]), 3))

# Keep the full result and a smaller copy without the fitted arrays.
result.save("results_example", allow_overwrite=True)
result.save("results_example_minimal", saving_options=SAVING_OPTIONS_MINIMAL, allow_overwrite=True)

# Reload the full result and check that the fitted signal survived.
loaded = load_result("results_example")
saved_fit = loaded.optimization_results["my_data"]
residual = saved_fit.residuals["residual"]
print("largest absolute residual:", round(float(abs(residual).max()), 4))
print("same fit after loading:", np.allclose(saved_fit.fitted_data, fit.fitted_data))

# Read individual files with xarray and pandas.
saved = xr.load_dataset("results_example/optimization_results/my_data/elements/decay.nc")
parameters_table = pd.read_csv("results_example/optimized_parameters.csv")
print("spectra on disk:", dict(saved.amplitudes.sizes))
print("rates on disk:", parameters_table["value"].round(4).tolist())
