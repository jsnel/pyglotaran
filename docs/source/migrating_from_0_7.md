# Migrating from 0.7

Start with **one fit you already understand**. Keep the 0.7 environment
and its results. Make a separate [0.8.0 environment](installation.md)
so that you can check the two versions side by side.

The main changes are how you describe the model and where you find the
results. You can reuse the data and parameter files in this example.
You will need to translate the model into a **scheme** and run the fit
again to get a 0.8 result.

## Overview

| In 0.7 | In 0.8.0 |
| --- | --- |
| `load_model("model.yml")` | `load_scheme("scheme.yml")` |
| A decay megacomplex and its `k_matrix` | A `kinetic` element in `library` with `rates` |
| `irf` and `initial_concentration` | An entry in the dataset's `activations` |
| `dataset` | `datasets` inside an experiment |
| `clp_link_tolerance` and `clp_link_method` on `Scheme` | Fields of the experiment |
| `clp_area_penalties` | `clp_penalties` on the experiment |
| `optimize(Scheme(model, parameters, data))` | `scheme.optimize(parameters, datasets)` |
| `result.data["my_data"]` | `result.optimization_results["my_data"]` |
| `result.root_mean_square_error` | `result.optimization_info.root_mean_square_error` |
| `save_result(result, "folder/result.yml")` | `result.save("folder")` |

### Check which datasets shared spectra

For a single dataset, move it into a single experiment. For several
datasets, check the old group's `link_clp` setting **before** moving them.
This choice can change the rates you recover.

| In your 0.7 group | In the new scheme |
| --- | --- |
| `link_clp: true` | Put linked datasets in one experiment. |
| `link_clp: false` | Put each dataset in its own experiment. Reuse the same parameter labels to keep shared rates. |
| `link_clp` omitted | Check the conditions below to see which case applied. |

With no explicit setting, 0.7.5 linked amplitudes only if the group had
no global model, all datasets used the same model dimension and the
check found one common name for the global coordinate. The check looks
at coordinate names across the data supplied to the fit. Extra coordinates
can affect the decision.

In 0.8.0 one experiment links matching amplitude labels at matching
global coordinates. If your old group fitted independent spectra, keep
them independent with separate experiments. A dataset with `global_elements`
also needs its own experiment. See [Fit several datasets together](user_documentation/multiple_datasets.md)
for a numerical example, including a change in signal strength.

## Model file to scheme file

Here is the three-state model from the 0.7.5 tutorial. A pulse populates
`s1`. Population passes to `s2`, then to `s3` and finally leaves the model.

**0.7.5** · {download}`model_07.yml <examples/migration/model_07.yml>`

```{literalinclude} examples/migration/model_07.yml
:language: yaml
```

**0.8.0** · {download}`my_scheme.yaml <notebooks/getting_started/my_project/models/my_scheme.yaml>`

```{literalinclude} notebooks/getting_started/my_project/models/my_scheme.yaml
:language: yaml
```

1. **Keep the direction of each transition.** The decay megacomplex
   and its `k_matrix` become one `kinetic` element. Copy the entries of
   `matrix` to `rates`, still in `(to, from)` order. For a sequential
   or parallel decay, write out the [paths between states](user_documentation/scheme.md#kinetic-element).
2. **Follow the pulse.** Move the Gaussian centre, width and initial
   populations to one activation. A state omitted from `compartments` gets
   no direct input. Here `input.0` was fixed at zero, so we can omit `s2`
   and `s3`. For an instantaneous excitation without an IRF, use `type: instant`.
3. **Connect the data.** Move `my_data` into the experiment and replace
   `megacomplex: [m1]` with `elements: [sequential]`. Keep the dataset
   label so your script can pass the same data.

The types `spectral`, `baseline`, `coherent-artifact`, `damped-oscillation`,
`clp-guide` and `pfid` keep their names as element types. Check the
[scheme schema](reference/public_api.md#json-schema-of-the-scheme) for
their fields.

## Script

To reproduce the comparison, put the two model files above and
{download}`parameters_07.yml <examples/migration/parameters_07.yml>` in a
new folder. Both versions use this parameter file. The 0.8 fit ignores
the unused `input.0`.

Use the same `data.nc` for both runs. To get the measurement used here,
run the [notebook tutorial](get_started.md#work-through-a-notebook).
In the folder it exports, copy
`optimization_results/my_data/input_data.nc` into your comparison folder
and name the copy `data.nc`.

Run each block in its own environment, from the comparison folder.
Use fresh output folders so you keep the original results.

### Fit with 0.7.5

```python
from glotaran.io import load_dataset, load_model, load_parameters, save_result
from glotaran.optimization.optimize import optimize
from glotaran.project.scheme import Scheme

model = load_model("model_07.yml")
parameters = load_parameters("parameters_07.yml")
dataset = load_dataset("data.nc")

result = optimize(Scheme(model, parameters, {"my_data": dataset}), verbose=False)
save_result(result, "fit_07/result.yml")
print(result.root_mean_square_error)
```

### Fit with 0.8.0

```python
from glotaran.io import load_dataset, load_parameters, load_scheme

scheme = load_scheme("my_scheme.yaml")
parameters = load_parameters("parameters_07.yml")
dataset = load_dataset("data.nc")

result = scheme.optimize(parameters, {"my_data": dataset}, verbose=False)
result.save("fit_08")
print(result.optimization_info.root_mean_square_error)
```

The scheme describes the model. Pass the parameters, data and optimizer
settings such as `maximum_number_function_evaluations` to `scheme.optimize`.
Keep the same time range, preprocessing, weights, starting values and
stopping criteria when comparing versions.

### Compare the answers

For this measurement both fits give an RMSE of about **0.01004** and
rates of **0.49935, 0.30019 and 0.09996** per picosecond. Compare the
`value` columns of the two `optimized_parameters.csv` files by **label**.
The row order can change.

Continue in the 0.8.0 session. You can read the original NetCDF arrays
with xarray even though the 0.7 result folder uses a different format.

```python
import numpy as np
import xarray as xr

old = xr.load_dataset("fit_07/my_data.nc")
fit = result.optimization_results["my_data"]
element = fit.elements["sequential"]

print("Signal:", np.allclose(old.fitted_data, fit.fitted_data))
print("Residuals:", np.allclose(old.residual, fit.residuals))
print("Spectra:", np.allclose(old.species_associated_spectra, element.amplitudes))
print("Populations:", np.allclose(old.species_concentration, element.concentrations))
```

All four checks should print `True` for this example. `np.allclose` allows
small numerical differences. For another model, check the axis order and
state labels before comparing the numbers. If they differ, start by checking
the [grouping of datasets](#check-which-datasets-shared-spectra) and the
initial populations.

## Results

In 0.7 a single dataset held all the arrays. In 0.8 each element and
activation has its own dataset. Using `fit` and `element` from the
comparison above, here is where to look.

| 0.7 on `old` | 0.8.0 |
| --- | --- |
| `species_associated_spectra` | `element.amplitudes` |
| `decay_associated_spectra_m1` | `element.kinetic_amplitudes` |
| `species_concentration` | `element.concentrations` |
| `a_matrix_m1`, `k_matrix_m1`, `k_matrix_reduced_m1` | `element.a_matrix`, `element.k_matrix`, `element.reduced_k_matrix` |
| `irf`, `irf_center` | `fit.activations["irf"]` contains `trace`, `center` and `shift` |
| `fitted_data` | `fit.fitted_data` |
| `residual` | `fit.residuals` |
| `data` | `fit.input_data` |
| `clp`, `matrix` | `fit.fit_decomposition.clp`, `fit.fit_decomposition.matrix` |

The old suffix `_m1` identified a megacomplex. Now you choose the element
by its label. The dimension `species` becomes `compartment`. Decay-associated
spectra have dimensions `activation`, `spectral` and `kinetic`. For this
model select `element.kinetic_amplitudes.sel(activation="irf")` to get
one set of spectra.

After [loading a saved result](user_documentation/results.md#save-and-load),
select `fit.residuals["residual"]` and `fit.input_data["data"]` to get
the arrays. For fit statistics, use [`result.optimization_info`](reference/public_api.md#results).
If you need the singular value decomposition in your dataset, use
`add_svd_to_dataset` from `glotaran.io.prepare_dataset`. It adds the
variables in place.

## Errors you see with 0.7 files and code

| Symptom in 0.8.0 | What to check |
| --- | --- |
| `KeyError: 'library'` loading a scheme | Translate the old model file as shown above. |
| `KeyError: 'library'` loading an old result | Open the result with 0.7, or refit the data with 0.8.0. |
| `load_model` is missing from `glotaran.io` | Import `load_scheme`. |
| `glotaran.optimization.optimize` cannot be imported | Call `scheme.optimize`. |
| `Result` has no attribute `data` | Check the new [result layout](#results) and the [plotting package](#plotting). |

## Removed in 0.8

- The `glotaran` command line interface and `Result.markdown()`.
  Saving a result no longer writes `result.md`.
- The 0.7 project registries, `generate_model` and `generate_parameters`.
  The new [Project](user_documentation/project.md) records and exports fits.
- The old `ParameterGroup` import. Use `Parameters` from `glotaran.parameter`.
- The `glotaran.examples` alias. For a self-contained analysis use the
  [downloadable examples](user_documentation/index.md). Importing some
  `glotaran.testing.simulated_data` modules runs a fit as a side effect.

## Plotting

The 0.7 plotting package expects the older result layout. For 0.8.0,
[install the compatible revision](installation.md#add-plotting-and-jupyterlab)
and use the result of the 0.8.0 fit.

```python
import matplotlib.pyplot as plt

from pyglotaran_extras import plot_overview
from pyglotaran_extras.compat import convert

plot_overview(convert(result))
plt.show()
```

## Plugins

A megacomplex plugin becomes an element plugin. Subclass `Element` from
`glotaran.model.element` and use the entry point group
`glotaran.plugins.elements`. See [Check your installation](user_documentation/using_plugins.md#check-your-installation).

If an analysis still gives a different answer, [open an issue](https://github.com/glotaran/pyglotaran/issues)
with the versions, the smallest model that reproduces the difference and
the quantities you compared.
