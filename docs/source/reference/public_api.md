# Public API and file formats

This reference describes **pyglotaran 0.8.0**. Install `pyglotaran` and
import it as `glotaran`. If this is your first analysis, the
[Quickstart](../quickstart.md) walks through a complete fit.

- [Load inputs](#reading-and-writing) and [run a fit](#scheme-and-fit).
- [Read a result](#results) and [check errors and warnings](#errors-and-warnings).
- Look up [dataset dimensions](#data) or [file layouts](#files).

## Workflow

Use these calls in a Python environment with pyglotaran 0.8.0. The paths
refer to the files written by the [Quickstart](../quickstart.md).

```python
from pathlib import Path

from glotaran.io import load_dataset, load_parameters, load_scheme

folder = Path("quickstart_result")
scheme = load_scheme(folder / "scheme.yml")
parameters = load_parameters(folder / "initial_parameters.csv")
data = load_dataset(folder / "optimization_results" / "my_data" / "input_data.nc")

result = scheme.optimize(parameters, {"my_data": data}, verbose=False)
info = result.optimization_info
fit = result.optimization_results["my_data"]
print(info.termination_reason)
print(result.optimized_parameters.to_dataframe()[["label", "value"]])
print(fit.fitted_data.shape)
```

You should see a termination message, rates near 0.6 and 0.1 and a shape
of `(201, 31)`. In the sections below, `result` refers to the whole fit,
`info` to its statistics and `fit` to the result for one dataset.

## Python API

### Reading and writing

Import these functions from `glotaran.io`. A loading function takes a path.
A saving function takes the object followed by the destination.

| Object | Read | Write |
| --- | --- | --- |
| [Scheme](#scheme-file) | `load_scheme` | `save_scheme` |
| [Parameters](#parameter-files) | `load_parameters` | `save_parameters` |
| [Measurement](#data-files) | `load_dataset` | `save_dataset` |
| [Result](#result-folder) | `load_result` | `save_result` or `result.save` |

Pass `format_name` to choose a plugin explicitly. Otherwise the file
extension usually selects the format. For a result you can pass the folder
or the path to `result.yml`.

**Save each fit in a new folder.** The default `allow_overwrite=False`
protects the path you supply. `result.save("trial")` refuses a non-empty
folder. If you pass `"trial/result.yml"` instead, the check covers only
that file. If it is absent, saving can replace other files already in
`trial`, including the scheme and parameter tables.

### Scheme and fit

`Scheme` from `glotaran.project` holds the library and experiments.
`scheme.optimize(parameters, datasets, **options)` returns a `Result`.
The fit works on copies of the inputs.

- `parameters` is a [Parameters](#parameters) collection.
- `datasets` maps each label in the scheme to an xarray dataset, an
  xarray data array or a file path. Supply every dataset, even if the
  scheme mentions a file. Extra dataset labels do not contribute to
  the fit.

Pass options by keyword, for example `scheme.optimize(parameters, datasets, dry_run=True)`.

**Method and stopping conditions**

- `optimization_method` defaults to `"TrustRegionReflection"`. Other choices
  are `"Dogbox"` and `"Levenberg-Marquardt"`.
- `maximum_number_function_evaluations` defaults to `None`, which uses
  SciPy's limit. Pass a positive integer to set your own limit.
- `ftol`, `xtol` and `gtol` default to `1e-8` each. They test for a small
  change in cost, a small step and a small gradient, respectively.

For the trust-region methods, `None` disables an individual tolerance.
Leave at least one usable tolerance. Levenberg–Marquardt requires all
three tolerances and does not support finite parameter bounds.

**Evaluation and output**

- `dry_run` defaults to `False`. Set it to `True` for a
  [single evaluation](../user_documentation/fit.md#a-dry-run) at the starting
  parameters. This solves for the amplitudes. It can stop at the first
  problem, so check the [data](#data) separately.
- `verbose` defaults to `True`. Set it to `False` to suppress the iteration
  table and keep only the starting values in the [parameter history](#result-folder).
- `raise_exception` defaults to `False`. Set it to `True` to raise an
  [optimizer error](#errors-and-warnings) immediately.

### Parameters

Import `Parameters`, `Parameter` and `ParameterHistory` from
`glotaran.parameter`. Load a collection with `load_parameters` or create it
with `Parameters.from_list`, `from_dict` or `from_dataframe`.

| Operation | Returns |
| --- | --- |
| `parameters.get("rates.1")` | One `Parameter`, or raises `ParameterNotFoundError` |
| `parameters.has("rates.1")` | Whether the label exists |
| `parameters.labels`, `parameters.all()` | The labels or the parameters themselves |
| `parameters.to_dataframe()` | A table with one row per parameter |
| `parameters.copy()` | An independent collection |

A `Parameter` has `label`, `value`, `minimum`, `maximum`, `vary`,
`non_negative`, `expression` and `standard_error`. After editing a value
in Python, call `parameters.update_parameter_expression()` to refresh
dependent values. Check the [file spellings](#parameter-files) when
writing YAML.

### Results

`Result` is available from `glotaran.project`. Use [`result.save`](#result-folder)
to keep a fit on disk.

| Attribute on `result` | Contents |
| --- | --- |
| `scheme`, `experiments` | Copy of the model and its experiments |
| `source_path` | Path after loading or saving, when set |
| `saving_options` | Settings associated with the result. Check the [saved files](#result-folder) for available arrays. |
| `initial_parameters` | Starting values |
| `optimized_parameters` | Parameters used by the model, with the estimates |
| `optimization_info` | Statistics and termination information for the whole fit |
| `optimizer_settings` | Method, tolerances and evaluation limit, or `None` if absent from the file |
| `optimization_results` | Dataset label → `OptimizationResult` |
| `input_data` | Dataset label → input dataset or array |
| `record` | Project record reference, or `None` |
| `recomputation` | Details from `Project.recompute`, or `None` |

#### Why the fit stopped

Read `info.success` **together with** `info.termination_reason`.
The [fit guide](../user_documentation/fit.md) compares these outcomes
on the same data.

| Outcome | `success` | What to expect |
| --- | --- | --- |
| Converged | `True` | A SciPy message about `ftol`, `xtol` or `gtol`. |
| Evaluation limit reached | `True` | SciPy reports that it exceeded the maximum number of evaluations. Check the estimates before using them. |
| All parameters fixed | `True` | `No free parameters to optimize.` One evaluation. |
| Dry run | `False` | `Dry run.` Arrays and statistics for the starting point. No Jacobian or covariance matrix. |
| Optimizer error | `False` if a result is returned | The exception message. A cost may be available even when the RMSE is missing. |

`OptimizationInfo` has no separate SciPy convergence flag or numeric
termination code. A project record stores `summary.converged`.

#### Fit statistics

| Question | Attributes on `info` |
| --- | --- |
| How large are the discrepancies? | `cost`, `chi_square`, `reduced_chi_square`, `root_mean_square_error`, `additional_penalty` |
| How many values were fitted? | `number_of_data_points`, `number_of_parameters`, `number_of_clps`, `degrees_of_freedom` |
| How much work did the optimizer do? | `number_of_function_evaluations`, `number_of_jacobian_evaluations`, `optimality` |
| How are the free parameters related? | `free_parameter_labels`, `jacobian`, `covariance_matrix` |
| How did the fit progress? | `parameter_history`, `optimization_history` |
| Which package is running? | `glotaran_version` |

The covariance rows and columns follow `free_parameter_labels`. When
standard errors are calculated, fixed and expression parameters have
`NaN` for their error. For a log-transformed parameter, see
[how to convert the error](../user_documentation/fit.md#what-to-check-after-a-fit).
Calculate correlations before saving. The Jacobian and covariance matrix
are absent after loading.

#### Arrays for one dataset

| Attribute on `fit` | Contents |
| --- | --- |
| `input_data` | The measured signal and any input weights |
| `residuals` | Data minus fit, before weighting |
| `fitted_data` | Input signal minus residuals |
| `elements` | Results by element label, e.g. `fit.elements["decay"]` |
| `activations` | Results by activation label when available |
| `fit_decomposition` | Fitted amplitudes (`clp`) and model matrix (`matrix`), when available |
| `meta` | `model_dimension`, `global_dimension`, `scale` and dataset errors |

In the example above, `fit.residuals` is an xarray `DataArray`. After
loading a full result, `fit.residuals` and `fit.input_data` are datasets.
Use `fit.residuals["residual"]` and `fit.input_data["data"]` for the
arrays. See [Read, save and load results](../user_documentation/results.md)
for a worked example.

`fit.meta.root_mean_square_error` describes this dataset. Its weighted
counterpart, `weighted_root_mean_square_error`, uses residuals multiplied
by the weights. The overall statistics on `info` include all datasets,
weights and any penalties. The overall RMSE accounts for the fitted
parameters and amplitudes in its [degrees of freedom](../quickstart.md#does-the-model-fit-the-data).

#### Types for applications

| Class | Import from |
| --- | --- |
| `OptimizationInfo` | `glotaran.optimization` |
| `OptimizerSettings` | `glotaran.optimization.info` |
| `OptimizationResult` | `glotaran.optimization.objective` |
| `OptimizationHistory` | `glotaran.optimization.optimization_history` |

### Projects

Import `Project` from `glotaran.project`. `Project.start(folder)` opens
or creates a project. With no argument it uses the working directory.
Its paths are `folder`, `results_folder`, `exports_folder` and `project_file`.

| Method | Purpose |
| --- | --- |
| `project.optimize` | Run and record a fit. A dry run skips recording. |
| `project.list_results` | Return a table of records. |
| `project.compare_results` | Show what changed between two fits. |
| `project.recompute` | Evaluate recorded estimates with the input data you supply. |
| `project.export` | Write a [portable result](#project-folder) and return its path. |

`RecordReference` from `glotaran.project.record` has `id` and `path`.
`FitComparison` comes from `glotaran.project.compare`. See the
[project guide](../user_documentation/project.md) for a complete example.

### Simulation

Import `simulate` from `glotaran.simulation`. The call
`simulate(model, library, parameters, coordinates, clp=None, **options)`
returns a dataset. Here `model` describes one dataset.

Supply either `global_elements` in the model or a `clp` array of
amplitudes. To add noise, use `noise=True`. The default standard
deviation is `noise_std_dev=1.0`. The default seed is `noise_seed=42`.
Set the seed to `None` for fresh noise on each call.

The [scheme example](../user_documentation/scheme.md) uses a spectral
element. The {doc}`notebook <../notebooks/getting_started/getting_started>`
supplies amplitudes directly.

### Building a scheme in code

`load_scheme(text, format_name="yml_str")` accepts YAML or JSON text.
For a dictionary with the same structure as the [scheme file](#scheme-file),
use `Scheme.from_dict(spec)`.

| Class | Import from | Describes |
| --- | --- | --- |
| `Scheme` | `glotaran.project` | Library and experiments |
| `ModelLibrary` | `glotaran.project.library` | Elements by label |
| `ExperimentModel` | `glotaran.model.experiment_model` | Datasets fitted together |
| `DataModel` | `glotaran.model.data_model` | One dataset and its elements |

### JSON Schema of the scheme

Download the {download}`0.8.0 schema <../_static/scheme.schema.json>`
or generate a schema that includes the plugins in your environment.

```python
from glotaran.utils.json_schema import create_model_scheme_json_schema

schema = create_model_scheme_json_schema()
create_model_scheme_json_schema("schema.json", parameters=parameters)
```

With no output path the function returns a dictionary. Passing
`parameters` from the [workflow](#workflow) adds parameter labels for
editor completion. A parameter file path works too.

Use three checks when accepting a scheme from another program.

1. The schema checks the structure, field names and types. It rejects
   unknown top-level keys that the loader may ignore.
2. `load_scheme` resolves elements and checks fields required by their
   types. A kinetic element without `activations` can pass the schema
   and fail here. So can a baseline-only dataset with `activations`.
3. `scheme.optimize(..., dry_run=True)` checks the inputs together. It can
   catch an unknown parameter or an empty `activations: {}` mapping.

### Plugins

Import the file plugin utilities from `glotaran.io`.

| Task | Measurement files | Schemes, parameters and results |
| --- | --- | --- |
| List formats | `data_io_plugin_table` | `project_io_plugin_table` |
| Select an implementation | `set_data_plugin` | `set_project_plugin` |
| Register a plugin | `register_data_io` | `register_project_io` |
| Implement an interface | `DataIoInterface` | `ProjectIoInterface` |

The entry point groups are `glotaran.plugins.data_io`,
`glotaran.plugins.project_io` and `glotaran.plugins.elements`.
For an element plugin, subclass `Element` from `glotaran.model.element`.
For the tables and the 0.8.0 registry imports, see
[Check your installation](../user_documentation/using_plugins.md#check-your-installation).

### Errors and warnings

Handle errors when loading inputs and when running `scheme.optimize`.
There is no single pyglotaran base class for all these exceptions.

**Model and dataset errors** come from `glotaran.model.errors`.

- `GlotaranUserError` can mean that a dataset is missing or that a
  dataset label occurs twice.
- `GlotaranModelError` signals an inconsistent model.
- `GlotaranModelIssues` is a subclass of `GlotaranModelError`. It reports
  problems found at fit time, such as empty activations.

**Other errors and warnings** have their own import paths.

- `ParameterNotFoundError` from `glotaran.parameter.parameters` means
  the model refers to an unknown parameter label.
- `UnsupportedMethodError` from `glotaran.optimization.optimization`
  means the optimizer does not recognise the method name.
- `GlotaranApiDeprecationWarning` from `glotaran.deprecation` warns
  that a name has been deprecated.

An invalid parameter label or an unexpected field on an experiment,
dataset, element or activation can raise `pydantic.ValidationError`.
Some problems surface as Python errors.

| Symptom | Check |
| --- | --- |
| `KeyError` | Required scheme sections, element labels and the model dimension |
| `AttributeError` | Is there a variable named `data`? |
| `StopIteration` | Does the measurement have a second dimension? |
| `ValueError` | Do the weights have the shape of the data? Are starting values within bounds? |

`raise_exception=False` handles exceptions **inside the optimizer**.
It emits a warning and returns a failed result if the model can still
be evaluated. Input errors before optimization still raise. If evaluation
fails again after an optimizer error, pyglotaran raises the original
exception. Use `raise_exception=True` to propagate it immediately.

#### Running fits from other applications

0.8.0 has no command-line interface. A program in another language can
run a Python script. `scheme.optimize` waits for the fit to finish and
temporarily replaces `sys.stdout` for the entire process, including with
`verbose=False`. It has no progress callback. The iteration history comes
from the printed table. Use a separate process if an application needs
to isolate output, cancel a fit or impose a timeout.

## Data

For a time-resolved spectrum, provide a two-dimensional `xarray.Dataset`
with a variable named `data`, or pass an `xarray.DataArray` as the signal.
Use one coordinate per axis. The [data guide](../user_documentation/data.md)
shows how to convert a measurement table.

- **Model dimension.** All entries in a dataset's `elements` must model
  the same axis. The default is `time` for `kinetic`, `damped-oscillation`,
  `coherent-artifact` and `pfid`, and `spectral` for a spectral element.
  Supply `dimension` explicitly for `baseline` and `clp-guide`.
- **Global dimension.** This is the other axis, often wavelength. An
  optional `global_elements` list describes that axis.
- **Weights.** An optional `weight` variable with the same shape as `data`
  multiplies the residuals. It takes precedence over `weights` in the
  scheme.

Check the signal and weights for missing and infinite values. For example,
`np.isfinite(data["data"]).all().item()` should be `True` for the data in
the [workflow](#workflow), with NumPy imported as `np`.

:::{warning}
A dry run does not guarantee finite data. With one NaN in the Quickstart
signal, the default optimizer reports a failure for free rates. With both
rates fixed it can return `success=True` and a NaN cost. A dry run can
also give a NaN cost. With `non_negative_least_squares` the same cases
raise `ValueError`.
:::

Dataset labels must be unique across experiments. Dataset, element and
activation labels become folder or file names. Within each set, avoid
labels differing only by case. Empty names, trailing dots or spaces,
control characters, the characters `<>:"/\|?*` and Windows device names
such as `CON` or `NUL` are invalid.

## Files

### Scheme file

A scheme is YAML (`.yml` or `.yaml`). This is the model from the
{doc}`notebook tutorial <../notebooks/getting_started/getting_started>`.

```{literalinclude} ../notebooks/getting_started/my_project/models/my_scheme.yaml
:language: yaml
```

- `library` maps labels to elements. Built-in types are `kinetic`,
  `spectral`, `baseline`, `coherent-artifact`, `damped-oscillation`,
  `pfid` and `clp-guide`. Plugins can add types.
- `experiments` maps labels to experiments. Each contains `datasets`.
  Other settings are `residual_function`, `scale`, `clp_relations`,
  `clp_penalties`, `clp_link_method` and `clp_link_tolerance`.
- A dataset lists its `elements`. It can also specify `global_elements`,
  `element_scale`, `global_element_scale`, `weights` and a `data` path.
  Kinetic, damped-oscillation and coherent-artifact elements use
  `activations`. A PFID element uses a single `activation` of type
  `multi-gaussian`.
- A parameter reference can be a label or a fixed number.
  A rate key is `(to, from)`. In the example, `s1` feeds `s2` at the rate
  `kinetic.1`. See [Write a scheme](../user_documentation/scheme.md).

#### Settings to double-check

`load_scheme` expects `library` and `experiments`. Missing keys raise
`KeyError`. Other top-level keys can be silently ignored. In contrast,
the [JSON Schema](#json-schema-of-the-scheme) rejects unknown top-level
keys.

Set `residual_function` on the **experiment**. The loader accepts the
field on a dataset, but it has no effect there. The default is
`variable_projection`. To restrict estimated amplitudes, use
[`non_negative_least_squares`](../user_documentation/constraints.md#non-negative-amplitudes).

A dataset with `global_elements` needs its own experiment. For such a
dataset the fit ignores `clp_constraints`, `clp_relations` and
`clp_penalties`. Keep the 0.8.0 spellings `equal_area` for the penalty
and `reciproke_global_axis` for the Gaussian response option.

### Parameter files

A YAML parameter file can hold a list or named groups. Each entry is
either a value or a list with an optional label, a value and optional
settings. This file supplies the starting values for the scheme above.

```{literalinclude} ../notebooks/getting_started/my_project/parameters/my_parameters.yaml
:language: yaml
```

Join group and entry names with dots, as in `irf.center`. An unnamed
entry uses its position starting at 1, as in `kinetic.1`. Use ASCII
letters, digits, underscores and dots. Some names are reserved.

| YAML setting | Alternative spelling | Default |
| --- | --- | --- |
| `vary` | | `true` |
| `min`, `max` | `minimum`, `maximum` | No bounds |
| `non-negative` | `non_negative` | `false` |
| `expr` | `expression` | None |
| `standard-error` | `standard_error` | Unknown |

`expr` calculates a value using references such as `$kinetic.1`.
`non-negative` fits the logarithm of the value. Unknown options can be
ignored without a warning. A typo such as `vari: false` can leave a
parameter free. See [Choose parameters](../user_documentation/parameters.md)
for examples and a check of the loaded values.

| Format | Read | Write |
| --- | --- | --- |
| `yml`, `yaml` or YAML text with `yml_str` | Yes | No |
| `csv`, `tsv`, `xlsx`, `ods` | Yes | Yes |

Tables need one row per parameter with `label` and `value`. Optional
columns are `standard_error`, `expression`, `minimum`, `maximum`,
`non_negative` and `vary`. The CSV writer uses the text `None` for a
missing standard error or expression.

### Data files

| Format | Read | Write | Contents |
| --- | --- | --- | --- |
| `nc` | Yes | Yes | NetCDF dataset |
| `ascii` | Yes | Yes | Wavelength-explicit or time-explicit Glotaran text |
| `sdt` | Yes | No | Becker & Hickl SDT data |

### Result folder

`result.save("my_result")` writes a folder. To reopen it, use
`load_result("my_result")` from `glotaran.io`. The available arrays depend
on the elements and activations in the scheme.

```text
my_result/
  result.yml
  scheme.yml
  initial_parameters.csv
  optimized_parameters.csv
  parameter_history.csv
  optimization_history.csv
  optimization_results/
    <dataset label>/
      input_data.nc
      residuals.nc
      fitted_data.nc
      elements/<element label>.nc
      activations/<activation label>.nc
      fit_decomposition/clp.nc
      fit_decomposition/matrix.nc
```

`result.yml` is the index. It stores relative paths, the statistics
of the fit and each dataset, and the optimizer settings. There is no
separate result format version. To find the writer's package version,
read `optimization_info.glotaran_version` **in the YAML file**. On a
loaded Python object this property reports the running version.

- `parameter_history.csv` starts with the initial values. With
  `verbose=True` it also records parameters at function evaluations.
  `optimization_history.csv` holds the iteration table. With
  `verbose=False` it has only a header.
- `input_data.nc` contains `data` and any input `weight`. The variable in
  `residuals.nc` is called `residual`.
- `fitted_data.nc`, `clp.nc` and `matrix.nc` use xarray's placeholder
  variable name `__xarray_dataarray_variable__`. Use `xr.load_dataarray`
  to open a single-array file without hard-coding that name.
- `optimized_parameters.csv` includes standard errors. The covariance
  matrix and Jacobian are omitted from the saved result.

#### Saving options

`glotaran.io` provides `SavingOptions`, `SAVING_OPTIONS_DEFAULT` and
`SAVING_OPTIONS_MINIMAL`. Pass `saving_options` to `result.save` or
`save_result`. The defaults use `data_format="nc"`,
`parameters_format="csv"` and `scheme_format="yml"`.

`data_filter` is the set of items to **leave out**. The choices are
`input_data`, `residuals`, `fitted_data`, `elements`, `activations` and
`fit_decomposition`. The minimal option requests all six exclusions.
Two details affect what you can recover.

1. **Keep the residuals if you need the fitted signal.** On loading,
   `fit.fitted_data` is calculated from input data and residuals. The
   loader does not read `fitted_data.nc`. If only `residuals` is filtered
   out, the file can still exist while `fit.fitted_data` returns `None`
   with a warning.
2. **Check where the input data live.** If you filter out `input_data`
   after using `load_dataset`, the saved result can point to the source
   file outside the result folder. Keep it in place. Inputs made in
   memory without a source path are written even with minimal saving.
   For an independent copy of the exact fitted inputs, use a project
   export.

### Project folder

A [project](../user_documentation/project.md) contains a `project.gta`
description, a `results` folder for records and an `exports` folder for
portable results. Both `record.yml` and `export.yml` have
`schema_version: 1`.

- **Record.** A fit through `project.optimize` keeps the scheme,
  parameters, histories and summaries. Supply the data again to
  `project.recompute`. A saved `Result` does not keep its live `record`
  reference.
- **Export.** `project.export` writes a result folder with the fitted
  inputs, `export.yml` and a copy of `project.gta`. If an export of that
  name exists, the default is to warn and leave the old copy unchanged.

(what-is-public)=
(stability-rules)=
(open-before-1-0)=
## Version compatibility

Use the import paths and spellings on this page for 0.8.0. Interfaces
can change before 1.0. Record the versions of pyglotaran, NumPy and SciPy
along with your inputs. Numerical results can vary slightly across
versions. A [project record](../user_documentation/project.md) captures
the versions for you.

Developers considering longer-term compatibility can read the
[draft API policy for 1.0](../dev_docs/public_api_draft.md).
