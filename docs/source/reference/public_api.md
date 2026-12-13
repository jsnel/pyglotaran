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

Pass the following options by keyword.

| Option | Default | Effect |
| --- | --- | --- |
| `optimization_method` | `"TrustRegionReflection"` | Also accepts `"Dogbox"` and `"Levenberg-Marquardt"`. |
| `maximum_number_function_evaluations` | `None` | Use SciPy's limit or supply your own. |
| `ftol`, `xtol`, `gtol` | `1e-8` each | Stop on a small change in cost, a small step or a small gradient, respectively. |
| `dry_run` | `False` | Evaluate once at the starting parameters. |
| `verbose` | `True` | Print iterations and retain the parameter history. |
| `raise_exception` | `False` | Raise an optimizer error immediately when set to `True`. See [exceptions](#errors-and-warnings). |

For the trust-region methods, `None` disables an individual tolerance.
Leave at least one usable tolerance. Levenberg–Marquardt requires all
three tolerances and does not support finite parameter bounds.

A [dry run](../user_documentation/fit.md#a-dry-run) is useful for checking
the model with your inputs. It also solves for the amplitudes. It can stop
at the first problem, so check the [data](#data) separately.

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
| `scheme` | Copy of the model used for the fit |
| `initial_parameters` | Starting values |
| `optimized_parameters` | Parameters used by the model, with the estimates |
| `optimization_info` | Statistics and termination information for the whole fit |
| `optimizer_settings` | Method, tolerances and evaluation limit |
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

The exceptions below do not all share a pyglotaran base class. Code
that must recover from a failed fit should handle errors both while
loading the inputs and while running `scheme.optimize`.

| Name | Import from | Typical cause |
| --- | --- | --- |
| `GlotaranUserError` | `glotaran.model.errors` | Missing dataset or repeated dataset label |
| `GlotaranModelError` | `glotaran.model.errors` | Inconsistent model |
| `GlotaranModelIssues` | `glotaran.model.errors` | Model problems found at fit time, e.g. empty activations. Subclass of `GlotaranModelError`. |
| `ParameterNotFoundError` | `glotaran.parameter.parameters` | Unknown parameter label |
| `UnsupportedMethodError` | `glotaran.optimization.optimization` | Unknown optimization method |
| `GlotaranApiDeprecationWarning` | `glotaran.deprecation` | Use of a deprecated name |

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

A dataset is an `xarray.Dataset` with a variable `data` of two dimensions. One is the model dimension, named by the `dimension` field of the elements of the dataset. Its default is `time` for the kinetic, damped-oscillation, coherent-artifact and pfid elements and `spectral` for the spectral element; the baseline and clp-guide elements have no default and take the dimension in `dimension`. All entries of `elements` of a dataset need the same dimension. The other is the global dimension, which `global_elements` describe. An optional variable `weight` with the same shape weights the residuals; it replaces the `weights` of the dataset in the scheme. An `xarray.DataArray` is taken as `data`.

Dataset labels name folders in a saved result. A label cannot be empty, end with `.` or a space, contain one of `<>:"/\|?*`, or be a Windows device name such as `CON`. Labels are unique across the experiments of a scheme and cannot differ only in case.

## Files

### Scheme file

A scheme file is YAML with the extension `.yml` or `.yaml` and two top-level keys.

```yaml
library:
  sequential:
    type: kinetic
    rates:
      (s2, s1): kinetic.1
      (s3, s2): kinetic.2
      (s3, s3): kinetic.3

experiments:
  my_experiment:
    datasets:
      my_data:
        elements: [sequential]
        activations:
          irf:
            type: gaussian
            center: irf.center
            width: irf.width
            compartments:
              s1: input.1
```

- `library` maps an element label to an element. `type` is one of `kinetic`, `spectral`, `baseline`, `coherent-artifact`, `damped-oscillation`, `pfid` and `clp-guide`, or the name of an element plugin.
- `experiments` maps an experiment label to an experiment. An experiment has `datasets` and the optional `residual_function` (`variable_projection` or `non_negative_least_squares`), `scale`, `clp_relations`, `clp_penalties`, `clp_link_method` and `clp_link_tolerance`.
- A dataset has `elements` and the optional `global_elements`, `element_scale`, `global_element_scale`, `weights` and `data` (a file path). It also accepts `residual_function`, which the fit does not use; set it on the experiment. Elements add fields: the kinetic, damped-oscillation and coherent-artifact elements add `activations`, the pfid element adds one `activation` of `type: multi-gaussian`.
- A value that is a parameter is the label of a parameter in the parameter file, or a number for a fixed value.
- A rate key `(to, from)` names the target and the source compartment.

The [JSON Schema](#json-schema-of-the-scheme) lists every field and type. `load_scheme` checks more, and the remaining checks run when a fit starts, also with `dry_run=True`: a missing parameter, and model issues such as an empty `activations: {}` of a kinetic dataset.

### Parameter files

A YAML parameter file is a list of parameters or a mapping of groups. A parameter is a value, or a list with an optional label, the value and an optional mapping of options.

```yaml
input:
  - ["1", 1, { vary: false }]

kinetic: [0.51, 0.31, 0.11]

irf:
  - [center, 0.31]
  - [width, 0.11, { min: 0, max: 1 }]
```

The label of a parameter is the labels of its groups and its own label joined by `.`, here `input.1`, `kinetic.1` to `kinetic.3`, `irf.center` and `irf.width`. A parameter without a label gets its position in the list, counted from 1. A label consists of ASCII letters, digits, `_` and `.`.

| Option | Meaning | Default |
| --- | --- | --- |
| `vary` | Optimize the parameter | `true` |
| `min`, `max` | Bounds | none |
| `non-negative` | Keep the value positive by optimizing its logarithm | `false` |
| `expr` | Expression that computes the value; `$label` refers to another parameter | none |

A table file (`.csv`, `.tsv`, `.xlsx`, `.ods`) has one row for each parameter with the columns `label` and `value`, and optionally `standard_error`, `expression`, `minimum`, `maximum`, `non_negative` and `vary`. Saved parameters use this layout.

| Format | Load | Save |
| --- | --- | --- |
| `yml`, `yaml`, `yml_str` | yes | no |
| `csv`, `tsv`, `xlsx`, `ods` | yes | yes |

### Data files

| Format | Load | Save | Content |
| --- | --- | --- | --- |
| `nc` | yes | yes | NetCDF, as written by xarray |
| `ascii` | yes | yes | Wavelength-explicit or time-explicit text file |
| `sdt` | yes | no | Becker & Hickl SDT file |

### Result folder

`save_result(result, "my_result/result.yml")` writes:

```text
my_result/
  result.yml                      index of the files below and the fit statistics
  scheme.yml
  initial_parameters.csv
  optimized_parameters.csv
  parameter_history.csv           starting values; with verbose=True one row for each function evaluation
  optimization_history.csv        iteration table of the optimizer; empty with verbose=False
  optimization_results/
    <dataset label>/
      input_data.nc               variable data, and weight if present
      residuals.nc                variable residual
      fitted_data.nc
      elements/<element label>.nc
      activations/<activation label>.nc
      fit_decomposition/clp.nc
      fit_decomposition/matrix.nc
```

`result.yml` holds the relative path of each file, the `meta` values of each dataset, `optimization_info` and `optimizer_settings`. `load_result` takes the folder or the path of `result.yml`.

`SavingOptions` selects the file formats (`data_format`, `parameters_format`, `scheme_format`) and, with `data_filter`, the arrays to leave out: `input_data`, `residuals`, `fitted_data`, `elements`, `activations` and `fit_decomposition`. `SAVING_OPTIONS_MINIMAL` leaves out all six.

Two entries of `data_filter` differ from the others:

- `fitted_data.nc` is not read by `load_result`. A loaded result computes `fitted_data` from `input_data` and `residuals`, so a result saved without `residuals` has no fitted data after loading.
- `input_data` is left out only for data that were loaded with `load_dataset`. `result.yml` then holds the path of the original file relative to the result folder, and the result loads only while that file stays in place. Data created in memory are always written.

The covariance matrix and the Jacobian are not saved; `optimized_parameters.csv` holds the standard errors.

### Project folder

A project folder holds `project.gta`, one record folder for each fit in `results/` and one folder for each export in `exports/`. `record.yml` and `export.yml` carry `schema_version: 1`. A record folder holds the scheme, the parameters and the histories of a fit, without data or result arrays; `Project.recompute` needs the input data again. An export is a result folder with `export.yml` and a copy of `project.gta` added, and includes the input data. [Projects](../user_documentation/project.md) describes the files.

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
