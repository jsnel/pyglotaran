# Record, repeat and share fits

Imagine you try five fits in a notebook. Next week you want to know
which one produced a figure, and a colleague wants to see the fitted
curves. A **project** gives you two ways to keep your work.

| What you need | What to keep | Does it contain your data? |
| --- | --- | --- |
| A history of attempts | A **record** for each fit, created by `project.optimize` | Only a summary. Keep your inputs and preprocessing steps. |
| A result you can open on another computer | An **export** made with `project.export` | Yes, the data as fitted. |

A project is optional. `scheme.optimize` works without one and creates
no record. If you only need to save one fit, see [Save and load](results.md#save-and-load).

## Starting a project

Run the [Quickstart](../quickstart.md) first. Then run the Python blocks
below in order, in the folder containing `quickstart_result`. We'll use
the files it saved to fit the same data in a new project called `decay_study`.

```python
from pathlib import Path

from glotaran.io import load_dataset, load_parameters, load_result, load_scheme
from glotaran.project import Project

folder = Path("quickstart_result")
scheme = load_scheme(folder / "scheme.yml")
parameters = load_parameters(folder / "initial_parameters.csv")
data_file = folder / "optimization_results" / "my_data" / "input_data.nc"
datasets = {"my_data": load_dataset(data_file)}

project = Project.start("decay_study")
```

`Project.start` creates the folder and a file called `project.gta` if
needed. Run it again to open the same project. An existing `project.gta`
stays as you left it.

## Recording fits

Use the same scheme, parameters and dataset mapping you would pass to
`scheme.optimize`. Give the fit a name you will recognise.

```python
result = project.optimize(scheme, parameters, datasets, name="two decays", verbose=False)
print(result.record.id)
print(result.optimization_info.termination_reason)
```

The first line of output is the record ID, based on the time the fit
started. Look in `decay_study/results` for a folder with that name.
The second line tells you [why the fit stopped](fit.md#how-a-fit-can-end).
In this case you should see `ftol`.

Each run creates a new record even if you reuse the name. If two fits
start in the same second, later IDs end in `_2`, `_3` and so on. The
ID and path are in `result.record`. A [dry run](fit.md#a-dry-run)
creates no record.

## Listing and comparing fits

```python
records = project.list_results(name="two decays")
print(records[["status", "rmse", "nfev"]])
```

The rows are sorted by start time. Look for an error (`rmse`) near 0.01.
`nfev` counts function evaluations. To see the notebook or script, scheme
file, cost and data summaries too, print the whole table. You can filter
by text in `source`, `scheme_source` or `name`, or by an exact `status`.

**Try a second fit.** Give the optimizer just two evaluations, then
compare the two attempts.

```python
limited = project.optimize(
    scheme, parameters, datasets, name="two evaluations",
    maximum_number_function_evaluations=2, verbose=False,
)
print(project.compare_results(result, limited))
```

Look for the change in `rates.2` and the RMSE. The second fit stops early,
even though its record can still say `success`. The comparison also shows
differences in the schemes, parameter settings, fit statistics and input
data. You can pass record IDs, paths or `result.record` in place of the
two results.

## Recomputing a recorded fit

To recover the curves from the first record, supply the data again.

```python
rebuilt = project.recompute(result.record, datasets=datasets)
print(rebuilt.optimization_results["my_data"].fitted_data.shape)
```

The shape should be `(201, 31)`. `recompute` evaluates the recorded scheme
**once at the fitted parameters**. It skips the search for new rates and
leaves the list of records unchanged. In a later session you can repeat
the [setup](#starting-a-project) and pass the record ID as a string in
place of `result.record`. You can also supply a path to an export.

If you selected a time window or scaled the data, repeat those steps
before recomputing. Keep them in a separate function or cell so you can
recreate the inputs without running every fit again.

### What if the data have changed?

The project compares the shape and numerical summaries of your inputs
with the record. A mismatch raises an error identifying the difference.
Matching summaries are a useful check, but cannot prove two arrays are
identical. Only use `allow_data_mismatch=True` if you intend to use
different data.

The check allows differences up to one millionth of the root mean square
(RMS) of an array. After evaluation, a relative change above one millionth
in the cost or a dataset's RMSE triggers a warning.

`rebuilt.recomputation` holds the original fit summary, record ID,
standard errors and cost history, plus the time, versions, input changes
and comparison for the reconstruction. Recomputing skips the original
Jacobian and covariance matrix. The reconstruction details survive saving
and exporting.

## Exporting a result

Export the first fit using its record ID as the folder name. Open the
copy and check the two rates.

```python
export_folder = project.export(result, name=result.record.id)
reopened = load_result(export_folder)
print(reopened.optimized_parameters.to_dataframe()[["label", "value"]])
```

You should see values close to 0.6 and 0.1. You can now share the **whole
folder** at `export_folder`. A colleague with pyglotaran 0.8.0 can call
`load_result` on that folder without the original measurement files.

The default export contains the input data and any weights, scheme,
parameters and result arrays. It also includes `project.gta` and an
`export.yml` with the record ID, file names, versions, settings and
summaries. To share an older fit, export the recomputed result. The
export then refers to the original record in `recomputed_from`.

### Names, reruns and export options

- `name="figure_3"` writes to `decay_study/exports/figure_3`. Omitting
  `name` uses `last_result`. An absolute path is used as given.
- If the folder exists, `export` warns and returns its path **without
  updating it**. Pick a fresh name to keep both versions. Use
  `overwrite=True` only to replace an existing export, including all
  files in that folder.
- `saving_options` accepts the same [options as a saved result](../reference/public_api.md#result-folder).
  An export always includes the fitted inputs, even with minimal saving.
- `include_source_files=True` also copies the original files into
  `source_files/<dataset label>/`. A missing file gives a warning.
  A source file may contain more data than you actually fitted.
- If you change optimized parameters in memory, the export contains the
  changed values and lists the changes in `export.yml`. Check the
  parameters before sharing.

## What is in the project folder?

```text
decay_study/
  project.gta
  results/
    <record ID>/
  exports/
    <export name>/
```

### Describing the project and its data

Edit `project.gta` to describe the measurement and give credit. The
fields are optional and follow DataCite where applicable. pyglotaran
copies the file into each export without interpreting it. For the example,
you could start with these fields.

```yaml
title: Two independent decays
description: Fit two decay rates to a simulated time-resolved spectrum.
data_description: >
  A simulated signal at 31 wavelengths from 600 to 700 nm,
  sampled every 0.1 ps for 20 ps. Noise standard deviation 0.01.
keywords: [spectroscopy, global analysis]
```

For a research project, fill in the creators, affiliations, ORCIDs,
licence, related identifiers and funding as appropriate.

### Inside a record

| File | Contents |
| --- | --- |
| `record.yml` | Status, source, versions, settings, data summaries and fit summary |
| `scheme.yml` | Model used for the fit |
| `initial_parameters.csv` | Starting values |
| `optimized_parameters.csv` | Fitted values and standard errors |
| `cost_history.csv` | Cost at each function evaluation |
| `parameter_history.csv` | Parameter history when `verbose=True` |

The data summary includes the shape, coordinate ranges, means and RMS
values for coordinates, signal and weights, and the source path if known.
The source can be `unknown` when pyglotaran cannot identify a notebook
or script.

A fit starts as `running` and ends as `success`, `failed` or `interrupted`.
A failed or interrupted fit records the last parameters evaluated. If the
kernel dies, the record can stay at `running`. A problem writing the record
gives a warning and the fit can continue. Check that the record exists
before relying on it.

### Two record collections in one project

`Project.start()` uses the working directory. It does not search parent
folders. Use `Project.start("..")` from a notebook one level below the
project. Paths are resolved when the project starts. A project created by
0.7 can be opened, but its old results do not appear in the list.

To keep two sets of trials separate, choose different record folders.
These instances share `project.gta` and `exports`.

```python
with_guide = Project.start("decay_study", results="results_with_guide")
no_guide = Project.start("decay_study", results="results_no_guide")
```
