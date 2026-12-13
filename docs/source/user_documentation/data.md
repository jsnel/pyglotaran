# Prepare data

Before choosing a model, pick one wavelength. Can you follow the signal
at that wavelength as time passes? If so, you already have the two axes
pyglotaran needs.

- The **model dimension** is the axis along which you model a change.
  For a decay it's usually `time`.
- The **global dimension** tells you which trace you're looking at.
  Here it's wavelength, named `spectral`. All the traces share the
  same decay rates.

A dataset keeps the numbers, axis names and coordinates together.
Download {download}`data.py <../examples/data.py>` and run `uv run data.py`
to try the conversions and file formats below with simulated data.

## Start with a table

Suppose your instrument exports a comma-separated file called
`measurement.csv`. The first column holds time in picoseconds. The other
column headings are wavelengths in nanometres. Here are three rows
and two wavelengths from an example measurement.

```text
time,630,670
0,0.988,1.014
5,0.048,0.612
10,0.012,0.374
```

You can save those four lines as `measurement.csv` to try the following
code. Use the complete measurement for an actual fit.

```python
import numpy as np
import pandas as pd
import xarray as xr

table = pd.read_csv("measurement.csv", index_col=0)
dataset = xr.Dataset(
    {"data": (("time", "spectral"), table.to_numpy(dtype=float))},
    coords={
        "time": table.index.to_numpy(dtype=float),
        "spectral": table.columns.to_numpy(dtype=float),
    },
)
print(dict(dataset.sizes))
print(dataset.data.sel(time=5, spectral=670).item())
print(np.isfinite(dataset.data.values).all())
```

You should see

```text
{'time': 3, 'spectral': 2}
0.612
True
```

The second line is a useful check. Find the row for 5 ps and the column
for 670 nm in the original file. Reading back the same number checks
that you've attached the labels to the right axes.

If wavelengths run **down** your table and times run **across** it,
insert `table = table.T` just after `read_csv`. Remove units from the
numeric column headings, but record them with your analysis. A rate
fitted to a time axis in picoseconds is in inverse picoseconds.

### Use the table in a fit

Once you've checked the full table, save the labelled dataset as a
NetCDF file. Use a new file name so you can keep the original measurement.

```python
from glotaran.io import save_dataset

save_dataset(dataset, "measurement.nc")
```

In the [fit from files](../quickstart.md#try-the-same-fit-from-files),
replace the line that sets `data_file` with `data_file = Path("measurement.nc")`.
Run it from the folder containing `measurement.nc` and `quickstart_result`.
The [scheme](scheme.md) and [starting values](parameters.md) should
describe your sample.

:::{tip}
**Practise with a full table.** In an empty folder, run the
[Quickstart](../quickstart.md) and use the following code to make a CSV
file from its 201 times and 31 wavelengths. The `mode="x"` option protects
an existing file with the same name.

```python
from glotaran.io import load_dataset

source = load_dataset("quickstart_result/optimization_results/my_data/input_data.nc")
source.data.to_pandas().to_csv("measurement.csv", mode="x")
```

Now follow [Start with a table](#start-with-a-table) using this file.
At 5 ps and 670 nm you should read about 0.612. After conversion and
refitting you should recover rates of about 0.6 and 0.1 per picosecond.
:::

## Start with arrays

With a two-dimensional array `signal` and arrays of times and wavelengths,
you can skip the table. The first axis of `signal` here has one entry per
time and the second has one per wavelength.

```{literalinclude} ../examples/data.py
:language: python
:start-at: dataset = xr.Dataset(
:end-before: print("from arrays:"
```

The variable holding the signal must be called `data` in an
`xarray.Dataset`. You can also pass an `xarray.DataArray` directly.
The dimension order can change as long as each name stays with its axis.
The kinetic element looks for `time` by default. If your axis is called
`delay`, rename it with `dataset = dataset.rename({"delay": "time"})` or set
`dimension: delay` on the element.

## Before you fit

- Count the samples on each axis. Plot a few [time traces](plotting.md)
  to check the time origin and signs of the signals.
- Check that the coordinates and signal are numeric and finite. A missing
  measurement and a measured zero mean different things. Investigate gaps
  before choosing how to handle them.
- Use the exact dataset label from your [scheme](scheme.md) when calling
  `scheme.optimize`. The [Quickstart](../quickstart.md#try-the-same-fit-from-files)
  uses `my_data`.

:::{warning}
A fit with missing values can be misleading. With a `NaN` in the data,
a fit with free parameters and the default solver reports
`Residuals are not finite in the initial point.` A dry run or a fit with
all parameters fixed can return a `NaN` cost, even with `success=True`
in the fixed case. Non-negative least squares raises `ValueError`.
:::

## Weights

If part of a detector is noisier, you may want it to have less influence.
A weight multiplies a residual **before** the fit squares it. At a weight
of 0.1 the same residual contributes one hundredth as much to the sum
of squares as it would at a weight of 1.

In `data.py`, the first five wavelengths lie between 600 and 615 nm.
Start with ones everywhere, then change just that interval.

```{literalinclude} ../examples/data.py
:language: python
:start-at: dataset["weight"] =
:end-before: print("weights:"
```

You can instead put weights under the dataset in the scheme. In this
fragment the second weight reduces the influence of early times.
The scheme uses the nearest sampled points for the interval endpoints
and includes both. Where the intervals overlap, the weights multiply to 0.05.

```yaml
experiments:
  my_experiment:
    datasets:
      my_data:
        elements: [decay]
        weights:
          - value: 0.1
            global_interval: [600, 615]
          - value: 0.5
            model_interval: [0, 1]
```

If the dataset already contains a `weight` variable, it takes precedence
over **all** the scheme weights. Weights from the scheme affect the fit
without becoming part of the result's `input_data`.

## File formats

Use `load_dataset` and `save_dataset` from `glotaran.io`. The extension
selects the format unless you supply `format_name`.

| Format | Read | Write | What it holds |
| --- | --- | --- | --- |
| `nc` | Yes | Yes | NetCDF keeps the labelled dataset, including weights. |
| `ascii` | Yes | Yes | Wavelength-explicit or time-explicit text with one signal array. Loading also computes a singular value decomposition. |
| `sdt` | Yes | No | Becker & Hickl SDT measurements. |

In `data.py`, compare what survives a round trip through each format.

```{literalinclude} ../examples/data.py
:language: python
:start-at: save_dataset(dataset,
```

The full script prints

```text
from arrays: {'time': 201, 'spectral': 31} ['data']
from a table: {'time': 201, 'spectral': 31}
weights: [0.1, 1.0]
from data_example.nc: {'time': 201, 'spectral': 31} ['data', 'weight']
weight in data_example.ascii: False
same values: True
```

Both files preserve the signal to the precision checked here. Choose NetCDF
if you also want the weights. See [plugins](using_plugins.md) to check which
formats your installation supports.
