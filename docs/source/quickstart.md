# Quickstart

Imagine measuring the light from a sample after a short laser pulse.
The signal at 630 nm fades quickly. At 670 nm it lingers. **Can we recover
both decay rates from one measurement?**

You'll run a complete analysis, then see how the script works. The script
makes a simulated measurement with two known rates and adds a little noise.
That gives you a way to check the answer.

## Run the script

1. Download {download}`fit_and_reload.py <examples/fit_and_reload.py>`
   into an empty folder. Each run replaces the example files in
   `quickstart_result`, so keep your own results elsewhere.
2. Open a terminal in that folder. If you haven't used `uv` before,
   [install uv](installation.md) first.
3. Run this command. The first run downloads Python and the packages it needs.

```shell
uv run fit_and_reload.py
```

If you've already [installed pyglotaran](installation.md#install-pyglotaran-for-your-own-scripts)
in an active environment, you can use `python fit_and_reload.py` instead.

The script prints the following results. The last digits may vary slightly.

```text
success: True
termination: `ftol` termination condition is satisfied.
root mean square error: 0.0100
rates.1 = 0.5999 +/- 0.0024
rates.2 = 0.0995 +/- 0.0002
loaded rates: [0.5999, 0.0995]
shape of the fitted data: (201, 31)
```

**Look at the two rates first.** The script used 0.6 and 0.1 per picosecond
to make the data. The fit found 0.5999 and 0.0995. The numbers after `+/-`
are the estimated standard errors of these rates.

A larger rate means a faster decay. For an exponential decay, the **lifetime**
is 1 divided by the rate. After one lifetime about 37% of the original
population remains. Here the lifetimes are about 1.7 ps and 10 ps.
One picosecond (ps) is one trillionth of a second.

## Check the answer by hand

For a single exponential decay with rate *k*, the fraction left after
time *t* is `exp(-k * t)`. Try it at **5 ps** using the two rates we
put in. The picoseconds cancel when you multiply the rate by the time.

- Fast decay, `exp(-0.6 * 5)` ≈ 0.05. About **5%** remains.
- Slow decay, `exp(-0.1 * 5)` ≈ 0.61. About **61%** remains.

At 630 nm almost all the signal comes from the fast decay. At 670 nm
the slow decay dominates. Both signals start near 1. Where should the
two curves cross the dashed line?

```{figure} images/png/quickstart_traces.png
:alt: At 5 ps the fitted curves lie near 0.05 at 630 nm and 0.61 at 670 nm. The simulated points scatter around the curves.
:width: 100%

The dots are the simulated measurements. The lines show the fit. At
5 ps the measured signals are 0.048 and 0.612, close to our predictions.
```

## Does the model fit the data?

Look at the left panel below. Time runs **up** the page. At the bottom,
just after the pulse, two bands are bright. Follow each band upwards.
Which one is still visible after 5 ps?

```{figure} images/png/quickstart_maps.png
:alt: Data and fit show a short band at 630 nm and a longer one at 670 nm. Neither band is visible in the residuals.
:width: 100%

The first two maps use the same colour scale. The right map shows much
smaller differences, with white near zero.
```

The band at 670 nm lasts longer, as you would expect for the smaller rate.
The fit in the middle panel reproduces both bands.

At each point, subtract the fit from the data. What's left is the
**residual**. A positive residual means the model predicts too little
signal. In this example the residuals look like noise. If a band were still
visible on the right, we'd want to know what the model had missed.

The **root mean square error** (RMSE) gives a typical size for these
differences. The printed value of 0.0100 is close to the noise level we
put in, 0.01. On real data, a small error alone can't tell you whether
you chose the right physical model.

:::{note}
You may also see an RMSE of 0.0099 for `my_data`. The dataset calculation
averages the squared residuals over all 6,231 measurements. The overall
fit accounts for the two rates and 62 fitted amplitudes (two signal
strengths at each of 31 wavelengths), so it divides by 6,167 instead.
Both calculations then take the square root.
:::

## How the script works

The code below comes from the download. You can read along without typing
it again.

### 1. Make a measurement

Think of the data as a table. Each row is a time after the pulse, and each
column is a wavelength. Reading down one column gives a **time trace**.
Reading across one row gives a **spectrum** at that time.

```{literalinclude} examples/fit_and_reload.py
:language: python
:start-at: import numpy
:end-before: "# 2. Scheme"
```

Each state contributes a table of its own. `np.outer` multiplies every value
in a decay curve by every value in its spectrum. We add the two tables and
some random noise. The fixed seed makes the noise repeatable.

**What happens between the peaks?** At 650 nm both states contribute
equally at time zero. After 5 ps the fraction of the signal left is
about `(0.05 + 0.61) / 2`, or 33%. This intermediate value comes from
mixing the two decays. We can explain it with the same two rates.

The `xarray.Dataset` keeps the signal and its labels together. Its variable
`data` has 201 rows (`time`) and 31 columns (`spectral`).

### 2. Describe the two decays

The **scheme** tells pyglotaran what physical processes to fit. This one
is written in YAML, a text format where indentation shows what belongs
together. The script reads it directly from a string.

```{literalinclude} examples/fit_and_reload.py
:language: python
:start-at: scheme = load_scheme(
:end-before: "# 3. Parameters"
```

Read the scheme in two parts.

- **`library`** defines an *element* called `decay`. It describes how the
  populations of two states, or *compartments*, change with time. The entry
  `(s1, s1): rates.1` means that `s1` decays at a rate named `rates.1`.
  The other state decays independently.
- **`experiments`** connects the model to the data. The experiment
  `my_experiment` has one dataset, `my_data`. It uses the `decay` element.
  Its *activation* describes an instantaneous pulse at time zero.

Why write `1` for both `s1` and `s2`? These numbers set **relative shares**.
The model divides each by their sum. Each state starts with half of the
excited population, 1 / (1 + 1) = 0.5. How much signal each state produces
also depends on its spectrum.

### 3. Choose starting values

```{literalinclude} examples/fit_and_reload.py
:language: python
:start-at: parameters = load_parameters(
:end-before: "# 4. Fit"
```

The first value in `rates` becomes `rates.1` and the second becomes
`rates.2`. We deliberately start at 1.0 and 0.05, some way from the
values used to generate the data.

### 4. Fit every wavelength together

```{literalinclude} examples/fit_and_reload.py
:language: python
:start-at: result = scheme.optimize(
:end-before: "# 5. Save"
```

The key `"my_data"` must match the label in the scheme. Both rates apply
to **all 31 wavelengths**. At each wavelength the fit can change how much
of the fast and slow decays it uses. This is how two traces can look so
different and still share the same rates.

The returned `result` holds the fitted parameters and the statistics
you saw in the terminal. Use `verbose=True` to see the individual steps.

The optimizer adjusts the rates to reduce the sum of the squared differences
between the measurement and the model. The `ftol` message means that further
steps were making very little difference to that sum. Always read the
[reason the fit stopped](user_documentation/fit.md) alongside `success`.

### 5. Save and reopen the result

```{literalinclude} examples/fit_and_reload.py
:language: python
:start-at: save_result(result,
```

The last two lines of output come from the copy on disk. Check that the
rates agree with the fit and that the fitted table still has 201 rows and
31 columns.

## Try the same fit from files

Open `quickstart_result`. The files `scheme.yml` and
`initial_parameters.csv` describe the model and the starting guesses.
The estimates are in `optimized_parameters.csv`. Keep the whole folder
together so `load_result` can find the data.

To see how a fit works with a file from an instrument, start with the
simulated data you just saved. In a new Python session with
[pyglotaran installed](installation.md), run this from the folder
containing `quickstart_result`.

```python
from pathlib import Path

from glotaran.io import load_dataset, load_parameters, load_scheme

folder = Path("quickstart_result")
scheme = load_scheme(folder / "scheme.yml")
parameters = load_parameters(folder / "initial_parameters.csv")
data_file = folder / "optimization_results" / "my_data" / "input_data.nc"
dataset = load_dataset(data_file)

result = scheme.optimize(parameters, {"my_data": dataset}, verbose=False)
print(result.optimized_parameters.to_dataframe()[["label", "value"]])
```

You should recover the same two rates. To try your own measurement, change
`data_file` to the path to your [prepared data](user_documentation/data.md).
If your instrument writes CSV files, first
[turn the table into a NetCDF file](user_documentation/data.md#start-with-a-table).
The label `my_data` still identifies the dataset in the scheme, whatever
the file is called.

Before interpreting the rates, check the time units and consider whether
two independent decays are a plausible [model](user_documentation/scheme.md)
for your sample. A time axis in nanoseconds gives rates per nanosecond.

## Where to go next

- [Check why the fit stopped](user_documentation/fit.md) and
  [plot the residuals](user_documentation/plotting.md).
- [Read the fitted spectra and concentrations](user_documentation/results.md)
  or [keep a record of each fit](user_documentation/project.md).
- Follow the {doc}`notebook tutorial <notebooks/getting_started/getting_started>`
  to fit a model in which one state feeds another.
- Look up the [Python API and file formats](reference/public_api.md).
