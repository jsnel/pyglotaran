# Read, save and load results

Which state produces the fast signal near 630 nm? How much of it remains
after 5 ps? You can answer both questions from the `Result` returned by
`scheme.optimize`.

Download {download}`results.py <../examples/results.py>` and run
`uv run results.py` in an empty folder. It repeats the [Quickstart](../quickstart.md)
fit and writes two folders, `results_example` and `results_example_minimal`.
Running it again replaces the example files.

## Where things are

Follow the same names you used in the scheme. Start with the whole fit,
choose the dataset `my_data`, then choose its kinetic element `decay`.

```{literalinclude} ../examples/results.py
:language: python
:start-at: fit = result.optimization_results
:end-before: "# Add the contributions"
```

`.sel` picks out values by their labels. Here `time=[0, 5]` asks for
measurements at **0 and 5 ps**, regardless of which rows they occupy.

The population of `s1` falls from 0.5 to 0.0249. Divide the second value
by the first. Only about **5%** of the original `s1` population remains.
Its spectrum peaks at 630 nm, which explains the fast drop there.

| Question | Where to look |
| --- | --- |
| What rates did I find? | `result.optimized_parameters` |
| Why did the fit stop? | `result.optimization_info.termination_reason` |
| How well did it fit this dataset? | `fit.meta.root_mean_square_error` |
| What signal did the model predict? | `fit.fitted_data` |
| What did it miss? | `fit.residuals` |
| Which elements and pulse responses have results? | `fit.elements` and `fit.activations` |

For the full set of attributes, see [Results](../reference/public_api.md#results).

## Kinetic element

`decay.concentrations` has one curve per state, sampled at 201 times.
`decay.amplitudes` has one spectrum per state, sampled at 31 wavelengths.
Multiply a state's population by its spectrum to get its contribution to
the signal. In this example, adding the two contributions gives the whole
fit.

```{literalinclude} ../examples/results.py
:language: python
:start-at: signal_from_states =
:end-before: "# Use the covariance"
```

xarray matches the two arrays by the `compartment` labels `s1` and `s2`.
After summing over those labels, you have a table of time and wavelength
again. NumPy's `np.allclose` checks that the numbers agree up to rounding.

Two kinds of spectra answer different questions.

- **Species-associated spectra** (`amplitudes`) describe the signal per
  unit population of each state.
- **Decay-associated spectra** (`kinetic_amplitudes`) describe the signal
  associated with each exponential decay. In a [sequence](scheme.md),
  population can move between states, so a single decay can contribute to
  the signals of several states.

The element also holds the rate matrices `k_matrix` and `reduced_k_matrix`
and the coefficients `a_matrix` relating the decays to the states.
`initial_concentrations` records the input weights, here 1 and 1. The
calculated concentrations start at 0.5 each because the weights add to 2.

## Save and load

If you want to [compare uncertainties in the rates](#do-the-rate-estimates-depend-on-each-other),
do that while you still have the original result in memory.

The script saves the fit twice. For your own data, start with
`result.save("my_result")` in a new folder. By default, saving to a
non-empty folder raises `FileExistsError`.

```{literalinclude} ../examples/results.py
:language: python
:start-at: result.save("results_example"
:end-before: "# Read individual files"
```

**Keep the full folder together** to reopen a fit. The file `result.yml`
points to the other files. The [result folder reference](../reference/public_api.md#result-folder)
lists them.

- A full save includes the input data, fit, residuals and element arrays.
  When you reload, pyglotaran calculates the fitted signal again from
  the input data and residuals.
- `SAVING_OPTIONS_MINIMAL` keeps the scheme, parameters, histories and
  statistics. You lose the residuals and fitted curves. Input data made
  in memory are still saved. For data read with `load_dataset`, this
  option keeps a path to the original file, so keep that file in place.

:::{tip}
For this example, `fit.residuals` is an array immediately after fitting.
After loading the full result, `saved_fit.residuals` is a dataset.
Pick the array named `"residual"` inside it, as shown above. The
[plotting guide](plotting.md) starts from a saved result.
:::

### Read the files in other tools

NetCDF files hold the arrays. The starting values and fitted parameters
are CSV tables. You can read individual files without loading a `Result`.
Here the script uses xarray (`xr`) and pandas (`pd`).

```{literalinclude} ../examples/results.py
:language: python
:start-at: saved = xr.load_dataset
```

### Do the rate estimates depend on each other?

Calculate the correlation **before saving**. The parameter table keeps
the standard errors, but the covariance matrix is only available in
memory after a fit that computed it.

```{literalinclude} ../examples/results.py
:language: python
:start-at: info = result.optimization_info
:end-before: "# Keep the full result"
```

The rows and columns follow `free_parameter_labels`. A value near 1 or
−1 means the estimated rates tend to move together or in opposite
directions. Here their correlation is close to zero. This statistic describes
uncertainty in the fitted rates. It cannot establish a physical interaction
between states.

## Check your output

The script prints the following. Both checks should read `True`.

```text
  label  value  standard_error
rates.1 0.5999          0.0024
rates.2 0.0995          0.0002
s1 at 0 and 5 ps: [0.5    0.0249]
s1 spectrum peaks at 630.0 nm
matches the fit: True
free parameters: ['rates.1', 'rates.2']
correlation of the two rates: 0.028
largest absolute residual: 0.038
same fit after loading: True
spectra on disk: {'spectral': 31, 'compartment': 2}
rates on disk: [0.5999, 0.0995]
```

Next, [plot the saved result](plotting.md) or
[record and share a fit in a project](project.md).
