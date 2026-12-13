# Plot the data and the fit

Start with the folder `quickstart_result` from the [Quickstart](../quickstart.md).
We'll open it in a new session, look for patterns in the errors and find
out which state gives the signal at each wavelength.

Use the [Python environment for your own scripts](../installation.md#install-pyglotaran-for-your-own-scripts).
For the first two plots you only need one extra package, Matplotlib.
Install it from the terminal.

```shell
uv pip install --python .venv matplotlib
```

Run the Python blocks below in order in the folder **containing**
`quickstart_result`. You can use a notebook or put the blocks in a file
called `plot_fit.py`. In a script, close each plot window to continue.

## What did the fit miss?

```python
import matplotlib.pyplot as plt

from glotaran.io import load_result

result = load_result("quickstart_result")
fit = result.optimization_results["my_data"]
residual = fit.residuals["residual"]

fig, ax = plt.subplots(layout="constrained")
residual.plot(
    ax=ax, x="spectral", y="time", cmap="BrBG", center=0,
    cbar_kwargs={"label": "Data − fit"},
)
ax.set(xlabel="Wavelength (nm)", ylabel="Time (ps)", title="Residuals")
plt.show()
```

`load_result` gives you the whole analysis. `fit` selects one dataset.
In this [reloaded result](results.md#save-and-load), the array we want
is called `residual`. It contains the measured signal minus the fitted
signal.

Compare your map with the [right-hand panel in the Quickstart](../quickstart.md#does-the-model-fit-the-data).
White is close to zero. A green patch means the model predicts too little
signal. A brown patch means it predicts too much.

**Follow one wavelength up the map.** You should see a jumble of small
positive and negative errors. On your own data, a band of one colour
lasting many time points is worth investigating.

- If it is concentrated near the pulse, check time zero and the
  [instrument response](scheme.md#activations).
- If it lasts well after the pulse, [compare a measured trace with the fit](fit.md#what-to-check-after-a-fit).
  A missing decay or a background offset could leave a pattern.
- If one wavelength stands out from its neighbours, inspect the original
  data at that wavelength before changing the model.

## Which state gives each band?

The kinetic element `decay` holds [populations and spectra](results.md#kinetic-element).
Use the same colour for a state in both panels so you can follow it from
time to wavelength.

```python
decay = fit.elements["decay"]
fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")

for state, colour in [("s1", "#9d3e09"), ("s2", "#006582")]:
    population = decay.concentrations.sel(compartment=state)
    spectrum = decay.amplitudes.sel(compartment=state)
    left.plot(population.time, population, color=colour, label=state)
    right.plot(spectrum.spectral, spectrum, color=colour, label=state)

left.set(xlabel="Time (ps)", ylabel="Population fraction")
right.set(xlabel="Wavelength (nm)", ylabel="Amplitude (arbitrary units)")
left.legend(frameon=False)
right.legend(frameon=False)
plt.show()
```

```{figure} ../images/png/quickstart_states.png
:alt: Both populations start at one half. State s1 falls faster and peaks at 630 nm. State s2 lasts longer and peaks at 670 nm.
:width: 100%

The fast state `s1` has almost disappeared after 5 ps. The slow state
`s2` still has a population near 0.3. Its spectrum peaks at 670 nm, so
that band stays bright for longer.
```

To save a figure, add `fig.savefig("states.png", dpi=200)` just before
the corresponding `plt.show()`.

## See the whole analysis at once

For a multi-panel overview, follow the
[installation instructions for pyglotaran-extras](../installation.md#add-plotting-and-jupyterlab).
Then run this block in the same session. If you restarted Python after
installing, run the first block again to define `result` and `fit`.

```python
from pyglotaran_extras import plot_data_overview, plot_overview
from pyglotaran_extras.compat import convert

dataset = fit.input_data
plot_data_overview(dataset)
plot_overview(convert(result))
plt.show()
```

The first overview uses only the measured data. For the second,
`convert` prepares the 0.8.0 result for the plotting package.
The {doc}`notebook tutorial <../notebooks/getting_started/getting_started>`
walks through the panels for a model in which one state feeds another.
