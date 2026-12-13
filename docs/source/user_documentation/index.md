# Guides

If you're new to pyglotaran, [run the Quickstart](../quickstart.md) first.
It fits two decays and saves the result. The guides below let you change
one part of that analysis at a time.

## From a measurement to a fit

1. [Prepare data](data.md). Turn a table of times, wavelengths and signals
   into a labelled dataset. Check the axes before fitting.
2. [Write a scheme](scheme.md). Decide whether the excited states decay
   independently or transfer population from one to the next.
3. [Choose parameters](parameters.md). Give the rates starting values
   and decide which quantities the fit can change.
4. [Run and check the fit](fit.md). Find out why the optimizer stopped,
   how uncertain the rates are and what the residuals tell you.
5. [Read and save results](results.md). Find the spectra and concentrations
   and open the result in a new session.

## Questions that come up next

- [How can I plot the data and the fit?](plotting.md)
- [Which quantities should two measurements share?](multiple_datasets.md)
- [How can I use prior knowledge about a spectrum?](constraints.md)
- [How can I keep track of different fits and share one?](project.md)
- [Which plugins can read my files?](using_plugins.md)

## Running the examples

A **download** is a complete Python script. It includes the data it needs.
Save it in an empty folder and run it with [uv](../installation.md).
For example, after downloading `data.py`, run

```shell
uv run data.py
```

Many guides show just the relevant part of a script. If you want to try
a variation, edit the downloaded file and run it again. Keep your own data
separate because some scripts replace their example files on each run.

```{toctree}
:hidden:
:maxdepth: 1

data
scheme
parameters
fit
results
plotting
multiple_datasets
constraints
project
using_plugins
```
