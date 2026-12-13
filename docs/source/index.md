# pyglotaran

A pulse of light excites a sample. At one wavelength the signal fades almost
immediately. At another it lasts much longer. **How many processes could
explain those changes, and how fast are they?**

pyglotaran is a Python package for analysing time-resolved spectra. You
propose a model and fit it to all the wavelengths together. The fit gives
you estimates of the rates and a way to see where the model misses the data.

## Try a first fit

[**Fit two decays and inspect the result**](quickstart.md) with pyglotaran 0.8.0.
The example makes its own data, so you can check the answer against the two
rates used to generate them. You can follow the explanation without
running the script, or [install uv](installation.md) and run it in a terminal.

```{figure} images/png/quickstart_traces.png
:alt: Two traces start near 1. After 5 ps the signal is about 0.05 at 630 nm and 0.61 at 670 nm.
:width: 100%

Two wavelengths from the Quickstart. The dots are simulated measurements,
the lines are the fit. Compare the signals five picoseconds after the pulse
(dashed line).
```

## What does the fit tell you?

- In **global analysis**, you look for a common set of lifetimes across
  wavelengths. A fast decay may dominate at one wavelength and barely show
  up at another. The fit estimates how much of each decay appears at each
  wavelength.
- In **target analysis**, you propose a physical model. For example, does
  one excited state feed a second state as it decays? You specify the
  [connections between states](user_documentation/scheme.md) and estimate
  the rates for those steps.

In both cases, compare the fitted signal with the measurements.
[Inspecting the differences](user_documentation/fit.md) helps you decide
whether to revisit the model.

## Where to go next

- **I want to write my own script.** [Install pyglotaran](installation.md#install-pyglotaran-for-your-own-scripts)
  and [fit a model from files](quickstart.md#try-the-same-fit-from-files).
- **I want to work in a notebook.** [Install the plotting tools](installation.md#add-plotting-and-jupyterlab)
  and follow the {doc}`notebook tutorial <notebooks/getting_started/getting_started>`.
- **I have measurements.** [Prepare your data](user_documentation/data.md),
  then follow the [guides](user_documentation/index.md) to fit a model.
  See [worked examples with measured data](https://github.com/glotaran/pyglotaran-examples).
- **I have several measurements of the same sample.** [Fit the datasets together](user_documentation/multiple_datasets.md).
- **I have a 0.7 analysis.** [Migrate the model, script and results](migrating_from_0_7.md).
- **I want to repeat or share an analysis.** [Record and export fits](user_documentation/project.md).
- **I need a particular function or file format.** Look it up in the
  [reference](reference/index.md).

## Help and citation

Ask a question on [GitHub](https://github.com/glotaran/pyglotaran/issues),
[Discord](https://discord.gg/KfnEYRSTJx) or the
[mailing list](https://groups.google.com/forum/#!forum/glotaran).
Before planning a study, read the
[usage notice for scientists](https://github.com/glotaran/pyglotaran/blob/main/NOTICE.md#usage-notice-for-scientists).

If you use pyglotaran in your research, please cite
[the paper describing pyglotaran](https://doi.org/10.1007/s43630-023-00460-y).
Looking for the Java interface to TIMP? See
[Glotaran](https://github.com/glotaran/glotaran-legacy).

```{toctree}
:hidden:
:maxdepth: 2

get_started
user_documentation/index
reference/index
dev_docs/index
authors
```
