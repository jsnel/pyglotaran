# Fit several datasets together

Suppose you measure a sample twice. One scan covers the first 5 ps in
detail. The other follows the decay for 40 ps, but the signal is only half
as strong. How can you use both scans to estimate the rates?

First decide **what the measurements should share**. In the example below,
both scans use the same two rates. You still have a choice about the
spectra.

| What you expect | How to set up the scheme |
| --- | --- |
| The same spectra, possibly with a change in signal strength | Put both datasets in one experiment. Fit a scale factor if needed. |
| Different spectral shapes, with the same decay rates | Put each dataset in its own experiment. Reuse the rate labels. |
| Different rates too | Give the different rates their own parameter labels in the library. |

Download {download}`two_datasets.py <../examples/two_datasets.py>` and run
`uv run two_datasets.py`. It simulates both scans and fits them together.
The script uses the same [two independent decays](../quickstart.md) in
each scan.

## Datasets in one experiment

The short scan gives us more points early in the decay. The long scan
helps us follow the slower process.

```{literalinclude} ../examples/two_datasets.py
:language: python
:start-at: datasets = {
:end-before: scheme = load_scheme
```

Here is the `experiments` section of the scheme. Both datasets use the
`decay` element and therefore the same `rates.1` and `rates.2`. Grouping
them in one experiment also links the amplitudes for matching states at
matching wavelengths.

```yaml
experiments:
  my_experiment:
    scale:
      long: scale.long
    datasets:
      short:
        elements: [decay]
        activations:
          excitation:
            type: instant
            compartments: {s1: 1, s2: 1}
      long:
        elements: [decay]
        activations:
          excitation:
            type: instant
            compartments: {s1: 1, s2: 1}
```

For example, the fit finds a **single** amplitude for `s1` at 630 nm.
It uses this value to predict both scans. The `scale` entry lets it
multiply the prediction for the long scan by a single factor at every
wavelength.

## Scale

A dataset omitted from `scale` has a factor of 1. Here `short` provides
the reference. We start `scale.long` at 1 and let the fit estimate it.
If the long scan really is half as strong, what value should we get?

```text
termination: `ftol` termination condition is satisfied.
rates.1 = 0.5971 +/- 0.0028
rates.2 = 0.0995 +/- 0.0004
scale.long = 0.4997 +/- 0.0009
short: root mean square error 0.0099
long: root mean square error 0.0100
same spectra in both datasets: True
```

The fit recovers the factor of 0.5 and both simulated rates, 0.6 and 0.1
per picosecond. Each dataset has its own entry in
`result.optimization_results`, with its own residuals. Both errors are close
to the noise level of 0.01.

**Try removing the scale.** Delete the `scale:` and `long: scale.long`
lines from the scheme in the script. Now the fit has to predict the same
signal strength in both scans. The overall RMSE rises to 0.0541 and the
slow rate shifts from 0.0995 to 0.1775. An incorrect assumption about
brightness can change the lifetime you infer.

## Datasets in separate experiments

If a change in brightness alone cannot explain the difference, let the
two scans have independent spectra. Replace the entire `experiments`
section above with this one. Keep the same `library`.

```yaml
experiments:
  first:
    datasets:
      short:
        elements: [decay]
        activations:
          excitation:
            type: instant
            compartments: {s1: 1, s2: 1}
  second:
    datasets:
      long:
        elements: [decay]
        activations:
          excitation:
            type: instant
            compartments: {s1: 1, s2: 1}
```

Run the script again. Both experiments still use `rates.1` and `rates.2`.
The fit finds 0.5987 and 0.0997 per picosecond. This time the last line
reads `False`. The peaks for `long` are about half as high as those for
`short`. Each spectrum can change shape as well as size.

In both variations the unused `scale.long` starting value can be removed
from the parameters. Each dataset label must be unique across the scheme.
A dataset with `global_elements` needs its own experiment in 0.8.0.

## Global dimensions that differ

In this example, the **global dimension** is wavelength. The amplitudes
fitted at each wavelength are called *conditionally linear parameters*
(CLPs). When the rates are fixed, finding those amplitudes is a linear fit.

In one experiment the fit links matching amplitude labels where the
global coordinates agree. By default, 630 nm and 630.1 nm count as
different wavelengths. Check the units before linking datasets. The
matching uses the numbers on the axes.

Two settings on the experiment control matching.

- `clp_link_tolerance` is the largest allowed distance, in the units of
  the axis. The default is 0.
- `clp_link_method` selects the closest available coordinate. The default
  `nearest` looks on both sides. `backward` looks at or below the new
  coordinate and `forward` at or above it.

For instance, with `clp_link_tolerance: 0.2` and `nearest`, a point at
630.1 nm in the second scan can match 630 nm in the first. Keep the
tolerance small enough that two points in one scan never map to the
same point.

For other ways to use prior knowledge about spectra, see
[constraints, relations and penalties](constraints.md).
