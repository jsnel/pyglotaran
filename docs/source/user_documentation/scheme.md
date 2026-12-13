# Write a scheme

In the [Quickstart](../quickstart.md), two excited states decay independently.
What if the first state turns into the second? Now the second population
can **rise** before it decays. A scheme lets you describe that sequence
and test it against a measurement.

Download {download}`target_model.py <../examples/target_model.py>` and run
`uv run target_model.py`. It simulates a pulse, transfer from `s1` to `s2`
and decay of `s2`. It then fits the rates and the timing of the pulse.

## A sequential model with an instrument response function

Start with a sketch of the process you expect.

```text
pulse → s1 → s2 → loss
```

The pulse populates `s1`. Each transition after that has its own rate.
Here is the complete scheme used for the **fit**. You could save it as
`scheme.yml` and read it with `load_scheme("scheme.yml")`. The example
script builds the same scheme in memory.

```yaml
library:
  sequential:
    type: kinetic
    rates:
      (s2, s1): rates.1
      (s2, s2): rates.2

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
              s1: 1
```

YAML uses spaces to show which lines belong together. The two sections
at the left margin answer different questions.

- **What can happen?** The `library` contains a kinetic element named
  `sequential`. It defines the two transitions. The names `rates.1` and
  `rates.2` point to [parameters](parameters.md) that hold the starting values.
- **Which measurement does it describe?** Under `experiments`, the dataset
  `my_data` uses `sequential`. Its `activations` describe how the pulse
  starts the process. Only `s1` gets a direct input.

## Kinetic element

The key to reading the rate entries is their order. In `(to, from)`
the **source comes second**. When the two names are the same, population
leaves the model.

| Entry | Physical meaning |
| --- | --- |
| `(s2, s1): rates.1` | Population moves from `s1` to `s2`. |
| `(s2, s2): rates.2` | Population leaves `s2` without entering another modelled state. |

**Try a change on paper.** Replace `(s2, s1)` with `(s1, s1)`.
How would population reach `s2`? It couldn't, because the pulse only
populates `s1`. To describe two independent decays like the Quickstart
you also need to excite both states.

Here are three possible elements for a `library`. Choose the one that
matches the paths you want to test.

```yaml
library:
  parallel:  # Both states decay independently.
    type: kinetic
    rates:
      (s1, s1): rates.1
      (s2, s2): rates.2

  sequential:  # s1 feeds s2, s2 feeds s3, then s3 decays.
    type: kinetic
    rates:
      (s2, s1): rates.1
      (s3, s2): rates.2
      (s3, s3): rates.3

  branched:  # Population in s1 can take either path.
    type: kinetic
    rates:
      (s2, s1): rates.1
      (s3, s1): rates.2
      (s2, s2): rates.3
      (s3, s3): rates.4
```

A rate can also be a fixed number. To reuse rates from another kinetic
element, put `extends: [other]` on the new element, where `other` is the
name of the original. You can then add or replace individual rates.

## Activations

An instrument takes a finite time to respond to a short pulse. A very
fast change in the sample can therefore appear spread out in time.
The **instrument response function** (IRF) describes that spread.

In this example, `irf.center` sets the time of the peak. The Gaussian
width `irf.width` is its standard deviation in the same units as time.
The entry `s1: 1` sets the relative input to `s1`. A compartment omitted
from `compartments` gets no direct input from this pulse.

| Type | When to use it | Fields |
| --- | --- | --- |
| `instant` | Treat the excitation as instantaneous at time zero. | `compartments` |
| `gaussian` | Describe one pulse with a bell-shaped response. | `compartments`, `center`, `width` |
| `multi-gaussian` | Represent a response as a sum of Gaussians. | `compartments`, lists for `center` and `width`, optional `scale` |

For a response that changes with wavelength, see `dispersion_center`,
`center_dispersion_coefficients` and `width_dispersion_coefficients`.
Gaussian activations also support a time `shift` and a streak camera
`backsweep`.

## Check the fit

To make the data, the script gives `s1` and `s2` spectra with peaks at
620 and 660 nm. It sets `global_elements: [spectra]` for this simulation.
For the fit, it leaves out those spectral shapes. This gives the fit a
chance to recover both peaks from the data.

Here are the starting values and the call that runs the fit.

```{literalinclude} ../examples/target_model.py
:language: python
:start-after: scheme = load_scheme(MODEL.format
:end-before: print("termination:"
```

The script prints

```text
termination: `ftol` termination condition is satisfied.
rates.1 = 2.0001 +/- 0.0046
rates.2 = 0.1000 +/- 0.0001
irf.center = 0.4996 +/- 0.0004
irf.width = 0.0993 +/- 0.0006
species associated spectra: {'spectral': 35, 'compartment': 2}
spectral maxima: {'s1': 620.0, 's2': 660.0}
```

Compare these with the simulated rates of 2.0 and 0.1 per picosecond
and the response centred at 0.5 ps with a width of 0.1 ps.
The last line locates the peak of each fitted spectrum. Recovering the
expected values is a check on this simulation. With measured data,
different physical models can sometimes fit equally well.

## Other elements

| Element type | What it describes | What to specify |
| --- | --- | --- |
| `spectral` | Spectra along the `spectral` axis | `shapes` of type `gaussian`, `skewed-gaussian`, `one` or `zero` |
| `baseline` | A constant offset | `dimension` |
| `coherent-artifact` | A feature around the pulse | `order`, `width` and dataset `activations` |
| `damped-oscillation` | Oscillations that die away | `oscillations` with `frequency` and `rate`, and dataset `activations` |
| `pfid` | Perturbed free induction decay | `oscillations` with `frequency` and `rate`, and a single `activation` of type `multi-gaussian` with lists for `center` and `width` |
| `clp-guide` | A known spectrum that guides the fit | `target` and `dimension` |

All entries in a dataset's `elements` must describe the same dimension.
The kinetic, coherent-artifact, damped-oscillation and pfid elements use
`time` by default. A baseline or clp-guide needs an explicit `dimension`,
such as `dimension: time` alongside a kinetic element. The `global_elements`
describe the other axis. See [analyses of measured data](https://github.com/glotaran/pyglotaran-examples)
for examples.

## Residual function

Set `residual_function` on the **experiment**. In 0.8.0 the loader accepts
the setting on a dataset, but the fit ignores it there.

- `variable_projection`, the default, allows positive and negative amplitudes.
- `non_negative_least_squares` keeps estimated amplitudes at or above zero.
  Values calculated from a [relation](constraints.md#non-negative-amplitudes)
  can still be negative.

## Completion and validation in an editor

You can give your editor a list of the fields and types in your installation
by writing a JSON Schema.

```python
from glotaran.utils.json_schema import create_model_scheme_json_schema

create_model_scheme_json_schema("schema.json")
```

Save the schema next to `scheme.yml`. In a YAML-aware editor such as VS Code
with the YAML extension, add this comment to the top of the scheme.

```yaml
# yaml-language-server: $schema=schema.json
```

The editor checks names and types. Use `load_scheme` as well. It can catch
missing element definitions and required fields such as `activations`.
Finally, [try a dry run](fit.md#a-dry-run) with your data and parameters.
A missing parameter raises `ParameterNotFoundError` at this stage.
An empty `activations: {}` on a kinetic dataset raises `GlotaranModelIssues`.
