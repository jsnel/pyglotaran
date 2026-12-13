# Constraints, relations and penalties

Suppose an independent measurement tells you that state `s1` produces no
signal above 660 nm. If you fit an amplitude at every wavelength anyway,
noise can give you a small peak there. How do you tell pyglotaran what
you already know?

| What you know | What to use | Where to put it |
| --- | --- | --- |
| A signal must be zero in a certain range. | A constraint | `clp_constraints` on the element |
| One spectrum must be a multiple of another in a range. | A relation | `clp_relations` on the experiment |
| You expect a particular ratio of the two spectral areas. | A penalty | `clp_penalties` on the experiment |

The first two rules hold exactly. A penalty lets the fit trade a departure
from the rule against a better match to the measurements.

## Example

Download {download}`constraints.py <../examples/constraints.py>` and run
`uv run constraints.py`. It simulates two decays and fits the same noisy
data four times. First it fits the spectra freely. Then it adds **one
rule at a time**. Each pair of lines compares the free fit with one rule.

```text
Largest absolute s1 amplitude above 660 nm
  free: 0.0202
  zero: 0.0000
Range of s2 / s1 from 600 to 612 nm
  free: -0.870 to 1.733
  relation: 0.500 to 0.500
Area of s1 / area of s2 (target 0.9889)
  free: 0.98994
  penalty: 0.98956
```

The `clp` in the field names stands for *conditionally linear parameter*.
In this example, once you choose the rates, the fit can find each
spectrum's amplitudes by solving a linear problem.

:::{important}
These rules apply to free amplitudes. If a dataset uses `global_elements`
to model the spectra explicitly, 0.8.0 ignores these rules for that
dataset without a warning.
:::

## Set part of a spectrum to zero

Add this fragment under `library → decay`, alongside `rates`.

```yaml
clp_constraints:
  - type: zero
    target: s1
    interval: [661, 700]
```

The largest absolute amplitude of `s1` above 660 nm drops from 0.0202 to
zero. Only the contribution of `s1` vanishes. The other state can still
produce a signal there.

The bounds include both endpoints and use the units of the global axis,
here nanometres. You can give a list of intervals. Use `type: only` to
allow a signal **inside** the intervals and set it to zero outside them.

## Link two spectra with a relation

Add this fragment under `experiments → my_experiment`, alongside `datasets`.

```yaml
clp_relations:
  - source: s1
    target: s2
    parameter: 0.5
    interval: [600, 612]
```

At every measured wavelength from 600 to 612 nm the fit calculates the
target (`s2`) as 0.5 times the source (`s1`). If `s1` is 0.08, `s2` must
be 0.04. A ratio can be very noisy when the denominator is small. That
explains the wide range from −0.870 to 1.733 in the free fit.

Omit `interval` to apply the relation across the whole spectrum. If you
know the spectra are proportional but don't know the factor, replace
`0.5` with a [parameter label](parameters.md) and give it a starting value.

## The equal area penalty

This time, use an approximate rule about a whole spectrum. Add this
fragment under `experiments → my_experiment`.

```yaml
clp_penalties:
  - type: equal_area
    source: s1
    target: s2
    parameter: 0.9889
    weight: 0.1
```

We expect the area of `s1` to be 0.9889 times that of `s2`. The penalty
adds one extra residual to the fit. Take the absolute difference between
the two sides of that statement and multiply it by `weight`.

In 0.8.0 an area is the **sum of amplitudes**. There is no correction for
uneven wavelength spacing. Use `source_intervals` and `target_intervals` to
sum over selected regions, or omit both to use the whole spectra.

**Try it.** Increase `weight` from 0.1 to 1 in the script. The ratio moves
from 0.98956 to about 0.98892, closer to the requested 0.9889. A stronger
penalty gives the assumption more influence. Check that it still fits
the data. For an application, see `ex_spectral_constraints` in
[pyglotaran-examples](https://github.com/glotaran/pyglotaran-examples).

## Non-negative amplitudes

Some signals can only be positive or zero. Others, such as a difference
between two measurements, can have either sign. Check which applies to
your measurement before restricting the fit.

To keep the amplitudes **estimated by the fit** at or above zero, add
this line under the experiment, at the same indentation as `datasets`.

```yaml
residual_function: non_negative_least_squares
```

In 0.8.0 the loader accepts this setting on a dataset, but it only takes
effect on the experiment. A relation computes its target from the source
after the estimation step. With a negative multiplier, that target can
still be negative.
