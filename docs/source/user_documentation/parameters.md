# Choose parameters

If a signal drops to about 37% of its initial value in 10 ps, a good first
guess for a single decay rate is 1 / 10 ps = 0.1 per picosecond. The fit
can improve that guess. If you measured the timing of the pulse separately,
you might want to keep it fixed.

A **parameter** gives a number a name and tells the fit whether it can
change. Download {download}`parameters.py <../examples/parameters.py>` and
run `uv run parameters.py` to try the options below. It writes
`parameters_example.csv` in the current folder, replacing any previous copy.

## Define parameters

The script reads this YAML text directly. You can also save the text between
the triple quotes as `parameters.yml` and call `load_parameters("parameters.yml")`.

```{literalinclude} ../examples/parameters.py
:language: python
:start-at: from glotaran.io import load_parameters
:end-before: print(parameters.to_dataframe
```

Read one entry at a time.

- `fast` starts at 2.0. The optimizer can change it down to a minimum of 0.
- `center` stays at 0.5 because `vary: false` fixes it.
- `width` starts at 0.1 and can move between 0.01 and 1.
- `total` follows the sum of the two rates. The expression replaces the
  placeholder 0 with 2.1 when the parameters load. The calculation is optional. It shows how one parameter
  can depend on two others.

## Labels

Use the group name and the entry name together in the scheme.
For example, `irf.width` means `width` in the `irf` group. Without an
entry name, pyglotaran uses the position in the list, starting at **1**.
That's why `amplitudes.2` starts at 0.5.

The [sequential scheme](scheme.md) uses `rates.1` and `rates.2`. If you
use the named rates above, change those two entries in the scheme to
`rates.fast` and `rates.slow`. The fit uses the parameters it needs and
ignores unused entries.

Labels can contain ASCII letters, digits, underscores and dots. Some names
are reserved, including `parameters` and `iteration`.

## Options

| YAML option | What it does | Default |
| --- | --- | --- |
| `vary` | Let the fit adjust the value. | `true` |
| `min`, `max` | Set lower and upper bounds. Start inside these bounds. | Unbounded |
| `non-negative` | Fit the logarithm of the value. Use a positive starting value. | `false` |
| `expr` | Compute the value from other parameters. Write `$` before each label. | None |
| `standard-error` | Store a previous estimate of uncertainty. This does not constrain the fit. | Unknown |

In 0.8.0 you can also spell these options `minimum`, `maximum`,
`non_negative`, `expression` and `standard_error`.
For an explanation of errors on a logarithmic scale, see
[What to check after a fit](fit.md#what-to-check-after-a-fit).

To give a whole group the same setting, put a mapping at the end of the list.

```yaml
rates:
  - [fast, 2.0]
  - [slow, 0.1]
  - {non-negative: true}
```

:::{warning}
A typo can silently change your fit. For example, `{vari: false}` leaves
the parameter free. Check the `vary` column before starting a long fit.
:::

## Parameters in code

```{literalinclude} ../examples/parameters.py
:language: python
:start-at: print(parameters.to_dataframe
:end-before: "# A table file"
```

`get` returns one parameter. `to_dataframe` lets you inspect them all.
When you change a value yourself, call `update_parameter_expression()` to
refresh any calculations that depend on it. During a fit, pyglotaran does
this for you.

**Predict the result.** After changing `rates.fast` to 3.0, what should
`rates.total` be? Check the last line after saving and reopening the file.

## Files

```{literalinclude} ../examples/parameters.py
:language: python
:start-at: save_parameters(parameters
```

The first table shows the original values. The last three lines come from
the saved file.

```text
       label  value  vary
  rates.fast    2.0  True
  rates.slow    0.1  True
 rates.total    2.1 False
  irf.center    0.5 False
   irf.width    0.1  True
amplitudes.1    1.0  True
amplitudes.2    0.5  True
irf.width: 0.1 0.01 1.0 True
rates.fast: 3.0
amplitudes.2 varies: False
rates.total: 3.1 = $rates.fast + $rates.slow
```

The total changed to 3.1 even though its `vary` flag is `False`. The
optimizer cannot adjust a calculated parameter independently.

You can **read** YAML (`.yml` or `.yaml`) and **read and write** tables
(`.csv`, `.tsv`, `.xlsx` or `.ods`). Each table row needs a `label` and
a `value`. Optional columns are `standard_error`, `expression`, `minimum`,
`maximum`, `non_negative` and `vary`.

When you [run a fit](fit.md), `scheme.optimize` works on a copy of the
starting parameters. To start another fit from the estimates, use
`result.optimized_parameters`. You can save them with `save_parameters`
just like the starting values.
