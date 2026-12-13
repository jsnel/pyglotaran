# Run a fit and judge the outcome

Can a single decay explain both bands in the [Quickstart](../quickstart.md)?
Try it. Download {download}`fit_outcome.py <../examples/fit_outcome.py>` and
run `uv run fit_outcome.py`. The script makes the same measurement and
fits it twice, first with two decays and then with one.

```{literalinclude} ../examples/fit_outcome.py
:language: python
:start-at: datasets = {"my_data": dataset}
:end-before: report("Two decays"
```

The key `my_data` connects the data to its label in each scheme. The two
calls return separate results. To see why the first fit stopped, look at
`two.optimization_info.termination_reason`.

## What to check after a fit

**Did the optimizer converge?** Both fits report `ftol`. This means the
optimizer found very little further improvement in the sum of squared
residuals. Both fits converged. Now look at what each model predicts.

```{figure} ../images/png/fit_one_or_two.png
:alt: At 630 nm the one-decay fit starts too low and then stays too high. The two-decay fit follows the data and its residuals scatter around zero.
:width: 100%

One column of the measurement, at 630 nm. The top panel shows the signal in
arbitrary units. The lower panel shows what is left after subtracting each
fit from the data.
```

**Do the residuals look random?** At time zero, the dashed curve falls
short of the data by about 0.65. By 5 ps, it is too high by about 0.14.
The one-decay model has to use the same rate at all wavelengths. It cannot
follow both the fast decay at 630 nm and the slow one at 670 nm.

**How big are the errors?** The script adds noise with a standard deviation
of 0.01. The root mean square error (RMSE) across all wavelengths is 0.0622
with one decay and 0.0100 with two. The second model brings the residuals
down to the noise level.

With real measurements, [plot the residuals](plotting.md) across the whole
dataset. A pattern could come from a missing process, an incorrect time
zero or an instrumental effect. Check these possibilities before adding
another decay. If you use weights or penalties, the overall RMSE also
reflects those choices.

### How certain are the rates?

Read the fitted values and their estimated standard errors together.

```python
rate = two.optimized_parameters.get("rates.2")
print(rate.value, rate.standard_error)
```

Here the slow rate is about 0.0995 per picosecond and its standard error is
about 0.0002 per picosecond. That estimate assumes the model is suitable.
Even the one-decay fit gives a small standard error for its single rate.

- If the error is large compared with the value, try other starting values.
  See whether different rates describe the data equally well.
- If a value ends up close to a bound, check the units and your reason for
  [choosing that bound](parameters.md). The bound may limit the fit.
- With `non-negative: true` the optimizer fits the **logarithm** of the
  value. For small errors, multiply `value` by `standard_error` to estimate
  the uncertainty in the original units. Here a log error of 0.0022 would
  give about 0.0995 × 0.0022 ≈ 0.0002 per picosecond.

## How a fit can end

**Read both `success` and `termination_reason`.** In 0.8.0, `success` can
be `True` even when the optimizer ran out of steps. The remaining examples
in the script show how to recognise the different outcomes.

| What happened | `success` | What to look for |
| --- | --- | --- |
| Converged | `True` | Little change in the error (`ftol`), a small step (`xtol`) or a small gradient (`gtol`). |
| Reached the evaluation limit | `True` | The message mentions the maximum number of function evaluations. |
| No parameters free to vary | `True` | `No free parameters to optimize.` Check the `vary` flags. |
| Evaluated the starting point | `False` | `Dry run.` |
| Optimization failed | `False` | An error message. Check the warning too. |

Here is the complete output. Exact counts and messages can vary with SciPy.

```text
Two decays: converged
  success=True, evaluations=5, RMSE=0.0100
  `ftol` termination condition is satisfied.
One decay: converged
  success=True, evaluations=8, RMSE=0.0622
  `ftol` termination condition is satisfied.
Two evaluations: stopped at the evaluation limit
  success=True, evaluations=2, RMSE=0.0115
  The maximum number of function evaluations is exceeded.
Dry run: evaluated only
  success=False, evaluations=1, RMSE=0.0433
  Dry run.
Fixed rates: evaluated only, all rates fixed
  success=True, evaluations=1, RMSE=0.0433
  No free parameters to optimize.
Start outside the bounds: failed
  success=False, evaluations=0, RMSE=none
  Initial guess is outside of provided bounds
  warnings: ['Optimization failed:']
  with raise_exception=True: ValueError
```

**Try it.** The third fit stops after two evaluations. Continue from the
rates it found by adding these lines to the script. Does the error get
closer to 0.0100?

```python
continued = scheme.optimize(limited.optimized_parameters, datasets, verbose=False)
report("Continued fit", continued)
```

You can also increase `maximum_number_function_evaluations` in the original
call. Give the fit more time only after checking the starting values and
the model.

## A dry run

```{literalinclude} ../examples/fit_outcome.py
:language: python
:start-at: trial = scheme.optimize
:end-before: report("Dry run"
```

A dry run evaluates the model once. The starting rates stay fixed while
pyglotaran finds the amplitudes for those rates. You can already
[inspect the fitted data and residuals](results.md) before committing to
a long optimization.

**Check your understanding.** Why do the dry run and the fixed-rate fit
give the same RMSE? Both evaluate the same two rates, 1.0 and 0.05, once.
The difference in `success` tells you how you asked for that evaluation.

## Output and running fits from an application

The final example starts a rate at 1.0 with a maximum of 0.5. By default,
pyglotaran warns about the optimizer error and returns a failed result if
it can still evaluate the model. Use `raise_exception=True` to raise the
optimizer error immediately.

Some errors always raise an exception. These include missing inputs such
as a dataset or parameter and errors that prevent evaluation after a
failure. For example, a NaN in the data can cause `non_negative_least_squares`
to raise `ValueError`. See the [exceptions](../reference/public_api.md#errors-and-warnings)
and [fit options](../reference/public_api.md#scheme-and-fit).

The default `verbose=True` shows an iteration table. Use `verbose=False` to
hide it. `scheme.optimize` blocks until the fit ends and temporarily
replaces `sys.stdout` for the process. Use a separate process if an
application needs to cancel a fit or enforce a timeout.
