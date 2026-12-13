# Get started

Choose the route that fits how you like to work. Both examples use simulated
data, so you can start without a measurement file.

## Run one script

The [Quickstart](quickstart.md) walks you through fitting two independent
decays. Download one file and run it with [uv](installation.md). The script
saves the result and opens it again. You can compare the numbers on screen
with the ones in the guide.

## Work through a notebook

Why does a signal keep growing after the pulse has passed? Follow the
{doc}`notebook tutorial <notebooks/getting_started/getting_started>`
to see how one excited state can feed the next.

1. [Install the plotting tools and JupyterLab](installation.md#add-plotting-and-jupyterlab).
2. Save {download}`getting_started.ipynb <notebooks/getting_started/getting_started.ipynb>`
   in your analysis folder. It makes its own data and includes the model.
3. Open it in JupyterLab and press **Shift+Enter** to run each cell.

If you prefer to edit the model in a text editor, you can also download
the {download}`scheme <notebooks/getting_started/my_project/models/my_scheme.yaml>`
and the {download}`starting parameters <notebooks/getting_started/my_project/parameters/my_parameters.yaml>`.
Load them with `load_scheme("my_scheme.yaml")` and
`load_parameters("my_parameters.yaml")` in place of the two YAML strings
for the fit. Keep the known simulation values unchanged.

## Bring an existing analysis

If your analysis uses pyglotaran 0.7, start with the
[migration guide](migrating_from_0_7.md). It shows which model settings
to check before comparing your old and new results.

```{toctree}
:hidden:
:maxdepth: 1

quickstart
installation
notebooks/getting_started/getting_started
migrating_from_0_7
```
