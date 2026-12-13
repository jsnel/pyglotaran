(prerequisites)=
# Installation

Choose what you want to run. The [Quickstart](quickstart.md) needs just
**uv**. For your own scripts, create a Python environment below. For the
[notebook tutorial](get_started.md#work-through-a-notebook), add the plotting
tools to that environment.

These instructions use pyglotaran **0.8.0** with Python **3.13 or 3.14**.
In Python you import the package as `glotaran`.

(recommended-installation-method-using-uv)=
## Run a downloaded example

[Install uv](https://docs.astral.sh/uv/getting-started/installation/),
then open a new terminal. On Windows you can use PowerShell. On macOS
or Linux use Terminal. Type the following command and press Enter.

```shell
uv --version
```

If you see a version number, you're ready. Download
{download}`fit_and_reload.py <examples/fit_and_reload.py>` to an empty
folder, open a terminal **in that folder** and run

```shell
uv run fit_and_reload.py
```

uv reads the Python version range and package requirement at the top
of the script and sets up an isolated environment for it.
[Compare the output with the Quickstart](quickstart.md#run-the-script).

## Install pyglotaran for your own scripts

In a new folder for your analysis, run these two commands once.

```shell
uv venv --python 3.14
uv pip install --python .venv "pyglotaran==0.8.0"
```

The first command creates a folder called `.venv` containing a private
Python environment. The second installs pyglotaran into that environment.
You can use its Python directly without activating it.

**Windows (PowerShell or Command Prompt)**

```powershell
.\.venv\Scripts\python.exe -c "import glotaran; print(glotaran.__version__)"
```

**macOS or Linux**

```shell
.venv/bin/python -c "import glotaran; print(glotaran.__version__)"
```

You should see `0.8.0`. To run your own script, replace `-c` and the
quoted command after it with the file name, for example `analysis.py`.
In an editor, select this same Python as the interpreter.

## Add plotting and JupyterLab

For the {doc}`notebook tutorial <notebooks/getting_started/getting_started>`,
first create the environment above. Install [Git](https://git-scm.com/downloads)
if you don't already have it. Run the following in the same folder.

```shell
uv pip install --python .venv "pyglotaran==0.8.0" "git+https://github.com/glotaran/pyglotaran-extras.git@82244d742db9de5dc8a7f009c59d454ece8fb073" jupyterlab
```

The long identifier selects the [revision of pyglotaran-extras](https://github.com/glotaran/pyglotaran-extras/commit/82244d742db9de5dc8a7f009c59d454ece8fb073)
tested with this tutorial. The 0.7.5 release of the plotting package
expects the older result format and lacks the `convert` function used here.

Save {download}`getting_started.ipynb <notebooks/getting_started/getting_started.ipynb>`
in your analysis folder. Start JupyterLab there using the command for
your system. When it opens in your browser, double-click the notebook
and run the first cell with **Shift+Enter**.

**Windows**

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

**macOS or Linux**

```shell
.venv/bin/python -m jupyterlab
```

## If something goes wrong

- **`uv` is unknown.** Reopen the terminal after installation and try
  `uv --version` again.
- **Python can't find the script.** Check that the terminal is in the
  folder containing the downloaded `.py` file. Use `dir` on Windows
  or `ls` on macOS and Linux to list the files.
- **`ModuleNotFoundError` in a notebook.** Run `import sys` followed by
  `print(sys.executable)` in a cell. Check that the path points into
  `.venv` in your analysis folder. If it doesn't, choose the matching
  kernel in JupyterLab.
- **Python can't import `pyglotaran_extras.compat`.** Check the notebook
  environment, install the plotting revision above and restart the kernel.

## From sources

For an editable installation of the development version, follow the
[contributor instructions](dev_docs/contributing.md#get-started).
The development branch can differ from 0.8.0.
