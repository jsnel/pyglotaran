# Which files and models can I use?

If a colleague sends an `.sdt` file, can pyglotaran read it? Can you save
a processed copy in the same format? A **plugin** adds support for a file
format or a model element. pyglotaran 0.8.0 includes several plugins and
loads them when you import the package.

## Built-in plugins

Most of the time you just call [`load_dataset`](data.md) or
[`load_scheme`](scheme.md). The file extension usually tells pyglotaran
which plugin to use.

| What you have | Built-in support |
| --- | --- |
| A measurement | Read and write NetCDF (`nc`) and Glotaran ASCII (`ascii`). Read SDT (`sdt`). |
| A parameter table | Read and write `csv`, `tsv`, `xlsx` and `ods`. |
| A YAML file | Read and write schemes and results. Read parameters. |

The CSV plugin reads **parameter tables**. To turn a CSV measurement
into a dataset, follow the [data guide](data.md).

### Check your installation

Run these commands in the Python environment you use for your analysis.

```python
from glotaran.io import data_io_plugin_table, project_io_plugin_table

print(data_io_plugin_table())
print(project_io_plugin_table())
```

The first table covers measurement files. The second covers parameters,
schemes and results. A `*` means the operation is supported. A `/` means
it is unavailable. For `sdt` you should see `*` under `load_dataset` and
`/` under `save_dataset`. You can save the processed data as NetCDF.

For help with the arguments of a reader, ask for that format and method.

```python
from glotaran.io import show_data_io_method_help

show_data_io_method_help("sdt", "load_dataset")
```

For example, the SDT reader accepts an `index` if your file lacks
wavelength coordinates. Check the units against your instrument settings.

### Model elements

In 0.8.0, compose a [scheme](scheme.md) from elements such as `kinetic`
and `spectral`. To list the element types available in this environment,
use the element registry. Its function still has `model` in its name.

```python
from glotaran.plugin_system.element_registration import model_plugin_table

print(model_plugin_table(plugin_names=True))
```

Use the short type name, for example `type: kinetic`, in the scheme.
If you are converting a 0.7 model, see the [migration guide](../migrating_from_0_7.md).

## Reproducibility and plugins

Two installed plugins can ask for the same short name. If you see a
conflict warning, list the full names and choose which plugin to use
**before loading the data**. For example, to select the built-in SDT
reader, run this after importing `data_io_plugin_table` above.

```python
from glotaran.io import set_data_plugin

print(data_io_plugin_table(plugin_names=True, full_names=True))
set_data_plugin("sdt", "glotaran.builtin.io.sdt.sdt_file_reader.SdtDataIo_sdt")
```

`plugin_names=True` adds a column identifying the implementation.
`full_names=True` also lists registrations under their complete names.
Copy the full name from the table in your environment.

For a scheme, result or parameter format, use `project_io_plugin_table`
and `set_project_plugin` from `glotaran.io`. For an element, use
`model_plugin_table` and `set_model_plugin` from
`glotaran.plugin_system.element_registration`. Keep the selection in your
analysis script and record the plugin versions so a colleague can repeat it.
