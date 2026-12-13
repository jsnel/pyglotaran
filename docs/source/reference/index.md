# Reference

Use the [Python API and file formats](public_api.md) to look up a name,
a setting or a file in pyglotaran 0.8.0. If you want to run a complete
analysis first, start with the [Quickstart](../quickstart.md).

## Find a function or setting

- [Read and write files](public_api.md#reading-and-writing) or
  [check which formats are installed](../user_documentation/using_plugins.md).
- [Set up a fit](public_api.md#scheme-and-fit), [choose which parameters can vary](public_api.md#parameters)
  or [simulate a measurement](public_api.md#simulation).
- [Find a fitted value, statistic or array](public_api.md#results) and
  [interpret why the fit stopped](../user_documentation/fit.md).
- [Look up an exception or warning](public_api.md#errors-and-warnings).
- [Record, compare and export fits](public_api.md#projects).

## Check a file

| What you have | Where to look |
| --- | --- |
| A signal and its axes | [Data layout](public_api.md#data) and [measurement files](public_api.md#data-files) |
| A model in YAML | [Scheme file](public_api.md#scheme-file) and [editor validation](public_api.md#json-schema-of-the-scheme) |
| Starting guesses or fitted values | [Parameter files](public_api.md#parameter-files) |
| A saved analysis | [Result folder](public_api.md#result-folder) or [project folder](public_api.md#project-folder) |

For a change between releases, see the [changelog](../changelog.md) or
[migration from 0.7](../migrating_from_0_7.md). For individual Python
classes and methods, browse the [generated module documentation](../dev_docs/api_documentation.md).

## Files for editors and other tools

Download the {download}`scheme schema (JSON) <../_static/scheme.schema.json>`
for your editor. The site also serves it at `_static/scheme.schema.json`.
If you use extra element plugins, [generate a schema from your installation](public_api.md#json-schema-of-the-scheme).

Two text files are available at the root of each documentation version.
`llms.txt` links to the source pages. `llms-full.txt` combines their
text with the example scripts and the YAML files used in the tutorial
and migration guide. The notebooks and generated module documentation
are excluded.

```{toctree}
:hidden:
:maxdepth: 1

public_api
../changelog
```
