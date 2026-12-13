# Draft API policy for 1.0

This is a proposal for maintainers. The scope, guarantees and questions
below are still open. For software that uses pyglotaran today, consult
the [0.8.0 API and file formats](../reference/public_api.md).

## Proposed scope

A starting point for the public interface is the set of imports, arguments
and attributes in the [Python API tables](../reference/public_api.md#python-api),
the [file layouts](../reference/public_api.md#files) and the scheme's
type and field names.

The proposal would keep most implementation details internal. These
include private names, Pydantic `serialize_*` and `validate_*` methods and
the import paths below `glotaran.builtin`. Schemes would identify elements
and activations by `type`. File plugins would use the names exported by
`glotaran.io` in preference to `glotaran.plugin_system`.

Other candidates for internal use are `glotaran.testing` and unlisted
names in `glotaran.optimization`, `glotaran.model`, `glotaran.utils` and
`glotaran.deprecation`. The proposed exceptions include the listed result
and model classes, `create_model_scheme_json_schema` and
`GlotaranApiDeprecationWarning`.

## Proposed stability rules

- Follow [Semantic Versioning](https://semver.org). A breaking change to
  the public API or file formats would require a major version.
- Keep deprecated public names working until the next major version.
  Emit `GlotaranApiDeprecationWarning` and document replacements in the
  changelog.
- Support loading files written by earlier releases in the same 1.x
  series. A minor version could add optional fields, element types or
  arrays. Older releases could still reject files that use new features.
- Allow numerical differences within floating-point tolerance. Record
  the versions of pyglotaran, NumPy and SciPy used for a fit.

## Open before 1.0

### Imports and scope

1. **Import locations.** Which shorter paths should applications rely on?
   Candidates for re-export include `OptimizationResult`, `OptimizerSettings`,
   `OptimizationHistory`, `ExperimentModel`, `DataModel`, `ModelLibrary`,
   `Element`, `RecordReference`, `FitComparison`, the exception classes and
   `create_model_scheme_json_schema`. Potential homes are `glotaran.project`,
   `glotaran.model`, `glotaran.optimization` and `glotaran.io`.
2. **Extent of the public API.** Which other methods of `Parameter` and
   `Parameters` should be supported? Decide whether to include
   `prepare_time_trace_dataset`, `load_datasets`, `get_dataloader`,
   `get_datasaver`, `get_project_io_method` and `show_*_help` from
   `glotaran.io`. Should we provide example data without the fit that
   runs on import in some `glotaran.testing.simulated_data` modules?

### Persisted data

3. **Result format version.** Should `result.yml` carry a schema version
   independent of `optimization_info.glotaran_version`?
4. **Unnamed arrays.** Should `fitted_data.nc`, `clp.nc` and `matrix.nc`
   have stable variable names in place of xarray's placeholder?
5. **Missing values.** How should parameter tables encode a missing
   expression or standard error, currently written as `None`?
6. **Covariance matrix.** Should saving preserve enough information
   to recover parameter correlations?
7. **Names.** Should we standardise the use of hyphens and underscores
   in `coherent-artifact`, `multi-gaussian` and `equal_area`? How could
   we correct `reciproke_global_axis` while keeping old schemes readable?

### Diagnostics and applications

8. **Errors.** Should the errors share a base class? Should model issues
   carry a code and a location? Decide how to handle built-in exceptions
   for malformed input and whether to use `GlotaranDefinitionError`.
9. **Silently ignored inputs.** Should the loader reject unknown keys and
   parameter options? What about unused datasets, `residual_function` on
   a dataset or amplitude rules alongside `global_elements`?
10. **Fit outcome.** How should applications distinguish convergence, a
    limit, a dry run and failure without parsing SciPy messages? Project
    records currently expose `summary.converged` separately.
11. **Progress and cancellation.** Could callbacks replace parsing
    printed iteration tables and redirecting process-wide `sys.stdout`?
    How could clients cancel a fit without `KeyboardInterrupt`?
12. **Command line.** Should clients in other languages have an interface
    in addition to invoking a Python script?

### Reading, checking and writing

13. **Parameters as YAML.** Should saving support the YAML parameter
    format that loading already accepts?
14. **Validation before a fit.** Could one operation check a scheme, its
    parameters and the data together? A dry run evaluates the model and
    can stop at the first problem. In particular, consider how to report
    non-finite measurements during fixed-parameter fits and dry runs.
15. **JSON Schema and loader.** How should the schema and the loader agree
    about top-level keys, references to elements and parameters, and
    dataset fields that depend on the selected elements?
16. **Saving options.** Should a loaded fit use `fitted_data.nc` when
    residuals are missing? How should saving handle input data supplied
    in memory and input paths outside the result folder?
