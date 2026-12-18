![PyPI - Version](https://img.shields.io/pypi/v/damask-parse) ![PyPI - Python Version](https://img.shields.io/pypi/pyversions/damask-parse)

# damask-parse
Input file writers and output file readers for the crystal plasticity code DAMASK.

## Installation

`pip install damask-parse`

## Solver versions

`damask_parse.readers.read_spectral_stdout(path)` includes a `version_info`
dictionary parsed from the startup banner. It records the reported DAMASK
`version`, PETSc `petsc_version`, `mpi_library` and `mpi_version` when recognized,
`mpi_standard`, `openmp_version`, and compiler details. Fields not reported by
the solver are omitted. MPI library and standard versions are separate.

To read the same fields without simulation output, use
`damask_parse.utils.parse_damask_spectral_version_info("DAMASK_grid")`. It runs
the executable with `--help` and can only report fields present in that banner.
Use `parse_damask_banner(text)` from the same module if the output is already
captured.
