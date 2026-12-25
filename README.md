# ASE TS/MEP Workflows

A standalone research package and CLI for isolated-system minimum-energy paths
using ASE's nudged elastic band (NEB) and climbing-image NEB (CI-NEB), with a
local MACE model. The Python API also accepts another ASE energy/force
calculator. This package is independent of the docking website.

**Research use only; not scientifically validated.** A converged NEB is not
proof of a transition state, reaction mechanism, rate, or binding affinity.
The highest image energy is not a free-energy barrier. This package does not
perform endpoint optimization, saddle refinement, vibrational/frequency or
IRC analysis, solvent modeling, periodic calculations, or FEP.

## Installation

Create a Python environment, then install from this directory:

```bash
python -m pip install -e '.[mace,test]'
python -m pytest
```

The MACE extra currently restricts PyTorch to `>=2.4,<2.10`; PyTorch 2.16
failed to import MACE's e3nn dependency in testing. MACE and its PyTorch
dependencies may require a compatible Python version and
device-specific installation; consult the
[MACE installation guide](https://mace-docs.readthedocs.io/en/latest/guide/installation.html).
For an API-only installation with your own ASE calculator, install `.[test]`
instead. MACE models are **not included or downloaded**. Only load a model
from a trusted source: loading a model can execute arbitrary code.

The default test suite uses analytical or ASE test calculators. To additionally
exercise the actual MACE CLI with a trusted, compatible model and geometry:

```bash
ASE_NEB_TEST_MACE_MODEL=/path/to/trusted.model \
ASE_NEB_TEST_MACE_GEOMETRY=/path/to/geometry.xyz python -m pytest
```

This is an integration smoke test, not scientific validation.

## Preparing inputs

Supply separate, single-frame geometries in a format ASE can read, such as XYZ.
They must contain the same atoms in **identical atom order**, including explicit
hydrogens where appropriate. Matching element sequences alone cannot prove
correct atom mapping. Use consistent charge, spin, geometry, and molecular
state, verify the MACE model supports the elements and chemistry, and assess
its energy/force units and accuracy for the reaction. ASE and this workflow
assume energies in eV, lengths in Angstrom, and forces in eV/Angstrom.

Optimize and verify both endpoints with an appropriate, consistent calculator
before running. Align their coordinates and inspect the interpolation: no
atom mapping, alignment, endpoint optimization, or chemical validation is
performed. This version accepts non-periodic, unconstrained systems only.
When present, endpoint `charge`, `spin`, `total_charge`, and `total_spin`
metadata must match; this check cannot establish the system's electronic state.
Linear interpolation can create atomic overlaps; IDPP may improve the initial
path but does not guarantee a chemically meaningful one.
