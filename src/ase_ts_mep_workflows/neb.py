"""Serial NEB and climbing-image NEB for isolated systems."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import ase
import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import FIRE


@dataclass(frozen=True)
class NEBConfig:
    """NEB settings; images includes both fixed endpoints."""

    images: int = 7
    fmax: float = 0.05
    steps: int = 500
    spring: float = 0.1
    interpolation: str = "linear"
    climb: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.images, bool) or not isinstance(self.images, int) or self.images < 3:
            raise ValueError("images must be an integer of at least 3")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 0:
            raise ValueError("steps must be a non-negative integer")
        if not math.isfinite(self.fmax) or self.fmax <= 0:
            raise ValueError("fmax must be finite and positive")
        if not math.isfinite(self.spring) or self.spring <= 0:
            raise ValueError("spring must be finite and positive")
        if self.interpolation not in ("linear", "idpp"):
            raise ValueError("interpolation must be linear or idpp")
        if not isinstance(self.climb, bool):
            raise ValueError("climb must be a boolean")


@dataclass(frozen=True)
class NEBResult:
    output_dir: Path
    path: Path
    energies: Path
    metadata: Path
    converged: bool


def read_endpoint(filename: str | Path) -> Atoms:
    """Read exactly one ASE-supported structure."""
    frames = read(str(filename), index=":")
    if len(frames) != 1:
        raise ValueError(f"{filename} must contain exactly one structure")
    return frames[0]


def _validate_endpoints(reactant: Atoms, product: Atoms) -> None:
    if not len(reactant) or not len(product):
        raise ValueError("endpoints must contain atoms")
    if not np.array_equal(reactant.numbers, product.numbers):
        raise ValueError("endpoints must have matching elements in the same atom order")
    for key in ("charge", "spin", "total_charge", "total_spin"):
        if (key in reactant.info) != (key in product.info) or (
            key in reactant.info and not np.array_equal(reactant.info[key], product.info[key])
        ):
            raise ValueError(f"endpoints must have matching {key} metadata")
    for label, atoms in (("reactant", reactant), ("product", product)):
        if atoms.pbc.any():
            raise ValueError(f"{label} must be non-periodic")
        if atoms.constraints:
            raise ValueError(f"{label} must not have constraints")
        if not np.isfinite(atoms.positions).all():
            raise ValueError(f"{label} positions must be finite")


def _optimize(neb: NEB, fmax: float, steps: int, logfile: Path) -> tuple[bool, int, float]:
    with FIRE(neb, logfile=str(logfile)) as optimizer:
        converged = bool(optimizer.run(fmax=fmax, steps=steps))
        iterations = optimizer.nsteps
    forces = neb.get_forces()
    residual = float(np.linalg.norm(forces, axis=1).max())
    if not np.isfinite(forces).all() or not math.isfinite(residual):
        raise ValueError("NEB produced non-finite forces or residual")
    return converged, iterations, residual


def run_neb(
    reactant: Atoms,
    product: Atoms,
    calculator: Calculator,
    output_dir: str | Path,
    config: NEBConfig = NEBConfig(),
    *,
    calculator_metadata: dict[str, str] | None = None,
) -> NEBResult:
    """Run NEB, optionally followed by CI-NEB, with one serial ASE calculator.

    Endpoints are fixed and must already be prepared in matching atom order.
    A non-converged calculation returns a result with ``converged=False``.
    """
    _validate_endpoints(reactant, product)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    images = [reactant.copy()]
    images.extend(reactant.copy() for _ in range(config.images - 2))
    images.append(product.copy())
    for image in images:
        image.calc = calculator
    neb = NEB(
        images,
        k=config.spring,
        method="improvedtangent",
        parallel=False,
        allow_shared_calculator=True,
    )
    neb.interpolate(method=config.interpolation)

    converged, iterations, residual = _optimize(neb, config.fmax, config.steps, output / "neb.log")
    stages = [{"stage": "neb", "converged": converged, "steps": iterations, "residual_ev_per_a": residual}]
    if converged and config.climb:
        neb.climb = True
        converged, iterations, residual = _optimize(
            neb, config.fmax, config.steps, output / "climb.log"
        )
        stages.append(
            {"stage": "climb", "converged": converged, "steps": iterations, "residual_ev_per_a": residual}
        )

    energies = [float(image.get_potential_energy()) for image in images]
    if not np.isfinite(energies).all() or any(not np.isfinite(image.positions).all() for image in images):
        raise ValueError("NEB produced non-finite energies or positions")
    snapshots = []
    for image, energy in zip(images, energies):
        snapshot = image.copy()
        snapshot.calc = SinglePointCalculator(snapshot, energy=energy)
        snapshots.append(snapshot)

    path_file = output / "path.extxyz"
    energy_file = output / "energies.csv"
    metadata_file = output / "metadata.json"
    write(path_file, snapshots, format="extxyz")
    with energy_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "energy_eV", "relative_to_reactant_eV"])
        for index, energy in enumerate(energies):
            writer.writerow([index, energy, energy - energies[0]])

    metadata = {
        "config": asdict(config),
        "converged": converged,
        "stages": stages,
        "ase_version": ase.__version__,
        "numpy_version": np.__version__,
        "calculator": {
            "class": f"{type(calculator).__module__}.{type(calculator).__qualname__}",
            "details": calculator_metadata or {},
        },
        "highest_image": int(np.argmax(energies)),
        "maximum_relative_energy_ev": max(energies) - energies[0],
        "product_relative_energy_ev": energies[-1] - energies[0],
    }
    metadata_file.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return NEBResult(output, path_file, energy_file, metadata_file, converged)
