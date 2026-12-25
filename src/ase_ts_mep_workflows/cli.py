"""Command-line entry point for MACE-backed NEB calculations."""

from __future__ import annotations

import argparse
import hashlib
import sys
from importlib.metadata import version
from pathlib import Path

from .neb import NEBConfig, read_endpoint, run_neb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated-system NEB with a local MACE model.")
    parser.add_argument("--reactant", required=True, help="Single reactant geometry")
    parser.add_argument("--product", required=True, help="Single product geometry in the same atom order")
    parser.add_argument("--model", required=True, help="Trusted local MACE model file")
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--images", type=int, default=7, help="Total images including endpoints")
    parser.add_argument("--fmax", type=float, default=0.05, help="NEB force convergence threshold (eV/Angstrom)")
    parser.add_argument("--steps", type=int, default=500, help="Maximum FIRE steps per stage")
    parser.add_argument("--spring", type=float, default=0.1, help="Spring constant (eV/Angstrom^2)")
    parser.add_argument("--interpolation", choices=("linear", "idpp"), default="linear")
    parser.add_argument("--climb", action="store_true", help="Run CI-NEB after ordinary NEB converges")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    args = parser.parse_args(argv)

    try:
        config = NEBConfig(args.images, args.fmax, args.steps, args.spring, args.interpolation, args.climb)
        reactant = read_endpoint(args.reactant)
        product = read_endpoint(args.product)
        model = Path(args.model).resolve(strict=True)
        digest = hashlib.sha256()
        with model.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        try:
            from mace.calculators import MACECalculator
        except ImportError as exc:
            raise RuntimeError(
                f"Unable to import MACE ({exc}); check the [mace] installation and its dependencies"
            ) from exc
        calculator = MACECalculator(model_paths=[str(model)], device=args.device, default_dtype=args.dtype)
        result = run_neb(
            reactant,
            product,
            calculator,
            args.output,
            config,
            calculator_metadata={
                "model_path": str(model),
                "model_sha256": digest.hexdigest(),
                "mace_torch_version": version("mace-torch"),
                "torch_version": version("torch"),
                "device": args.device,
                "dtype": args.dtype,
            },
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ase-neb: {exc}", file=sys.stderr)
        return 1
    if not result.converged:
        print(f"ase-neb: did not converge; inspect {result.output_dir}", file=sys.stderr)
        return 2
    print(f"Converged: {result.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
