import csv
import hashlib
import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.io import read, write

from ase_ts_mep_workflows import NEBConfig, read_endpoint, run_neb
from ase_ts_mep_workflows.cli import main


class CurvedDoubleWell(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, y, z = atoms.positions[0]
        offset = y - 0.5 * (1 - x * x)
        self.results = {
            "energy": (x * x - 1) ** 2 + offset**2 + z**2,
            "forces": np.array([[-4 * x * (x * x - 1) - 2 * offset * x, -2 * offset, -2 * z]]),
        }


class StraightDoubleWell(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        x, y, z = atoms.positions[0]
        self.results = {
            "energy": (x * x - 1) ** 2 + y**2 + z**2,
            "forces": np.array([[-4 * x * (x * x - 1), -2 * y, -2 * z]]),
        }


def endpoints():
    return Atoms("H", positions=[[-1, 0, 0]]), Atoms("H", positions=[[1, 0, 0]])


def test_neb_and_climb_outputs(tmp_path):
    reactant, product = endpoints()
    result = run_neb(
        reactant, product, CurvedDoubleWell(), tmp_path / "run",
        NEBConfig(images=5, fmax=0.02, steps=500, climb=True),
        calculator_metadata={"model": "analytic test"},
    )
    assert result.converged
    metadata = json.loads(result.metadata.read_text())
    assert [stage["stage"] for stage in metadata["stages"]] == ["neb", "climb"]
    assert all(stage["converged"] and stage["residual_ev_per_a"] <= 0.02 for stage in metadata["stages"])
    assert metadata["calculator"]["details"]["model"] == "analytic test"
    images = read(result.path, ":")
    assert len(images) == 5
    assert np.allclose(images[0].positions, reactant.positions)
    assert np.allclose(images[-1].positions, product.positions)
    assert images[2].positions[0, 1] > 0.1
    assert np.allclose(reactant.positions, [[-1, 0, 0]])
    assert np.allclose(product.positions, [[1, 0, 0]])
    with result.energies.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 5
    assert float(rows[0]["relative_to_reactant_eV"]) == pytest.approx(0)
    assert float(rows[2]["energy_eV"]) == pytest.approx(images[2].get_potential_energy())
    assert metadata["highest_image"] == 2
    assert (result.output_dir / "climb.log").is_file()
    with pytest.raises(FileExistsError):
        run_neb(reactant, product, CurvedDoubleWell(), result.output_dir)


def test_nonconvergence_does_not_run_climbing(tmp_path):
    result = run_neb(
        *endpoints(), CurvedDoubleWell(), tmp_path / "run",
        NEBConfig(images=5, steps=0, fmax=0.001, climb=True),
    )
    metadata = json.loads(result.metadata.read_text())
    assert not result.converged
    assert not metadata["converged"]
    assert [stage["stage"] for stage in metadata["stages"]] == ["neb"]
    assert not (result.output_dir / "climb.log").exists()


def test_three_image_climbing_force_is_included_in_convergence(tmp_path):
    reactant = Atoms("H", positions=[[-1, 0, 0]])
    product = Atoms("H", positions=[[1.2, 0, 0]])
    result = run_neb(
        reactant, product, StraightDoubleWell(), tmp_path / "run",
        NEBConfig(images=3, steps=0, fmax=0.01, climb=True),
    )
    stages = json.loads(result.metadata.read_text())["stages"]
    assert stages[0]["converged"]
    assert stages[1]["stage"] == "climb"
    assert not result.converged
    assert stages[1]["residual_ev_per_a"] > 0.1


@pytest.mark.parametrize(
    "kwargs",
    [{"images": 2}, {"images": 3.5}, {"steps": -1}, {"fmax": float("nan")},
     {"spring": 0}, {"interpolation": "bad"}, {"climb": "yes"}],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        NEBConfig(**kwargs)


def test_invalid_endpoint_and_multiple_frames(tmp_path):
    reactant, product = endpoints()
    product.numbers[0] = 2
    with pytest.raises(ValueError, match="same atom order"):
        run_neb(reactant, product, CurvedDoubleWell(), tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    product = reactant.copy()
    product.pbc = True
    with pytest.raises(ValueError, match="non-periodic"):
        run_neb(reactant, product, CurvedDoubleWell(), tmp_path / "periodic")
    product.pbc = False
    product.info["charge"] = 1
    with pytest.raises(ValueError, match="charge"):
        run_neb(reactant, product, CurvedDoubleWell(), tmp_path / "charge")
    write(tmp_path / "frames.xyz", [reactant, product], format="xyz")
    with pytest.raises(ValueError, match="exactly one"):
        read_endpoint(tmp_path / "frames.xyz")


def test_idpp_interpolation(tmp_path):
    reactant = Atoms("Cu2", positions=[[0, 0, 0], [2.4, 0, 0]])
    product = Atoms("Cu2", positions=[[0, 0, 0], [3.0, 0.2, 0]])
    result = run_neb(
        reactant, product, EMT(), tmp_path / "idpp",
        NEBConfig(images=4, interpolation="idpp", steps=0),
    )
    assert len(read(result.path, ":")) == 4
    assert json.loads(result.metadata.read_text())["config"]["interpolation"] == "idpp"


def test_cli_mace_adapter_and_nonconvergence(tmp_path, monkeypatch, capsys):
    reactant, product = endpoints()
    write(tmp_path / "r.xyz", reactant)
    write(tmp_path / "p.xyz", product)
    (tmp_path / "model").write_bytes(b"test model")
    calculators = types.ModuleType("mace.calculators")
    calculators.MACECalculator = lambda **kwargs: CurvedDoubleWell()
    monkeypatch.setitem(sys.modules, "mace", types.ModuleType("mace"))
    monkeypatch.setitem(sys.modules, "mace.calculators", calculators)
    monkeypatch.setattr("ase_ts_mep_workflows.cli.version", lambda _: "test-version")
    args = [
        "--reactant", str(tmp_path / "r.xyz"), "--product", str(tmp_path / "p.xyz"),
        "--model", str(tmp_path / "model"), "--output", str(tmp_path / "run"),
        "--steps", "0", "--climb",
    ]
    assert main(args) == 2
    assert "did not converge" in capsys.readouterr().err
    metadata = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert metadata["calculator"]["details"]["mace_torch_version"] == "test-version"
    assert metadata["calculator"]["details"]["model_sha256"] == hashlib.sha256(b"test model").hexdigest()


@pytest.mark.skipif(
    not os.environ.get("ASE_NEB_TEST_MACE_MODEL") or not os.environ.get("ASE_NEB_TEST_MACE_GEOMETRY"),
    reason="set ASE_NEB_TEST_MACE_MODEL and ASE_NEB_TEST_MACE_GEOMETRY for a real MACE test",
)
def test_real_mace_cli(tmp_path):
    reactant = read(os.environ["ASE_NEB_TEST_MACE_GEOMETRY"])
    product = reactant.copy()
    product.positions[0, 0] += 0.1
    write(tmp_path / "r.xyz", reactant)
    write(tmp_path / "p.xyz", product)
    command = [
        sys.executable, "-m", "ase_ts_mep_workflows.cli",
        "--reactant", str(tmp_path / "r.xyz"), "--product", str(tmp_path / "p.xyz"),
        "--model", os.environ["ASE_NEB_TEST_MACE_MODEL"], "--output", str(tmp_path / "run"),
        "--images", "3", "--steps", "0", "--fmax", "1e-10",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert completed.returncode == 2, completed.stderr
    metadata = json.loads((tmp_path / "run" / "metadata.json").read_text())
    assert metadata["calculator"]["class"].endswith(".MACECalculator")
    assert not metadata["converged"]
    assert np.isfinite(metadata["maximum_relative_energy_ev"])
    success_command = command.copy()
    success_command[success_command.index(str(tmp_path / "run"))] = str(tmp_path / "converged")
    success_command[success_command.index("1e-10")] = "1e5"
    success_command.append("--climb")
    completed = subprocess.run(success_command, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    metadata = json.loads((tmp_path / "converged" / "metadata.json").read_text())
    assert metadata["converged"]
    assert [stage["stage"] for stage in metadata["stages"]] == ["neb", "climb"]
    assert len(read(tmp_path / "converged" / "path.extxyz", ":")) == 3
