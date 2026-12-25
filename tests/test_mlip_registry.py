"""Plumbing tests for the MLIP registry (scripts/benchmark/mlip.py).

Uses ``sevennet-nano-5.5`` with ``enable_flash=True`` (CLAUDE.md); values are not physics results.
"""

import contextlib
import importlib
import json
import os
import sys

import numpy as np
import pytest
import torch
from ase.build import molecule

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "benchmark"))

import mlip  # noqa: E402

NANO = "sevennet-nano-5.5"
FEATURE_FILES = (
    "features_phase2_55.json",
    "features_expanded_elements_75.json",
    "features_expanded_neg_30.json",
    "features_patent_expansion_49.json",
    "features_db_backfill_74.json",
)


def test_paths_follow_the_tag_layout():
    assert mlip.data_path("x.json", "7net-0") == os.path.join(PROJECT_ROOT, "database", "mlip", "7net-0", "x.json")
    assert mlip.data_path("x.json") == mlip.data_path("x.json", mlip.ACTIVE)
    assert mlip.ACTIVE in mlip.MODELS


@pytest.mark.parametrize("tag", ["7net-0", "7net-omni_matpes_pbe"])
def test_element_refs_cover_every_element_of_the_7net0_tables(tag):
    base = mlip.element_refs("7net-0")
    refs = mlip.element_refs(tag)
    for kind in ("isolated_atom_ev", "standard_state_ev"):
        assert set(base[kind]) <= set(refs[kind])
        assert all(np.isfinite(v) for v in refs[kind].values())


def test_7net0_feature_archive_is_complete():
    for name in FEATURE_FILES:
        assert os.path.exists(mlip.data_path(name, "7net-0")), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flash kernels need CUDA")
def test_nano_calculator_with_flash_runs_and_computes_refs():
    calc = mlip.make_calculator(NANO)
    assert calc is not None
    at = molecule("H2O")
    at.center(vacuum=8.0)
    at.calc = calc
    e = float(at.get_potential_energy())
    assert np.isfinite(e) and e < 0.0
    refs = mlip.compute_element_refs(calc, ["H", "O"], ["H", "O", "Si"])
    assert set(refs["isolated_atom_ev"]) == {"H", "O"}
    assert set(refs["standard_state_ev"]) == {"H", "O", "Si"}
    # bound standard state (H2 per atom) lies below the isolated atom
    assert refs["standard_state_ev"]["H"] < refs["isolated_atom_ev"]["H"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flash kernels need CUDA")
def test_phase2_features_run_with_registry_calculator():
    import run_phase2_sevenn_features as p2

    calc = mlip.make_calculator(NANO)
    out = p2.compute_precursor_physical_features("C[Si](C)(C)Cl", calc, frag_cache={})
    assert out["center_atom"] == "Si"
    assert np.isfinite(out["e_eq"])
    assert np.isfinite(out["bde_min"]) and np.isfinite(out["delta_e_dimer_kcal_mol"])


def test_active_refs_file_records_its_calculator():
    with open(mlip.data_path("element_refs.json", "7net-omni_matpes_pbe"), encoding="utf-8") as fh:
        d = json.load(fh)
    assert d["calculator"] == mlip.MODELS["7net-omni_matpes_pbe"]["calc"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flash kernels need CUDA")
def test_feature_record_carries_relax_provenance():
    """compute_precursor_physical_features returns the start-geometry hash, the relax settings and the relaxed
    monomer/fragment geometries with their energies; BDE_min follows from those energies (nano: plumbing only)."""
    from run_phase2_sevenn_features import (compute_precursor_physical_features, relax_protocol,
                                            relax_provenance_fields, relax_start_geometry, start_geometry_hash)

    smi = "[O+]#[C-]->[Ni](<-[C-]#[O+])(<-[C-]#[O+])<-[C-]#[O+]"
    p = compute_precursor_physical_features(smi, mlip.make_calculator(NANO), frag_cache={})
    f = relax_provenance_fields(p)
    mol_h, pos = relax_start_geometry(smi)
    assert f["relax_smiles"] == smi
    assert f["start_hash"] == start_geometry_hash([a.GetSymbol() for a in mol_h.GetAtoms()], pos)
    assert f["relax_protocol"] == relax_protocol()
    rel = f["relaxed_geoms"]
    assert len(rel["mono"]["symbols"]) == 9 and len(rel["mono"]["pos"]) == 9
    bdes = []
    for cut in rel["cuts"]:
        if cut["mode"] == "fragment_dissociation":
            bdes.append((sum(g["e_ev"] for g in cut["frags"]) - rel["mono"]["e_ev"]) * 23.0605)
        else:
            bdes.append((cut["stretched"]["e_ev"] - rel["mono"]["e_ev"]) * 23.0605)
    assert bdes and abs(min(bdes) - p["bde_min"]) < 0.01


def test_omol_single_point_falls_back_to_cpu_only_when_gpu_memory_runs_out(monkeypatch):
    calc = mlip.OmolSinglePoint("MACE-OMol")
    calc._device = "cuda"
    message = "CUDA out of memory. Tried to allocate 278.00 MiB."

    def energy(self, atoms, device):
        if device == "cuda":
            raise RuntimeError(message)
        return -1.5

    monkeypatch.setattr(mlip.OmolSinglePoint, "_energy", energy)
    assert calc.get_potential_energy(None) == -1.5 and calc.n_cpu_fallback == 1
    message = "shape mismatch"
    with pytest.raises(RuntimeError, match="shape mismatch"):
        calc.get_potential_energy(None)


@pytest.mark.parametrize("rid, bde, e_int", [("EXP_28", 79.318, -3.5726), ("PREC_HK_03", 120.430, -4.8966),
                                             ("EXT-ALD-152", 92.520, -3.3861)])
def test_stored_mace_omol_values_are_float64(rid, bde, e_int):
    """References: MACE-OMol in float64 on the CPU (kcal/mol). The float32 values were off by up to 5 kcal/mol."""
    tag = "7net-omni_matpes_pbe"
    with open(mlip.derived_path("ensemble_bde_v2_mace.json", tag), encoding="utf-8") as fh:
        assert min(json.load(fh)["records"][rid]["models"]["MACE-OMol"]["cut_bdes"]) == pytest.approx(bde, abs=0.02)
    with open(mlip.derived_path("ensemble_dimer_v2.json", tag), encoding="utf-8") as fh:
        assert json.load(fh)["records"][rid]["MACE-OMol"]["e_int_kcal"] == pytest.approx(e_int, abs=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("module, func, args", [
    ("run_phase2_sevenn_features", "compute_precursor_physical_features", (None, None)),
    ("run_tiered_dimer_reeval", "_eval_one_molecule", (None,)),
    ("run_dimer_ensemble_v2", "_sevenn_one", (None,)),
    ("run_dimer_ensemble_v2", "_ref_one", (None,)),
    ("run_ligand_redistribution", "_relax_species", (None,)),
    ("run_ligand_redistribution", "_refine_one", (None,)),
    ("run_ligand_redistribution", "_relax_variant", (None,)),
    ("run_ligand_redistribution", "_pm_relax", (None,)),
    ("run_refinement_and_rxn_check", "_smiles_to_ase_relaxed", (None, None)),
    ("run_sevenn_decomp_neb_benchmark", "run_single_ci_neb", (None, None)),
    ("run_sevenn_decomp_neb_benchmark", "run_path_resolution", ([None], None, None)),
])
def test_each_molecule_starts_with_an_empty_gpu_cache(module, func, args):
    """The per-molecule functions first release the GPU memory PyTorch kept from earlier molecules. The invalid
    input stops each function right after that, so no model is needed."""
    fn = getattr(importlib.import_module(module), func)
    block = torch.empty(64 * 2**20, dtype=torch.uint8, device="cuda")
    del block
    before = torch.cuda.memory_reserved()
    with contextlib.suppress(Exception):
        fn(*args)
    assert before - torch.cuda.memory_reserved() >= 64 * 2**20
