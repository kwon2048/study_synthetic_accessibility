"""Locked held-out set (database/external/literature_holdout_set.json): content hash, drawings, quotes, no reuse."""

import csv
import glob
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter
from functools import reduce
from math import gcd

import pytest
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts", "benchmark"), os.path.join(ROOT, "scripts", "data")]
import verify_failed_precursor_evidence as evidence  # noqa: E402
from element_physics import is_coordination_center_atom  # noqa: E402

NAME = "literature_holdout_set.json"
# Everything except `uses`. Change it only together with a LOG.md entry that says why the set was changed.
SHA256 = "630c7bdeb62081020ff69995b51848db62f3820a1c5afcb7e9973887d2c4ba48"

with open(os.path.join(ROOT, "database", "external", NAME), encoding="utf-8") as f:
    DOC = json.load(f)
RECORDS = DOC["records"]


def _formula(s):
    return Counter({e: int(n or 1) for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", re.sub(r"[+-]\d*$", "", s))})


def _key(smiles):
    """Metal and ligand skeletons, independent of bond orders, charges, hapticity and chelate drawing."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    centers = {a.GetIdx() for a in mol.GetAtoms() if is_coordination_center_atom(a.GetSymbol(), a.GetAtomicNum())}
    skeleton = Chem.RWMol()
    for a in mol.GetAtoms():
        skeleton.AddAtom(Chem.Atom(a.GetAtomicNum()))
    for b in mol.GetBonds():
        if not centers & {b.GetBeginAtomIdx(), b.GetEndAtomIdx()}:
            skeleton.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    for a in skeleton.GetAtoms():
        a.SetNoImplicit(True)
    parts = Counter(Chem.MolToSmiles(m) for m in Chem.GetMolFrags(skeleton, asMols=True, sanitizeFrags=False))
    n = reduce(gcd, parts.values())
    return frozenset((k, v // n) for k, v in parts.items())


def _smiles_in_other_files():
    metals = "|".join(sorted({r["metal"] for r in RECORDS}))
    in_json = re.compile(r'"([^"\s]*\[(?:%s)[^"\s]*)"' % metals)
    in_csv = re.compile(r"\[(?:%s)" % metals)
    found = {}
    for path in glob.glob(os.path.join(ROOT, "database", "**", "*"), recursive=True):
        if "holdout" in os.path.basename(path) or not path.endswith((".json", ".jsonl", ".csv")):
            continue
        with open(path, encoding="utf-8", newline="") as f:
            if path.endswith(".csv"):
                cells = {c for row in csv.reader(f) for c in row if in_csv.search(c)}
            else:
                cells = {json.loads('"%s"' % s) for s in set(in_json.findall(f.read()))}
        for s in cells:
            found.setdefault(s, os.path.relpath(path, ROOT))
    return found


def test_content_is_locked():
    locked = {k: v for k, v in DOC.items() if k != "uses"}
    text = json.dumps(locked, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == SHA256


def test_every_series_has_fail_and_work_of_one_metal():
    assert len(RECORDS) == 37 and len({r["id"] for r in RECORDS}) == 37
    assert {r["series"] for r in RECORDS} == set(DOC["series"])
    for s in DOC["series"]:
        rows = [r for r in RECORDS if r["series"] == s]
        assert {r["outcome"] for r in rows} == {"fail", "work"}, s
        assert len({r["metal"] for r in rows}) == 1, s


def test_drawings_match_the_formula_and_each_other():
    for r in RECORDS:
        for field in ("smiles", "geometry_smiles"):
            mol = Chem.MolFromSmiles(r[field])
            assert mol is not None and Chem.GetFormalCharge(mol) == 0, (r["name"], field)
            assert _formula(CalcMolFormula(mol)) == _formula(r["formula"]), (r["name"], field)
        assert _key(r["smiles"]) == _key(r["geometry_smiles"]), r["name"]
        assert r["metal"] in {a.GetSymbol() for a in mol.GetAtoms()}, r["name"]


def test_no_compound_is_in_another_database_file():
    held = {_key(r["smiles"]): r["name"] for r in RECORDS}
    assert len(held) == len(RECORDS)
    used = {}
    for s, path in _smiles_in_other_files().items():
        used.setdefault(_key(s), path)
    assert _key("CC(=O)C=C(C)O[Fe]OC(C)=CC(C)=O") in used  # Fe(acac)2: the scan does find known compounds
    assert {held[k]: used[k] for k in held if k in used} == {}


def test_no_code_reads_the_set_before_a_logged_use():
    if DOC["uses"]:
        assert all({"date", "commit", "mlip", "criterion"} <= set(u) for u in DOC["uses"])
        return
    readers = []
    for path in glob.glob(os.path.join(ROOT, "scripts", "**", "*.py"), recursive=True):
        with open(path, encoding="utf-8") as f:
            if NAME in f.read():
                readers.append(os.path.relpath(path, ROOT))
    assert readers == []


def test_quotes_are_on_the_cited_page():
    if shutil.which("pdftotext") is None:
        pytest.skip("pdftotext not installed")
    pages = {}
    for key in {e["bib_key"] for r in RECORDS for e in r["evidence"]}:
        path = os.path.join(evidence.FOLD, "pdf", key + ".pdf")
        if not os.path.exists(path):
            pytest.skip("local PDF missing: " + key)
        pages[key] = evidence.load_pages(path, "pdftotext")
    for r in RECORDS:
        assert r["evidence"], r["name"]
        for e in r["evidence"]:
            assert e["page"] in evidence.find_pages(pages[e["bib_key"]], e["quote"]), (r["name"], e["quote"])
