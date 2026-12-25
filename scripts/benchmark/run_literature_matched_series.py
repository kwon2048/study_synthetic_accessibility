"""Physics values of database/external/literature_matched_series_eval.json on the current start geometries.

Every record is relaxed from ``geometry_smiles`` (else ``smiles``) with chelates closed, by the active MLIP
(compute_precursor_physical_features: BDE_min and the simple dimer, single model, not dimer v2).
All records are computed with one protocol, because they are only compared within their series.

    python scripts/benchmark/run_literature_matched_series.py            # compute (resumes from the checkpoint)
    python scripts/benchmark/run_literature_matched_series.py --write    # and store; the 2026-12-18 values stay as *_first_pass
    python scripts/benchmark/summarize_literature_matched_series.py --write
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mlip  # noqa: E402
from summarize_literature_matched_series import PATH  # noqa: E402

CKPT_PATH = mlip.data_path("_literature_matched_series_ckpt.jsonl")
WORKERS = 2  # each worker holds its own model copy on the GPU (CLAUDE.md)
KEYS = {"bde_min": "bde_min_kcal_mol", "delta_e_dimer_kcal_mol": "delta_e_dimer_kcal_mol"}

_CALC = None


def geometry_smiles(rec):
    return rec.get("geometry_smiles") or rec["smiles"]


def _init_worker():
    global _CALC
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.6 / WORKERS)
    _CALC = mlip.make_calculator()


def _eval_one(name, smi):
    from run_phase2_sevenn_features import compute_precursor_physical_features, relax_provenance_fields

    t0 = time.time()
    p = compute_precursor_physical_features(smi, _CALC, frag_cache={})
    lost = p["fallback_fields"]  # placeholders, not computed values
    return {"name": name, "geometry_smiles": smi,
            **{out: None if key in lost or "e_eq" in lost else float(p[key]) for key, out in KEYS.items()},
            "bde_mode": p["bde_mode"], "mono_detached_donors": p["mono_detached_donors"],
            **relax_provenance_fields(p), "elapsed_s": round(time.time() - t0, 1)}


def load_done(records):
    """Checkpoint lines relaxed from the current start geometry and settings, by record name."""
    from element_physics import close_kappa1_chelates
    from run_phase2_sevenn_features import relax_is_current

    want = {r["name"]: close_kappa1_chelates(geometry_smiles(r)) for r in records}
    done = {}
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH, encoding="utf-8") as f:
            for obj in map(json.loads, filter(str.strip, f)):
                if obj["relax_smiles"] == want.get(obj["name"]) and relax_is_current(obj):
                    done[obj["name"]] = obj
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="store the values in the evaluation file")
    a = ap.parse_args()
    with open(PATH, encoding="utf-8") as f:
        data = json.load(f)
    records = data["records"]
    done = load_done(records)
    pending = [r for r in records if r["name"] not in done]
    print(f"{mlip.label()}: {len(pending)} of {len(records)} records to compute", flush=True)
    if pending:
        with ProcessPoolExecutor(WORKERS, initializer=_init_worker) as pool, open(CKPT_PATH, "a", encoding="utf-8") as ck:
            futs = [pool.submit(_eval_one, r["name"], geometry_smiles(r)) for r in pending]
            for k, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                done[res["name"]] = res
                ck.write(json.dumps(res, ensure_ascii=False) + "\n")
                ck.flush()
                print(f"  [{k}/{len(pending)}] {res['name']} BDE={res['bde_min_kcal_mol']} "
                      f"dEdim={res['delta_e_dimer_kcal_mol']} {res['elapsed_s']}s", flush=True)
    if a.write:
        from element_physics import missing_donor_centers

        for r in records:
            for key in KEYS.values():
                r.setdefault(key + "_first_pass", r[key])
                r[key] = done[r["name"]][key]
            r["relax_smiles"] = done[r["name"]]["relax_smiles"]
            r["hold_reasons"] = (missing_donor_centers(r["relax_smiles"])
                                 + [f"{d} left the metal" for d in done[r["name"]]["mono_detached_donors"]])
        with open(PATH, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
        print("wrote", len(records), "records")


if __name__ == "__main__":
    main()
