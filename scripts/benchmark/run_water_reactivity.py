"""Reaction with water as a stand-in for the surface reaction (docs/physics_filter_ideas.md, item 18): first step, measured outcomes only

M-L + H2O -> M-OH + H-L, precursors that grow an oxide film with water against precursors of the same metal that do not.
This step only collects the outcomes; no energy is calculated before the set is large enough.

Rules fixed before any paper was searched for outcomes (2026-12-29):
  water   H2O or D2O vapor is the only oxygen source; H2O2, alcohols, O2 or O3 next to water and plasmas do not count
  no      the source says that this compound gave no film with water, or less than 0.1 A/cycle, at a temperature where it evaporates
          and does not decompose
  yes     the source reports oxide growth with water of at least 0.2 A/cycle, below the decomposition of the compound
  neither anything between, impure films, growth only by decomposition, growth on one substrate only, sources that disagree
  source  the compound itself must be named; a statement about a class of ligands does not count. level "primary" is the paper of the
          experiment, "cited" is another paper that reports it with a reference. Both count and are reported separately
  film    the oxide of that metal alone
  pair    one "no" and one "yes" of the same metal in the same oxidation state
Compounds of the held-out set (literature_holdout_set.json) and its sources are not used.

Enough to go on with the calculation, fixed at the same time:
  0  at least 10 pairs from at least 5 metals
  1  at least 3 of them undecided by the plain rule "a beta-diketonate does not react with water" (both or neither compound is one);
     without them the calculation cannot be shown to be better than that rule

    python scripts/benchmark/run_water_reactivity.py   # stored outcomes only
"""
import json
import os

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "database", "external", "water_reactivity.json")
MIN_PAIRS, MIN_METALS, MIN_UNDECIDED = 10, 5, 3


def pairs(records):
    """(no, yes) records of the same metal in the same oxidation state."""
    return [(a, b) for a in records for b in records if (a["outcome"], b["outcome"]) == ("no", "yes")
            and (a["metal"], a["oxidation_state"]) == (b["metal"], b["oxidation_state"])]


def main():
    with open(DATA, encoding="utf-8") as fh:
        records = json.load(fh)["records"]

    def count(rows, label):
        found = pairs(rows)
        metals = sorted({a["metal"] for a, _ in found})
        undecided = [(a, b) for a, b in found if a["beta_diketonate"] == b["beta_diketonate"]]
        print(f"{label}: {len(found)} pairs, {len(metals)} metals {metals}, {len(undecided)} undecided by the beta-diketonate rule, "
              f"{len({a['name'] for a, _ in found})} failed and {len({b['name'] for _, b in found})} working compounds")
        return len(found) >= MIN_PAIRS and len(metals) >= MIN_METALS and len(undecided) >= MIN_UNDECIDED

    print({o: sum(r["outcome"] == o for r in records) for o in ("no", "yes", "neither")})
    enough = count(records, "all")
    count([r for r in records if r["read"] == "text"], "read in the paper on both sides")
    count([r for r in records if r["level"] == "primary"], "primary source on both sides")
    print("enough for the calculation:", enough)


if __name__ == "__main__":
    main()
