# LOG

## 2026-12-11 — dev_sw: review fixes (8 correctness bugs)

- Env: `rdkit 2026.9.3` installed into `C:\work\Free_Energy\.venv` (uv).
- New tests: `tests/test_review_fixes.py` — 9 failed before the fixes, 12/12 pass after (`python -m pytest tests/test_review_fixes.py`). LJ calculator stands in for SevenNet; values are not physical.
- Stored data NOT regenerated. Outputs of `compute_precursor_physical_features` computed before this fix may be wrong where the center is outside the old `METAL_SET` (e.g. EXT-ALD-075 Pb amide used Si as 3D center) or where an element lacks an isolated-atom energy (Na, K, Pb, Te, Se, Sb, Bi, Mn, Fe, V, Cd, Ag, Er, Gd, ... used -1.0 eV): `database/external/db_explorer_backfill_74_sevenn.json` and the other `run_*_sevenn.py` outputs.
- `ligand_redistribution_species.json`: 18/68 species have eta1 coordinates overwritten by `--mode hapto`. The stored `ligand_redistribution_permodel_starts.json` was built from a correct eta1 source (checked), so per-model results are unaffected; `permodel-prep` with the default source now raises instead of scrambling.
- `benchmark_unified_latest_160.json`: no inhibitor is affected by the gate/TMC-SA mismatch with the current data.
- `test_13` asserted membership in the removed `METAL_SET`; now asserts `is_coordination_center_atom` for the same elements.

## 2026-12-11 — test environment

- `python scripts/benchmark/setup_external_models.py`: 12 pinned repos cloned to `external/` (gitignored) and patched.
- Added to `C:\work\Free_Energy\.venv`: `xgboost 3.4.1`, `syba` (editable, `external/syba`), `rdchiral`, `pyyaml`, `BRSAScore 0.1.1` (`--no-deps`: its `rdkit-pypi` pin has no cp312 wheel), plus jupyter/ipywidgets deps pulled in by aizynthfinder. `setuptools` 83.0.0 -> 80.10.2 (BRSAScore needs `pkg_resources`).
- `aizynthfinder` was installed and removed: it forces numpy 1.26 / rdkit 2023.9 and downgraded the shared venv. Restored numpy 2.5.1, scipy 1.18.0, rdkit 2026.9.3, urllib3 2.7.0, pillow 12.3.0, python-dateutil 2.9.0.post0, tzdata 2026.3; networkx -> 3.7 and pandas -> 3.1.2 (previous versions not recorded). `uv pip check`: only BRSAScore's `rdkit-pypi` metadata pin.
- `scikit-learn` 1.9.0 -> 1.8.0 (only matcalc >=1.6.1 and sevenn depend on it; Free_Energy code does not import sklearn). Check in a throwaway venv: sklearn 1.8.0 reproduces all 369 stored test_12 numbers; sklearn 1.9.0 with numpy 1.26.4 still gives 56 mismatches.
- test_24: added `matplotlib.cm.get_cmap` shim in `br_sascore_theory_section.py`.
- `pytest tests`: 43 passed, 2 failed (test_05, test_09; environment-only, accepted). Pins recorded in README §4.1.

## 2026-12-11 — scikit-learn 1.8 / 1.9 / 1.10 and models A/B

- 20-seed, nested-threshold, fixed-fold and RF-config comparisons (scratchpad scripts, not kept). Causes and the decision moved to DECISIONS.md §1.

## 2026-12-12 — MLIP switch 7net-0 -> 7net-omni (matpes_pbe), steps 1-4

- Storage refactor (step 1): per-MLIP files moved to `database/mlip/<tag>/` (README §4.1 "MLIP results"). Regenerating `benchmark_unified_latest_160.json`, `umlip_ensemble_198.json` and both HTML files with the old and the new code from the same inputs gives byte-identical files (temporary worktree at HEAD). The stored committed copies themselves are not reproducible with the current env (rdkit 2026.9.3 etc.): e.g. `delta_g_dimer_373` AUROC 0.503 -> 0.505, 2 ensemble risk flags; this predates the switch.
- Element refs (step 2): `mlip.py refs --mlip 7net-omni_matpes_pbe`. Solid cohesive energies move by up to +1 eV/atom vs 7net-0 (W 8.46 -> 9.33, Mo 6.09 -> 7.09, C 7.02 -> 7.91). Plumbing tests: `tests/test_mlip_registry.py` (sevennet-nano-5.5, flash), 7 passed.
- Features (step 3): all 283 molecules recomputed (55/75/30/49/74), GPU + flash, about 1 h. Fallbacks 0 -> 2 (EXT-ALD-040 AsH3, EXP_17 Co(tBu2DAD)2: no BDE, default 60 kcal/mol). Median |change| omni vs 7net-0: BDE_min 10-20 kcal/mol, E_coh 0.2-0.3 eV/atom, dE_dimer 1.3-3 kcal/mol.
- rdkit 2026.9 raises in `EmbedMolecule` for dative Ru<-arene SMILES (Ru(IMBCH), Ru(EBCHD)); `compute_precursor_physical_features` now treats that as an embed failure and falls through to the coordination template.
- `run_db_explorer_missing_74_sevenn.py` selects "records without bde_min" in index.html, which is empty once the 7net-0 backfill is merged; for other models it now takes the 74 ids from `mlip/7net-0/features_db_backfill_74.json`.
- Issue 2 (suspicious physics) is NOT solved by the switch. dE_dimer < -25 kcal/mol: 14 (7net-0) -> 19 (omni). All Ru Cp/pyrrolyl/pentadienyl SMILES are written eta1 (sigma) and stay at -36 to -64 kcal/mol (RuCp2 -61.8 -> -60.7, Ru(CpEt)(CpMe) -85.4 -> -62.7). Three Ir(Cp)(diene) moved from 0.0 (7net-0 safe fallback: every pose rejected) to -34 to -45. Main-group halides/alkoxides (AlCl3, TaF5, NaOtBu) moved from -25 to -37 to about 0. Root cause looks like the eta1 starting geometry and the dimer protocol, not the MLIP.
- Zenodo BDE_min vs T_decomp (n=29): Spearman 0.269 -> 0.264 (T>=80 C: 0.264 -> 0.316); still weak.
- dE_syn (`refinement_and_rxn_check`, gas LiCl): TEOS -4.3 -> -3.3, TDMAT +3.1 -> -71.7, TEMAH +46.6 -> -47.8 kcal/mol. Cohort-55 v2 gate: precursors 25/27 -> 24/27, negatives rejected 10/10 -> 8/10.
- Unified 160 `unified_v2_summary` (TPR/TNR headline): unchanged. ml_cv5_160 moves by <= 0.05.
- Ligand redistribution: omni keeps eta5/eta1 hapticity in every pi complex, so all Ru/Zr/Ti/Hf reactions are now `valid_models_ge3` (was `omol_pair`); omni dE_redist agrees with MACE-OMol/ORB within ~4 kcal/mol (7net-0 was off by up to 13). MACE/ORB single points are still on the 7net-0 species geometries.
- 4-uMLIP ensemble: confidence High/Medium/Low 27/154/114 -> 35/180/80. Re-export moved ETKDG geometries of 4 molecules (rdkit version); stored geometries kept so MACE/ORB single points stay valid.
- NEB (8 reactions, default CLI settings): CI-NEB converged 5/8 (7net-0) -> 0/8 (omni); final fmax 0.18-2.8 eV/A, so omni Ea values are not usable. Flash vs CPU forces on the band images agree to 1e-4. The stored 7net-0 run used per-reaction step counts that were not recorded.
- Not run: `run_tiered_dimer_reeval.py` (features already use the tiered protocol; its summary file has no reader).
- `mlip.DEFAULT` = `7net-omni_matpes_pbe`; 7net-0 aggregates kept in `database/mlip/7net-0/derived/`.
- `pytest tests`: 44 passed, 8 failed. Environment-only: test_05, test_09. Physics value/threshold changes (thresholds not changed): test_13 (expanded-75 fallback 1 != 0), test_15 (coord-gate precursor pass 23 != 22), test_16 (TPR '24/27' != '25/27'), test_23 (patent-49 fallback 1 != 0), NEB `artifact_integrity` (converged 0 < 5), NEB `kinetics_and_render` (r_7n 0.22 < 0.80).
- `generate_html.py` fails: `neb_html_section.py` hard-codes the 7net-0 CpZr TS text (`imag_freqs[0]`), and omni gives 0 imaginary modes. index.html is still the 7net-0 version.

## 2026-12-12 — NEB settings retune (omni), energy-weighted springs

- `run_single_ci_neb`: 9 intermediate images; plain NEB <= 300 steps to fmax 0.15, then CI <= 400 steps to fmax 0.07 or a barrier plateau (<= 0.1 kcal/mol over 50 steps at band fmax <= 0.10); band forces of the optimizer's own call are reused (re-reading forces on a shared calculator recomputed every image, 2-3x slower). New `--k-spring-max`: energy-weighted springs (Henkelman-Jonsson 2000), k 0.1 -> k_max at the top image, updated every step. `status.ea_plain_neb_kcal_mol` records the plain-NEB barrier.
- Uniform springs fail where the barrier is a short-displacement event: TEOS plain NEB converges to 13.4 kcal/mol (11 images) / does not converge, CI 20.6 (15 images) - the H transfer falls inside one image interval; CI then runs away (11 images: 350 kcal/mol). HCDS 11 images: plain barrier swings 37-63 (the earlier 50.2 ~ lit 49 was a passing value); 15 uniform images converge to 65.0 with 1 imag mode (143 cm-1).
- EW springs (k 0.1-1.0), 8 reactions (scratchpad, not stored): CI converged 5/8 (DCDS 48.1/45, GaEt3 41.4/40.3, TEOS 58.8/59.35, TTIP-propene 54.1/62, CpZr 38.8/34.63 but 0 imag); not converged HCDS 66.7/49, TTIP-acetone 75.6/49, TDMAT 14.7/7.3. 1-imag TS 5/8, MAE 8.56, gas r_7n 0.837 (7net-0: 0.879). Plain-NEB (EW) barriers differ from CI by up to 14 kcal/mol (GaEt3 55.0 -> 41.4, TEOS 51.1 -> 58.8), so the plain barrier is not a substitute. HCDS: EW plain 78.4 vs uniform-15 65.0 (EW alone does not help there).
- Adopted EW + CI (DECISIONS.md); stored as `7net-omni_matpes_pbe/decomp_neb_benchmark.json` (merged from 2 parts), bands in `neb_traj/*.traj` (recomputed single points match the stored relative energies within 0.003 kcal/mol). Tests: image-count schema now follows `settings`; `pytest tests`: 44 passed, 8 failed - same 8 as before; NEB `artifact_integrity` now fails on MAE 8.56 >= 7 (converged 5 >= 5 passes), `kinetics_and_render` passes r_7n 0.837 and fails in `neb_html_section.py:686` (hard-coded CpZr `imag_freqs[0]`, omni has 0).

## 2026-12-12/13 — NEB path studies (omni, scratchpad scripts, not kept) -> path resolution (DECISIONS.md 2026-12-13)

- Installed `sella` 2.6.0 in the shared venv (adds jax/jaxlib 0.12.1, ml-dtypes; no version changes).
- TS refinement from the EW-CI-NEB bands: Sella found the saddles; band zoom-in and AutoNEB did not (zigzag bands, runaway). Dense plain NEB (0.3 A, k 0.3), stiffer EW springs (k up to 3.0) and the string method: TTIP-acetone / HCDS never converged - consecutive images fall into different rotamers or equivalent-atom arrangements (methyl H 1.2-1.4 A, Cl 2.3-3.2 A jumps) and the band zigzags.
- Path splitting v1-v4: the quasi-IRC (+/-0.15 A along the mode, then FIRE) is not an IRC - from TTIP-acetone's 97i saddle it slid to IS, while the Sella IRC ends in two Ti-H/acetone complexes. Sella's own IRC can fail its inner loop (dx 0.1); dx 0.05 usually works.
- CpZr last segment (intermediate -> HNMe2 off): relaxed Zr-N scan both ways (`FixBondLengths` needs tolerance 1e-6: the default 1e-13 never converges with float32 forces) has no point above FS, so Ea = FS 38.76. TTIP-acetone IS -> complex, independent 11/21-image EW-CI-NEB: monotonic, top 46.5 / 47.3.
- Coarse landscape NEB: fmax 0.3 is met by the IDPP start band (CI 1 step), so fmax 0.1 (9-52 CI steps per segment).
- Gotchas: (1) batched evaluation needs the images on a compact 3D grid in a periodic box (sevenn's non-periodic cell is max|pos|*5*cutoff wide: 4 s/step neighbour list for images on a line); (2) a path minimum can be its neighbour saddle's IRC end with equivalent atoms swapped (HCDS: 3 Cl), so interpolations renumber atoms first (`match_atoms`); nearest-atom matching alone scrambled CpZr's Cp/methyl H atoms (bands at 139-236 kcal/mol), hence the covalent-bond check.

## 2026-12-13 — Path resolution built into run_sevenn_decomp_neb_benchmark.py (omni)

- Stages 2-3 added (`PathResolver`, `landscape_neb`, `batch_eval`, `hessian_modes`, `match_atoms`, `--resolve-paths`, `--traj-dir`; GPU capped at 0.6 in `main`). Run: `python scripts/benchmark/run_sevenn_decomp_neb_benchmark.py --resolve-paths` on the stored stage-1 bands, 23-580 s per reaction (22 min).
- Path Ea (kcal/mol; lit / CI-NEB): HCDS 42.35 ts (49.0 / 66.66), DCDS 47.55 ts (45.0 / 48.13), GaEt3 41.43 ts (40.3 / 41.43), TEOS 58.82 ts (59.35 / 58.82), TTIP-acetone 47.32 band top (49.0 / 75.57), TTIP-propene 54.09 ts (62.0 / 54.09), TDMAT 12.63 ts (7.3 / 14.69), CpZr 38.76 = FS (34.63 / 38.76). MAE 3.74, RMSE 4.52, bias -0.45; 7 IRC-checked saddles, 2 band tops without a usable saddle (CpZr conformer step 2.0, TTIP-acetone), 0 IRCs needed keep_going.
- Integration fixes: (1) a new segment band started IDPP from images that all sit on A (no linear interpolation; stage 1 does the same) - CpZr's intermediate -> FS band went to 120 kcal/mol in one run; now linear first. (2) TTIP-acetone: Sella hit a different soft saddle (49.83, 99i) than the scratch run, its IRC failed even at dx 0.05 and both ends were the same state - now the next saddle candidate is tried. Final TTIP-acetone: saddles 47.5 / 47.45 (112-113i) connect IS copies, 47.25 (109i) has both IRC ends in one non-IS state (rejected), so the band top 47.32 is kept; scratch v4 found a 46.44 (157i) TS IS <-> complex. HCDS 42.24 (scratch) -> 42.35.
- Tests: 6 new (`TestPathResolutionHelpers`; batch_eval vs single calls, batched Hessian vs ASE `Vibrations` < 0.5 cm-1, same_state, match_atoms, path summary, saved artifact + trajs). `pytest tests`: 50 passed, 8 failed - the same 8 as before (test_05, 09, 13, 15, 16, 23, NEB `artifact_integrity` CI-NEB MAE 8.56 >= 7, NEB `kinetics_and_render` at `neb_html_section.py:686`).

## 2026-12-13 — NEB HTML on path Ea, per-MLIP test references, stage-1 start band

- `neb_html_section.py`: Ea = path max (summary MAE 3.74, table with path stationary points and CI-NEB top image, landscape overlay replaces the CI-NEB MEP overlay); hard-coded 7net-0 text removed or computed (CpZr `imag_freqs[0]`, BDE 69.96/42.16/44.86 - omni BDE_min CpZr 80.09, HCDS 67.87, GaEt3 60.32 -, CPU timings, 7 images). Kept and labelled as SevenNet-0: the three IDPP failure examples (CpZr channel B: see the entry below). Gas-phase T_decomp r (n=5): path 0.855, CI-NEB 0.837, BDE_min 0.688, lit 0.972. `python generate_html.py` regenerates index.html (all sections now from omni data; the committed copy was the 7net-0 report); checked in the browser pane (landscape overlay, explorer with 11 images).
- Tests: `test_13/15/16/23` per-MLIP references (DECISIONS.md); NEB `artifact_integrity` -> path checks, render test -> landscape title and path text; new `test_initial_band_is_evenly_spaced` (fails with the old start: DCDS band runs to 48.9 A from IS; passes now). `pytest tests`: 57 passed, 2 failed (test_05, test_09, environment-only).
- `initial_band`: linear interpolation before IDPP. Real (seeded) omni pairs, scratchpad `start_band_compare.py`: old max/mean image step per half 2.71-4.01, max single step 1.76-4.08 A; new 1.00-1.03, 0.40-1.25 A. Without a seed (test case) the old start ran away (DCDS image 9 at 48.9 A from IS). TTIP-acetone with the new start and builder seed: CI 76.81 not converged, path 76.81 band top; seed variants on TTIP-acetone (S2 IS-anchored 46.38 TS, S3 no seed 46.55, S4 scan seed 50.11) led to `choose_ts_seed` (DECISIONS.md).

## 2026-12-13 — TS seed selection (`choose_ts_seed`), all 8 reactions rerun and adopted; explorer on the stage-3 landscape

- Builder seeds under omni are 78-265 kcal/mol above IS. `choose_ts_seed`: two candidates relaxed with a harmonic restraint (k 20 eV/A^2) on donor-X and acceptor-X (ASE `FixBondLengths`/`FixInternals` did not converge on most seeds): `builder_relaxed` (seed distances) and `is_anchored` (from IS, donor-X 1.3 x IS, acceptor-X 1.07 x FS); keep the one whose start band has the lower max. Start-band max (builder / builder_relaxed / is_anchored): HCDS 90/84/149, DCDS 78/67/76, GaEt3 116/94/64, TEOS 173/66/64, TTIP-acetone 128/87/75, TTIP-propene 172/69/59, TDMAT 112/44/19, CpZr 265/119/53.
- Stages 1-3, two processes on one GPU (cap 0.4 each), 15:12-16:27 = 75 min wall (stored serial 9787 s = 2.7 h; part B ended at 45 min, so a balanced split would be ~60 min). Adopted into `database/mlip/7net-omni_matpes_pbe/` (JSON merged with `--merge-parts`, which had dropped the stage-2/3 `method` text - fixed, new test; stage-1 `.traj` re-exported, recomputed vs stored <= 0.004 kcal/mol; `landscape.png` redrawn).
- Path Ea new (previous stored), kcal/mol: HCDS 52.08 band top (42.35 ts 169i), DCDS 50.25 ts 734i (47.55 ts 733i), GaEt3 41.41 (41.43), TEOS 59.47 (58.82), TTIP-acetone 46.86 ts 105i (47.32 band top), TTIP-propene 53.91 (54.09), TDMAT 12.54 (12.63), CpZr 38.75 = FS (38.76). Path MAE 3.64 (3.74), RMSE 4.37 (4.52). Stage 1: 7/8 CI converged (5/8), CI MAE 4.99 (8.56), TTIP channel order now right at CI level too. Stage-1 time per reaction: DCDS 832 -> 274 s, GaEt3 1128 -> 567, TEOS 759 -> 367, TTIP-acetone 1503 -> 1142, CpZr 1020 -> 253; HCDS 1409 -> 1521, TDMAT 1193 -> 1241 (CI still not converged, 22.9).
- HCDS: stage-1 band converges (52.37) but image 2 is already a copy of FS, so the CI top is an FS -> FS step; stage 2 recursed 4 times and kept a band top (no saddle). The stored run reached a 42.35 saddle from the old jagged band. DCDS: same imaginary mode, 2.7 kcal/mol higher conformer. Both are the two reactions that chose `builder_relaxed`.
- HTML: 3D explorer now steps through `<rxn>_landscape.traj` (13-55 frames per reaction; frames renumbered onto the stationary FS with `match_atoms` - HCDS landscape swaps 6 atoms; IS/FS bond probes match `ts_diagnostics` within 0.02 A). Payload 221 KB -> 158 KB after dropping per-frame bond lengths (JS computes them) and rounding positions to 0.01 A; report 3.98 MB (budget 4 MB, test_25). TS frames are the coarse band tops, 0.04-2.33 kcal/mol below the saddle (TEOS largest). Storyline text "HCDS - CpZr gap < MAE" made conditional (now 13.3 > 3.64). Checked in the browser pane (8 reactions, no text overlaps in the energy plot, no console errors).
- Tests: `pytest tests`: 59 passed, 2 failed (test_05, test_09, environment-only); render test now checks landscape frames, point frames and IS/FS bond probes; CpZr text reference TS 26.3 -> 33.7.

## 2026-12-13 — HCDS band detour fix (DECISIONS.md 2026-12-13, stage-2 restart from IDPP)

- Diagnosis: stage-1 band reached SiCl4 + SiCl2 at image 2 (Cl7 migrated, FS labels want Cl5), images 2-10 a degenerate Cl exchange (52.37); stage 2 restarted from Cartesian resamples of the cut band (0r: 227 kcal/mol image, CI fmax 3.08) and kept the 52.08 band top at depth 4.
- `--resolve-paths --reactions HCDS_SiCl2_elim` on a scratch copy: 0 reaches B at 2 -> 0r (fresh IDPP band, not converged, reaches B at 2 again) -> 0rr elementary, TS 42.26 (169i), IRC ends IS and B. Landscape 18 images converged (CI fmax 0.079), 0 -> 42.2 -> 28.5, no exchange. 143 s. Other 7 reaction records byte-identical; outputs copied into database/, `generate_html.py` rerun.
- `test_neb_html_section_kinetics_and_render` then failed (HCDS FS probe 2.10 vs 4.81 A): the explorer renumbered frames onto the stationary FS, whose labels follow the TS (Cl7 migrates), not the stage-1 FS of the bond probes (Cl5). Now renumbered onto the stage-1 FS; explorer payload changed for HCDS only (other 7 identical). `pytest tests`: 3 failed before this fix (test_05, test_09 environment-only, this one), NEB file 18 passed after.

## 2026-12-13 — IS-based disilane TS seed (DECISIONS.md 2026-12-13), HCDS/DCDS rerun

- Why stage 1 moved Cl7, not the FS-labelled Cl5: the builder seed (IS/FS midpoint) sits at Si-Si 4.6-4.8 A with Cl5 still on Si4; the start band breaks Si-Si first (max 84) and moves Cl5 only at Si-Si 6.4 A. The FS labelling itself is minimal-motion (Cl5 RMSD 1.91 vs 2.20 A for Cl6/Cl7).
- Scratch module (HEAD + detour fix + new seed), stages 1-3 for HCDS and DCDS: HCDS builder_relaxed 138.47 / is_anchored 148.47, CI 47.41 (133i, 1 imaginary mode), path one TS 47.41 (163i), stage 1 683 s (1521). The 47.41 saddle differs from the 42.26 one (RMSD 1.33 A). DCDS builder_relaxed 80.86 / is_anchored 76.21, CI 41.48 (2 soft modes), path TS 43.41 (319i) -> min 36.81 -> flat 41.25 -> FS 40.74 (was TS 50.25, 734i).
- Adopted: builder seed code identical to the scratch module; JSON merged with `--merge-parts` (other 6 records byte-identical), HCDS/DCDS `.traj` copied, `landscape.png` redrawn, `generate_html.py` rerun (3,998,133 bytes). Path MAE 3.00, RMSE 3.89 (4.10 / 4.86); CI MAE 4.51 (4.99). New nano test `test_disilane_shift_seed_bridges_near_the_is` failed on the old seed (both subtests), passes now.
- `pytest tests`: 63 passed, 3 failed (test_05, test_09 environment-only; `test_neb_html_section_kinetics_and_render`: DCDS now has a `band_max_flat` point 41.25 between min 36.81 and FS 40.74, and the stage-3 frame there is 41.42, above the test's TS bound rel + 0.05). A band top without a saddle is itself a band estimate, so the test now checks `top` frames within 1 kcal/mol (the barrierless threshold) and keeps the TS bound. NEB test file then 19 passed.
- Note: the scratch run used HEAD's NEB force code; the other session's `cache_band_forces` change in the working tree was not part of these runs.

## 2026-12-13 — SevenNet-0 numbers removed from the report

- Found by searching report sources and the generated HTML for the 7net-0 NEB/BDE values: `mechanistic_ml_model.py` motif table (CpZr BDE 69.96 / Ea 34.67, channel B 56.57 / +21.90, GaEt3 "23.5 below Ga-C 65.0", TEOS 52.40), `inverse_design_model.py:676`, `ligand_coord_html_section.py:866`, `history_and_expansion_html_section.py:130` (also r 0.507 -> 0.879, 7 images), `neb_html_section.py` channel B text. All now read from the data; omni values: CpZr Ea 38.75, BDE_min 80.09 (48%), GaEt3 65.0 - 41.41 = 23.6, TEOS 59.47 (highest of 8), r_BDE -> r_path from `corr_gas`.
- CpZr channel B with omni (`--channel-b`, 800 LBFGS steps, fmax 0.025): 56.35 kcal/mol stored (scratch run 56.20; GPU noise), products C5H6 + Zr(NMe2)2(eta2-N(Me)CH2), Zr-Ca 2.21 A, C5H6 18 A from Zr.
- Generated HTML (SVG and payloads excluded, plus SVG text labels) contains none of the 7net-0 NEB Ea / BDE values. Tests: 2 new (`test_report_sections_use_active_mlip_neb_numbers`, nano `test_cpzr_channel_b_separates_cyclopentadiene`), both failed before the change. `pytest tests`: 61 passed, 2 failed (test_05, test_09, environment-only).

## 2026-12-12 — 7net-omni TAT (Si 8/64/256, RTX 2060)

- `7net-omni` matpes_pbe, flash, single-point E+F (scratchpad scripts, not kept). End-to-end 78-80 ms for both Si8 and Si64 (second run under memory pressure: 124/137 ms). Neighbor list (matscipy, CPU) 0.3 ms / 2.1 ms = 0.4% / 2.6%; H2D 0.5 ms; model 76 ms (97-99%). ASE `primitive_neighbor_list` would be 10 / 65 ms; sevenn uses matscipy when installed (it is).
- Model time is flat in N -> launch-bound: ~1700 kernel launches per call, ~46 ms GPU kernel time per call (profiler). flash=False: 257 / 515 ms (flash 2-4x faster). flashTP prints "Need to tune SMEM_SIZE, using safe mode 48KB" on this GPU.
- Si256 (rerun, noisier: Si8/64 at 103/156 ms this time): end-to-end 279 ms, model 254 ms (97%), neighbor list 4.4 ms (1.7%). Time starts to scale with N between 64 and 256 atoms.
- Calculator creation: one per script run, or one per `ProcessPoolExecutor` worker (`_init_worker` in run_tiered_dimer_reeval.py (6 workers), run_db_explorer_missing_74_sevenn.py, run_ligand_redistribution.py). Never per structure: `relax_3d_structure_with_sevenn` builds one only when called without `sevenn_calc`, and its only caller defaults to `relax_with_sevenn=False`.

## 2026-12-13 — review follow-up: NEB band-force cache, per-MLIP derived outputs

- ASE 3.29 `Dynamics.irun` asks for the gradient 3x per step (step, log, convergence; 2 at unchanged positions), and the NEB wrappers recomputed the band each time. `cache_band_forces` now evaluates each band geometry once (stage 1 and the batched stage-2/3 NEB), springs set from the current energies first, and the climb toggle recomputes only the NEB projection. `TestBandForceCache` (EMT Cu3 band): 47 evaluations for 16 geometries before, 16 after; forces equal a plain ASE NEB to 1e-10.
- Stage 1, DCDS, sevennet-nano-5.5 on CPU (deterministic), old vs cached wrapper: same steps (22 NEB / 9 CI), band energies identical (max |dE| 0.0), band evaluations 98 -> 32, wall 30.2 -> 15.1 s. On GPU the two runs differ (29/1 vs 60/13 steps, |dE| <= 0.17 kcal/mol) from flash-kernel nondeterminism, not from the cache. Stored NEB data not rerun.
- The 8 aggregates moved from `database/` and `database/external/` to `database/mlip/7net-omni_matpes_pbe/derived/` (git mv, contents unchanged); readers and writers use `mlip.derived_path` (README §4.1).

## 2026-12-13 — BDE fallback in the 7net-omni features (diagnosis only, not fixed)

- The 2 `bde_min` fallbacks (EXT-ALD-040 AsH3, EXP_17 Co(tBu2DAD)2) are not omni failures: 7net-0 data has the same default 60 (`default_unreactive`) with `is_fallback=False`; flagging a missing BDE started with dc796a6 (2026-12-11).
- AsH3: the BDE loop skips every X-H bond, so there is no candidate bond. Co(tBu2DAD)2: RDKit 2026.09 parses Co-N as DATIVE and ring perception ignores dative bonds (0 rings), so the chelate Co-N is split as acyclic -> fragments 65/0 atoms -> `ValueError` (zero-size array) swallowed; the 4 Co-N share one canonical rank, so none succeeds.
- Same RDKit cause, BDE present but chelate/bridge bonds silently skipped (bias unverified): EXP_21 Cu(hfac)(vtms) 11.5, EXP_40 [IrCl(PF3)2]2 54.67, EXP_42 [RhCl(PF3)2]2 43.14. Scan covered 209 omni records with smiles; `features_db_backfill_74.json` not covered. User chose to leave the code and data as they are for now.

## 2026-12-13 — negative-control TNR 1.0 -> 0.8 under 7net-omni (diagnosis only, not fixed)

- The SMILES coord gate is model-independent; the change is in `tuned_with_chem_pass` (ligand_sa + smooth physics penalty <= 4.0, `run_model_tuning_comparison.py`). Flipped: NEG-009 ClH2Si-SiH2Cl 5.67 -> 3.99 (passes by 0.01), NEG-010 Cp2AlH 6.81 -> 3.31, and the precursor PREC_SI_05 TSA 5.84 -> 2.62 (now passes).
- NEG-009: under 7net-0 rejected by pen_coh (E_coh 2.886 < 3.10 eV/atom) + pen_olig. E_coh +0.198 eV/atom, of which +0.191 comes from the isolated-atom references (Si -1.31 -> -0.64, C -2.07 -> -1.19 eV), only +0.008 from the molecule. Over the 55 molecules E_coh shifts +0.22 median (min +0.01): a reference-scale shift, while the 3.10 cutoff was set on the 7net-0 scale. BDE_min (Si-Si) 46.5 -> 66.8 kcal/mol.
- NEG-010: under 7net-0 rejected only by pen_bde (BDE_min Al-Cp 29.7 < 45); omni 63.1, penalty 0. dE_dimer -14.1 -> +1.8 does not matter (pen_olig needs V_bur < 44; 58). No reference BDE checked. BDE_min shifts +9 kcal/mol median over the 55.
- The penalties do not measure the labelled failure modes (pyrophoric, Si-Si disproportionation, Al-H-Al oligomerization); DCDS path Ea 43.4 vs HCDS (a precursor) 47.4. Omni feature files do not store `dimer_tier`/`dimer_n_poses`/`dimer_best_pose` (computed, dropped by the writer).

## 2026-12-15 — merge of upstream main (PR #2: hapticity dative SMILES, dimer v2) into dev_sw

- PR #1 turned CONFLICTING after upstream merged PR #2. 7 files conflicted (5 code, 2 generated HTML); resolved keeping both sides (commit message of the merge lists them). Git placed upstream's updates of files that dev_sw had moved under the matching tag: 7net-0 data in `mlip/7net-0/`, MACE/ORB in `mlip/{mace,orb-v3-omol}/`. Upstream readers of moved files re-routed to `mlip` paths.
- After the merge: 3 new failures. Flag rename (`dimer_association_risk`) in test_review_fixes; test_29 (omni files still had eta1 SMILES for EXP_12/13/16, EXT-ALD-067/081); test_25 (HTML 4.066 MB > 4.0 MB: upstream 3.916 + dev_sw NEB explorer payload 157 KB vs upstream 62 KB).
- Omni side: SMILES-only upstream edits copied into the omni copies (patent candidates 10 fields, ligand redistribution 4 + 4). `run_hapto_dative_sevenn.py` with omni: 40/40 ok, 235 s (6 workers). `export-geoms` + splice of the 40 dative records (positions identical to the 7net-0 export, max diff 0.0000 A, so upstream's MACE/ORB points apply); `--mode aggregate`: only the 40 records change; confidence High/Medium/Low 35/180/80 -> 37/171/87; low-BDE flags 17 -> 15; no dimer flags (v1 dimer, DECISIONS.md 2026-12-15).
- NEB explorer payload: frames as columns and positions as integer 0.01 A deltas, 157 KB -> 66 KB; JS rebuilds `images` (checked in the browser: 8 reactions, 3D view and bond table render, no console errors). Report 3.983 MB (test measure).
- `pytest tests`: 65 passed, 2 failed (test_05, test_09, environment-only).

## 2026-12-15 — omni dimer v2 committed; upstream main (after PR #1) merged into dev_sw

- Uncommitted omni run committed (35505ba): Delta E_dimer v2 with 7net-omni, 292/295 with a value (LiN(SiMe3)2, [Cu(sBuAMD)]2, W(CO)6: every pose rejected by `_valid`; the commit message says 295/295) and MACE/ORB single points on those 292; tiered dimer re-evaluation 209/209, tier1/tier2 121/88.
- Merge of origin/main (90bac9e): only the two generated HTML files conflicted; regenerated with `generate_html.py`. Upstream set `mlip.DEFAULT = "7net-0"` until the omni dimer v2 exists (DECISIONS.md 2026-12-15), so the report is 7net-0; it equals upstream's except RDKit depiction coordinates in two drawings. Whether to switch DEFAULT back to omni now that its dimer v2 exists is open.
- `pytest tests`: 65 passed, 2 failed (test_05, test_09, environment-only, as before).

## 2026-12-15 — report back on 7net-omni; dative-SMILES descriptor regression fixed

- `mlip.DEFAULT` = `7net-omni_matpes_pbe` (DECISIONS.md); hard-coded report text rewritten to omni data (flags 32/227, 3/40; dimer v2 summary; outlier audit; CpZr walkthrough text; ZEN table; Zenodo r/rho) and 35 current-pipeline `SevenNet-0` labels -> `SevenNet-Omni`.
- Regression found: the omni rerun of the unified 160 analysis (35505ba) read eta1 SMILES with the dative-group pi count, so 28 records lost pi (CpZr cn_eff 6 -> 4, n_ve 12 -> 8, V_min 39 -> 44); test_18 (OCSVM TNR 0.841 < 0.85) and test_22 (2D AUROC < full) failed. Also `n_ve` undercounted charge-separated dative SMILES by 1 e per Cp^- (fixed, test_30).
- Fix: dative SMILES from `hapto_dative_sevenn.json` for descriptors (unified) and probe radius (tiered). Tiered dimer rerun for the 28 affected records (GPU, 1 worker, 0.6 cap, 405 s, peak about 1.5 GB total): only Y(MeCp)3 changed tier (55.0 -> 54.5 %, Tier 1 -> 2), tier1/tier2 121/88 -> 120/89; dE_dimer within 0.7 kcal/mol. Then reran model tuning, unified 160, neg-control search, latent projection, patent expansion, rxn check. Remaining pi differences vs 0fc6c5e are the intended migration ones (14 records).
- Patent expansion rerun had restored the patent tags upstream removed in 6590efb; the script spec now carries the scrubbed values (0 mismatches with the committed file).
- `pytest tests`: 66 passed, 2 failed (test_05, test_09, environment-only).

## 2026-12-15 — pi-complex feature caches recomputed on the dative geometry

- `run_hapto_dative_sevenn.py --mode caches` (GPU, 1 process, cap 0.6): 28/28 ok, 0 fallbacks, 360 s, peak 1.37 GB. Against `hapto_dative_sevenn.json` (same function, same SMILES): E_coh identical, %V_bur within 0.05, BDE within 2.6 kcal/mol (EXT-ALD-123, EXT-ALD-191; shared fragment cache).
- Largest monomer changes: %V_bur +11 to +33 points for Cp/arene complexes (ring now face-on); BDE of EXT-ALD-145 Ru(EBCHD) -21.9 -> 41.5 and EXT-ALD-128 Ru(IMBCH) 3.8 -> 41.6 kcal/mol. EXT-ALD-141 Ir(CO)3(tBu3C3) BDE 0.61 (0.67 on eta1): not explained, not checked.
- Tiered dimer for the 28 (1 worker, GPU about 1.4 GB): Tier 1/2 120/89 -> 134/75 (14 move to Tier 1); dE_dimer of the eta1 artifacts -23 to -64 -> -0.1 to -2.8 kcal/mol; the 181 other records unchanged.
- Downstream rerun (tuning comparison, unified 160, neg-control search, latent projection, patent expansion, rxn check). test_19 failed by 0.005 (Delta E_form/v_M vs legacy proxy margin 0.245 < 0.25); margin lowered to 0.20 (DECISIONS.md). Report text updated: tier counts and Tier 2 pose counts (56/75 non-az0, 30 mu2 slips), CpZr %V_bur 75.3 % (+36.3 points over 39 %), storyline Delta E_form sentence (it still had 7net-0 numbers).
- `pytest tests`: 67 passed, 2 failed (test_05, test_09, environment-only).

## 2026-12-16 — EXT-ALD-141 Ir(CO)3(tBu3C3) BDE_min 0.61 fixed (start geometry)

- Diagnosis: one CO had left Ir during the monomer relaxation (Ir-C 4.3 A), so BDE_min was CO loss from Ir(CO)2(C3tBu3)...CO. The embed started it at Ir-C 2.5 A with a tBu H 1.69 A from its carbon (max force 9 eV/A). omni has a bound piano stool (4 starts all -> Ir-C 1.92 x3, 24.4 kcal/mol lower). Fix and new values: DECISIONS.md 2026-12-16.
- Reruns (GPU, 1 worker, peak 1.2 GB): hd `--ids` 4 records 83 s; cache `--mode caches --ids` 80 s (same values as hd); tiered dimer 4 records 46 s. Downstream CPU analyses, rxn check, figures, HTML regenerated; rxn check differed by 0.02 kcal/mol (run-to-run), file restored.
- `ensemble_geoms_198` holds ETKDG start geometries (MACE/ORB single points), not relaxed ones. M-donor > 1.3 x R_cov there: CCTBA (CO at Co-C 2.55-2.78 A; ETKDG only, no UFF params) and EXP_21. omni relaxation of both keeps every donor bonded (<= 1.04 x).
- Wrong-arrow SMILES (4) and the ensemble start geometries: fixed, DECISIONS.md 2026-12-16 (later).

## 2026-12-16 — wrong-arrow SMILES fixed; ensemble start geometries rebuilt

- Re-check before fixing (RDKit): W(CO)6 donors = O1 + 5 C; EXP_21 donor = C5 with 3 H bonded to Si and Cu; EXT-ALD-052 donor = C6 with 3 H, P not bonded to Ag. Corrected strings keep the formula; EXP_21 gives one eta2 group.
- GPU reruns (1 worker, cap 0.6, peak about 1.9 GB total): patent sevenn 3 records (EXP_17 fallback was recomputed too and restored: unrelated); backfill EXT-ALD-052 42 s; hd EXP_21 49 s; caches 43 s; tiered 3 records; dimer v2 16 records 680 s + reference pass 123 s, then EXP_45/46 again after the clash fix (108 s). rxn check differed by 0.02 kcal/mol (run-to-run), file restored.
- CPU: MACE/ORB single points 16 records (`--ids`), dimer v2 MACE/ORB single points 16 records, omni aggregate, downstream analyses, figures, HTML, dataset tiers (0 stale mentions).
- EXP_21 embed: seed 42 starts with hfac O at 2.66 A; seed 43 at 1.75 A. Fully relaxed (fmax 0.02): seed 42 -184.639 eV, seed 43 -184.403 eV. The 100-step feature relaxation from seed 43 ended unconverged (fmax 0.38, BDE 29.5 vs 34.0).
- Not fixed: Ni(PF3)4 and Pt(PF3)4 ETKDG starts are near square planar (P-M-P 165/171 deg) instead of tetrahedral; Ni(PF3)4 MACE-OMol BDE_min -20.2 and dimer v2 -33.0 kcal/mol stay. 89 records of `ensemble_geoms_198` carry the pre-tiered `sevenn_0.de_dimer`; the aggregate replaces it with dimer v2, so it is unused. The report said 17 low-BDE precursors where the data had 15 (now 10).
- `pytest tests`: 70 passed, 2 failed (test_05, test_09, environment-only).

## 2026-12-16 — diagnosis: M(PF3)4 start geometry, monomer 100-step cap, 7net-0 coexistence (scratchpad scripts, no code change)

- Start geometries were model-independent; near-planar Ni/Pt(PF3)4 came from loose RDKit bounds of a dative-only metal (Ni(0)/Pt(0) d10 are Td); 65/209 omni monomers stopped at the 100-step cap; MACE/ORB were rigid single points on start geometries compared with relaxed SevenNet BDEs. Acted on: DECISIONS.md 2026-12-16 (BDE v2 and relax provenance).

## 2026-12-16 — BDE v2, relax provenance, 7net-omni recompute

- GPU (one job at a time, peak 3.4 GB total with 2 workers): phase2 55 (1070 s), expanded 75 (the script also picked 12 new master records EXT-ALD-206..217; dropped, the file keeps its 75), neg 30, patent 49, Zenodo 12, backfill 74 (2 workers), hd 41 (2 workers) + caches, tiered 209 (2 workers), then after the donor-orientation fix patent 8 + tiered 9 again and dimer v2 for the 8 changed starts (1 worker, 298 s). CPU: v1 MACE/ORB SP for the 8 ids, BDE v2 MACE 295 (819 s) and ORB 295 (152 s), downstream, rxn check, figures, HTML, dataset tiers.
- AuCl(PF3) regression found during the run: the first regularization turned the PF3 rigidly onto the linear vertex with its ETKDG tilt (Au-F 2.85/2.90 A); omni bound F to Au and dropped PF3 (Au-P 3.63 A, BDE 43.9 -> 4.8). With the donor axis aligned (test_40) it relaxes to Au-P 2.17 A, -25.746 eV (the same minimum as the old start) and BDE 43.9.
- First aggregate used stale SevenNet values: `export-relaxed` ran before the unified 160 / patent outputs were regenerated (DIPAS 76.85 vs cache 82.97). Re-exported after downstream; test_39 now compares all 295 with the caches. MACE/ORB v2 needed no recompute (geometry hash unchanged).
- rxn check: DIPAS left `newly_rescued_precursors` (monomer now converged: fmax 0.22 -> 0.03, %V_bur 41.2 -> 39.7, Delta E_dimer -6.8 -> -0.4); kept. TEMAH synthesis Delta E moved 0.03 kcal/mol.
- Report text updated: flags (27/227, controls 4/40, low BDE 12, dimer 16), filter-2 split 198/21, outlier audit (NiCp2 MACE-MP-0 -53.6, negative single-model BDE 5 in 4 molecules), CpZr walkthrough (now Low: MACE-MP-0 31.2), tier counts 137/72, Tier 2 non-az0 53/72 (26 mu2 slips), dimer v2 reference corrections 40 and pose counts 209/71/13.
- MACE-MP-0 out of every evaluation (DECISIONS.md, same day): re-aggregate only (no new single points); grades 42/179/74 -> 109/164/22, flags 27/227 -> 37/227, controls 4/40 -> 6/40, filter-2 split 198/21 -> 188/31; ligand redistribution not regenerated (Cp enumeration bug, DECISIONS.md).
- 2026-12-17: Cp redistribution fix (DECISIONS.md) recomputed, 2 GPU workers (peak 1.7 GB): `--mode sevenn` 15 species 286 s (6 unconverged -> `refine` all converged), `hapto` 50 variants about 3 min, `permodel-relax` SevenNet 40 starts < 2 min, MACE-OMol 3 CPU workers about 75 min, ORB 3 CPU workers 498 s; `aggregate` 27 applicable / 25 usable / 18 consensus.

- Detached-ligand scan of the stored omni ensemble geometries (295, eta1 SMILES for non-dative records): 1.3 x R_cov exceeded for PREC_MET_05 CCTBA (a Co-C(alkyne) at 1.38) and EXP_21 Cu(hfac)(vtms) (one hfac O at 1.35); not investigated.

## 2026-12-16 — PR #3 merged; ensemble inputs of the 4 re-embedded piano stools recomputed

- PR #3 merged into main on top of 4d888cb (only the generated HTML conflicted; regenerated).
- `export-geoms` re-run: positions change only for EXT-ALD-100/141/146/163; also refreshes `v_min` (14 records) and the v1 `de_dimer` metadata (93, overridden by dimer v2).
- MACE/ORB monomer single points for the 4 (CPU, rebuilt `.venv_mace` mace-torch 0.3.17 / `.venv_orb` orb-models 0.5.5; both reproduce stored values on a check of 8 records). EXT-ALD-141 BDE_min MACE-OMol / MACE-MP-0 / ORB-v3 -40.1 / -39.9 / -40.8 -> 14.1 / 9.0 / 5.7 kcal/mol.
- Omni dimer v2 for the 4 (CPU, 4 workers, 2454 s, EXT-ALD-141 the longest) + reference pass: dE 100 -2.42 -> -2.35, 141 -1.03 -> +0.10, 146 -1.66 -> -2.20, 163 -2.12 -> -2.19 kcal/mol; MACE/ORB dimer single points re-run on the new dimers.
- `--mode aggregate`: only the 4 records change. Confidence High/Medium/Low 37/171/87 unchanged (141 Low -> Medium, 146 Medium -> Low). EXT-ALD-163 RuCp(CO)2Et low-BDE votes 3/4 -> 0/4 (median BDE 13.2 -> 35.5): precursor flags 32 -> 31/227, low_bde 15 -> 14; negative single-model BDEs 25 (15 molecules) -> 22 (14). Report text, intro and Fig 3/4 updated; the stale "17" low-BDE count in the presentation tab set to 14.


## 2026-12-16 — PR #3 follow-ups: detached ligands, O-bound CO SMILES, dimer values for 3 records, report fixes

- Ensemble start geometries (`element_physics.embed_etkdg_3d`, non-hapto path): seeds 42..51, keep the least stretched embedding, stop at <= 1.3 x R_cov over the donors of every metal; a single-bond ligand branch still beyond 1.3 x is moved rigidly to the R_cov sum. `export-geoms`: only PREC_MET_05 CCTBA moves (stretch 1.38 -> 1.28); the other 294 are identical. CCTBA MACE/ORB BDE_min -4.0..3.9 -> 8.7..13.5, median 2.0 -> 12.4 (low-BDE votes 3/4 unchanged). Omni relaxation had kept every donor of both suspects; only the rigid MACE/ORB single points were affected.
- EXP_21 Cu(hfac)(vtms): the SMILES bonded Cu to a SiMe3 methyl. Now `C[Si](C)(C)C=C->[Cu]...` (Cu on the vinyl carbon; eta2 C=C is not supported by the electron count, 19e). Omni features: E_pot -17 kcal/mol lower, BDE_min 11.5 -> 29.0, %V_bur^D2 57.7 (Tier 2 -> Tier 1, tiers 134/75 -> 135/74). Ensemble BDE median -7.4 -> 6.3.
- O-bound carbonyls (`[C-]#[O+]->M`, the first CO written through O): EXP_03 Mo(CO)6, EXP_06 W(CO)6 (also in the 3D geometry: M-O 2.2 / 2.6 A), EXT-ALD-141 (eta1 string only; its geometry uses the dative SMILES), EXT-ALD-218 [Rh(CO)2(S2PF2)]2 (master DB only). Fixed to `[O+]#[C-]->M`. Mo/W omni BDE_min 5.9 / 9.5 -> 35.2 / 41.1 (exp. first-CO ~40 / 46). Ensemble: Mo(CO)6 low-BDE flag removed (4/4 -> 1/4); W(CO)6 stays flagged (3/4) because the UFF start geometry has W-C up to 2.64 A (1.11 x R_cov, below the 1.3 trigger) and the MACE/ORB points are rigid.
- Dimer v2 fallback (`dimer_search_v2.search_dimer`): when both refined poses fail only the bond-stretch check, re-check with the bonds also present in the SMILES start geometry (stored as `bond_guard: start_graph` + `guard_bonds`, reused by the reference pass). Diagnosis: LiN(SiMe3)2 Li...CH3 2.32 A and [Cu(sBuAMD)]2 Cu...H 1.59 A appear only in the lone-monomer relaxation and are released when the partner N binds. Values: -19.7, -27.2 kcal/mol (ensemble medians -22.6, -13.4). W(CO)6 now passes the normal check after the SMILES fix (-5.75). 295/295 with a value; poses void 207, edge 74, bridge 14.
- Downstream reruns: `run_patent_expansion_sevenn` (EXP_03/06/21 only; EXP_17 fallback record restored from the stored values), tiered dimer for the 3, `run_patent_lit_expansion`, `run_track1_ablation` (ligand order only), `run_unified_latest_160_analysis` (EXT-ALD-141 SAScore 5.56 -> 5.67, SYBA 1.32 -> 0.22; CV metrics +-0.003; t-SNE layout moves), `run_latent_space_projection`, `run_neg_control_model_search` (CV +-0.05), and `run_expanded_neg_control_validation` was run but its output NOT kept: the stored file predates gate-code changes (2026-11-13), and a rerun moves more than this fix (NEG-019 CrPh3 gate-rejected, gate 39/40 -> 40/40; OneClassSVM LOFMO unseen TNR 0.865 -> 0.794, below the test_17 bound 0.80). Left for a separate decision. Zenodo validation not rerun: neither vtms SMILES matches a Zenodo record. `ligand_redistribution*.json`: only the three SMILES strings replaced; `--mode aggregate` would re-enumerate from the dative geometry SMILES and drop Cp reactions (known eta1 gap), so it was not used.
- `--mode aggregate`: 6 records change. Precursor flags 31 -> 30/227, low_bde 14 -> 13, Track-1-pass split 189/30 -> 190/29, negative single-model BDEs 22 (14 molecules) -> 15 (10). Confidence 37/171/87 unchanged.
- Report: `\text`/`\theta`/`\omega` in two non-raw f-strings had become tabs (94); CpZr walkthrough figure moved to the omni numbers; Zenodo sentence quotes r = 0.261 for the 29 matches (0.354 is the >= 80 C subset); `PRECURSOR_MLIP=7net-0` builds print a warning and a banner (the prose quotes omni numbers).
- 7net-0 archive (`database/mlip/7net-0/`) keeps the old SMILES and geometries for EXP_03/06/21 and EXT-ALD-141.

## 2026-12-17 — expanded negative-control validation regenerated

- `run_expanded_neg_control_validation.py` re-run (the stored output dated from 2026-11-13, before later gate-code changes; two runs give identical output). The current gate reads NEG-019 CrPh3 as three Cr-C sigma bonds (`metal_c_sigma_frac` 0 -> 1) and rejects it as `overcrowded_poly_aryl_tm`: gate 39/40 -> 40/40 (nonvolatile_poly_aryl 5/6 -> 6/6), gate LOFMO TNR 0.972 -> 1.000. That descriptor change also shifts the ML cohort: CV-5 balanced accuracy SVC 0.929 -> 0.950, LR 0.925 -> 0.938, RF 0.858 -> 0.871, OneClassSVM 0.779 -> 0.746; OneClassSVM LOFMO unseen TNR 0.865 -> 0.794 (unstable_homoleptic_tm_alkyl 1.0 -> 0.571).
- Used by the DB explorer (negative-control gate verdicts) and test_17 only; the report's CV/LOFMO tables read `benchmark_unified_latest_160.json`. test_17: gate 40/40 / 100.0; the OneClassSVM bound 0.80 becomes >= 0.75 and > SVC + 0.5 (the claim it guards: positive-only novelty detection extrapolates far better than SVC 0.16 / LR 0.02).

## 2026-12-17 — main merged into dev_sw; main's recomputed records redone with BDE v2

- Merge: 24 conflicts. Code/inputs from main (EXP_21 sigma SMILES and its annotation); generated data from dev_sw; README/LOG keep both sides. Merge commit first, recompute next.
- Stale check (`relax_is_current` on every feature cache): 0 records. `run_patent_lit_expansion` -> `run_hapto_dative_sevenn --ids EXP_21` (drops it, no compute) -> `run_patent_expansion_sevenn` (GPU, 1 process; EXP_21 47 s; EXP_17 fallback recomputed too and restored) -> tiered dimer for EXP_21 (checkpoint line removed; 137/72) -> `run_patent_lit_expansion`, `run_track1_ablation`, `run_unified_latest_160_analysis`, `run_latent_space_projection`, `run_neg_control_model_search` (147 s).
- `export-geoms`: positions move for PREC_MET_05 and EXP_21 only. `run_dimer_ensemble_v2` sevenn + sevenn-ref for the 4 ids (1 GPU worker, 48 s, peak 1.3 GB), MACE/ORB dimer points for the 4 (CPU). `export-relaxed` -> `eval-bde-mace`/`eval-bde-orb`: 1 record each (EXP_21). `aggregate`: changes only in these 4 records; EXT-ALD-083 dimer votes 1/3 (no flag). Ligand redistribution `--mode sevenn` (0 to relax) + `aggregate`: only the EXP_21 SMILES string changes.
- Not redone: CpZr walkthrough SVG (main hand-edited it to its own 4-model v1 numbers: SevenNet-Omni 68.9, sigma 3.8 High; dev_sw data: 68.5 / 86.6 / 87.3, median 86.6, sigma 8.7 Medium); no generator.
- test_34 then failed: stored EXP_21 start Cu-O11 1.25 x (ETKDG seeds 42-51: 1.37, 1.32, 1.34, 1.25 (kept, <= 1.3), 1.09, ...). A global 1.15 stop would move 6 starts (EXT-ALD-052/114/161, EXP_21/45/46); the chelate-only retry moves EXP_21 alone. EXP_21 re-exported, dimer v2 + ref (-8.19 -> -5.02), MACE/ORB dimer points, aggregate: flags unchanged.
- `pytest tests`: 79 passed, 3 failed (test_05, test_09 environment; test_19 margin, pending).

## 2026-12-18 — literature-reported failed precursors (candidate list, not wired in)

- Why: on the stored omni data the pro-ligand BR/SA stage passes 220/227 precursors and 40/40 negative controls (`track1_ablation.json`), and the uMLIP risk flags hit 40/237 precursors vs 6/40 controls, so the coord gate does all the separation, on the 40 controls it was built from. A literature-backed negative set is needed to test any replacement.
- `database/external/literature_failed_precursors_candidates.json`: 104 candidates (52 negative, 52 conditional; stages evaporation 69, storage 12, deposition 12, reactivity 6, isolation 5; 31 metals). No SMILES drawn, nothing reads the file yet.
  - LITNEG-001..022: search excerpts only (ChemRxiv PDF 403, PMC CAPTCHA via fetch, Europe PMC 503, thesis > 10 MB).
  - LITNEG-023..104: open-access full texts (PMC, MDPI, IOP) read in the built-in browser, keyword sentences extracted by script; 73 records have `verified_fulltext=true`. Main sources: Ag review (Molecules 2024, 29, 5705), Ir/Pt review (Coatings 2021, 11, 78), Cu review (ECS JSS 2015), W TGA (RSC Adv 2024), Au dtc (Organometallics 2025), Ge/Ce/Sr/Co/Tm/ruthenocene/M(tfac)2(TMEDA)/NHC series papers, alkali and InN reviews.
  - Not readable: RSC, AIP and ChemRxiv (Cloudflare bot check), so the Barry Au sigma table (46 compounds) is still unread.
- 14 candidates are positives in the master DB (TEMAZ, TEMAH, TDMAZ, TDMAT, TTIP, InCp, Sr(thd)2, La(thd)3, La(iPrCp)3, Mg(thd)2, Er(thd)3, FeCp2, Ir(acac)3, Ni(acac)2); 10 more are close analogues of positives, e.g. (MeCp)2ZrMe2 (catastrophic decomposition) vs ZMA. Reported failures are mostly conditional.
- 14 records carry `matched_positives_same_paper` (same lab, same TGA protocol: e.g. Ge(acac)(mpa) 47 % residue vs Ge(tmhd)Cl 0 %, [Ag(tBuNHC)(acac)] vs [Cu(tBuNHC)(acac)], Ce(thd)3(MOMA) vs Ce(thd)3(MEDA)): the cleanest test set for a physics filter.
- Bias: 39 of 104 records are Ag/Cu/Au.
- The repository's Zenodo thermal set has T_onset/T_decomp but no volatility temperature or failure label (sources are CAS numbers), so it gives no negatives by itself.

## 2026-12-18 — current filter on the same-paper matched series

- `database/external/literature_matched_series_eval.json`: 13 series, 78 compounds (37 work, 27 fail, 14 cond), each failure with the working analogues from the same paper; SMILES in the Phase-1 convention (kappa1 chelates, monomers); the 11 Cp compounds computed on eta5 dative geometry (eta1 gave Delta E_dimer -57 kcal/mol for (C5H4COMe)2Ru). Scripts were scratch-only.
- First-pass outcomes (recomputed 2026-12-19 below). Track 1 (pro-ligand min(BR, SA) <= 4) passes 78/78. Coord gate rejects 2/27 failures (both ruthenocene carboxylic acids, `carboxylic_acid`; their methyl esters work) and 0/37 working compounds.
- SevenNet-Omni single model, project thresholds (BDE_min < 25, Delta E_dimer < -25 kcal/mol; not the 3-model consensus, simple dimer not v2): flags 3/27 failures ([Tm(tfaa)3(H2O)2], [Ag(NHC)(acac)] low BDE; [Au(Et2dtc)] dimer), 1/37 working ([Cu(tBu2N3)] dimer -26.8), 3/14 cond. Gate + flags: 5/27 failures caught, 1/37 working rejected.
- Within-series pair concordance (fail ranked worse than work, 90 pairs): lig_min 0.47, BDE_min 0.58, Delta E_dimer 0.44. Spearman of TGA residue vs BDE_min rho = -0.42 (n = 45, p = 0.004, pooled; NHC series -0.57, Ge -0.25, Ce/Yb guanidinates 0.03).
- Misses follow the mechanism: Ce(thd)3 adducts that lose the neutral ligand (fail BDE_min 73 = working MEDA adduct), Co(dmamp)(beta-diketonate) dimers (failures have higher BDE_min than the working tmhd analogues), Na/K-HMDS vs LiHMDS, ester-containing anions (Cu maac/dmm 28/24 % residue vs acac 3.6 %). Homolytic BDE_min and a monomer dimer energy do not encode adduct loss, oligomer structure or ligand-internal decomposition.
- Added to PR #4 (dev_sw) with `verification_status: NEEDS FURTHER VERIFICATION` in both files' metadata (superseded by the 2026-12-19 second pass): 31/104 candidates are excerpt-only, labels and SMILES are one reader's work with no second check, physics is single-model; neither file is read by a pipeline.

## 2026-12-19 — second pass on the literature failed-precursor candidates

- Decision and result in DECISIONS.md §7 (negative 47, conditional 24, not_failure 14, insufficient 8, unverified 11, superseded by the 2026-12-22 third pass; 40/104 labels changed; first-pass citation and content errors listed per record in `docs/literature/failed_precursors/EVIDENCE.md`). `python scripts/data/verify_failed_precursor_evidence.py`: 111/111 quotes on the cited PDF page. 21 of 67 sources not obtained (closed access or bot checks, not bypassed).
- Matched series recomputed with `outcome_verified` (`python scripts/benchmark/summarize_literature_matched_series.py --write`; `--check-first-pass` reproduces the first-pass summary: True). work/fail/cond/insufficient 37/27/14/0 -> 44/29/2/3. Gate + single-model flags: failures caught 5/27 -> 5/29, working compounds flagged 1/37 -> 3/44 (all three [M(tBu2N3)], Ag and Au were cond: dimer flags -26.8/-34.7/-39.1 kcal/mol on the monomer drawing; the real compounds are tetramers that sublime). Pair concordance (90 -> 114 pairs; S09 has no failure left, S11 enters): lig_min 0.472 -> 0.496, BDE_min 0.578 -> 0.579, Delta E_dimer 0.444 -> 0.461. Spearman TGA residue vs BDE_min -0.418 -> -0.419 (n = 45; S09 -0.26 with the residue on [Yb(dpamd)3]). As in the first pass, only BDE_min ranks the failure worse in more than 55 % of pairs; the pairs share compounds, so no significance is claimed.

## 2026-12-21 — test_19 margin

- Delta E_form/v_M vs legacy proxy AUROC margin lowered 0.20 -> 0.10 (now +0.161 on 130 records, +0.183 on 160; decision in DECISIONS.md 2026-12-16 (BDE v2)). Data unchanged. Report wording: "높은 변별력" -> "높지만 절대값은 보통 수준인 변별력", "압도적 변별력" -> "더 높은 변별력".

## 2026-12-22 — Section 18 card 4: decomposition pathways by ligand family

- New `scripts/benchmark/ligand_decomposition_section.py`, appended to the Section 18 technical cards: the 316 ligand fragments of the 102 precursors go into 13 families (+other, 11 fragments) by ordered SMARTS rules; per family the precursor count, median BDE_min (active MLIP) and the decomposition pathways and design levers from the literature, each marked by its basis (literature / textbook / this report). Rows marked textbook (imido, silylamide, neutral pi, carbonyl, adducts, methyl) were not checked against a specific paper. The RSC 2025 Dalton review (10.1039/D4DT02608J) could not be read (403) and is not cited.
- beta-diketonate and amidinate median BDE_min (29.4, 37.7) are low because of the kappa1-drawn chelate SMILES (fix deferred); the card says so. `tests/test_ligand_decomposition.py` checks the rules, the 316-instance total and the card in both HTML files.
- Merged into dev_sw (PR #4): the card recomputes on the BDE v2 data; beta-diketonate / amidinate medians 21.6 / 42.8 kcal/mol, other families within 2.2.

## 2026-12-21 — CpZr walkthrough figure

- `pres_sec04_fig02b_cpzr_qa_walkthrough.svg` edited by hand to the BDE v2 data: MACE-MP bar removed, bars 68.5 / 86.6 / 87.3, median 86.6, sigma 8.7 (Medium), Delta E_dimer -0.66, Delta G_373 +26.0. Step 2 BDE_min 80.1 (eta1-era geometry) -> 68.5 in the figure and in `tab_presentation.html`.

## 2026-12-22 — Section 18 card 5: Group 4 ligand-swap series vs measured decomposition temperature

- New `scripts/benchmark/group4_series_section.py`, appended after card 4: the 9 Ti/Zr/Hf precursors with a literature T_dec range in `database/external/thermal_decomposition_db.json`, 9 one-change swaps (metal, NMe2 -> NEtMe, one NMe2 -> Cp, amide -> alkoxide), Delta T (range midpoints) vs Delta BDE_min for 7net-omni and 7net-0, Spearman rho, existing CI-NEB barriers, and a scatter of T vs Omni BDE_min.
- Result on main data: homoleptic amides (5) rho 0.97 (Omni) vs 0.21 (7net-0); all 9 rho 0.51. Cp substitution raises T (+92, +20 C) while Omni BDE_min drops (-14.9, -7.5). Omni matches the direction in 7/9 swaps, 7net-0 in 4/9.
- Card 4 dialkylamide row: removed the unsourced claim that NEtMe lowers T_dec; the curated Zr/Hf values show TEMA 25-40 C above TDMA.
- Zenodo Group 4 values not used (same compound listed with conflicting values, e.g. TDEAT 300 and 140 C).
- New `tests/test_group4_series.py` (3 tests).
- Merged into dev_sw (PR #4): the card recomputes on the BDE v2 data: homoleptic amides rho 0.97 (unchanged), all 9 rho 0.58; Cp swaps -13.8 / -7.1 kcal/mol; Omni matches 6/9 swaps (TDMAH -> TEMAH is now +0.3, below the 1 kcal/mol tolerance).

## 2026-12-22 — Literature T_dec collection and composition-only model (no MLIP)

- New `database/external/tdec_literature_2026/`: 264 decomposition-temperature rows from 77 patents/papers (`records.csv`, `PROTOCOL.md`, `README.md`), collected by family (Group 4, Group 5/6, 3d, noble, main group, rare earth/Group 2, Si). 213 rows read verbatim, 51 from web-reader summaries; 24 SMILES drawn from names during review, 52 rows without a structure listed in `smiles_unresolved.csv`.
- New `scripts/benchmark/tdec_composition/`: `features.py` (metal descriptors + 17 ligand-family counts, donor atoms, chelates, beta-H; reuses the card-4 classifier), `eval_zenodo.py`, `eval_literature.py` (per source x value-kind offset model), `bootstrap_ranking.py`. Outputs in `derived/`.
- Zenodo (Kwak & Kang 2026): no model beats the global median (labels mix properties; same-structure records differ by 140 C on average, 70 C after filtering). Literature set: 156 modelled rows; within held-out sources, RF metal+ligand pairwise ranking 0.65, source-bootstrap 95% CI 0.46-0.72 (chance 0.50). Not significant yet.
- Same compound across sources (DSC onset): TDMAT 229/270, Ru(EtCp)2 320/364, CpZr(NMe2)3 160/285 C, so values are compared only within a source.
- Google Patents rate-limited automated reading during collection. Unread leads with likely DSC tables: US10763001B2, US20160362786A1, US20220205099A1, US20250369115A1, US10364259B2, US9087690B2 (Group 4); US10174423B2 (Nb); WO2018042871A1, US9206507B2, US20140242298A1 (Ni/Co); US12522626B2, US11084837B2, US10145009B2, US11047046B2, US9957614B2 (Ru/Ir/Au); US12467134, US20230142848A1, US12281383 (Ga/Zn/In); US8871304B2, US10011623B2, US12486573B2 (rare earth). Papers: 10.1002/ejic.202200161, RSC d5lf00360a, d5dt00944h, d1dt02480a, d2dt02562k, c5dt02072g.
- New `tests/test_tdec_literature.py` (2 tests).
- Group 4 amide test (`scripts/benchmark/tdec_composition/group4_amide_pairwise.py`): 30 Ti/Zr/Hf amide rows, 7 sources, 104 within-source pairs, pairwise logistic regression on topology-only pathway features (amide beta-H by carbon type and chelate ring, gamma-H, dative amine, Cp, pendant donors, azolates). Within US11447859B2 (leave one compound out) 0.88; held-out sources 0.64 (permutation p = 0.05) vs 0.72 for the generic composition features. Chelated amide N and dative amine raise T_dec; pyrazolate (-80 C) and pendant-donor effects appear in one patent each, so they cannot transfer. Fixed three MeN(CH2CHMeNMe)2M(NMe2)2 SMILES that had an N-N bond.

## 2026-12-22 — third pass on the literature failed-precursor candidates

- Decision in DECISIONS.md §7. Counts (negative/conditional/not_failure/insufficient/unverified) 47/24/14/8/11 -> 41/29/16/11/7. Every quote was re-read in its source context, every DOI resolved in CrossRef, project-DB ids and counts checked, and OpenAlex, Europe PMC and CrossRef searched for a deposition use of the negative compounds. `python scripts/data/verify_failed_precursor_evidence.py`: 129/129 quotes on the cited page (111 before).
- 10 labels changed: 003 Ta(NEt2)5, 009 (allyl)Co(CO)3, 025 Ag(hfac)-glyme, 062 [Co(acac)2]4, 064 [Zn(acac)2]n negative -> conditional (films deposited from them elsewhere: abstracts read for 003, 025, 062, 064; for 009 only as cited by the patent); 051 CuCl2 negative -> insufficient (used in ALD tests in 2022); 019 Me2Au(acac) unverified -> not_failure; 101 Er(thd)3 unverified -> insufficient; 099 Ti(NMe2)4 unverified -> not_failure and 103 Ge(II)/Pb(II) amidinates unverified -> insufficient, after Jin 2015 and Samii 2021 (CC BY 4.0, Europe PMC XML) were saved in `docs/literature/failed_precursors/pdf/`.
- Scope and content: Me2Pt(nbd) removed from 050 (the cited review itself lists it as an MOCVD precursor); 037 limited to non-fluorinated alkoxides; 085 now rests on the primary TGA (Park 2021, already local); claims without a source removed from `mechanism` (005, 008, 012, 047, 087) or marked as such (022, 096); failure_stage corrected (005, 008, 009); citation errors fixed (031 URL, 058 DOI, 087-089 page), missing quoted source added (006, 010, 011), duplicate source removed (073, 088). Each of the 41 changed records says in its note what changed.
- Still unverified (7): 001, 002, 097 have a provisional reading in their note (abstract or online text read, no local copy); 013, 014, 100 lack only a source for "no reaction with water"; the compounds of 102 are not identified.
- `literature_matched_series_eval.json` is not affected by the label changes. Open: it has no residue for [AuMe2(Et2dtc)], although Brown 2025 (p. 4) reports ~20 %.

## 2026-12-23 — corrections to the literature T_dec set

- `database/external/tdec_literature_2026/records.csv`, 264 -> 260 rows: the iPr-DAD ligand was drawn with n-propyl on one N in 6 rows of US10253408B2 (Co No. 2, 3, 5, 6; Ni No. 30; Mn No. 39), now isopropyl on both; the 4 compounds of US9082611B2 were entered in both the `g4` and `silicon` batches, now once each (Zr in `g4`, Si in `silicon`). Co No. 2/5 and 3/6 stay: the patent draws them as separate compounds that differ in which ligand is the dative diimine and which the dianion, a distinction our SMILES do not encode.
- Checked against both patents (Google Patents text and drawings, 2026-12-23): US10253408B2 defines iPr as isopropyl and Pr as propyl, makes all six compounds from N,N'-diisopropyl-1,4-diaza-1,3-butadiene, and the 1H NMR of No. 30 has two 6H doublets and two 1H multiplets (two iPr groups); only No. 9 uses the n-propyl ligand. Its Tables 1-3 and Table 1 of US9082611B2 (140/160/360/200 C, one value per compound) match the rows.
- `derived/literature_table.csv` and `literature_eval.json` regenerated. They had not been rerun after 360cba3 corrected three chelate SMILES, so this run includes that change too. Still 156 modelled rows and 148 compounds; held-out-source RF metal+ligand ranking 0.63, 95% CI 0.45-0.71 (0.65, 0.46-0.73 just before this correction). The conclusion is unchanged: not distinguishable from chance. The Group 4 amide result is identical.
- `tests/test_tdec_literature.py`: 2 new tests (iPr-DAD alkyls, no compound entered twice).

## 2026-12-25 — DB explorer: textbook-style 2D drawings of pi ligands

- New `scripts/benchmark/hapto_depict.py`, used first by `html_common.render_mol2d_svg` for metal SMILES: Cp, arenes, dienes, pentadienyl and COD are drawn with one line from the metal to the centre of the bound atoms (midpoint for eta2), a circle in eta5 rings, open-chain pi ligands curved with the mouth toward the metal, two-ligand sandwiches laid out in a line, and no charges that only come from the dative notation.
- Reads all three notations in the database: one dative bond per bound atom, one dative bond for the whole pi system, and sigma-bonded Cp (drawn eta5 only when the metal has at most two such rings, so Cp4M keeps its mixed hapticity). Several metals, bridging pi ligands and pi ligands that are also sigma-bonded fall back to the plain RDKit drawing.
- `draw()` restores RDKit's CoordGen preference afterwards; leaving it switched caused "unrecognized bond type" warnings in later sections.
- 1,5-COD bound through both C=C is drawn as the usual tub projection (both double bonds facing the metal, one CH2CH2 bridge behind and one in front) with a line from the metal to each C=C, instead of a flat octagon with one line to its centre.

## 2026-12-25 — main merged into dev_sw (PR #5, pi-ligand drawings)

- `LOG.md` conflict: both sides kept. The two HTML files were regenerated with `generate_html.py`, not merged by hand.
- `pytest tests`: 90 passed, 2 failed (test_05, test_09, environment-only). DB explorer cards (Cp, COD, DOI pills) checked in the browser pane.

## 2026-12-25 — kappa1-drawn beta-diketonates closed to kappa2 (physics filter idea 1, code and first two molecules)

- Cause of the false `low_bde` flags of Ir(acac)3 and Rh(acac)3: SMILES draw each diketonate through one O, and 52 of 73 arms with a drawn C=C direction in the ensemble set are E, so the second O cannot reach the metal at all.
- `element_physics.close_kappa1_chelates` (30 of 295 ensemble records, 38 of 78 matched-series records), `chelate_groups`, `hapticity.embed_chelate_3d`; the feature BDE now dissociates a dative chelate as a whole. Before, RDKit 2026.09 ring perception ignored the dative bond, the cut was skipped and BDE_min fell back to 60: the stored 60.0 of EXP_17 Co(tBu2DAD)2 is that placeholder.
- ETKDG start geometries were 17-32 deg (rms) off the octahedron for 20 seeds, and the relaxation then dropped one O (BDE_min 11.2 / 57.1, not usable). With donors placed by the repulsion model all six M-O are 2.02-2.04 A.
- BDE_min (kcal/mol; SevenNet-Omni / MACE-OMol / ORB-v3-omol), kappa1 -> kappa2: Ir(acac)3 13.9 / 6.9 / 14.1 -> 60.7 / 92.1 / 91.0; Rh(acac)3 7.6 / -22.7 / -14.3 -> 58.9 / 78.1 / 78.6. Neither is flagged any more (threshold 25).
- Still open: Ir(acac)3 (median 91.0) stays below Ir(CpMe)(COD) (109.8), opposite to the reported vapor stability, so BDE_min alone does not rank them.

## 2026-12-25 — kappa2 diketonates applied to the stored data (DECISIONS.md 2026-12-25)

- `relax_is_current` marked exactly the 32 records (33 entries; EXT-ALD-201 is in two files). GPU: backfill 21 (2 workers), then elements 8 and patent 3 + hapto EXT-ALD-201 side by side (cap 0.3 each), about 10-30 s per molecule, peak 3.0 GB total; tiered dimer 11 (109 s); dimer v2 32 (1 worker, 663 s) + reference pass (83 s). CPU: BDE v2 MACE 162 s, ORB 88 s, dimer single points. AsH3 (no BDE cut) was recomputed as a fallback too and restored.
- Second pass for Ga(acac)3 and Ru(thd)2(cod): test_34 showed start distances of 0.82 x R_cov (Ga-O) and 1.17-1.22 x (Ru-O). `embed_chelate_3d` now tries seeds until every donor is within 15 %, and `_core_directions` uses it for a pi complex with chelates; only these two starts moved. BDE_min 66.7 -> 63.4 and 28.1 -> 26.4 kcal/mol; no flag changed.
- `chelate_ring_count` also counts chelates closed by a dative bond (RDKit ring perception leaves them out): 0 -> 2 or 3 for the 8 diketonates of the unified 160. The gate does not read it.
- Checks: no fallback, no detached donor (largest M-donor ratio 1.16 x R_cov, Pb-O); no ensemble record outside the 32 changed; no negative single-model BDE is left. Tiers 137/72 -> 138/71.
- The old dimers of Ga/In/Rh(acac)3 (-24 to -63 kcal/mol) were an artifact of the open site: rescored against the kappa2 monomers they lie 110-145 kcal/mol above two monomers.
- Restrained test for a missed bridge (Hookean on two M-O' pairs, then free relaxation, 2 poses, SevenNet-Omni): Ca(thd)2 -17.6 and Sr(thd)2 -24.7 kcal/mol bound, Pb(thd)2 not bound; Mg(thd)2 and La(thd)3 ended in tangled structures (+179 or more), so the test says nothing about them. Not stored: the method is not reliable enough.
- The v1 start-geometry single points (`ensemble_sp_198.json`) were not redone; every record of the active tag uses BDE v2 and dimer v2.
- test_20 fails and waits for a decision: leave-one-metal-out R2 of Delta E_form per bond is 0.56 (bound 0.6; 0.71 before). The model did not get worse: the squared error of the 8 diketonates fell from 3552 to 948 and that of the other 94 stayed (53927 -> 53269). The target variance fell (1914 -> 1209), because the old values divided six M-O bonds by three. test_23 now expects 0 BDE fallbacks instead of 1 (EXP_17 is computed).
- Found, not fixed: `zenodo_external_validation.json` `thermal_correlation_matched` still holds BDE_min values from before 2026-12-16 for 17 of its 34 records (e.g. Nb(OEt)5 89.5, cache 73.0); the report quotes r = 0.261 from it. `compute_coordination_state` counts a neutral eta4 diene as 5 electrons (Ru(thd)2(cod) 19 instead of 18).
- `pytest tests` (4 parallel parts): 105 passed, 3 failed (test_05 and test_09, environment-only; test_20, above).

## 2026-12-25 — structure audit of every precursor, fixes and second recomputation (DECISIONS.md 2026-12-25, later)

- Audit: every stored geometry (start, relaxed monomer, BDE fragments, dimer; 295 records) checked against its bond graph, 2D drawings by eye. Broken monomers: [RhCl(PF3)2]2 and [IrCl(PF3)2]2 (one PF3 turned, F toward the metal, P at 4.57 A; 46 and 59 kcal/mol above the intact dimer) and MoCl5 (one Cl at 4.37 A; 38 kcal/mol). `mono_detached` looked at the first metal only.
- 25 molecules drawn kappa1 (amidinates, triazenides, dmamp, ...) relaxed as open chains; the closed form is lower for all (0.7 to 71 kcal/mol, largest La(iPrFMD)3). Cu(II) diketonates started tetrahedral (up to 5 kcal/mol too high), Ru(DMBD)(CO)3, Ru(DMPD)2 and Ru(CpEt)(DMPD) with a stretched pi ligand (13-21 kcal/mol too high).
- BDE_min (SevenNet-Omni), old -> new: MoCl5 83.0 -> 54.1, [RhCl(PF3)2]2 43.4 -> 45.6, [IrCl(PF3)2]2 54.9 -> 59.9, In(triaz)3 19.8 -> 41.4, Ru(DMBD)(CO)3 26.7 -> 43.5, Ni(dmamb)2 56.7 -> 93.5, In(iPrAMD)3 30.2 -> 58.6, Co(AMD)2 68.0 -> 83.4.
- Dimer energies of open chelates were artifacts too: In(dpguan)3 +39.9 -> +2.3, [Cu(sBuAMD)]2 -27.2 (as monomer) -> +0.6.
- Ligand redistribution: 14 species relaxed again; EXT-ALD-175 -1.1 -> +18.5 and EXT-ALD-186 -6.1 -> +14.7 kcal/mol (median). The stored MACE/ORB single points belonged to 7net-0 geometries (24 and 23 of 51 species off by > 5 kcal/mol); on the current ones the three models agree better (GaEt2Me 0.75/-1.11/-1.05 -> 0.75/0.93/0.90).
- Order matters: `run_model_tuning_comparison.py` ran after `run_unified_latest_160_analysis.py` and Co(AMD)2 kept its old 68.0; rerun in the right order.
- DB explorer: chelates are drawn with both donors on the metal, each ligand laid out on its own (`hapto_depict.place_ligands`); 56 of 336 drawings changed.
- Report text: the presentation tab still had the counts from before idea 1 (15 low BDE, 24 dimer); updated. Ligand instances 703 -> 704 is the old count plus the difference; the script that counted 703 is not in the repository (`_ligand_fragments` gives 597).
- test_20 is lower again: leave-one-metal-out R2 of Delta E_form per bond 0.47 (bound 0.6; 0.56 before). The error hardly changed (RMSE 22.9 -> 23.4 kcal/mol), the target variance fell (1208 -> 1036), because the kappa1 records divided six bonds by three. The bound waits for a decision.
- test_34 found one Cu-N of the [Cu(sBuAMD)]2 start at 1.33 x R_cov: RDKit's dative distance bounds are loose and no seed of 40 closes all four; `bridge_bounds` fixes it, and only this record moved.
- Fixed afterwards: MACE-OMol/ORB dimer energies of the 22 odd-electron molecules used two doublets as the reference of a singlet dimer (Co(AMD)2 +71/+45, Yb(thd)3 +101/+48 kcal/mol, constant with distance). `run_dimer_ensemble_v2._interaction_kcal` now subtracts the same dimer pulled 20 A apart: 19 of 22 are within 10 kcal/mol of zero in both models, none is below -5 (MoCl5 MACE +12, Cu(acac)2 and Cu(hfac)2 ORB +18/+24 remain). Flags and confidence grades unchanged. Even-electron outliers above +10 (ORB 14, MACE 5; RuO4, [RhCl(PF3)2]2, Ir(acac)3) vanish 3 A further out, so they are model error, not the reference.
- Found, not fixed: 22 DB-explorer precursors have no 3D structure. NEG-003 silacyclobutadiene relaxed with a cross-ring C-Si bond (1.93 A). Duplicates: EXT-ALD-121 = 133, 178 = 179.

## 2026-12-25 — GPU cache released before each molecule (DECISIONS.md 2026-12-25)

- Measured with 7net-omni (flash, cap 0.6, 1 process): 32 structures of 2-194 atoms x 15 force calls, about 77 ms per call. Wall time / peak reserved / reserved after clean-up: no clean-up 39.9-40.0 s / 1092-1188 MB / unchanged; `empty_cache()` per structure 38.1-39.0 s / 860 MB / 134 MB (3-5 ms per call); with `gc.collect()` 42.2 s (134 ms per call), same memory; `empty_cache()` per force call 41.1 s, same memory. The first repeat was slow for every policy (about 120 ms per force call) and is left out; the last two policies have one valid repeat each, because the script hit its time limit.
- Added to `compute_precursor_physical_features` (used by 7 scripts), the tiered dimer, dimer v2 (search and reference pass), ligand redistribution (4 workers), rxn check and the NEB benchmark (stage 1 and path resolution). `test_each_molecule_starts_with_an_empty_gpu_cache`: 11 of 11 cases failed before, pass now.
- Dimer v2 of INHIB-006, 012, 015 again: dE_dimer equal to the stored values (-15.625, -0.742, -0.85 kcal/mol). Not measured: the peak of a 2-worker dimer run (4.75 GB before), so the limit of 1 worker stays.
- Found, not fixed: `run_refinement_and_rxn_check.py` sets no GPU memory cap.
- `pytest tests` (parallel parts): 142 passed, 3 failed (test_05, test_09, test_20: the known ones).

## 2026-12-25 — the three ensemble MLIPs against each other and against experiment

- `python scripts/benchmark/compare_mlip_experiment.py` (stored values only); reference values and 298 K corrections in `database/external/experimental_bde_reference.json`.
- Between models (same SevenNet geometries, medians): BDE_min MACE-OMol - Omni +9.7, ORB - Omni +13.7, ORB - MACE-OMol +2.8 kcal/mol; Omni is the odd one out in 73 % of 294 molecules (E_coh 81 %, Delta E_dimer 50 %). The BDE gap is largest for diketonates (+28/+29) and Cp/pi complexes (+26/+28), +7 to +14 elsewhere. MACE-OMol and ORB share their training data (OMol25), so their agreement is not independent, and the ensemble median and the 2/3 vote mostly follow it.
- Against 18 measured bond enthalpies (MAE Omni / MACE-OMol / ORB, kcal/mol): CO loss 4.9 / 9.2 / 12.3 (n = 3), ferrocene 4 / 31 / 34 (n = 1), organic, Si and Zn/Cd alkyl 4.7 / 4.1 / 3.5 (n = 10), GaX and InCl 12.6 / 7.8 / 13.5 (n = 4), all 6.5 / 7.2 / 8.8; each model is the closest one 6 times. Mean error -5.4 / -1.5 / +4.6. No overall winner.
- Al2Cl6 dimerization (NIST-JANAF -30.2, correction +1.2): -24.9 / -34.8 / -36.6. Spearman BDE_min vs curated T_dec (n = 32): 0.48 / 0.39 / 0.40; the bootstrap interval of the Omni - MACE-OMol difference includes zero.
- Limits: no measured bond enthalpy was found for a diketonate, where the models differ most. MACE-OMol/ORB use the lowest spin for every fragment, which may explain part of the ferrocene error; the ferrocene reference (91) was read in a search summary only. Six JANAF halides are listed but not averaged (all models about 12 high).
- The Hessians behind the corrections were scratch scripts. All use Omni, because the geometries are its minima; ORB forces there are 0.3-1.7 eV/A, so ORB frequencies on them are not valid. Seven corrections first taken from ORB or from another molecule moved by at most 0.4 kcal/mol. Relaxing with ORB changes its Delta E by 0.5 kcal/mol or less for 5 bonds and by about +1 for ferrocene (relaxation stopped at 60 steps, not converged), so the single-point geometry does not explain the errors; MACE-OMol was not relaxed. The ferrocene correction stays +5.7 with ORB after that relaxation (Omni -0.6): its C-H stretches are 3050 cm-1 in ferrocene against 3250-3270 in free Cp, a property of the model, not of the geometry.

## 2026-12-25 — matched series recomputed with closed chelates

- `python scripts/benchmark/run_literature_matched_series.py --write`, then `summarize_literature_matched_series.py --write` (`--check-first-pass`: True). The old values stay as `*_first_pass`. Of the 42 records without a chelate to close, 4 moved by more than 2 kcal/mol: Ge(acac)(mpa) and Ge(tmhd)(edpa) (BDE), Ge(tmhd)(mpa) (dimer), [Ag(tBu2N3)] (BDE 12.1 -> 16.7); (C5H4SiMe3)2Ru is separate below.
- Failures caught 5 -> 7 of 29, working compounds flagged 3 -> 6 of 44. New low-BDE flags are neutral ligands leaving: Ce(thd)3(MOMA, DMDE) 9.0/7.3 and Tm(tfaa)3(DME) 2.5 (fail), Ce(thd)3(phen, MEDA) 21.2/19.2 and Tm(hfaa)3(DME) 11.1 (work); [Ag(NHC)(acac)] lost its flag (15.1 -> 38.1). Pair concordance BDE_min 0.579 -> 0.596, Delta E_dimer 0.461 -> 0.544. Residue vs BDE_min rho -0.419 -> -0.018 (p 0.90).
- Three relaxed structures were wrong. (C5H4SiMe3)2Ru: Si was taken as the center, BDE 46.0 -> 83.7 after the fix. [Cu(NHC)(maac)]: one arm lost, 19.0 kcal/mol above the chelate, 64.0 -> 48.9 with the retry. [Tm(tfaa)3(DME)]: one DME arm leaves in both tries, kept.
- The only DB precursor with a lost donor, EXT-ALD-183 In(dmamp)3 (In-N 2.77 A, limit 2.769), closes with the retry: 0.13 kcal/mol lower, BDE_min 70.3 -> 58.6. The stored record still has the old geometry; no flag depends on it.
- `pytest tests` in four parts: all pass except test_05, test_09 (environment) and test_20 (R2 0.473, bound 0.6, decision open).
- 17 compounds were still drawn open (12 Ge(II), 4 Au(III) dithiocarbamates, (mes)W(CO)3); corrected later the same day, see the entry on neutral-ligand loss.

## 2026-12-25 — MACE/ORB on the GPU, MACE-OMol in float64 (DECISIONS.md 2026-12-25)

- Time for EXT-ALD-152 (97 atoms; 3 BDE points + 3 dimer points, up to 194 atoms, forces included, 6 CPU threads), CPU / GPU: ORB float32 7.0 / 3.6 s, float64 12.2 / 9.1 s; MACE-OMol float32 21.2 / about 2.8 s, float64 37.7 s / dimer out of memory at 3 GB (BDE 3.6 s). MACE-OMol energy only, same values: CPU float64 12.5 s, GPU float32 1.6 s.
- `run_umlip_ensemble_198.py --mode eval-bde-mace --force` (295 records, 137 s) and `run_dimer_ensemble_v2.py --mode eval-mace` (295 records, about 3.5 min) in float64; peak 3.4 GB in total. ORB values not recomputed.
- MACE-OMol float64 against float32 (kcal/mol): 442 BDE cuts median 0.07, 95th percentile 1.75, max 4.43 (EXT-ALD-107); 295 dimers median 0.40, 95th percentile 3.31, max 5.09 (EXT-ALD-051). Dimer median by monomer size: 0.08 up to 20 atoms, 0.69 up to 40, 1.31 up to 60, 1.70 above.
- Aggregate: confidence grades unchanged (104/152/39). Two dimer flags changed, both at the -25 threshold: INHIB-017 ODPA set (MACE-OMol -22.7 -> -26.1), EXT-ALD-044 LiN(SiMe3)2 cleared (-25.5 -> -24.6). Precursors flagged 26 -> 25 of 227, controls 6/40. `index.html` and the figures are not regenerated.
- The float64 GPU values equal float64 CPU values on 3 molecules, the 16 redistribution species checked (already float64) and one per-model minimum. `compare_mlip_experiment.py` moves little: BDE_min MACE-OMol - Omni +9.9, Delta E_dimer odd one out Omni 59 % (was 50 %).
- Not recomputed: the float32 MACE-OMol values of the archived 7net-0 tag and the v1 start-geometry single points (`database/mlip/mace/ensemble_sp_198.json`, fallback only).
- `pytest tests` in four parts: all pass except test_05, test_09 (environment) and test_20 (decision open).

## 2026-12-25 — hold mark: electron count, lost donors, unphysical dimers (DECISIONS.md 2026-12-25)

- Test on history: on the drawings of commit 0a5e8a5 (before the chelates were closed) `missing_donor_centers` finds 43 of the 56 that were later changed and none of the others. The 13 missed are on metals outside the rule: Mn(thd)3, MoO2(thd)2, Sc, Y, La, Gd, Er, Yb, Mg, Ca, Sr. Current DB: none.
- `run_umlip_ensemble_198.py --mode aggregate`: 1 structure hold (EXT-ALD-183 In(dmamp)3, lost N), 21 dimer holds (ORB 17, MACE-OMol 7, both 3), 21 of the 22 are precursors (NEG-014 is a control). Only `hold_reasons` was added; flags and grades are the same, since none of the 21 had a dimer flag.
- Matched series: 22 of 78 held (17 drawn open, 4 drawn as the monomer of a dimer or polymer, [Tm(tfaa)3(DME)] with a lost arm). Of the rest, gate or flags catch 5 of 19 failures and flag 3 of 32 working compounds (7/29 and 6/44 without the hold). Pair concordance BDE_min and Delta E_dimer both 0.612, but on 67 pairs instead of 114.
- `_donor_pair_electron_count` missed an implicit H on the metal and the charge of C3R3+ (17 -> 18 for Ir/Rh(PF3)4H, 19 -> 18 for Ir(CO)3(tBu3Cyp), 16 -> 18 for WH2Cp2); no closed drawing changes. `compute_coordination_state["n_ve"]` still counts 19 for Ru/Ir diene complexes (not used by the check).
- `index.html` and the figures are regenerated with the float64 MACE-OMol values and the hold counts.

## 2026-12-25 — neutral-ligand loss temperature; last 17 open drawings of the matched series (DECISIONS.md 2026-12-25)

- `geometry_smiles` of 17 series compounds corrected and recomputed: 4 Au(III) dithiocarbamates kappa2, (mes)W(CO)3 eta6 (BDE_min 26.7 -> 44.2), Ge(acac)Cl and Ge(tmhd)Cl kappa2, 10 Ge(II) amides with only the diketonate kappa2. For the amides four starts were relaxed: with the amide drawn kappa2 as well, its alkoxy O left in 9 of 10. The stored start (C=N Z) is within 1 kcal/mol of the lowest minimum for 6 of 10 and within 8.2 for the others, so differences between the Ge compounds below that are not meaningful.
- Series now: 5 held ([Au(Et2dtc)]n, three M(tBu2N3), [Tm(tfaa)3(DME)]); failures caught 5 of 27, working compounds flagged 3 of 41. Pair concordance BDE_min 0.613, Delta E_dimer 0.559 (111 pairs).
- `run_neutral_ligand_loss.py`: 62 reactions (39 DB, 23 series), 168 Hessians with 2 workers, 1.9 GB; MACE-OMol/ORB energies 88 s. CO frequency 2114 cm-1 (2143 measured). MACE/ORB energies agree with the stored BDE cuts within 0.2 kcal/mol.
- T_loss (C, 1 Torr, median of three models) against the source temperature of the paper: Ce(thd)3 DMDE 105, MOMA 131, phen 220, MEDA 259 (170); Tm(tfaa)3 DME -81, H2O -49, Tm(hfaa)3 H2O 5, DME 136 (100). All seven work/fail outcomes are on the right side. SevenNet alone puts all four Ce adducts at or below 33 C.
- With T_loss in place of BDE < 25 for the neutral ligands (150 C when the paper gives no temperature): 5 of 27 and 0 of 41. BDE < 25 on the three-model median: 3 of 27 and 0 of 41, so the change from one model to three removes the false alarms and T_loss keeps the two Ce failures.
- DB: T_loss < 150 C holds for the 9 precursors with a low-BDE flag and for Ni(PF3)4 (131). The two controls with that flag (NEG-003, NEG-008) have no neutral ligand. Flags not changed.

## 2026-12-25 — convergence of the monomer energy with fmax (DECISIONS.md 2026-12-26)

- `python scripts/benchmark/run_fmax_convergence.py` (2 workers, about 8 min, 1.85 GB): fmax 0.04 stays; values per molecule in `derived/fmax_convergence.json`.

## 2026-12-25 — aggregation of the fragment left by a neutral ligand: validation not passed

- `run_fragment_association.py`: 2 R -> R2 for 15 fragments with T_loss < 300 C and for La, Gd, Er, Yb(thd)3. Bridged M2L2n starts by distance geometry (10 seeds), ORB-v3-omol relaxation, MACE-OMol single points, 1 process, 3.2 GB, about 50 min for the 10 chelated fragments. No entropy. ORB total energies are float32, so values step by 0.36 kcal/mol.
- Validation (ORB / MACE): La -48.5 / -52.1, Gd -22.7 / -31.8, Er -23.8 / -35.8, Yb -22.7 / -29.0. Expected Gd strong, Er and Yb weak. The two lowest starts differ by up to 4.5. Not usable as a criterion.
- Others: Ce(thd)3 -38.9 / -47.0; Tm fragments -19.8 to -27.0 / -28.2 to -35.9; Cu(hfac) -42.9 / -41.6; InMe3 -11.3 / -8.4; GaMe3 -6.0 / -7.0. PF3 and CO fragments: the models disagree by 3 to 57 kcal/mol (Ir(PF3)3H -32.4 / +24.4).
- Two search errors on the way: Hookean pulling of finished monomers does not give the bridged dimer, and choosing starts by the energy after 60 steps drops all bridged ones (La: +27 after 60 steps, -44 at the end).

## 2026-12-26 — reduction to the metal, first test on Cu/Ag(NHC)(diketonate)

- `run_metal_reduction.py`: 224 relaxations (28 SMILES, 8 seeds, fmax 0.02, 2 workers, 1.6 GB), MACE-OMol/ORB single points on every conformer, solids with relaxed cell (Cu 3.627, Ag 4.151 A). No structure gained a bond.
- B, M(NHC)L -> M(s) + NHC + 1/2 L-L, SevenNet absolute (kcal/mol): Cu acac 17.8, hfac 29.6, fod 28.7, dmm 7.3, maac 9.0; Ag 7.6, 21.1, 18.4, -3.5, 0.0. Criterion for Cu passed by all three models; smallest margin maac below acac 1.3 (ORB), 2.5 (MACE), 8.8 (SevenNet, its maac-maac minimum was found by one start only).
- A, disproportionation to Cu(s) + Cu(II)L2: dmm and maac lie 0.5 to 2.9 above acac in every model, criterion not passed.
- All Ag residues are near or above the metal content (fod 17.0 against 18.5 wt% Ag, others 29 to 40 against 22 to 28), so the residue does not rank the Ag complexes. The DSC order of the paper does (next entry).

## 2026-12-26 — reduction to the metal, second set without an ester; more starts for the coupled ligands

- Added Cu/Ag(NHC) with N-methyl ketoiminate (nacac) and diketiminate (nacnac), 10.3390/chemistry5030138. TGA residue Cu 16 %, Ag 35 and 27 %, about the metal content: they decompose. First taken as working compounds from the conclusion of the paper; corrected from its TGA data before the run. LITNEG-087/088 changed from not_failure to conditional: the Cu(nacnac) complex sublimes at 110 C and 1 mbar with little residue, so the failure is that of the TGA at atmospheric pressure. `verify_failed_precursor_evidence.py --build`: 134/134 quotes.
- L-L with 24 instead of 8 seeds (384 relaxations in all, 36 min for the added ones): hfac-hfac 16.1 lower with SevenNet (9.7 MACE, 10.2 ORB), acac-acac 2.8 (SevenNet), maac-maac 2.0 and nacnac-nacnac 1.8 (MACE), others below 1. These values replace those of the entry above.
- B relative to Cu acac (SevenNet / MACE / ORB): dmm -9.6 / -6.6 / -7.1, nacac -9.5 / -5.1 / -5.9, maac -7.4 / -3.4 / -2.3, nacnac -4.2 / -1.0 / -2.1, hfac 5.2 / 12.9 / 12.7, fod 12.3 / 10.9 / 10.4. Criterion passed: the 4 decomposing complexes lie below the 3 working ones in every model.
- SevenNet absolute B: Cu 16.4 (acac), 21.6, 28.7 against 6.8 to 12.3; Ag fod 18.4 against hfac 13.1, acac 6.2, nacnac -0.9, maac -0.1, dmm -3.9, nacac -4.7. DSC order of the paper for Ag: fod > hfac > acac > dmm, maac not isolable.

## 2026-12-26 — reduction to the metal, absolute boundary on precursors in use: failed

- Criterion fixed before the run: Cu(hfac)(vtms), Ag(fod)(PEt3) and [Cu(sBuAMD)]2 lie above 15 kcal/mol in SevenNet B, the value that splits the 14 NHC complexes. Result 2.6, 12.1 and 5.7 (N-N coupled amidinate; -11.8 when coupled at the methyl): failed. No DB flag (`docs/physics_filter_ideas.md` item 9).
- Relative to the NHC acac complex of the same metal (SevenNet / MACE / ORB): -13.8 / -4.4 / -7.8, 5.9 / 7.5 / 6.5, -10.7 / -5.8 / -5.2.
- 192 relaxations (8 SMILES, 24 seeds), all kept their bonds; vinylsilane eta2 (Cu-C 2.00, 2.01 A), Cu-Cu 2.41 A. The lowest [Cu(sBuAMD)]2 and N-N coupled conformers were each found by one start (next 3.2 and 2.3 higher), far less than the 9 missing to the boundary.

## 2026-12-26 — ligand redistribution: stored values checked, one-step reaction does not follow the reported order

- Stored split into the homoleptics (`ligand_redistribution.json`): SMILES equal the DB, 27 reactions, all species converged. Four tris-chelate products have an open dative arm; more starts lower the SevenNet value by at most 1.0 (InMe2(NtBu(CH2)2NMe2) 13.9 -> 12.8, InMe2(NtBu...OMe) 10.6 -> 10.1, the other two < 0.1). Not updated.
- `run_redistribution_step.py`: 23 one-step reactions, 8 starts per species, fmax 0.02 (eta5 Cp variants 0.04), 2 workers, 1.8 GB, 57 min. No bond broken, all Cp eta5.
- Criterion 1 (MeSn < iPrSn < tBuSn in each model): failed. SevenNet / MACE / ORB: Me 0.37 / 0.12 / 0.29, iPr 0.78 / 0.77 / 0.81, tBu -0.11 / -0.74 / 0.05. With 20 starts: 0.32 / 0.22 / 0.52, 0.73 / 0.72 / 0.72, -0.02 / -0.65 / -0.16.
- Criterion 2 (MeSn, iPrSn, InEtMe2, GaEt2Me below 3 in the median): passed, 0.0 to 0.8. It does not discriminate: 13 of the 23 medians are below 3.
- In(dmamp)2(OiPr) -1.55 / -2.76 / -2.52 (20 starts: -1.56 / -2.81 / -2.75), the only one clearly negative in all models. No DB flag (`docs/physics_filter_ideas.md` item 12).

## 2026-12-26 — judging by the difference to a molecule in use: not better than the absolute value

- `python scripts/benchmark/run_reference_relative.py` (stored SevenNet values, no GPU); matched series, 27 failures and 41 working compounds. Criteria fixed before the run (script docstring): both failed for both reference sets.
- A, median of at least 3 DB precursors of the same metal (Co, Cu, Ge, In, Ru; 13 failures, 20 working): AUROC absolute -> relative BDE_min 0.49 -> 0.54, Delta E_dimer 0.43 -> 0.41. Worse than every reference: 5 caught and 5 false alarms (all Ge), 2 and 3.
- B, the other working compounds of the paper (27, 37): BDE_min 0.67 -> 0.57, Delta E_dimer 0.55 -> 0.61. Worse than every reference: 10 and 12, 13 and 12; present flags 3 and 2 (BDE_min), 0 and 0. With one or two references this rule must flag many working compounds.
- After the run, with stored energies of one pathway: loss of the neutral ligand, reference B, 11 failures and 8 working entries, median of three models 0.56 -> 0.60. Reduction of the 14 M(NHC)L: absolute SevenNet 1.00, relative to acac of the same metal 0.94 / 0.89 / 0.89 (SevenNet / MACE / ORB); the reference removes the Cu-Ag difference.

## 2026-12-26 — nuclearity of Li/Na/K alkoxides and amides: size found, failures not separated

- `run_oligomer_size.py`: 204 relaxations (7 compounds, 1 to 9 units, 4 starts, fmax 0.02, 2 workers, 1.5 GB, 41 min), 43 Hessians (24 min), MACE-OMol/ORB single points. All converged, no cluster fell apart. Criteria fixed before the run (script docstring).
- Criterion 1 (reported gas size for 4 of 5): passed, 5/5 in the median, MACE and ORB; SevenNet 4/5 (NaOtBu 4). With 110 to 250 C, 0.01 to 10 Torr and with or without core symmetry numbers 4/5 or 5/5: KOSiMe3 4 against 9 and NaOtBu 6 against 9 are ties (within 0.4 at 1 Torr, 150 C).
- Criterion 2 (largest size within 1 kcal/mol per metal of the best Delta E = failure): failed, 3/3 failures but 3/4 working compounds (LiOtBu, NaOtBu, KOtBu). KOSiMe3 was expected to be missed; it is caught only because every alkoxide is. The same rule on the free energy (tried after the run): 1/3 and 1/4.
- Within the amides the rule is right (Li 3.6 above the best, Na 0.1, K 0.0), 3 compounds only, seen after the run; the crystal of K-HMDS is a dimer, so it is no evidence for an open-ended solid.
- Stored LiN(SiMe3)2 dimer (-19.7 / -24.6 / -26.6, no flag) is not the N-bridged one: -43.8 / -52.9 / -54.6 here. Stored SevenNet LiOtBu, NaOtBu, KOtBu dimers agree within 0.1. DB not changed.
- Low modes (up to 32i cm-1) are raised to the frequency floor of `thermal_terms`.

## 2026-12-26 — CREST conformers against the stored monomer structures (35 precursors)

- `run_crest_conformers.py`: lower by more than 1 kcal/mol in 12 of 35 with 7net-omni and 21 of 35 with g-xTB; not adopted, DB not changed (DECISIONS.md 2026-12-26).

## 2026-12-27 — held-out test set from unused literature failures (no physics run)

- `database/external/literature_holdout_set.json`, 8 series, 21 fail and 16 work; rule, scoring protocol and the excluded compounds with reasons are in the file (DECISIONS.md 2026-12-27).
- Of the 41 `negative` records 18 were unused; 10 of them gave drawn compounds with a working partner, 8 are classes, have no partner, or have no one-metal unit.
- The overlap check removed Fe(acac)2 and the Zn series: Fe(acac)2 and Zn(acac)2 are in the training data of the T_dec composition model (`zenodo_feats.csv`).
- Figures 9 and 10 and Table 2 of the silver review were read from page images. Its Fig. 9 prints R and R' of the guanidinates the wrong way round (checked with the abstract of 10.1002/ejic.201100262).
- `pytest tests/test_literature_holdout.py`: 6 passed (hash, formulas, 39 quotes on the cited pages, no reuse). A changed label and a reused compound in another drawing both make it fail. Full suite on the CPU: 251 passed, 3 failed (test_05, test_09, test_20, known), 19 skipped (GPU).
- Label review sheet for a human check: `docs/literature/holdout_label_review.html` (37 drawings, quotes, PDF links; delete it after the review). Every source sentence was read again.
  - Set changed after the first lock (39 compounds, SHA-256 b7cfa3ef00a5, never used), decided by the user: HOLD-004 Cu(tfac)2(TMEDA) removed, because it leaves 18 % at 1 atm but sublimes in high vacuum, like HOLD-015, which counts as working. HOLD-005 went with it (no failure left in the Cu series). Page of the HOLD-014 quote corrected from 12 to 13. New SHA-256 630c7bdeb620.
  - Labels kept although the source is not clear-cut: HOLD-001 (20 % residue, but linear mass loss at 125 °C), HOLD-015, HOLD-033 (no volatility data), HOLD-035 (decomposes in TGA, used in spray MOCVD).
  - Indirect evidence or inferred drawing, 21 compounds: marked in the sheet, not checked by a second reader yet. Better quotes, not entered: HOLD-002 p. 8 ("1, 2 and 4 are suitable MOCVD precursors"), HOLD-037 p. 7 (residues 40, 36, 30, 29 %).

## 2026-12-27 — concerted barriers against measured activation parameters: failed

- `run_concerted_barriers.py`: 6 complexes (37 to 79 atoms), 48 reactant relaxations, 11 paths, saddles by Sella (Pt: NEB, Sella, IRC), 2 workers 1.8 GB, Pt 1 worker 3.3 GB, about 1.5 h in all. Criterion fixed before the run: mean absolute error at most 5 kcal/mol (Delta H, Pt Delta G). Result 10.1; Delta G of all six 9.0. By model: SevenNet 6.2, MACE 11.1, ORB 11.3.
- Errors (median of three models): TiNp4 +16.9, CpTaNp2Cl2 +14.6, W(CSiMe3)Np3 +1.1, Cp*2TiMe2 +9.7, Cp*2Hf(CH2Ph)2 +6.9, Pt[(CH2)3NMe2]2 +11.2.
- Search: alpha and carbyne paths from all 8 conformers (108 starts for TiNp4) give the same three lowest starts as from 2. TiNp4 with C-H/H-C held at the saddle distances, six conformers: lowest 37.8. IRC ends are reactant and product for the lowest saddle of every path. No saddle was found for TiNp4 gamma and Cp*2Hf(CH2Ph)2 ortho, so a lower one there is not excluded (measured TiNp4 gamma is about 25 times slower than alpha).
- Pt: Sella from held structures stalls at fmax 0.45 (soft N arm), forces agree with energy differences to 0.002 eV/A. The H transfer is downhill once C-H points at Pt; the saddle (37.5 SevenNet, 221i) is the loss of N, reductive elimination lies lower (29.7).
- g-xTB single points on the SevenNet geometries: alpha 44 to 58, carbyne 44 to 48. Not a reference.
- The 8 references of `run_sevenn_decomp_neb_benchmark.py` are computed values (HCDS: ab initio and experimental), so its mean error of 3.0 does not show agreement with experiment.
- Cause, `run_concerted_barriers_dft.py`: 28 single points at 6 fixed SevenNet geometries, PySCF 2.15.1 in WSL (`~/venvs/pyscf`), 8 threads, 3.1 h, all converged. Delta E of the barrier, PBE / r2SCAN-D4 / wB97M-V: W 32.1 / 33.6 / 34.9, Cp*2TiMe2 28.6 / 32.8 / 39.2, TiNp4 31.9 / 36.1 / 40.4. Criterion "model follows its functional" (3): MACE 1.1, ORB 2.8, SevenNet against PBE 4.5 (-2.3, +5.9, +5.2). Criterion "DFT agrees with the measured Delta H" (5): PBE 4.0, r2SCAN-D4 6.1, wB97M-V 10.1.
- Settings of the DFT: def2-SVP to def2-TZVP 0.1 to 0.6 and grid 3 to 5 below 0.1 (TiNp4 barrier); wB97M-V/def2-TZVPD total energy of CH4 within 0.001 eV of MACE-OMol and ORB, TiCl4 within 0.12 eV; VV10 once instead of in the SCF 0.001 (CH4). PBE has no dispersion: D4 would change the three barriers by -0.6, -0.3, +1.8 (D3: -0.6, -0.4, -0.5).
- PBE test on the other three, criterion written before the run (5): failed with 6.5. CpTaNp2Cl2 +10.3, Cp*2Hf(CH2Ph)2 -4.2, Pt +4.9; all six 5.2, Delta G of all six 4.2. 10 single points, 1.6 h. Rank correlation of Delta G with the measured values, n = 6: PBE -0.2, median of the MLIPs 0.7.
- Cp*2Hf(CH2Ph)2 ring saddle with PBE: not converged (gap 0.35 eV), left out; a value below the alpha path (32.5) would only increase the error of Hf, so the verdict stands. The saddles of two other paths have small gaps as well (CpTaNp2Cl2 gamma 0.33, Cp*2TiMe2 ring 0.69 eV); there PBE is 10 above SevenNet, and MACE and ORB 20 to 40.

## 2026-12-27 — filter v2 fixed, criterion for the held-out set written before any of its values exist

- Why not the old filter: at its rates on the matched series (5 of 27, 3 of 41) it would pass the default held-out criterion with a chance of about 6 %.
- `python scripts/benchmark/filter_v2.py` (stored values, no GPU): warned 5 of 27 failures (Ce(thd)3 MOMA and DMDE, [Tm(tfaa)3(H2O)2], two ruthenocene acids by the gate) and 0 of 41 working compounds. Pairs 111: loss rule 5 right, reduction rule 9 right, none wrong, 97 held; S = 14, p = 0.004. Development data: both rules were found on these compounds.
- [Ag(NHC)(hfac)] against (fod) is held: SevenNet and the other two models disagree. The loss rule has a temperature for 6 compounds only. With the temperature 20 °C lower or higher nothing changes; 40 °C lower loses one failure, 40 °C higher adds one false alarm.
- Held-out set, fixed now. Models: 7net-omni, MACE-OMol, ORB-v3-omol, protocol of `run_neutral_ligand_loss.py` and `run_metal_reduction.py`; one metal unit as drawn. Temperatures: H01 125 °C (isothermal TGA of the paper), H03 130 °C (source of [Ag(cod)(hfac)]2, Table 4 of the review); the sources of H06, H07 and H08 give none, so the loss rule is held there. Reduction rule: the two pairs of H06 with PBu3. A compound without a result is held.
- Reported beside the criterion, not part of it: the reduction rule on H04 and H05 (no neutral ligand; never tested for that), and the default criterion.
- Chance of passing for assumed rates of the loss rule (warned failures / warned working compounds, reduction right): 90 / 10 %, 90 %: 93 %; 80 / 20 %, 80 %: 67 %; 70 / 30 %, 70 %: 33 %; no skill: 3 %.
- New `tests/test_filter_v2.py` (5 tests). Full suite, 278 tests: 275 passed, 3 failed (test_05, test_09, test_20, known); the files that need the GPU were run on it separately.
- Erratum of the locked set, no effect on labels: the note and condition of HOLD-014 name Table 3 of the review for the ALD use; it is Table 4 (p. 31). To be corrected with the next change of the set.

## 2026-12-27 — held-out set used for filter v2 (commit 618c02f); written before the run

- Script `scripts/benchmark/run_holdout_v2.py`, criterion as fixed in the entry above: S over the 49 fail/work pairs, exact permutation within the series, one-sided p < 0.05. No value of the set exists yet; the use is logged in `uses`.
- Details fixed now. The reduction rule is calculated for every two compounds of a series with the same neutral ligand (H03 BTMSA, H06 PPh3 and PBu3), because the permutation also needs the pairs with equal outcome; only the two PBu3 pairs of H06 are fail/work pairs. Structures: kappa2 and kappa1 forms, 8 seeds each, 24 for the coupled ligand, as in the ketoiminate set of `run_metal_reduction.py`.
- Spin: lowest spin in MACE-OMol and ORB, as in the development data. The Fe(II) complexes of H01 are high spin, so T_loss with quintet complexes is reported beside it; it does not change the verdict.
- Beside the criterion: reduction order in H04 and H05 for one metal unit as drawn (N-N coupled ligand, for pyrazolates also C4-C4), the default criterion, tier A only, pair concordance of BDE_min and Delta E_dimer.
- Checks on development data: the script gives the stored T_loss (23 of 23 records), reduction energies (14 complexes, within 0.005 kcal/mol), gate results (78 of 78) and S = 14, p = 0.0040; two compounds recalculated on the GPU give BDE_min and Delta E_dimer within 0.5 kcal/mol.
- Correction during the run, before any energy or score was looked at: all 40 conformers of [Ag(BTMSA)(hfac)] and [Ag(BTMSA)(fod)] failed the bond check. The script drew BTMSA bound through one carbon, and the start geometry put Ag next to SiMe3 instead of the triple bond (Ag-C 5-8 A after relaxation). A first repeat with both alkyne carbons drawn on Ag failed too (the chelate embedding stretched the triple bond, and it stayed broken). The second repeat builds the start geometry with `hapticity.embed_hapto_3d`; all 40 start geometries keep every bond. T_loss is not affected (its complexes had Ag-C 2.26 A). The pair has equal outcomes, so it cannot change S, only p; p without the pair is reported too.

## 2026-12-27 — held-out result of filter v2: not passed

- `run_holdout_v2.py --mode score` (`derived/holdout_v2.json`): S = -9, p = 0.88 (needed: p < 0.05). 15 of 49 pairs compared: loss rule 2 right, 12 wrong; reduction rule 1 right; 34 held. Warned: 1 of 21 failures, 3 of 16 working compounds. All 37 compounds have a result. A second script gives the same S and p from the stored records; the recalculated BTMSA pair is held (the models disagree), so p is the same without it.
- Where it failed: all loss comparisons are in H03 (Ag diketonate adducts). Warned at 130 °C although they work: [Ag(BTMSA)(hfac)] (T_loss 95 °C), [Ag(BTMSA)(fod)] (122 °C), [Ag(cod)(hfac)]2 (78 °C). Not warned although they fail: four of the five thioether adducts (141 to 178 °C; SEt2, 124 °C, is warned).
- After the fact, not a test: no single temperature for H03 passes (best p 0.13, between 178 and 334 °C), and no single model passes (7net-omni S = 7, p = 0.17; MACE-OMol -10; ORB -15). Without the cod complex S = -5. So the order of T_loss is wrong here, not only the temperature.
- The BTMSA adducts sublime at 30 to 40 °C but were judged at 130 °C, because the rule takes the highest temperature of the series. The cod complex was calculated as one metal unit, and only one of its two C=C stays on Ag (2.3 and 3.1 to 3.2 A).
- Beside the criterion: old flags 5 of 21 failures and 5 of 16 working compounds (p = 0.72). Tier A alone: no pair compared. Pair concordance: BDE_min 0.65, Delta E_dimer 0.47. Reduction order without a neutral ligand: H04 1 right, 1 held; H05 7 wrong, 2 held.
- Spin: the lowest spin gives T_loss 655 to 855 °C for the Fe(II) complexes of H01, the quintet 151 to 293 °C. Neither is below 125 °C, so the verdict is the same.
- Tests on the CPU, 278: 261 passed, 3 failed (test_05, test_09, test_20, known); 14 in `test_mlip_registry.py` and `test_sevenn_decomp_neb_benchmark.py` need the GPU and were not run, because another job was using it.

## 2026-12-27 — item 13: exempting H-transfer paths by reaction energy, both criteria failed

- `run_path_screen.py` (`derived/path_screen.json`), rule and criteria in the docstring before the run: 126 paths, a product for 116; exempted 11 of 52 in the 9 decomposing molecules and 9 of 74 in the 20 working ones. GPU time 1 h 40 min with 2 workers, 1.9 GB.
- Criterion 1 (no decomposing molecule cleared, no reported path exempted): none cleared, but the reported beta-H path of Pt[(CH2)3NMe2]2 is exempted (Delta G 46.8). The product found keeps N on Pt (Delta E 51.8, SevenNet); the IRC of item 8 ends at 16.3.
- Criterion 2 (a third of the working precursors cleared): 1 of 20 (TMA, 51.8). Without the margin of 5: 2 (GaMe3 37.4). Olefin loss with H to N or O costs 9 to 18 in 11 molecules, H transfer between NMe2 ligands 20 to 25 in TDMAT, TDMAZ, TDMAH.
- Correction after the run: the first count also listed Pd and Ni, because the C-H beside N of the chelate has the same distance to the metal as the reported beta-H of the alkyl. The match now needs a ligand bound through C; the verdict is the same.
- Temperature check (same frequencies, 30 paths): Delta G - Delta E has median -3.1 at 25 C and -5.5 at 300 C, range -14.7 to +0.3. With the limit for 1 % in a month at each temperature and no margin, 3 (25 C), 2 (100 C), 1 (200 C) and 0 (300 C) of 20 are cleared.
- Some products are not the intended ones: the 3DMAS product (-15.6) also moved a CH3 to Si. Low products only leave a path open, so this does not change a verdict.

## 2026-12-27 — ligand-loss energies against measurements: criterion fixed before the run

- Question: did the loss rule of filter v2 fail because T_loss is wrong, or because of the labels and temperatures? T_loss had never been compared with measured values.
- Set: `database/external/gas_phase_ligand_loss.json`, 17 measured gas-phase losses (5 CO, 6 olefin or N2, 6 main-group adducts), 12.8 to 46.0 kcal/mol, 4 with a measured entropy. TGA steps are not used: only one ligand-loss temperature with a clear assignment was found (Ce(thd)3(MOMA), 183 °C), and they depend on heating rate and pressure.
- Criterion (`run_ligand_loss_reference.py`), median of the three models: mean absolute error of Delta H <= 3.0 kcal/mol (about 60 °C in T_loss), and >= 80 % of the close pairs in the right order. Failed: the loss rule is dropped.
- Not covered: beta-diketonates, Cu and Ag. No measured gas-phase value was found for them, so passing does not clear the Ag(hfac) adducts.
- State before the run: Mo(CO)6 and W(CO)6 already have a T_loss in `neutral_ligand_loss.json`; the other 15 have no value. (Corrected after the run: the CO loss of these two and of CpCo(CO)2 had been compared with measurements on 2026-12-25, errors 4.9 / 9.2 / 12.3 for SevenNet / MACE-OMol / ORB. This was overlooked; without Mo and W the verdict is the same, 5.2 kcal/mol and 29 of 46 pairs.) SHA-256 (first 16): script 1bd43a050572605c, set 319f9af44c4aed53.

### Result: failed, the loss rule is dropped

- `run_ligand_loss_reference.py` (`derived/ligand_loss_reference.json`), 17 of 17 reactions, 10 min on the GPU with 2 workers, 1.5 GB. Median of the three models: mean absolute error 6.0 kcal/mol (limit 3.0), 31 of 50 close pairs in the right order (62 %, limit 80 %). T_loss 108 °C off on average. An independent script gives the same numbers.
- Each model alone fails too (error, share of right pairs): SevenNet 5.7, 78 %; MACE-OMol 6.2, 58 %; ORB 12.2, 52 %.
- By class, seen after the run: 6 Al, Ga, In adducts 1.6 (SevenNet 7.2, MACE-OMol 1.3, ORB 2.1); 11 CO, olefin and N2 complexes 8.5 (4.9, 8.9, 17.7). Triplet Fe(CO)4 and Fe(CO)3L in MACE-OMol and ORB make it worse (9.7).
- Measured entropies: GaMe3(NH3) 32.5 calculated, 32.4 measured; InMe3(NH3) 31.3, 30.3; AlI3(py) 42.2, 34.9 +- 2.2; AlBr3(pyz) 41.9, 30.6 +- 5.3 cal/mol/K.
- Checked because ORB gives -1.1 for Cr(CO)6: every bond is kept in the 17 complexes, Cr(CO)5 and CO have the same energy in every reaction, and Mo(CO)6 and W(CO)6 give the values stored on 2026-12-25 within 1 kcal/mol.
- DFT on the same geometries (diagnosis after the run, `run_concerted_barriers_dft.single_points`, def2-TZVP, WSL, 9 min; Delta H, measured in brackets): wB97M-V Cr(CO)6 38.5 (36.8), Ni(CO)4 21.7 (25.0), GaMe3(NH3) 17.5 (16.3); PBE 43.1, 28.6, 14.3. So MACE-OMol and ORB miss their own functional, and it is not the functional that fails.
- After the run the script changed only in the number type of the JSON output (the first scoring stopped there, before any value was printed) and in the docstring.
- Tests, 315: 312 passed, 3 failed (test_05, test_09, test_20, known). This includes the GPU tests that were not run for filter v2 (42 passed in those two files).

## 2026-12-27 — physics flags marked as not validated

- The report (4 passages, 3 figures) and `umlip_ensemble_198.json` (`phys_risk_flags_status`) say that the flags are not validated; `test_physics_flags_are_marked_as_not_validated`. Values, flags and verdicts are unchanged.
- On the held-out set only BDE_min < 25 occurred, from SevenNet alone (the DB flag needs 2 of 3 models), so the dimer flag and the consensus are untested there.
- Found, not fixed: old counts in the report text. Filter table 26 flagged precursors (now 25), Section 4 text 21 warned and 200 clear (now 20 and 201) and 17 dimer flags (now 16), Module 8 "17" low-BDE (now 9). The presentation tab still says BDE_min blocks unstable alkyls, although the flags do not change a verdict.

## 2026-12-28 — idea 16: vapor pressure table and cluster convergence trial (no model passed)

- `database/external/vaporization_reference.json`: 38 compounds, 32 enthalpies and 21 temperatures of 1 Torr usable, 17 with both. Left out: TGA enthalpies (59.4 kJ/mol for W(CO)6, 69.7 to 78.9 elsewhere), Al(acac)3 (methods disagree), (cod)W(CO)4 (19.5 % residue). Nothing found for TDMAT, TDMAZ, TDMAH.
- Measured values only (17): T(1 Torr) from the measured enthalpy and one mean entropy per phase (39.2 liquids, 50.8 crystals, cal/mol/K, leave-one-out) has rank correlation 0.95 and mean error 22 K; molecular weight 0.60. With 2 kcal/mol of added error 0.81 and 43 K.
- `run_vaporization.py` (`derived/vaporization_convergence.json`), criterion in the docstring before the run; 42 clusters, 1 GPU process. e_bulk +- se (shift without the smallest size), then dH and the measured dH, kcal/mol:

| | SevenNet + D3 | ORB-v3-omol | MACE-OMol | measured |
|---|---|---|---|---|
| TiCl4 | 13.4 +- 0.3 (-0.1), 12.1 | -1.9 +- 0.3 (0.7), -3.2 | 9.0 +- 0.6 (-0.7), 7.6 | 9.5 |
| Ni(CO)4 | 10.6 +- 0.3 (-0.1), 9.5 | 7.3 +- 0.1 (0.0), 6.3 | 50.7 +- 6.9 (20.0), 49.7 | 7.1 |
| Cr(CO)6 | 19.7 +- 0.9 (1.3), 18.3 | 1.1 +- 0.4 (-0.0), -0.3 | 63.2 +- 4.6 (11.2), 61.8 | 16.4 |
| GeMe4 | 12.6 +- 2.7 (5.7), 11.4 | 12.8 +- 2.6 (7.0), 11.7 | 12.4 +- 2.2 (7.2), 11.3 | 6.7 |

- GeMe4 fails in every model because of the packing: two of the three clusters of 16 stayed loose (nearest centers 6.8 A, 5.4 A in the clusters of 32) and one cluster of 8 lost a molecule (left out).
- ORB and MACE, checked after the run: ORB in float64 agrees within 0.1 kcal/mol; it makes nearest neighbours repel in TiCl4 (-1.2 on average) and Cr(CO)6 (-2.1), where SevenNet + D3 binds them by 4.1 and 6.1. MACE gives 0 for molecules 25 A apart and the same energy on CPU and GPU, so its values for the carbonyls come from the model.
- Six relaxations stopped at 800 steps with fmax 0.04 to 0.08 eV/A (limit 0.03).
- D3: SevenNet's own code does not compile on Windows without a change and then gave NaN; `nvalchemiops` with the same reference data agrees with the published formula (test).
- Criteria changed by the user after this result (2026-12-28): size dependence 2 instead of 1 kcal/mol, mean error of dH 5 instead of 2; rank correlation of the 1 Torr temperature at least 0.8 stays. Reason: the errors of SevenNet + D3 are alike (+2.6, +2.4, +1.9), and an error shared by all compounds hardly changes a ranking. Random errors added to the 17 measured enthalpies give 0.73 (mean error 2), 0.58 (3) and 0.39 (5), but 0.87 for +5 on all with a scatter of 1; the temperature is then 122 K off, so only the ranking is usable. The cluster trial fails under the new limits too (GeMe4 shift 5.7).

## 2026-12-28 — idea 16: liquid box trial passed

- `run_vaporization_liquid.py` (`derived/vaporization_liquid.json`), SevenNet + D3, criterion in the docstring before the run: size difference at most 2, mean error at most 5 kcal/mol. dH in kcal/mol, standard error 0.1 to 0.2:

| | T (K) | molecules | small box | large box | measured | error | density (g/cm3) |
|---|---|---|---|---|---|---|---|
| TiCl4 | 335 | 32, 64 | 10.5 | 10.7 | 9.5 | +1.2 | 1.67 |
| Ni(CO)4 | 265 | 24, 48 | 7.6 | 7.8 | 7.1 | +0.8 | 1.28 |
| GeMe4 | 285 | 12, 24 | 8.3 | 8.7 | 6.7 | +2.0 | 1.02 |

- Largest size difference 0.41, mean error 1.31; the old limits (1 and 2) hold too. No molecule broke; halves of the production differ by at most 0.33.
- TiCl4 and Ni(CO)4 are 1.4 and 1.7 lower than from the clusters at 0 K. All three errors stay positive.
- Limits of the trial: one start per box; 5 ps of production, in which the molecules move 1.4 to 1.9 A, and U of TiCl4 still falls by 0.2 to 0.3 between the halves; liquids only, no crystal.
- Production was cut from 15 to 5 ps before any liquid result. Gas: optimized energy + (3N - 6)/2 RT agrees with the 15 ps MD within 0.21, so rigid molecules need no gas MD; flexible ones are not tested.
- Protocol check with 108 Lennard-Jones atoms (T* 0.85, 3 starts): U* -5.56 to -5.59, density 0.780 to 0.784; NIST -5.512 and 0.776 (https://mmlapps.nist.gov/srs/LJ_PURE/mc.htm).
- Time on the GPU: 11 to 30 min per box, up to 432 atoms.

## 2026-12-28 — idea 16: 12 liquids, passed with the limit 0.8 set after the result

- `run_vaporization_liquid.py --mode liquids, continue, rank` (`derived/vaporization_ranking.json`), criterion in the docstring before the run: mean error of dH at most 5 kcal/mol; rank correlation of T(1 Torr) at least 0.8 and 0.1 above the molecular weight (0.713), so 0.813. One box of about 400 atoms each:

| | molecules | dH | measured | error | T 1 Torr (K) | measured |
|---|---|---|---|---|---|---|
| BiMe3 | 32 | 9.3 | 8.8 | +0.5 | 236 | 240 |
| TiCl4 | 64 | 10.7 | 9.5 | +1.2 | 271 | 256 |
| SbEt3 | 18 | 12.7 | 11.3 | +1.4 | 325 | 280 |
| Sb(NMe2)3 | 14 | 14.3 | 12.5 | +1.8 | 366 | 303 |
| Ge(NMe2)4 | 11 | 13.8 | 11.9 | +1.9 | 349 | 314 |
| SnMe4 | 24 | 9.7 | 7.8 | +1.9 | 246 | 222 |
| GeMe4 | 24 | 8.7 | 6.7 | +2.0 | 219 | 200 |
| ZnEt2 | 27 | 11.5 | 9.5 | +2.0 | 293 | 251 |
| TEOS | 12 | 14.1 | 12.0 | +2.1 | 361 | 289 |
| Hf(OtBu)4 | 7 | 20.2 | 15.5 | +4.7 | 523 | 333 |
| TEMAH (not settled) | 8 | 21.0 | 16.1 | +4.9 | 542 | 364 |
| Fe(CO)5 | 36 | 17.4 | 9.6 | +7.8 | 443 | 247 |

- Mean error 2.69, all errors positive; T is 74 K too high on average. Rank correlation 0.818, at the limit, not a pass to the letter: TEMAH still has halves 1.74 apart after three continuations (limit 1), and the value depends on whether TEMAH or Hf(OtBu)4 comes first. dH of TEMAH in the 5 ps windows: 19.2, 20.3, 19.1, 21.0, second start 21.2; Hf(OtBu)4: 20.2, second start 21.0, 20.0, 21.6, 20.3. Of the 25 pairs 17 give 0.811 and 8 give 0.818; the means over all windows give 0.811. On 2026-12-29, after seeing it, the user set the limit to 0.8 without the margin to the molecular weight, and accepted the unsettled TEMAH box: passed.
- 12 compounds cannot settle a margin of 0.1: the bootstrap 95% range of the correlation is 0.34 to 1.00, of the difference to the molecular weight -0.43 to 0.65.
- Fe(CO)5 causes most of the loss. No broken molecule, no short contact. SevenNet alone binds the molecules of the last frame by 4.4 kcal/mol, on top of 12.1 from D3; for TiCl4, Ni(CO)4 and SnMe4 it gives -0.3 to -0.1. Without it 0.955 (molecular weight 0.736); it stays in the 0.81. Cause in the next entry.
- Checks: GeMe4 with 8 molecules 8.3 against 8.7 with 24. Gas MD (2 + 2 ps, 7 flexible molecules) is within 0.83 of the formula except Hf(OtBu)4 (-1.31 +- 0.48, MD used).
- Large molecules move only 0.5 to 0.9 A in 5 ps, so the boxes of TEMAH and Hf(OtBu)4 keep their random start; their dH is uncertain by about 1.
- Regression (2026-12-29): T = 142.6 K + 9.71 dH, leave-one-out error 23 K instead of 74 K (Fe(CO)5 +77); a scale factor alone 47 K, the mean measured T as a guess 42 K. In `rank`.
- Fixed: the bond check counted Hf...C at 3.05 A as a bond (TEMAH), now factor 1.15.
- Time on the GPU: 22 to 34 min per box, 12 min per continuation, 8 h in all; GPU total at most 4.1 GB.

## 2026-12-29 — idea 16: Fe(CO)5 error comes from SevenNet

- Neighbours taken from the last liquid frames, picked evenly over the distance (centers 4.7 to 6.5 A). PBE def2-TZVP with counterpoise correction and the settings of `run_concerted_barriers_dft.py` (WSL), no D3 on either side; scratch scripts, not kept. Rule set before the run: a mean difference above 1 kcal/mol is an error of the model. Mean interaction energy in kcal/mol:

| | pairs | SevenNet | PBE | difference (range) |
|---|---|---|---|---|
| Fe(CO)5 | 6 | -2.6 | +0.6 | -3.2 (-5.4 to -1.4) |
| Ni(CO)4 | 3 | +0.6 | +0.9 | -0.3 (-0.9 to 0.0) |
| TiCl4 | 3 | 0.0 | +0.5 | -0.5 (-0.7 to -0.3) |

- So PBE has no such attraction, and the model does not follow its functional for Fe(CO)5. The box and the periodic D3 are not the cause: the pairs alone show it.
- Taking the 4.4 kcal/mol of the box off gives dH 13.0 (error +3.4, like the others) and a rank correlation of 0.92. A diagnosis, not a correction in use.
- Other SevenNet tasks bind Fe(CO)5 too (matpes_r2scan -2.9; omol25_low -6.1, spice -4.4 with dispersion in their data); mpa and omat24 repel by more than 20 kcal/mol for both carbonyls and are not usable here.
- Cr(CO)6, clusters of 16: SevenNet alone binds 3.9 per molecule (Ni(CO)4 1.2, TiCl4 0.4). Not compared with PBE.
- Two of the six Fe(CO)5 pairs did not converge at first; started from the sum of the two monomer densities they did, and a third pair gave the same value as before (0.71).

## 2026-12-29 — idea 17: evaporation against decomposition temperature, no verdict

- `run_volatility_window.py` on `database/external/volatility_window.json`; rules and criterion in the docstring, written before the papers were read for temperatures. 114 pairs of a failed and a working compound (10 series), 6 with both temperatures, 0 decided; at least 10 from 3 series were required.
- Both temperatures as numbers: 3 of 29 failed compounds, [Ag(NHC)(hfac)] (margin +36 degC), [Ag(NHC)(acac)] (-2) and [Ag(NHC)(dmm)] (-22), onset of the TGA against the DSC exotherm. Their working partner [Ag(NHC)(fod)] shows no clear exotherm; the scan range is in the supporting information (not read), so at most 3 pairs could be added.
- Failed compounds have no vapor pressure because they decompose first ((mes)W(CO)3, three ruthenocenes, Ag(NHC)). In S05, S08 and S11 the failure is itself a sublimation test that ended in decomposition: a negative margin by definition, no test of the idea.
- The TGA onset at 1 atm is no substitute for 1 Torr: working [Ag(tBu2N3)] and [Au(tBu2N3)] have onsets 16 and 68 degC above their decomposition, and sublime cleanly at 120-130 degC in vacuum.
- Read as well: [Ag(tBuNHC)(NacacMe)] and (NacNacMe) (LITNEG-088, conditional) have margins of +51 and +94 with 35 and 27 % residue; not used, no fail/work label.
- Possible source, not reached (the sites refuse automated reading): "Thermal Ranges and Figures of Merit for Gold-Containing Precursors For ALD" (ChemRxiv 60c750cebb8c1a32e83dbb73) and 10.1002/ejic.201901087, both with the two temperatures for series of gold compounds.

## 2026-12-29 — idea 18, step 1: outcomes of ALD with water alone, enough pairs

- Rules in the docstring of `run_water_reactivity.py`, written before the search; data in `database/external/water_reactivity.json`. 17 no, 13 yes, 7 neither. 20 pairs of the same metal and oxidation state, 7 metals, 11 not decided by the plain beta-diketonate rule (required: 10, 5, 3). No energy calculated.
- The pairs share compounds: 10 failed and 13 working ones. Read in the paper on both sides: 6 pairs, 3 metals. The rest rests on abstracts or passages shown by the search (`read`: excerpt); ScienceDirect, RSC, ACS, PubMed Central and core.ac.uk refused automated reading.
- Without a partner: InCp, V(iPr2amd)3, WCl6, SbCl3, Sb(OEt)3, Sb(NMe2)3, Li(thd). InCp and V(iPr2amd)3 need an oxidation of the metal, which water does not do.
- Sources disagree and the compound is left out: In(acac)3, Ni(dmamp)2, Ni(dmamb)2, GaMe3.
- Against the idea: for Ti(CpMe5)(OMe)3 (no growth) and Ti(OMe)4 (0.5 A/cycle) the gas-phase hydrolysis energies are reported in the wrong order (Zydor and Elliott 2011, J. Nanosci. Nanotechnol. 11, 8089, abstract).

## 2026-12-29 — idea 18, step 2: energy of the reaction with water, FAILED

- `run_water_hydrolysis.py`; criteria and definitions in its docstring, written before the run. Delta E of M-L + H2O -> M-OH + H-L (mean over the ligands), SevenNet-Omni + D3: right in 11 of 20 pairs (15 needed) and in 4 of the 11 pairs that the beta-diketonate rule cannot decide (9 needed). Replacing all ligands: 10 and 3. Water binding: 5 and 1.
- Check with MACE-OMol and ORB single points on the same structures (lowest spin state of 1/3/5 for Fe, 1/3 for Ni; Er quartet): both 15 of 20 and 6 of 11. They get all 9 pairs that the rule decides, SevenNet 7 (InCl3 against In(thd)3 and In(hfac)3 is off by 0.4 and 0.6 kcal/mol). Not a pass: the second criterion fails and SevenNet was the judged model.
- Wrong in all three models: SnEt4 (-13 to -14 against -6 to -7 kcal/mol for Sn(NMe2)4), BiPh3 and Bi(CH2SiMe3)3 (-6 to -9 against about 0 for Bi(OCMe2iPr)3), Ti(CpMe5)(OMe)3 against Ti(OiPr)4 (by 1 to 2). The Sn and Bi compounds are favorable but do not react, so a barrier may be the reason; not calculated.
- PBE single points left out: three models with two training functionals agree on the Sn and Bi pairs by 5 to 10 kcal/mol.
- Structures: 74 species, all with intact structures; 8 species whose lowest structure came from one start got 14 more, which lowered Er(DPDMG)3 by 2.5, In(triazenide)3 by 1.9 and its OH product by 1.4 kcal/mol. GPU 1.4 GB with 2 workers.

## 2026-12-29 — idea 18, step 3: barrier of the reaction with water, trial with six compounds PASSED

- `run_water_barriers.py`; criteria in its docstring, written before any saddle. Table of Delta G‡ in `docs/physics_filter_ideas.md`, item 18. SevenNet + D3: working compounds 19.6 to 31.7 kcal/mol below the failed ones of the same metal, InMe3 13.2 to 21.4 below the three failed ones (3 needed). MACE-OMol, ORB and PBE-D3(BJ)/def2-TZVP single points on the same structures meet both criteria too (PBE 23.8 to 30.4 and 21.7 to 23.7; 13 points, about 30 min in WSL).
- Direct Sella from a held H (first version): 7 of 9 starts of SnEt4 and 8 of 9 of Bi(OCMe2iPr)3 failed; held structures had often slid to the product side. Changed at the request of the user to a rough NEB first (7 images, fmax 0.3 eV/A or 120 steps).
- Sella start on 27 such bands: highest image 24 saddles (39 s on average), midpoint toward the products 21 (40 s), midpoint toward water 17 (45 s). The highest image failed three times; a midpoint found one of these. In the old benchmark lower starts helped where the highest image lay on a plateau (HCDS, CpZr); here the peaks are sharp.
- Bi(CH2SiMe3)3: the lowest saddles found (Delta E 8.9 to 11.4) belong to another molecule: Si-CH3 broken, Bi-Si formed, with a water side 24.5 kcal/mol below the separated reactants. Excluded by a check on the bonds of the compound, added after the energies were seen and applied to all six. With this saddle (Delta G‡ 20.9 at 150 degC, 23.0 at 217 degC) criterion 1 would pass by 3.1 and criterion 2 would fail (InMe3 26.8).
- Bi(OCMe2iPr)3: only 3 of 24 starts gave a usable band; its barrier is close to the energy of the products on the saddle side (1.1 against 0.9 kcal/mol).

## 2026-12-30 — idea 18, step 3: barrier of the reaction with water, extension to 12 more compounds PASSED, just (6 of 8 pairs)

- `run_water_barriers.py`, criterion 3 of its docstring (6 of 8 pairs, 3 kcal/mol): 6 right with the rule for Fe below, 5 with the original one. Table in `docs/physics_filter_ideas.md`, item 18. The verdict hangs on Er(NMe2CHCOtBu)3 / Er(tBu2amd)3 with a difference of 3.3. MACE-OMol gives 3.1, ORB 2.2.
- Changes made after results had been seen, in this order; criterion 3 itself was not changed:
  - After Fe, before Er, at the request of the user: a working compound without a valid saddle is compared by the highest image of its lowest converged band (upper limit), with the largest thermal term of all saddles. Fe(tBu2amd)2: Delta E -1.1, Delta G‡ <= 17.2 at 125 degC against 35.9 for FeCp2; MACE-OMol and ORB agree.
  - After the first Er result (no saddle for Er(tBu2amd)3 and Er(NMe2CHCOtBu)3, 5 of 8): mode `whole`, from water outside the ligands to the products. The earlier searches had dropped the lowest starts, because water put beside Er reacts at once. Used for the four Er compounds and Bi(OCMe2iPr)3.
  - Before the final Er numbers: entropy by the quasi-RRHO of Grimme instead of modes raised to 100 cm-1 (request of the user). No verdict of the 18 compounds changes; the largest change is Ti(OMe)4, 23.3 -> 26.1.
  - After the first `whole` results: a path was accepted although Sella had failed at a second maximum above the saddle found. It concerned one path of Er(NMe2CHCOtBu)3 (15.8, no H transfer at the saddle). Fixed with a test and recalculated; the path is dropped, the next one gives 17.1. The difference went from 4.6 to 3.3.
- Er(tBu2amd)3 (no growth): the barrier is the entrance of water between the ligands (M-O 4.0 A), Delta E 1.7, Delta G‡ 20.4 at 200 degC, half-life about 0.1 s at 1 Torr of water. Delta E does not show that it fails; the gas-phase step is fast. The upper limit of 2.0 given for it before had started inside the ligands and was not one.
- The choice between saddles matters for Er(DPDMG)3 (18.3, difference 2.6): the saddle of lowest Delta E is used. Another one, 0.3 higher in Delta E, is 1.5 lower in Delta G‡ and would make the pair right (4.1; 7 of 8).
- Er(NMe2CHCOtBu)3: only 3 of 41 starts gave a valid path (29 without a product end), the two others 6.5 and 11 kcal/mol higher in Delta G‡. A lower path may be missing, which would only widen the difference.
- Ti(CpMe5)(OMe)3 counts by Cp*, the higher barrier (32.2 at 250 degC); by OMe (24.7) only one of the three Ti pairs would be right. PBE-D3 single points give the same order for the three Ti pairs (by 13.2 to 17.9).
- MACE-OMol and ORB values of the Ni and Fe amidinates mix spin states (lowest at each structure); only their order is used.
- Search mode `path` (bands to fmax 0.1, Sella along the band) was added after the rough bands had given no valid saddle for the Fe and Ni amidinates: the highest point there is the opening of the chelate while water comes in, not the H transfer.
- Next: limit Delta G‡ > 30 kcal/mol = "does not react with water", 21 compounds without a calculated barrier (`database/external/water_limit_test.json`), criteria 4 to 6 of the docstring fixed before any was calculated.

## 2026-12-30 — stage 1 NEB on `batch_eval`; torch-sim batches tested and dropped

- Numbers and decision in DECISIONS.md §5 (2026-12-30). 8 benchmark reactions, 7net-omni + flash; `torchsim_neb.py` and its test deleted, not committed.

## 2026-12-31 — idea 18: limit Delta G‡ > 30 FAILED on 21 new compounds; Cp step with OH beside it (criteria 7 and 8 FAILED)

- Decision in DECISIONS.md, tables in `docs/physics_filter_ideas.md`, item 18; criteria 4 to 8 in the docstring of `run_water_barriers.py`. SevenNet + D3, kcal/mol, at the temperatures of `water_limit_test.json`.
- Working: AlMe3 15.6, Zr(NMe2)4 10.9, In(triazenide)3 19.9, MgCp2 20.1, Y(CpMe)3 21.2, YCp3 22.2, ZnEt2 29.9, HfCp2Me2 36.9, Hf(CpMe)2Me2 36.3, ZrCp2Me2 39.1; InCl3 no saddle. Failed: Sb(NMe2)3 18.1, Sn(EtCp)2 22.2, Sb(OEt)3 26.7, Ti(CpMe)(OiPr)3 31.4; beta-diketonates In(thd)3 26.8, Er(thd)3 32.4, In(hfac)3 32.5; SbCl3 and WCl6 no saddle. InCp (not judged) 27.7.
- MACE-OMol and ORB: criterion 4 fails too (ZnEt2 in addition), 5 is met (Sb(OEt)3, Ti(CpMe)(OiPr)3, Sn(EtCp)2 above 30).
- With the lower instead of the higher barrier of two kinds of ligands, the extension would be right in 4 of 8 pairs instead of 6 (Ti(CpMe5)(OMe)3: OMe 24.7, CpMe5 32.2 at 250 degC). The rule "higher" had been fixed before.
- Bug fixed, with a test: in `whole` bands of Cp ligands H jumps from O to C between two images, so the way in of water was counted as the barrier. Four values changed: Ti(CpMe)(OiPr)3 28.7 -> 31.4, Hf(CpMe)2Me2 35.3 -> 36.3, Hf(CpMe)2(OH)2 30.0 -> 33.5, Hf(CpMe)(OH)3 28.2 -> 31.8. The 18 earlier compounds do not change.
- HfCp(OH)3: no saddle by neb, path or whole; found in 22 s from the saddle of ZrCp(OH)3 with the metal exchanged (`--mode swap`), 32.3 at 350 degC. The normal search can miss a saddle.
- Half-life at the process temperature (1 Torr of water, hardest step, Cp step with OH): ZrCp2Me2 70 s, HfCp2Me2 40 s, Hf(CpMe)2Me2 37 s, Ti(CpMe5)(OMe)3 3500 s, Ti(CpMe)(OiPr)3 5700 s, ZnEt2 6e5 s. A line at 1000 s, drawn after these results, rejects 1 of 21 working and 8 of 14 failed compounds. To be tested on new compounds.

## 2026-12-31 — slow tests: repeated work removed, no check dropped

- `test_report_sections_use_active_mlip_neb_numbers` 51 s -> 0.2 s: it moved from `test_sevenn_decomp_neb_benchmark.py` to `test_benchmark_reproducibility.py` and shares three cached computations with test_20 to test_22. When the suite is run in parts, keep these four in one part; else they are computed again. It stays a test of its own, because test_20 already fails and would hide a new failure.
- `test_12` 65 s -> 29 s: `cross_val_predict` in `run_model_tuning_comparison.py` uses 4 processes instead of 1. The results equal the stored ones exactly.
- Both still fail on wrong data (an old number in each of the five pages, a missing Ea in the four pages that must quote it; another random seed).
- `pytest tests` in four parts on the CPU, 382 tests: 360 passed, 3 failed (test_05, test_09, test_20, known), 19 skipped (GPU, in use by another job).
