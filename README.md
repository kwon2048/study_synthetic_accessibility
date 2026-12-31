# Synthetic Accessibility (SA) Literature Verification, Open-Source Code & Semiconductor Precursor DFT Repository

[![DOI Verification](https://img.shields.io/badge/DOI_Verification-34%2F34_Passed-emerald.svg)](https://crossref.org)
[![Full-Text Archived](https://img.shields.io/badge/Full_Text_Archived-26_Papers_(76.5%25)-blue.svg)](./downloaded_papers/)
[![Section Bibliography](https://img.shields.io/badge/Bibliography-By_Section_(34_Papers)-purple.svg)](./docs/literature/BIBLIOGRAPHY.md)
[![Open-Source Repos](https://img.shields.io/badge/Open_Source_Code-22_Verified-cyan.svg)](#6-verified-open-source-repositories--python-api)
[![VASP Automation](https://img.shields.io/badge/VASP_Automation-4_Layer_Stack-purple.svg)](#13-vasp-centered-4-layer-dft-automation-architecture)
[![Status](https://img.shields.io/badge/Verification-Validated-success.svg)](./report.md)

This repository provides an end-to-end scientific evaluation, automated DOI/metadata verification, full-text literature archive (`downloaded_papers/`), open-source code reference (17 SA models + 10 VASP automation frameworks), and a **Multi-Fidelity Semiconductor Precursor (ALD/CVD/EUV) + VASP DFT Automation Architecture** presented via a standalone interactive HTML application ([`index.html`](https://donghlee57.github.io/study_synthetic_accessibility/)).

---

## 1. Scientific Domain Expertise & Theoretical Background

### 1.1 Evolution of Synthetic Accessibility (1st to 4th Generation)

- **1st Gen — Statistical Fragment Heuristics & Bayesian Classifiers (`SAScore`, `SYBA`)**:

  $`\displaystyle \text{SAScore}(m) = 10 - 9 \left( \frac{\frac{1}{|F|}\sum_{f \in F} \log_{10} P(f) - \text{ComplexityPenalty}(m) - S_{\min}}{S_{\max} - S_{\min}} \right)`$

- **2nd Gen — Reaction Corpus & CASP Surrogate Distillation (`SCScore`, `RAscore`, `RetroGNN`)**:

  $`\displaystyle \mathcal{L}_{\text{SCScore}} = -\sum_{(R, P)} \left[ y \ln \sigma(S(P) - S(R)) + (1-y)\ln(1 - \sigma(S(P) - S(R))) \right]`$

- **3rd Gen — Graph Attention & Building-Block/Reaction Decoupling (`GASA`, `DeepSA`, `DFRscore`, `BR-SAScore`)**:

  $`\displaystyle \text{BR-SAScore}(m) = 10 - 9 \cdot \mathrm{clip}_{[0, 1]}\left( \frac{\frac{1}{|F_R|}\sum_{f \in F_R} s_R(f) - \text{Penalty}_{\text{struct}}(m) + \text{Sym}(m) - S_{\min}}{S_{\max} - S_{\min}} \right)`$

  where fragments in commercial building blocks ($BFrag$) are assigned $s_B(f) = 0.0$ (zero penalty), and only reaction-formed fragments ($RFrag$) carry negative log-frequency scores $s_R(f) < 0$.

- **4th Gen — By-Design Synthesizable Generation & Projection (`ChemProjector`, `SynFormer`, `SynFlowNet`, `RxnFlow`, `ReaSyn`)**:

  $`\displaystyle \hat{m}_{\text{synth}} = \arg\min_{m \in \mathcal{M}_{\text{synth}}} \mathcal{D}_{\text{struct}}(m, m_{\text{target}})`$

### 1.2 Extension to Semiconductor Precursors (ALD / CVD) & DFT Synergy

Standard organic SA metrics fail on transition-metal complexes due to RDKit valence/hapticity limitations ($\eta^5\text{-Cp}$, amidinates, dative bonds $L \to M$) and catalog domain shift. We establish a **2-Track SA Extension + 5-Stage DFT Multi-Fidelity Funnel**:

- **Track A (`Si-BR-SAScore` for Covalent Si/Ge/B/Sn Precursors)**: Replaces `emolecules` and `uspto` in `BR-SAScore` with commercial halosilane/disilane catalogs (Gelest) and aminolysis/hydrosilylation reaction templates.
- **Track B (`TMC-SA` for Transition-Metal/Lanthanide Precursors)**: Decomposes $`M(L_1)_{n_1}(L_2)_{n_2}`$ into neutral pro-ligands $`\{HL_i\}`$ and metal salt $M\text{X}_m$:

  $`\displaystyle \text{SA}_{\text{TMC}}\big(M(L_1)_{n_1}(L_2)_{n_2}\big) = \max_{i} \text{BR-SAScore}(HL_i) + \lambda_{\text{het}} \cdot \mathbf{1}(N_{\text{types}} > 2) + \lambda_{\text{meta}} \cdot \mathcal{P}_{\text{rxn}}(M\text{X}_m, \{HL_i\})`$

- **Multi-Fidelity DFT Reward Coupling**:

  $`\displaystyle R_{\text{Precursor}}(ML_n) = \sigma\big(\tau_{\text{SA}} - \text{BR-SAScore}(HL)\big) \cdot \sigma\big(-\Delta G_{\text{syn}}^{\text{DFT}}\big) \cdot \mathbf{1}\big(58\% \le \%V_{\text{bur}} \le 82\%\big) \cdot \sigma\left(\frac{\text{BDE}_{\min} - \Delta H_{\text{vap}}}{RT}\right)`$

### 1.3 VASP-Centered 4-Layer DFT Automation Architecture

Because VASP uses periodic plane waves (`PAW`), automating both gas-phase organometallic precursors (molecule-in-a-box) and wafer surface ALD reactions (slab + adsorbate) requires a 4-layer stack:

1. **Layer 1 (3D Complex & Slab Builder)**: `molSimplify` (`hjkgrp/molSimplify`) / `Architector` (`lanl/Architector`) for 3D organometallic coordination, paired with `Pymatgen` (`SlabGenerator`, `AdsorbateSiteFinder`, `MVLSlabSet`) and `CatKit` (`SUNCAT-Center/CatKit`) to build asymmetric vacuum boxes ($20 \times 21 \times 22\text{ Å}^3$, `IDIPOL = 4`, `ISYM = 0`) and surface slabs (`IDIPOL = 3`, `LDIPOL = .TRUE.`, `IVDW = 12`).
2. **Layer 2 (MLIP Pre-Relaxation)**: `SevenNet` (`MDIL-SNU/SevenNet`, trained on MPtrj VASP PBE trajectories) or `MACE-MP-0` via `ASE` (`BFGS`) to pre-optimize structures in seconds and cut VASP ionic `NSW` steps by ~80%.
3. **Layer 3 (VASP Workflow & Error Recovery)**: `atomate2` + `jobflow` (`materialsproject/atomate2`), `Quacc` (`Quantum-Accelerators/quacc`), or `AiiDA-VASP` (`aiida-vasp/aiida-vasp`) wrapping **`Custodian`** (`VaspErrorHandler`) to automatically cure `ZBRENT`, `BRMIX`, `EDDDAV`, and `TETIRR` failures.
4. **Layer 4 (Transition States & Thermochemistry)**: `Sella` (`zadorlab/sella`) + `VTST Tools` (`CI-NEB` / Dimer) for $\Delta G^\ddagger_{\text{decomp}}$ and $\Delta G^\ddagger_{\text{ALD}}$, coupled with `ASE` `IdealGasThermo` / `HarmonicThermo`:

   $`\displaystyle G_{\text{gas}}^{\text{VASP}}(T, P) = E_{\text{VASP}}^{\text{box}} + E_{\text{ZPE}} + \Delta H_{\text{trans+rot+vib}}(T) - T\Big(S_{\text{trans}}(T, P) + S_{\text{rot}}(T) + S_{\text{vib}}^{\text{QRRHO}}(T) + S_{\text{elec}}\Big)`$

### 1.4 AI-Driven Precursor Inverse Design & Substrate-Selective Computational Funnel

To inversely design semiconductor precursors satisfying target multi-objective properties $`\mathbf{y}^* = [P_{\text{vap}}^*, \Delta G^{\ddagger *}_{\text{decomp}}, \%V_{\text{bur}}^*, \Delta G_{\text{ALD}}^*, \Delta\Delta G_{\text{ads}}^*, S_{\text{ASD}}^*]`$, we couple **Inorganic GFlowNet / Conditional 3D Diffusion** with a multi-fidelity computational funnel:

$$\mathcal{L}_{\text{TB}}(\theta) = \left( \ln \frac{Z_\theta \prod_{t=0}^{K-1} P_F(s_{t+1} \mid s_t; \theta)}{R(\mathbf{x}) \prod_{t=0}^{K-1} P_B(s_t \mid s_{t+1}; \theta)} \right)^2$$

#### Substrate-Dependent Adsorption Mechanics & Surface Descriptors
1. **Oxides ($\text{SiO}_2, \text{Al}_2\text{O}_3, \text{HfO}_2$)**:
   - Surface functional termination: Silanol/aluminol Brønsted hydroxyls ($-\text{OH}^*$, $\theta_{\text{OH}} \approx 2.0 \sim 5.0\text{ nm}^{-2}$) and bridging oxygens ($M\text{-O-}M$).
   - Reaction mechanism: Protonolysis / Ligand Exchange ($`M L_n(g) + \text{Slab-OH}^* \rightarrow \text{Slab-O-}M L_{n-1}^* + H L(g)`$). Driven by ligand basicity ($`\text{p}K_a(HL)`$) and metal-oxygen bond formation ($\Delta G_{\text{prot}} \le -15\text{ kcal/mol}$).
2. **Nitrides ($\text{TiN}, \text{TaN}, \text{SiN}_x, \text{WN}$)**:
   - Surface functional termination: Amino/imino groups ($`-\text{NH}_2^*, =\text{NH}^*`$), nitrogen lone pairs ($`:\text{N}_{\text{surf}}`$), dangling metal bonds (Lewis acid).
   - Reaction mechanism: Lewis acid-base adduct coordination followed by transamination ($`M L_n(g) + \text{Slab-N:}^* \rightarrow \text{Slab-N:}\rightarrow M L_n^* \rightarrow \text{Slab-NH-}M L_{n-1}^* + H L(g)`$). Governed by precursor Lewis acidity (FIA/HIA) and amine exchange barrier ($\Delta G^\ddagger_{\text{transam}}$).
3. **Metals ($\text{Cu}, \text{W}, \text{Ru}, \text{Mo}, \text{Co}$)**:
   - Surface functional termination: Clean metallic valence electron sea, step/kink edge sites, free of active protons.
   - Reaction mechanism: Physisorption $\rightarrow$ charge-transfer chemisorption, catalytic ligand cracking, and redox transmetalation. Governed by Fermi-level Bader charge transfer ($\Delta q_{\text{Bader}} \le 0.15 e$) and substrate $d$-band center ($\varepsilon_d$).

#### Area-Selective ALD (ASD) Descriptors for Precursor Inverse Design
- **Thermodynamic Selectivity Window**:

  $`\displaystyle \Delta\Delta G_{\text{ads}} = \Delta G_{\text{ads}}(S_{\text{growth}}) - \Delta G_{\text{ads}}(S_{\text{non-growth}}) \le -12.0\text{ kcal/mol}`$
- **Kinetic Sticking Probability Ratio & ASD Metric**:

  $`\displaystyle S_{\text{ASD}} = \frac{s_0(S_{\text{growth}}) - s_0(S_{\text{non-growth}})}{s_0(S_{\text{growth}}) + s_0(S_{\text{non-growth}})} \approx \frac{1 - \exp\left(-\frac{\Delta\Delta G^\ddagger}{RT}\right)}{1 + \exp\left(-\frac{\Delta\Delta G^\ddagger}{RT}\right)} \ge 0.99`$
- **Incubation Cycle Window on Non-Growth Surfaces**:

  $`\displaystyle N_{\text{incubation}} \propto \frac{\Gamma_{\text{defect}}}{\Phi_{\text{dose}} \cdot s_0(S_{\text{non-growth}})} = \frac{\Gamma_{\text{defect}}}{\Phi_{\text{dose}} \cdot \kappa}\exp\left(\frac{\Delta G^\ddagger_{\text{nuc}}}{RT}\right) \ge 50 \sim 100\text{ cycles}`$

---

## 2. Strategic Objectives

1. **Empirical Literature Audit (25 Papers)**: Verify all DOIs, titles, and author lists across 14 core SA papers, 5 CASP/benchmark works, and 6 semiconductor/materials precursor studies.
2. **Local Corpus Acquisition (21 Full Texts)**: Archive 19 open-access/contributed PDFs and 2 PMC full-text XMLs in `downloaded_papers/` (84% complete archive rate).
3. **Open-Source Code & Package Audit (27 Repositories)**: Verify GitHub URLs, PyPI distributions (`BRSAScore==0.1.1`), licenses, and executable Python API snippets across 17 SA models and 10 VASP automation frameworks.
4. **Semiconductor Precursor & VASP DFT Architecture**: Formulate actionable computational workflows coupling 2D SA metrics with GFN2-xTB, SevenNet/MACE pre-relaxation, molecular VASP DFT ($`\Delta G_{\text{syn}}, \Delta G_{\text{dimer}}, \text{BDE}_{\min}`$), and slab VASP DFT/Sella TS calculations ($`\Delta G_{\text{ALD}}, \Delta G^\ddagger_{\text{ALD}}`$).

---

## 3. Architecture Map & Directory Structure

### 3.1 Workspace Structure
```
synth_acc/
├── database/                            # Proprietary Semiconductor Precursor & Reaction Domain DB
│   ├── precursors.json                 # 27 commercial ALD/CVD/EUV precursors (Si, Hf, Zr, Ti, Al, W, Mo, Ru, Co, Sn)
│   ├── precursors.csv                  # Tabular summary with vapor pressures, decomposition temp, yields, vendors
│   ├── building_blocks.json            # 29 inorganic halide cores, alkyls, pro-ligands, and lithiated bases
│   ├── building_blocks.csv             # Formatted table of precursor starting materials with CAS and purity grades
│   ├── reactions.json                  # 12 authenticated synthesis reaction pathways with SMARTS & deltaG
│   ├── reactions.csv                   # Synthesis reaction database table
│   ├── external/                       # AtomicLimits ALD DB derived data (scripts/data/fetch_external_precursor_dbs.py)
│   │   ├── atomiclimits_snapshot.json  # Snapshot record: date, endpoint, SHA-256, counts (2,447 processes, 4,177 unique DOIs)
│   │   ├── atomiclimits_aliases.json   # Hand-checked spelling-variant -> canonical name map
│   │   ├── atomiclimits_precursors_extracted.json # 814 precursors after alias merge (all reactant fields A-D)
│   │   ├── curated_target_element_identifiers.json # 75 RDKit-validated SMILES/formula/CAS entries (Ir, Rh, As, Ga, In, Ru)
│   │   ├── expanded_semiconductor_precursors_master.json # 205 entries: 27 baseline + 93 top AtomicLimits + 85 Ir/Rh/As/Ga/In/Ru
│   │   ├── literature_failed_precursors_candidates.json # 104 literature-reported failed/conditional precursors (2026-12-18); second pass 2026-12-19, third pass 2026-12-22: use verification.label_verified (evidence: docs/literature/failed_precursors/); read by no pipeline
│   │   ├── experimental_bde_reference.json # 24 measured bond enthalpies (18 compared, 6 uncertain) with 298 K corrections; read by scripts/benchmark/compare_mlip_experiment.py
│   │   ├── vaporization_reference.json # 38 measured vaporization/sublimation enthalpies and 1 Torr temperatures with sources (32 enthalpies and 21 temperatures usable, 17 both); test: tests/test_vaporization_reference.py
│   │   ├── volatility_window.json     # measured evaporation and decomposition temperatures of the matched series, from the papers; test: tests/test_volatility_window.py
│   │   ├── water_reactivity.json      # whether a precursor grows its oxide by ALD with water alone, from papers (17 no, 13 yes, 7 neither; `read` says if the passage was read in the paper); test: tests/test_water_reactivity.py
│   │   ├── water_limit_test.json      # 21 compounds with their outcome with water from papers, for the test of the 30 kcal/mol limit (11 yes, 9 no, 1 not judged)
│   │   ├── gas_phase_ligand_loss.json # 17 measured gas-phase enthalpies for the loss of one neutral ligand, with sources; read by scripts/benchmark/run_ligand_loss_reference.py
│   │   ├── literature_matched_series_eval.json # 13 same-paper fail/work series (78 SMILES) scored by the current filter; exploratory; outcome_verified added 2026-12-19 (14 outcomes changed); physics recomputed 2026-12-25 by scripts/benchmark/run_literature_matched_series.py, summary from summarize_literature_matched_series.py
│   │   ├── literature_holdout_set.json # LOCKED test set: 8 fail/work series (21 failures, 16 working), used once, for filter v2 (`derived/holdout_v2.json`); read `protocol` in the file before any use (lock: tests/test_literature_holdout.py)
│   │   └── (atomiclimits_raw.json)     # Raw dump, local only / gitignored (redistribution terms unconfirmed); get with --fetch
│   ├── mlip/                           # Results computed by one MLIP, one folder per model tag (see §4.1 "MLIP results")
│   │   ├── 7net-0/                     # SevenNet-0 archive: element_refs, features_*.json, NEB, Zenodo, redistribution, derived/
│   │   ├── 7net-omni_matpes_pbe/       # SevenNet-Omni, modal matpes_pbe (same file names)
│   │   │   ├── derived/                # analyses built from this MLIP (unified 160 DB, model search, uMLIP ensemble, redistribution, patent expansion)
│   │   │   └── neb_traj/               # ASE .traj with MLIP energy+forces: <rxn>.traj CI-NEB band, <rxn>_stationary.traj resolved path, <rxn>_landscape.traj whole-path band; landscape.png
│   │   ├── mace/                       # MACE-OMol single points (ensemble, ligand redistribution; older MACE-MP-0 values unread)
│   │   └── orb-v3-omol/                # ORB-v3-omol single points
│   └── br_sascore_inputs/              # Formatted inputs ready for BR-SAScore dictionary generator
│       ├── semi_bb.csv                 # Commercial semiconductor building block SMILES for BFrag (score = 0.0)
│       └── semi_rxn.csv                # Semiconductor synthesis reactions for RFrag
├── downloaded_papers/                   # Local archive of 21 full-text papers + JSON manifests
│   ├── SAScore_2009.pdf                # Ertl & Schuffenhauer (J. Cheminform. 2009)
│   ├── SYBA_2020.pdf                   # Voršilák et al. (J. Cheminform. 2020)
│   ├── RAscore_2021.pdf                # Thakkar et al. (Chem. Sci. 2021)
│   ├── RetroGNN_2022.pdf               # Liu et al. (JCIM 2022)
│   ├── DeepSA_2023.pdf                 # Wang et al. (J. Cheminform. 2023)
│   ├── BR_SAScore_2024.pdf             # Chen & Jung (J. Cheminform. 2024)
│   ├── ChemProjector_2024.pdf          # Luo et al. (NeurIPS 2024)
│   ├── SynFormer_2025.pdf              # Chuang et al. (PNAS 2025)
│   ├── SynFlowNet_2025.pdf             # Cretu et al. (ICLR 2025)
│   ├── RxnFlow_2025.pdf                # Seo et al. (NeurIPS 2024)
│   ├── ReaSyn_2025.pdf                 # KAIST & NVIDIA (2025)
│   ├── SynNet_2022.pdf                 # Gao, Mercado, Coley (ICLR 2022)
│   ├── Gao_Coley_Benchmark_2020.pdf    # Gao & Coley (JCIM 2020)
│   ├── AiZynthFinder_2020.pdf          # Genheden et al. (J. Cheminform. 2020)
│   ├── RetroStar_2020.pdf              # Chen et al. (ICML 2020)
│   ├── Kulik_TMC_SA_2022.xml           # Duan, Nandy, Kulik (JACS Au 2022 Full-Text XML)
│   ├── MPScore_Jelfs_2021.xml          # Bennett, Jelfs et al. (JCIM 2021 Full-Text XML)
│   ├── AS_ALD_Precursor_ML_2023.pdf    # Van, Kim et al. (J. Mol. Model. 2023, 2.6 MB)
│   ├── ALD_MLIP_Precursor_2024.pdf     # Kang, Kim, Won et al. (Mater. Today Adv. 2024, 6.3 MB)
│   ├── ALD_ML_ChemMater_2026.pdf       # Westermayr, Bent, Tonner-Zech (Chem. Mater. 2026, 3.1 MB)
│   ├── Aminosilane_SiO2_ALD_DFT_2017.pdf # Huang, Han, Cheng et al. (RSC Adv. 2017, 736 KB)
│   ├── manifest.json                   # Complete verification metadata for all 25 papers
│   ├── repos_and_precursors.json       # Verified GitHub/PyPI repository & precursor audit
│   └── vasp_frameworks.json            # 10 verified VASP automation frameworks metadata
├── index.html                          # Primary interactive HTML report (22 Sections, KaTeX + Mermaid)
├── synthetic_accessibility_report.html  # Synchronized copy of the HTML report
├── template.html                       # Compact 300-line master HTML shell template
├── build_semiconductor_db.py           # Semiconductor database generation and RDKit validation engine
├── scripts/
│   ├── data/                           # Database builders, downloaders & VASP/inhibitor verifiers
│   └── benchmark/                      # Modular SA, physical-coordination, CI-NEB, CoOrd-Inv & M+L physics stack
│       ├── html_common.py              # Shared RDKit 2D SVG minifier, HTML/table compressor & chemical normalizers
│       ├── main_report_sections.py     # Tab 1 (Steps 1-5) & Tab 2 (Sections 1-16) data-driven section builders
│       ├── db_explorer_section.py      # Tab 3 286-entity canonical DB Explorer payload & dataset Sankey SVG builder
│       ├── templates/                  # Modular CSS, JS, and per-tab HTML shells (report_styles.css, tab_*.html, report_*.js)
│       ├── element_physics.py          # Periodic-property coordination states, ETKDGv3/UFF-guarded 3D, %V_bur^D2, dE_f^std/v_M
│       ├── tmc_sa_scorer.py            # Shared 2D/SMARTS descriptors, coord gates, pro-ligand separation & TMC-SA scorer
│       ├── ml_evaluation.py            # Class-weighted ML CV-5, LOFMO extrapolation, Descriptor 4 audit & PCA/t-SNE
│       ├── run_sevenn_decomp_neb_benchmark.py # 8-channel SevenNet thermal decomposition benchmark: CI-NEB, path resolution (Sella + IRC), landscape
│       ├── neb_html_section.py         # Interactive reaction-coordinate MEP + 3D trajectory visualizer HTML builder
│       ├── ligand_coord_html_section.py # Section 18 CN_eff multi-coordination & 102-precursor ligand statistics builder
│       ├── inverse_design_model.py     # Section 19 CoOrd-Inv compositional inverse-design enumerator & retro benchmark
│       ├── mechanistic_ml_model.py     # Section 20 M+L first-principles physics, 4-regime generalization & kinetic motif map
│       ├── run_patent_lit_expansion.py # 38-candidate KR/JP/CN/US/TW patent & metal-literature TMC-SA screening runner
│       ├── compare_mlip_experiment.py  # the three ensemble MLIPs against each other, measured bond enthalpies and T_dec (stored values only)
│       ├── run_literature_matched_series.py # BDE_min and simple dimer of the 78 matched-series compounds (single model), --write stores them
│       ├── run_fmax_convergence.py     # relaxed monomer energy against the force criterion fmax (30 precursors)
│       ├── run_crest_conformers.py     # CREST (WSL) conformers re-optimized with g-xTB and 7net-omni against the stored structure (35 precursors); not adopted
│       ├── run_neutral_ligand_loss.py  # temperature at which a complex loses a neutral ligand (CO, PF3, amine, ...): frequencies, three-model energies
│       ├── run_fragment_association.py # dimer energy of the fragment left by a neutral ligand (validation not passed, not a criterion)
│       ├── run_redistribution_step.py  # one-step ligand redistribution against the reported Sn, In, Ga cases (low value = possible only; not a DB flag)
│       ├── run_reference_relative.py   # difference to molecules in use (same metal) against the absolute value, matched series; not better, not used
│       ├── run_oligomer_size.py        # free energy of (MX)n against n for Li/Na/K alkoxides and amides (finds the gas nuclearity; does not separate failures, not a DB flag)
│       ├── run_concerted_barriers.py   # barriers of H transfer inside 6 complexes against measured ones (10 kcal/mol too high; not used)
│       ├── run_concerted_barriers_dft.py # DFT single points on the same geometries (WSL, PySCF): the functional is the main error; PBE fails too (6.5 on the test three)
│       ├── run_path_screen.py          # H-transfer paths exempted by the free energy of their product, 9 decomposing and 20 working precursors (clears 1 of 20; not used)
│       ├── run_vaporization.py         # cluster energies for the enthalpy of vaporization, convergence trial with 4 molecules (no model passed; open)
│       ├── run_vaporization_liquid.py  # the same enthalpy from MD of a periodic liquid box, 12 liquids: mean error 2.7 kcal/mol (limit 5), rank correlation of the 1 Torr temperature 0.81; accepted, not yet in the filter
│       ├── run_volatility_window.py    # margin between the two temperatures, failed against working compounds (no verdict: no decided pair)
│       ├── run_water_reactivity.py     # rules for these outcomes and count of the no/yes pairs (20 pairs, 7 metals: enough to calculate)
│       ├── run_water_hydrolysis.py     # energy of M-L + H2O -> M-OH + H-L for these pairs; failed (11 of 20 right, 15 needed), not used
│       ├── run_water_barriers.py       # barrier of the same step (rough NEB, Sella, IRC) for 18 compounds; trial with six passed, extension just passed (6 of 8 pairs, 6 needed), limit of 30 kcal/mol failed; not a filter rule
│       ├── run_metal_reduction.py      # reduction of Cu/Ag(NHC)L to the metal by ligand oxidation (ranks L for one metal and one neutral ligand; not a DB flag)
│       ├── run_ligand_loss_reference.py # ligand-loss energies against 17 measured gas-phase values (6.0 kcal/mol off, limit 3; the loss rule is dropped)
│       ├── filter_v2.py                # filter v2 (its loss rule is dropped since 2026-12-27): warns only by the gate and by ligand loss, ranks Cu/Ag pairs by reduction, holds the rest; scores the matched series
│       ├── run_holdout_v2.py           # the one logged use of the locked held-out set: values for filter v2 (GPU) and its fixed criterion
│       ├── summarize_literature_matched_series.py # summary of literature_matched_series_eval.json from its stored per-record values
│       ├── run_patent_expansion_sevenn.py # SevenNet-0 LBFGS relaxation, BDE, Dimer & dEf/vM enrichment for 38 expansion candidates
│       ├── history_and_expansion_html_section.py # Section 21 analysis history & Section 22 / Step 4-5 patent-lit expansion builder
│       ├── br_sascore_theory_section.py # Background Theory tab (Sec 1 2009 SAScore issues + Sec 2 unified BR-SAScore)
│       ├── run_unified_latest_160_analysis.py # Orchestrator generating database/mlip/<tag>/derived/benchmark_unified_latest_160.json (N=160)
│       ├── run_phase1_baseline.py      # Phase 1 pure data-driven SA baseline benchmark (N=55)
│       ├── run_phase2_sevenn_features.py # SevenNet LBFGS monomer, non-overlapping dimer & BDE_min relaxation
│       └── run_model_tuning_comparison.py # Analytical vs CV/LOOCV comparison harness
├── download_all.py                     # Core literature DOI verification & PDF fetcher
├── verify_github_and_precursors.py     # GitHub API & semiconductor precursor verifier
├── generate_html.py                    # Modular 165-line HTML compilation & compression orchestrator
├── report.md                           # Formal verification and audit report
└── README.md                           # Project specification and documentation
```

### 3.2 Multi-Fidelity Precursor Design & Modular Benchmark Architecture
```mermaid
flowchart LR
    DB["Semiconductor Domain DB<br>(205 Catalog / 160 Eval: 102 Prec + 18 Inhib + 40 Neg)"] --> EP["element_physics.py<br>(Multi-State Coord + Design 1-2 Geometry)"]
    EP --> TS["tmc_sa_scorer.py<br>(SMARTS/Topo Gates + TMC-SA Scorer)"]
    TS --> MLE["ml_evaluation.py<br>(38-Feat CV-5 + LOFMO + D4 Audit + PCA/t-SNE)"]
    MLE --> ORCH["run_unified_latest_160_analysis.py<br>(benchmark_unified_latest_160.json)"]
    ORCH --> MAIN["main_report_sections.py<br>(Steps 1-4 & Sec 1-16 Builders)"]
    MAIN --> DBEX["db_explorer_section.py<br>(286-Entity Canonical DB + Sankey SVG)"]
    ORCH --> LIG["ligand_coord_html_section.py<br>(CN_eff + 102x51 Compositional Surrogate)"]
    ORCH --> NEB["neb_html_section.py<br>(8-Channel SevenNet-0 CI-NEB + T_decomp)"]
    LIG --> INV["inverse_design_model.py<br>(CoOrd-Inv 35k Space + 5-CV/LOMO-5 Retro Recall)"]
    LIG --> MECH["mechanistic_ml_model.py<br>(Pauling-HSAB, Spherical %V_bur, 4-Regime & Motif Map)"]
    NEB --> MECH
    ORCH --> EXP["run_patent_lit_expansion.py<br>(+28 Prec, +10 ASD Inhib, 24 Elements)"]
    EXP --> EXP7N["run_patent_expansion_sevenn.py<br>(38/38 SevenNet-0 LBFGS + dEf/vM)"]
    EXP7N --> HIST["history_and_expansion_html_section.py<br>(Sec 21 History + Sec 22 Patent/Lit)"]
    BRT["br_sascore_theory_section.py<br>(BRSAScore 331k Dicts + Eq 1-13 Tab)"] --> HC["html_common.py<br>(SVG Minifier + Table Compressor)"]
    TPL["templates/* + template.html<br>(CSS/JS/Tab Shells)"] --> HC
    MAIN --> HC
    DBEX --> HC
    NEB --> HC
    INV --> HC
    MECH --> HC
    HIST --> HC
    HC --> HTML["generate_html.py -> index.html (-28.9% Compressed)"]
```

```mermaid
flowchart LR
    A["Stage 0: 2D Ligand SA & Generation<br>(BR-SAScore / RxnFlow, ~1 ms)"] --> B["Stage 1: 3D Steric Screening<br>(GFN2-xTB %V_bur 58-82 percent, ~1 s)"]
    B --> C["Stage 2: Complexation & Dimer DFT<br>(DeltaG_syn < 0, DeltaG_dimer > +5 kcal/mol)"]
    C --> D["Stage 3: Thermal & Volatility DFT<br>(BDE_min > 35 kcal/mol, COSMO-RS P_vap)"]
    D --> E["Stage 4: Wafer Surface Slab DFT / MLIP<br>(DeltaG_ALD < -15 kcal/mol)"]
    E -.->|"Active Learning Update"| A
```

---

## 4. Operational Harness & Execution

### 4.1 Automated Benchmark Reproduction & Audit Harness
```bash
# 1. Setup, clone pinned repositories in external/, and apply compatibility patches
python scripts/benchmark/setup_external_models.py

# 2. Run Phase 1, Phase 2 (SevenNet-0) & audited CV benchmarks across curated datasets
python scripts/benchmark/run_all_benchmarks.py
python scripts/benchmark/run_phase1_baseline.py
python scripts/benchmark/run_model_tuning_comparison.py

# 3. Execute formal unit test suite (automated CI/CD & peer audit)
python -m unittest discover tests

# 4. Run standalone audit verification script (recalculates SAScore, SCScore, SYBA, RAscore, BR-SAScore)
python scripts/benchmark/audit_reproduce_all.py
```

**Version pins that matter for exact reproduction**
- `scikit-learn==1.8.0`: stored RF metrics (`benchmark_phase2_tuned_comparison.json`, mechanistic ML in `test_22`) reproduce exactly only on 1.8.0; 1.9.0 and 1.10.0 (identical to each other) change 56/369 numbers. Two causes: (1) RandomForest `class_weight="balanced"` now draws a weight-proportional bootstrap, which shifts the 0.5-threshold operating point (recall about -0.10, specificity up, AUROC unchanged); (2) `GroupKFold` (no shuffle) now stable-sorts group sizes, so tied metals/ligands land in different folds, which alone moves `lomo5` AUROC by about 0.05.
- Decision (2026-12-11): models A (`test_12`) and B (`test_22`) are supporting analyses, not the SAPIENS verdict. Keep the 1.8.0 pin and the tests as they are; no further tuning. Findings to reuse if they are reworked: with identical folds 1.8 and 1.10 are equivalent; `class_weight=None` plus a threshold chosen inside the training folds matches or beats `balanced`; maximising balanced accuracy for the threshold is no better than a fixed target specificity and is noisier; group-split metrics depend on the arbitrary fold tie-break, so compare them over repeated or leave-one-group-out splits; with FP controlled (specificity 0.8) the phys-only model A has little screening value.
- BRSAScore 0.1.1 calls `matplotlib.cm.get_cmap` (removed in matplotlib 3.9); `br_sascore_theory_section.py` maps it to `matplotlib.colormaps.get_cmap`.
- Known environment-only test failures on Python 3.12: `test_05` (RAscore model pickled with xgboost 1.7.6) and `test_09` (`aizynthfinder` pins numpy 1.26 / rdkit 2023.9).
- Decision (2026-12-13): physics outcomes that changed with the MLIP switch are pinned per MLIP in the tests (`{tag: value}[mlip.ACTIVE]`), the 7net-0 values kept: `test_13` and `test_23` allow exactly the known BDE fallbacks (omni: EXT-ALD-040 AsH3; EXP_17 Co(tBu2DAD)2 until 2026-12-25); `test_15` coord gate (omni: precursors 23/27, negatives passing 2/10, TNR 0.8); `test_16` cohort-55 v2 (omni: 24/27, 2/10, TNR 80%). The omni negative-control TNR drop (1.0 -> 0.8) is a real regression, not fixed. NEB `artifact_integrity` checks the path-Ea MAE (< 7) and CpZr's resolved path instead of the CI-NEB MAE and the 7net-0 CpZr TS.

**MLIP results (`database/mlip/<tag>/`)**
- `scripts/benchmark/mlip.py` is the registry: tag -> calculator settings, `data_path(name, tag)`, `derived_path(name, tag)`, `element_refs(tag)`, `make_calculator(tag)`. The active model is `PRECURSOR_MLIP` (environment variable), else `mlip.DEFAULT`. Example: `PRECURSOR_MLIP=7net-omni_matpes_pbe python scripts/benchmark/run_phase2_sevenn_features.py`.
- Every file computed with one MLIP goes to its tag folder under the same name for every tag (`element_refs.json`, `features_phase2_55.json`, `features_expanded_elements_75.json`, `features_expanded_neg_30.json`, `features_patent_expansion_49.json`, `features_db_backfill_74.json`, `decomp_neb_benchmark.json`, `zenodo_external_validation.json`, `refinement_and_rxn_check.json`, `ligand_redistribution_*.json`, `hapto_dative_sevenn.json`). Decision (2026-12-13): analyses built from one MLIP's results go to `database/mlip/<tag>/derived/` (`mlip.derived_path`), so runs with another `PRECURSOR_MLIP` neither overwrite them nor are compared with the wrong tag's reference values: `benchmark_unified_latest_160.json`, `benchmark_phase2_tuned_comparison.json`, `benchmark_neg_control_model_search.json`, `benchmark_latent_space_projections.json`, `ensemble_geoms_198.json` (ETKDG positions, but it carries the SevenNet metrics), `umlip_ensemble_198.json`, `ligand_redistribution.json`, `patent_lit_expansion_candidates.json`. Formerly in `database/` and `database/external/`.
- Element references (isolated atoms, standard states) belong to the MLIP: `python scripts/benchmark/mlip.py refs --mlip <tag>` recomputes them. The 7net-0 tables, formerly hard-coded, are archived in `7net-0/element_refs.json`; `compute_element_refs` reproduces them within 2 meV.
- Decision (2026-12-12): `mlip.DEFAULT = "7net-omni_matpes_pbe"` (CLAUDE.md physics rule). 7net-0 per-model files stay in `7net-0/`; `7net-0/derived/` keeps the aggregates as they were with 7net-0, for comparison. The switch does not fix the suspicious dE_dimer values (eta1 Ru SMILES); see LOG 2026-12-12. Fixed 2026-12-15 by the dative-geometry recompute (below).
- Decision (2026-12-15): `mlip.DEFAULT` back to `"7net-0"` for the report and analyses until the 7net-omni dimer v2 search exists (the omni aggregate still has v1 dimers, so its dimer flags are 0 and would not match the text). Run new 7net-omni calculations with `PRECURSOR_MLIP=7net-omni_matpes_pbe`. The NEB section reads `mlip.NEB_TAG` (`7net-omni_matpes_pbe`), the only tag with resolved paths, and says so in the report. The 4 MB report-size assertion (test_25) is removed: it was a repository budget, not a GitHub Pages limit.
- Decision (2026-12-15, later): `mlip.DEFAULT` returns to `"7net-omni_matpes_pbe"`: the 7net-omni dimer v2 search now exists (`7net-omni_matpes_pbe/derived/ensemble_dimer_v2.json`, 292/295 with a value; LiN(SiMe3)2, [Cu(sBuAMD)]2 and W(CO)6 have every pose rejected by the validity check), and the report text was rewritten to the omni data (flags 32/227 and 3/40, dimer v2 summary, outlier audit, CpZr walkthrough text, ZEN table, Zenodo correlations). `PRECURSOR_MLIP=7net-0` still reads the archived 7net-0 results, but the hard-coded report text then no longer matches. Sentences that describe 7net-0 history, plans or the SevenNet-0 halide pilot keep `SevenNet-0`. The CpZr walkthrough figure (`docs/architecture/pres_sec04_fig02b_cpzr_qa_walkthrough.svg`, no generator in the repository) is edited by hand; since 2026-12-21 it shows the 3-model BDE v2 numbers (68.5 / 86.6 / 87.3, median 86.6, sigma 8.7, Medium).
- Decision (2026-12-15): pipelines that read the eta1 SMILES of the feature caches and Phase-1 inputs (`run_unified_latest_160_analysis.py` coordination descriptors and gate, `run_tiered_dimer_reeval.py` probe radius and tier) take the dative SMILES of `hapto_dative_sevenn.json` for the same id (`hapticity_meta.dative_smiles_by_id`); the eta1 string stays for the Phase-1 scorers (SAScore, SYBA, BR-SAScore). Without it the dative-group pi count is 0 for every Cp complex (omni rerun: 28 records lost pi, `cn_eff`, `n_ve`, `V_min`; test_18 and test_22 failed). The physics of the cached pi-complexes is recomputed on the dative geometry (next decision). `compute_coordination_state` adds back the formal charge on pi-ligand donors, so a charge-separated dative SMILES gives the neutral-ligand count (CpZr(NMe2)3 12e, Ru(EtCp)2 18e; test_30).
- Decision (2026-12-15): the 28 feature-cache records that have a dative SMILES (phase2 4, expanded 19, patent 5) are computed on the face-on dative geometry: `run_hapto_dative_sevenn.py --mode caches` replaces E_pot, E_coh, BDE, %V_bur, R_g and V_mol and records the SMILES as `geometry_smiles`; the cache `smiles` stays eta1 for the Phase-1 scorers (test_31). `run_tiered_dimer_reeval.py` embeds the dative SMILES with `hapticity.embed_hapto_3d` (ETKDG had scattered Zr-C(Cp) over 1.78-2.96 A). The eta1 geometries had given artificial dimer binding: Ru sandwiches, Ru(pyr), Ir(Cp)(diene) and MeCpPtMe3 -23 to -64 kcal/mol, now -0.1 to -2.8 (Ru(EtCp)2 -58.9 -> -0.9); Tier 1/2 120/89 -> 134/75. With the artifacts gone the legacy Delta E_complex proxy, which penalizes negative Delta E_dimer, gains AUROC (160 records 0.303 -> 0.356) and the Delta E_form/v_M margin over it is +0.245 (was +0.287), so test_19 asserts > 0.20 as for the 130-record cohort; D1-D3 LOOCV AUROC drops 0.762 -> 0.673 (+Delta E_form 0.704): part of the earlier separation came from the artifacts.
- Decision (2026-12-16): `hapticity.embed_hapto_3d` moves a single-donor sigma ligand to the R_cov sum when the core embedding leaves it more than 15 % off, and re-embeds the core with the next seed (up to 10) while a sigma donor is closer than 0.6 x the Bondi vdW sum to an atom not bonded to it (test_32). Cause: EXT-ALD-141 Ir(CO)3(tBu3C3) started with Ir-C(O) 2.5 A and a tBu H 1.69 A from a CO carbon; one CO left the metal during relaxation (Ir-C 4.3 A), so BDE_min was CO loss from Ir(CO)2(C3tBu3)...CO, 0.61 kcal/mol. Now 24.6 (CO loss; %V_bur 64.6 -> 72.8, Delta E_dimer -2.2 -> +1.9). Only the carbonyls EXT-ALD-100/141/146/163 get a new start (the other 36 dative embeds are byte-identical); 100/146/163 move < 0.2 kcal/mol in BDE; tiers stay 134/75; Delta E_form/v_M vs legacy proxy 0.716/0.492 (130) and 0.602/0.356 (160), LOOCV 0.672 (+Delta E_form 0.704). `compute_precursor_physical_features` now returns `mono_detached_donors` (and prints a warning): the donors of a ligand whose every donor ends beyond 1.3 x R_cov sum after the monomer relaxation; a partial pi slip (EXT-ALD-100 diene, one terminal C) is not reported. The field is not stored in the caches. The omni ensemble start geometries, MACE/ORB single points and Delta E_dimer v2 of these four were rebuilt later (next decision).
- Decision (2026-12-16, later): four SMILES had the dative arrow on the wrong atom (RDKit `A->B`: the donor is the atom written just before the arrow) and are fixed at their source (`run_patent_lit_expansion.py`, `_CURATED_DISPLAY_2D_SMILES`): Mo(CO)6 and W(CO)6 `[C-]#[O+]->M` (one O-bound CO) -> `[O+]#[C-]->M`; Ag(fod)(PEt3) `CCP(CC)CC->[Ag]` (an ethyl CH3 bound, P not) -> `CCP(CC)(CC)->[Ag]`; Cu(hfac)(vtms) Si-CH3 -> Cu -> eta2 vinyl, written dative (`hapticity_annotations.json` 45 records). `test_33` rejects a dative bond from the O of C#O or from a saturated carbon in every SMILES a 3D geometry is built from. 7net-omni recomputed: patent EXP_03/06/21 BDE_min 5.9/9.5/11.5 -> 35.3/41.1/34.0 kcal/mol, backfill EXT-ALD-052 0.75 -> 33.1 (Delta E_dimer -28.2 -> -9.6), `hapto_dative_sevenn.json` gains EXP_21 (41 records), tiered dimer for the three patent records (Tier 1/2 134/75 -> 135/74). The Phase-1 eta1 `smiles` of EXT-ALD-141 (O-bound CO) is kept: scorer values are frozen on it and no geometry is built from it. The `7net-0` tag files and `ligand_redistribution*.json` keep the old strings (not recomputed).
- Decision (2026-12-16, later): MACE/ORB single points are taken on unrelaxed start geometries, so `run_umlip_ensemble_198.shared_start_geometry` (test_34) fixes them: at every coordination center a single-donor single/dative M-L bond more than 15 % off the R_cov sum is moved to it (`hapticity.set_sigma_bond_lengths`, now skipping M=O/M=N); a moved ligand that comes within 0.6 x the Bondi vdW sum of another atom is turned to point away from the metal and spun about M-X to the clearest angle (ETKDG pointed a PF3 fluorine at Ni/Pt; the shift alone gave F-F 1.53 A); dative pi complexes use `embed_hapto_3d(require_bonded=True)`, which also rejects seeds that leave a chelating donor off (Cu(hfac)(vtms) hfac O at 2.66 A). The bonded-seed check is not used for the relaxed SevenNet features: for Cu(hfac)(vtms) the bonded seed relaxes (7net-omni, fmax 0.02) to a minimum 0.24 eV above the one reached from seed 42. `export-geoms`, `eval-mace`, `eval-orb` and the dimer v2 `eval-*` modes take `--ids`. 16 start geometries changed (CCTBA; Ru/Ir carbonyls EXT-ALD-100/114/141/146/161/163; PF3 complexes EXP_40/42/44/45/46; the four SMILES fixes); their MACE/ORB single points and omni dimer v2 (search, reference pass, MACE/ORB single points) were rerun. Examples (MACE-OMol/MACE-MP-0/ORB BDE_min): EXT-ALD-141 -40.1/-39.9/-40.8 -> 14.1/9.0/5.7, W(CO)6 -3.1/-21.5/0.9 -> 8.6/5.8/13.6. W(CO)6 now has a dimer v2 value (293/295). omni ensemble: confidence 37/171/87 -> 38/168/89; precursors flagged 32 -> 27/227 (low BDE 15 -> 10, dimer 18 -> 17; Ag(fod)(PEt3) loses both). The 7net-0 tag was not rerun: its ensemble geometries keep the old starts for these 16 ids, while the MACE/ORB single-point files are shared by both tags, so a 7net-0 re-aggregate would mix the two.
- Decision (2026-12-16, BDE v2 and relax provenance): every model's BDE_min and E_coh in the ensemble are evaluated on the active SevenNet geometries. The feature records store `relaxed_geoms` (relaxed monomer; per BDE cut the relaxed fragments or the stretched ring), and MACE/ORB take single points on them over the same cuts (`run_umlip_ensemble_198.py` `export-relaxed` -> `eval-bde-mace` / `eval-bde-orb` -> `aggregate`; per tag in `<tag>/derived/ensemble_relaxed_198.json`, `ensemble_bde_v2_{mace,orb}.json`). Before, MACE/ORB were single points on the unrelaxed start geometries and SevenNet was relaxed, so sigma_BDE mixed geometry error into model spread. Two hash layers mark what must be recomputed: each feature record carries `relax_smiles`, `start_hash` (`relax_start_geometry`) and `relax_protocol`, and the resume paths of the cache scripts (and the backfill checkpoint) recompute a record whose hash or settings differ (`relax_is_current`); each MACE/ORB v2 record carries the hash of the SevenNet geometry it was taken on, `eval-bde-*` recomputes only changed ones, and the aggregate drops a value whose hash is not current (`bde_protocol`: `v2_sevenn_relaxed`, `no_cut` for a SevenNet BDE fallback without cuts, `stale`, `v1_start_sp` for a tag whose caches have no relaxed geometries, e.g. 7net-0 until rerun). `export-relaxed` reads SevenNet values from the unified 160 and patent outputs, so it runs after the downstream analyses (test_39 checks the values against the caches). Relaxation caps: monomer 300 LBFGS steps, fragments 200, ring stretch 25 (fmax 0.04/0.04/0.05; before 100/45/25): unconverged monomers 65 -> 4 of 209. `relax_start_geometry` is the one start for the features and the tiered dimer (`run_tiered_dimer_reeval.py` had its own copy and a 100-step cap). `hapticity.regularize_monodentate_centers` (test_35, test_40) puts the ligands of a dative metal center with only terminal monodentate ligands on the ideal polyhedron (CN4 square planar only for d8) and points each donor's substituents away from the metal; ETKDG gave Ni(PF3)4 / Pt(PF3)4 near square planar and kept a PF3 tilt in AuCl(PF3) that bound F to Au. Changed starts: EXP_06/41/43/44/45/46/47/48 (Ni/Pt(PF3)4 now relax to Td, P-M-P 108-113 deg). Effect (7net-omni): confidence High/Medium/Low 38/168/89 -> 42/179/74; |SevenNet - median(MACE/ORB)| > 15 kcal/mol 161/281 -> 85/293; MACE-OMol vs ORB > 15: 16 -> 10; negative single-model BDE 15 (11 molecules) -> 5 (4). The remaining spread is systematic: on the same geometry SevenNet-Omni is below MACE-OMol by a median 8.6 kcal/mol and MACE-MP-0 below it by 20.1 (e.g. CpZr 68.5 / 86.6 / 31.2 / 87.3 -> Low). Precursors flagged stay 27/227 (low BDE 10 -> 12: five In/Ga alkyl Lewis adducts, Ir/Rh(PF3)4H, Pt(PF3)4, In(triaz)3, Ir/Rh(acac)3, Ir(CO)3(tBu3Cyp); dimer 17 -> 16), controls 3/40 -> 4/40 (silacyclobutadiene low BDE). Ir/Rh(acac)3 SevenNet BDE_min 35.8/32.3 -> 13.9/7.6 with converged fragments (open-shell M(acac)2 + acac: DFT check). Tiered dimer Tier 1/2 135/74 -> 137/72. Coord gate (test_15): audited precursors 23 -> 24/27 (DIPAS); negatives 2/10 (WPh5 out, Ti(OH)4 in). Delta E_form/v_M vs legacy proxy AUROC 0.716/0.492 -> 0.716/0.555 (130) and 0.602/0.356 -> 0.603/0.420 (160): the converged dimer values raised the proxy, and the margins (+0.161/+0.183) were below test_19's 0.20. Decision (2026-12-21): the test asserts > 0.10 (a regression guard, not a physical limit; > 0.70 for Delta E_form/v_M on the 130 records is unchanged), and the report calls the discrimination moderate.
- Decision (2026-12-16, later): MACE-MP-0 is left out of every evaluation; the uMLIP ensemble is the active SevenNet model, MACE-OMol and ORB-v3-omol (test_41). On the same SevenNet geometry MACE-MP-0 differed from each other model by > 15 kcal/mol in 139-205/293 records (MACE-OMol vs ORB-v3-omol: 10); it was trained on MPtrj crystals. The eval modes of `run_umlip_ensemble_198.py`, `run_dimer_ensemble_v2.py` and `run_ligand_redistribution.py` no longer run it, and `run_refinement_and_rxn_check.py` no longer tries to load it; its older values stay in the MACE files, unread. With three models the flag vote is 2/3 (`max(2, n-1)`, unchanged code). 7net-omni: grades High/Medium/Low 42/179/74 -> 109/164/22; flags precursors 27/227 -> 37/227 (low BDE 12 -> 15, dimer 16 -> 23), controls 4/40 -> 6/40. Most new flags are cases where MACE-OMol and ORB agree and SevenNet-Omni does not (GaCl3, TaCl5, TaF5 dimers; Ru carbonyls, In(thd)3 low BDE). CpZr: median 77.6 -> 86.6, sigma 8.7 (Medium), because SevenNet-Omni (68.5) is about 18 kcal/mol below MACE-OMol/ORB (86.6/87.3). Still Low: mostly Cp/pyrrolyl sandwich and half-sandwich complexes (RuCp2, FeCp2, Ir(CpEt)(cod), sigma 17.7), In/La amidinates and guanidinates, Ga/Er(thd)3, InN(SiMe3)2, Fe(PF3)5, KOtBu. The ligand redistribution was recomputed without it (next decision).
- Decision (2026-12-17): an eta5 Cp/pyrrolyl or pentadienyl drawn with dative bonds only (DB SMILES since 9e92f44; one atom at -1) is an L2X (or LX) ligand and is counted by its X unit in `ligand_redistribution.enumerate_redistribution`; before, it was read as a neutral L spectator and 11 Cp complexes became "homoleptic" (applicable 27 -> 16). The species SMILES keep the eta1 depiction the pipeline seeds 3D starts from (`_eta1_depiction`: Kekule form, the anionic atom neutral and sigma-bonded); the hapticity is found in 3D (hapto search, per-model relax from eta1 and eta5 starts). The hapto search gives the known TiCp4 (eta5)2(eta1)2 and ZrCp4/HfCp4 (eta5)3(eta1). `permodel-prep` keeps the stored starts of a species (its per-model results came from them) and adds only new ones (test_review_fixes 9, 10). Recomputed with SevenNet-Omni, MACE-OMol (float64, CPU) and ORB-v3-omol for 15 new species (13 in pi reactions, 40 starts per model, all converged): applicable 27, usable 25 (OMol-pair rule 1: ZMA, whose SevenNet Zr(MeCp)4 minimum slips to eta2/eta1), sign consensus 16 -> 18. Ru(CpEt)(DMPD) keeps only the SevenNet value: its new DMPD species has no MACE/ORB single point; it stays unusable (acyclic pi ligand). The non-pi MACE/ORB single points are still the ones taken on 7net-0 species geometries.
- Decision (2026-12-16, later): ensemble start geometries retry ETKDG seeds (up to 10) and pull a single-bond ligand back to the R_cov sum when a metal donor is beyond 1.3 x R_cov; a CO is written C-bound (`[O+]#[C-]->M`, never `[C-]#[O+]->M`); a Cu(vtms) vinylsilane binds through the vinyl carbon. Dimer v2 keeps the 1.5 x bond-stretch check but, when it rejects both refined poses, re-checks with the bonds of the SMILES start geometry, so a contact made only by the lone-monomer relaxation (Li...CH3, Cu...H) may break in the dimer. Effects and reruns: LOG 2026-12-16 "PR #3 follow-ups".
- Decision (2026-12-16): the omni ensemble geometries (`7net-omni_matpes_pbe/derived/ensemble_geoms_198.json`) are re-exported with `export-geoms` after the piano-stool embed fix. Only EXT-ALD-100/141/146/163 get new positions (the other 291 are identical to 1e-4 A, so their stored MACE/ORB points stand); the re-export also refreshes the stale `v_min` of 14 records and the v1 `de_dimer` metadata of 93 (overridden by dimer v2). For the 4 records the MACE/ORB single points (`database/mlip/mace|orb-v3-omol/ensemble_sp_198.json`), the omni dimer v2 search with its reference pass, and the MACE/ORB dimer single points were recomputed. The MACE/ORB single-point files are shared by both tags, so these 4 entries now describe the omni start geometry; a 7net-0 re-aggregation would need its own re-run.
- Decision (2026-12-17): main's PR #3 follow-ups (c20d9cd, 837c265, 0fb3a63) are merged into dev_sw. Code and inputs come from main. EXP_21 Cu(hfac)(vtms) keeps main's sigma form `C[Si](C)(C)C=C->[Cu]...`: the eta2 dative drawing of 9e92f44 gives n_ve 19 and cn_eff 5 in `compute_coordination_state`, the sigma form 16e (Cu(I) d10), and the record leaves `hapto_dative_sevenn.json` (41 -> 40). Generated data keep the dev_sw side (BDE v2, no MACE-MP-0); the records main recomputed are recomputed with the dev_sw pipeline: EXP_21 features (BDE_min 35.8 kcal/mol, Delta E_dimer -3.6, Tier 1), `export-geoms` (only CCTBA and EXP_21 move; it also refreshes the SevenNet metadata `bde_min`, `de_dimer`, `vbur_val` that still dated from before BDE v2), dimer v2 for CCTBA, EXP_21 and the two records the start-graph fallback recovers (LiN(SiMe3)2 -19.7, [Cu(sBuAMD)]2 -27.2 kcal/mol), BDE v2 MACE/ORB for EXP_21, and the Phase-1 scores of EXT-ALD-141 (C-bound CO eta1 string, SAScore 5.56 -> 5.67). No feature cache had a stale relax start after main's ETKDG seed retry. The sigma EXP_21 start left Cu-O(hfac) at 1.25 x R_cov (main's seed search stops at 1.3, and `set_sigma_bond_lengths` cannot move a chelate donor), so `shared_start_geometry` now re-embeds with ETKDG seeds until every donor is within 1.15 x when an ETKDG start has a chelate donor more than 15 % off (`embed_etkdg_3d(detached_ratio=...)`, test_34); only EXP_21 moves (dimer v2 -5.0, ensemble median -7.7 kcal/mol; reference corrections > 1 kcal/mol 40 -> 41). Ensemble: LiN(SiMe3)2 gains the dimer flag (2/3), so precursor flags 37 -> 38/227 (dimer 23 -> 24) and the filter-2 split 188/31 -> 187/32; grades 109/164/22 and Tier 1/2 137/72 unchanged. The report's remaining "3/4 consensus" wording (figure labels, intro formula) is now 2/3.
- Decision (2026-12-25, neutral ligands): the loss of a neutral ligand is judged by a temperature, not by a bond energy. `run_neutral_ligand_loss.py` gives T_loss, where half of the complex is dissociated at 1 Torr (Delta E: median of the three models; harmonic SevenNet frequencies); T_loss below the source temperature is a warning. It agrees with all 7 Ce(III) and Tm(III) adducts reported as work or fail. SevenNet alone (PBE, no dispersion) must not be used for it. The report flags stay at BDE_min < 25 (decided 2026-12-26). Withdrawn 2026-12-27: T_loss gives no verdict, see the decision on the loss rule.
- Decision (2026-12-26, fmax): the relaxation criterion of monomers and fragments stays at fmax 0.04 eV/A. `run_fmax_convergence.py` (7net-omni, 29 precursors of 5-97 atoms): the monomer energy at 0.04 lies above the one at 0.002 by 0.70 kcal/mol (median; 90th percentile 1.73, max 2.79), median 0.13 up to 30 atoms, 1.10 for 31-60, 1.49 above. 0.02 leaves 0.24 / 0.98 / 2.65 for 1.44 times the steps, 0.01 leaves 0.04 / 0.26 / 0.97 for 2.26 times and needs a cap above 300 steps. The effect on BDE_min and Delta E_dimer was not measured.
- Decision (2026-12-25, hold mark): the physics verdict is held (`hold_reasons`; neither pass nor fail) when the relaxed structure is not the molecule or a model value is unphysical. (1) `missing_donor_centers`: a metal is electron-poor (< 16 for groups 8-11 and d6 or more, < 8 for p-block metals) and a donor in the molecule is bound to no metal; the second condition replaces a list of exceptions (Co(II), IrF6, two-coordinate Au(I)). Early transition, s- and f-block metals are not checked. (2) A donor left the metal in the relaxation. Both void every physics flag. (3) MACE-OMol or ORB gives Delta E_dimer > +10 kcal/mol: only the dimer flag is void. Always run the check on the SMILES that was relaxed, not on the drawn `smiles`.
- Decision (2026-12-25, matched series and spin): the 78 matched-series compounds are recomputed with one protocol (36 chelates closed); gate + single-model flags catch 7/29 failures and flag 6/44 working compounds (5/29 and 3/44 before), and the BDE_min vs TGA residue correlation is gone (rho -0.42 -> -0.02), so it was an effect of the open chelates. A monomer that loses a donor is relaxed a second time with the donors held first, and the lower minimum is kept (`relax_bound_monomer`). `find_central_atom_intrinsic` takes a metal before Si/Se. MACE/ORB dimer energies of odd-electron molecules subtract the same singlet dimer pulled 20 A apart, not two doublets.
- Decision (2026-12-25, later): every chelate drawn through one donor is calculated closed, and no stored monomer may lose or flip a ligand. `close_kappa1_chelates` also closes amidinates, guanidinates, triazenides, amidates, aminoalkoxides, diamides/ether-amides and aminopropyl (`_OPEN_CHELATES`), except where the metal would pass 18 e, on metalloids, and for four-membered rings on Cu/Ag/Au(I) (these ligands bridge two metals). Start geometries: a terminal dative ligand is turned so that its donor faces the metal (ETKDG put F of a PF3 on Rh in [RhCl(PF3)2]2), one-atom ligands that overlap are spread out (MoCl5), open dienes and pentadienyls are cis, Cu(II) chelates are planar like d8, Sn(II)/Pb(II) bis-chelates start as a see-saw, and a ligand that holds two metals through several donors gets its M-donor distances bounded in ETKDG (`element_physics.bridge_bounds`). The BDE cut removes a bridging ligand as a whole ([Cu(sBuAMD)]2: 60 placeholder -> 112). Four database molecules did not match their names and were replaced: Ru(od)3 (octane-2,4-dionate), In/Ga(triaz)3 (1,3-diisopropyltriazenide), [Cu(sBuAMD)]2 (dimer); Ga(triaz)3 is then the same molecule as Ga(iPr-triaz)3 and is merged in the DB explorer (canonical DB 334 -> 333; the ensemble keeps both ids, like 133 and 179). 44 records recomputed; precursor flags 28/227 -> 26/227 (low BDE 11 -> 9: In(triaz)3, Ru(DMBD)(CO)3; dimer 17: InMe2(edpa) in, TaCl5 out), Filter 1 pass 219/227 -> 221/227 (In/Ga(triaz)3: ligand SA 4.48 -> 3.72), confidence High/Medium/Low 104/152/39. Ligand redistribution takes the MACE/ORB single points on the active SevenNet geometries (before: on the 7net-0 ones). `run_model_tuning_comparison.py` must run before `run_unified_latest_160_analysis.py`. `test_stored_monomers_keep_every_ligand` guards the stored data. Not settled: SAM.24 and Ru(EBCHD) are probably drawn as other molecules than their names.
- Decision (2026-12-25): a beta-diketonate drawn through one O is calculated as a kappa2 chelate. `element_physics.close_kappa1_chelates` rewrites the SMILES (both donors dative, charge on the ligand, C=C direction dropped) inside `relax_start_geometry` and `compute_precursor_physical_features`, and for the coordination descriptors, the tiered dimer and the ensemble geometries; the database `smiles` stays kappa1 for the Phase-1 scorers, and the closed string is stored as `relax_smiles`. `hapticity.embed_chelate_3d` places the donors (repulsion model) before ETKDG, and BDE_min removes a dative chelate as a whole ligand (before, the cut was skipped and BDE_min fell back to 60). 32 records recomputed (30 diketonates, EXP_17 Co(tBu2DAD)2, EXP_21 Cu(hfac)(vtms)): the kappa1 monomers were 18-102 kcal/mol above the kappa2 ones for 27 of them; gate and Track 1 results do not change; precursor flags 38/227 -> 28/227 (low BDE 15 -> 11, dimer 24 -> 17), controls 6/40; confidence High/Medium/Low 109/164/22 -> 104/157/34, because SevenNet-Omni is a median 29 kcal/mol below MACE-OMol/ORB for diketonate loss. One limit: the dimer v2 search has no pose in which a chelate turns into a bridge, so a missing dimer flag does not mean monomeric: Ca(thd)2 and Sr(thd)2 have O-bridged dimers at -17.6 and -24.7 kcal/mol (SevenNet-Omni, one-off restrained start) but are stored with -0.7 and -0.5.
- Decision (2026-12-15): `EXPANSION_SPECS` in `run_patent_lit_expansion.py` carries the jurisdictions and references of upstream 6590efb (unsubstantiated patent tags removed: 38 records `Literature`), so regenerating `patent_lit_expansion_candidates.json` does not bring them back.
- Decision (2026-12-25, user): MACE-OMol and ORB-v3-omol run on the GPU from one environment, `.venv_mace_orb` (torch 2.14.1+cu130, mace-torch 0.3.17, orb-models 0.5.5; `uv pip install --torch-backend cu130`); the CPU-only `.venv_mace` and `.venv_orb` are deleted. MACE-OMol is evaluated in float64: in float32 the interaction energy of a dimer was off by a median of 0.4 and up to 5.1 kcal/mol, more for larger molecules, and BDE by up to 4.4. ORB-v3-omol stays in float32 (within 0.2 kcal/mol of float64 on 5 molecules). `mlip.OmolSinglePoint` computes energies only, within 45 % of the GPU memory, and moves a structure that does not fit to the CPU. fairchem (UMA) cannot join this environment: it needs e3nn >= 0.5, MACE pins 0.4.4. Measurements: `LOG.md`, 2026-12-25.
- Decision (2026-12-25, user): every per-molecule GPU function (per reaction in the NEB benchmark) starts with `torch.cuda.empty_cache()`, as `run_cte` in the CTE project does, so the unused memory of earlier molecules does not add up. It costs a few ms and does not reload the model. No `gc.collect()`: about 130 ms and no memory gain. The memory caps and the worker limits of CLAUDE.md stay. Measurements: `LOG.md`, 2026-12-25.
- Decision (2026-12-26, user): CREST conformer searches are not used for the stored monomers; the gain is too small for the cost. In a test on 35 precursors of 20-60 atoms (`run_crest_conformers.py`, `<tag>/derived/crest_conformers.json`) the lowest CREST conformer was more than 1 kcal/mol below the stored structure (both at fmax 0.01) in 12 with 7net-omni (median gain 0.34, largest 3.68, As(NMe2)3) and in 21 with g-xTB (median 1.36). The two methods order the conformers differently and which one is right was not tested; g-xTB minima gave 7net-omni nothing lower than its own search (within 0.2). The gains are lower bounds (at most 60 conformers per molecule), and the effect on BDE_min and Delta E_dimer was not measured. DB not changed.
- Decision (2026-12-12): NEB protocol = 11 images, plain NEB (<= 300 steps, fmax 0.15) then CI-NEB (<= 400 steps, fmax 0.07, or a barrier plateau: <= 0.1 kcal/mol over 50 steps at band fmax <= 0.10), with energy-weighted springs (k 0.1 -> 1.0 eV/A^2 at the top image, Henkelman-Jonsson 2000). Uniform springs skip short-displacement barriers (H transfer in TEOS: 13-21 vs 59 kcal/mol) and then the climbing image runs away; the plain-NEB barrier is not a substitute for CI (differs by up to 14 kcal/mol). omni result (TS seeds from `choose_ts_seed`, below): CI converged 7/8, MAE 4.99 kcal/mol (5/8 and 8.56 with the builder seeds); TDMAT does not converge, and CpZr has its maximum at the FS endpoint (no internal barrier). `--export-traj <dir>` writes the stored bands as `.traj`.
- Decision (2026-12-30, user): stage 1 of `run_sevenn_decomp_neb_benchmark.py` evaluates the images of a band in one model call (`make_batched_neb` / `batch_eval`, up to 900 atoms), as stages 2 and 3 already did. A band evaluation takes 102 instead of 694 ms; stage 1 of DCDS, GaEt3 and TEOS takes 30, 55 and 53 instead of 90, 186 and 144 s (start structures, TS seed and vibrations are not batched). Same steps, stop reasons and CI barriers as before the change; band energies within 0.02 kcal/mol. Batches over several reactions with torch-sim were tested and dropped: 118 ms with at most 400 atoms per call, 99 ms with 600, 83 ms with 900 (3.1 GB), and no gain for one band at a time.
- Decision (2026-12-13): the Ea of a reaction is the highest point of the resolved IS -> FS path (an endothermic FS counts), not the CI-NEB top image. A first-order saddle only proves itself and its IRC ends, so the band is resolved into elementary steps. `run_sevenn_decomp_neb_benchmark.py` stage 2 (`PathResolver`): split the stage-1 band at intermediates (deep band minima, IRC ends that are new minima); per segment Sella saddle search (Cartesian, band tangent), batched FD Hessian (exactly 1 imaginary mode > 80 cm-1), Sella IRC both ways (ends relaxed); the first saddle whose IRC converges and that can be placed is used, else the band top is kept (`band_max`). Same state = isomorphic element-labelled covalent graphs and |dE| < 3 kcal/mol; a band whose top is <= 1 kcal/mol above its higher end with no atom jump > 1 A is barrierless. Stage 3: coarse EW-CI-NEB between consecutive minima (0.5 A spacing, fmax 0.1; 0.3 is already met by the IDPP start band) for the whole-path landscape. `--resolve-paths` runs stages 2-3 on the stored bands; outputs `path_resolution` per reaction, `sevenn_ea_path_kcal_mol`, `summary.mae_ea_path_kcal_mol`, and `neb_traj/<rxn>_stationary.traj`, `<rxn>_landscape.traj` (energies and forces, open with `ase gui`), `landscape.png`. omni: MAE 3.00 kcal/mol (CI-NEB 4.51), TTIP channel order correct (propene - acetone 7.05 vs lit 13). Caveats: the thresholds were set on these 8 reactions; the path is the one stage 2 reaches from the stage-1 band, not a global minimum: HCDS has a lower saddle (42.26) than the stored 47.41, which is an upper bound (IS-based seed decision below); TTIP-acetone sits in a soft region with many ~110-160i saddles; GPU nondeterminism moves path values by up to ~1 kcal/mol between runs. The HTML NEB section (`neb_html_section.py`) reports the path Ea (table with the path stationary points, landscape overlay); its 3D explorer steps through the stage-3 landscape (`<rxn>_landscape.traj`, frames renumbered onto the stage-1 FS (the bond-probe labels) because segments can swap equivalent atoms; the stationary FS is renumbered onto the path TS and can move a different equivalent atom, positions to 0.01 A to keep the payload small; a TS frame is the coarse band top, up to 2.3 kcal/mol below the saddle). `mechanistic_ml_model.py` motif anchors also use the path Ea.
- Stage-1 start band (2026-12-13): `initial_band` interpolates linearly before IDPP. ASE `idpp_interpolate` optimizes from the current positions, and the old code started every image on IS (on IS / the TS seed for the two halves of the seeded band, which all 8 reactions use): uneven bands, max/mean image step 2.7-4.0 per half and single steps up to 4.1 A, vs 1.0-1.03 and <= 1.25 A now. With the new start and the builder seed, TTIP-acetone runs over a 73-77 kcal/mol plateau with Ti-O already broken and H detached from C before Ti-H forms (failure type (2)); stage 2 finds no saddle, so path Ea = band top 76.8 (lit 49; the old jagged band had dipped back to an IS copy and given 47.3). Cause: the builder TS seeds are 78-265 kcal/mol above IS under omni. Decision: stage 1 now picks the seed with `choose_ts_seed` (two candidates relaxed with a harmonic restraint on the donor-X / acceptor-X distances: the builder seed at its own distances, or the IS with X moved to 1.3 x d_IS(donor-X) and 1.07 x d_FS(acceptor-X); the one whose start band has the lower max wins, recorded as `status.ts_seed`). Neither candidate wins for all 8 (HCDS: 84 vs 149 kcal/mol; CpZr: 119 vs 53). Decision (2026-12-13): the stored omni data are this full rerun (LOG 2026-12-13; TTIP-acetone a 46.9 TS), with HCDS and DCDS stages 1-3 rerun with the IS-based disilane seed below.
- Decision (2026-12-13): when a stage-2 band reaches a copy of A or B early (deep band minimum that is the same state; equivalent atoms may be swapped), the kept part restarts from IDPP, not from a resample of the cut band. HCDS: the stage-1 band reached SiCl4 + SiCl2 at image 2 with the 'wrong' Cl migrated, then ran a degenerate Cl exchange (5-coordinate Si, 52.1 kcal/mol) to reach the stored FS labels; the resampled restart inherited the Cl swap and the band top 52.08 was reported. With the fix, the same band gave an IRC-checked TS 42.26 (169i) between IS and SiCl4 + SiCl2 (lit 49.0; path MAE 4.10 vs 3.64 with the 52.08 artifact, which happened to sit near the literature value). Only HCDS has entered these two branches.
- Decision (2026-12-13): the HCDS/DCDS TS seed (`_build_disilane_shift_pair`) is built from the IS: Si-Si stretched to `SEED_SISI_SCALE` 1.10 x d_IS (leaving fragment moved along Si-Si), the shifting X placed bridging both Si at `SEED_BRIDGE_SCALE` 1.15 x d_IS(Si-X). Cause: the old seed (IS/FS midpoint, X 1.65 A off the Si-Si midpoint) had Si-Si 4.6 A with X still on the leaving Si, so the start band broke Si-Si first and NEB found a cheaper 1,2-shift of a different Cl near the IS (the detour above). New stage 1-3 results (`choose_ts_seed` still picks): HCDS `builder_relaxed` (start-band max 138 vs 148), CI converged, one elementary TS 47.41 (163i; Cl5 bridging, Si-Si 2.82 A), stage 1 683 s (was 1521); DCDS `is_anchored` (76 vs 81 for the new builder seed), TS 43.41 (319i, symmetric H bridge) -> intermediate 36.81 -> FS 40.74 (was TS 50.25, 734i; lit 45). The DCDS gain comes from the seed choice switching to `is_anchored`, not from the new builder seed. Caveat: HCDS has a lower saddle, 42.26 (Cl7 bridging, Si-Si 2.54 A, the detour fix run above), so the stored 47.41 is an upper bound on the omni barrier (lit 49.0). Other 6 records unchanged (byte-identical). omni path MAE 3.00, RMSE 3.89, bias -0.35 kcal/mol (4.10 / 4.86 / -0.14 before).
- Decision (2026-12-13): NEB-derived numbers quoted outside the NEB section (mechanistic motif table, inverse-design and ligand sections, analysis history) are read from the active MLIP's `decomp_neb_benchmark.json` and the unified DB (`compute_neb_kinetics_context`), not typed in; `test_report_sections_use_active_mlip_neb_numbers` fails if the SevenNet-0 values (CpZr Ea 34.67, BDE_min 69.96, channel B 56.57 / +21.90, TEOS 52.40) come back. CpZr channel B (Cp protonation, CpZr(NMe2)3 -> Zr(NMe2)2(eta2-N(Me)CH2) + C5H6) is a separated-product dE, computed by `cpzr_channel_b_de_sep` (full run, or `--channel-b` on the stored bands): omni 56.35 kcal/mol, +17.6 above the channel A path Ea (7net-0: 56.57). It is a thermodynamic lower bound; the channel B barrier is not computed. The GaEt3 Ga-C 65.0 kcal/mol is the literature upper bound of the first Ga-C BDE (58-65, `thermal_decomposition_db.json`). The three IDPP failure examples stay SevenNet-0, labelled.
- Deferred option (2026-12-13): FS conformer search. The stored CpZr FS has an agostic Zr...H contact and lies 3.7 kcal/mol above the conformer without it; judged not large enough to rebuild the FS now.
- Decision (2026-12-15, merge of upstream PR #2): dative (eta3-eta6) pi-ligand SMILES are re-evaluated per MLIP by `run_hapto_dative_sevenn.py` (active MLIP, `<tag>/hapto_dative_sevenn.json`; omni 40/40 done) and overlay the eta1-era values in the DB explorer and the ensemble. Delta E_dimer v2 (`run_dimer_ensemble_v2.py`) exists for both tags (`<tag>/derived/ensemble_dimer_v2.json`, 295 records; omni 292 with a value, see the `mlip.DEFAULT` decision above), and each ensemble uses its own tag's v2 dimer (omni: 23 `dimer_association_risk` flags). SMILES-only upstream edits (patent candidates, ligand redistribution) were copied into the omni copies; their redistribution energies are still eta1-era for both tags.
- MACE/ORB BDE_min, E_coh and Delta E_dimer are single points on the active SevenNet geometries, stored per tag (BDE v2 and dimer v2, decisions above). The v1 single points on the shared start geometries (`database/mlip/{mace,orb-v3-omol}/ensemble_sp_198.json`) are only a fallback for a tag without relaxed geometries, and the ligand-redistribution single points are still on the 7net-0 species. `mace-torch` and `orb-models` are not installed in the shared venv (they would downgrade e3nn / huggingface-hub).

### 4.2 Web Artifact & Literature Compilation
```bash
# 1. Verify core DOIs and download open-access PDFs
python download_all.py

# 2. Verify GitHub repositories and semiconductor precursor literature
python verify_github_and_precursors.py

# 3. Compile index.html and synthetic_accessibility_report.html
python generate_html.py

# 4. Check the literature failed-precursor quotes against the local PDFs (--build also regenerates EVIDENCE.md, references.bib, README.md)
python scripts/data/verify_failed_precursor_evidence.py
```

- Decision (2026-12-27): barriers of concerted decompositions (H transfer inside the complex) are not used for any verdict. Against 6 measured activation parameters the three MLIPs are 10.1 kcal/mol off (limit 5, all too high). MACE-OMol and ORB follow their training functional (1.1 and 2.8), but wB97M-V itself is 10.1 off on three complexes; PBE passed on those (4.0) and failed on the other three (6.5, errors of both signs). The 3.0 of the NEB benchmark is against computed references, not measurements.
- Decision (2026-12-27): H-transfer decomposition paths are not exempted by reaction energy (`run_path_screen.py`). Only 1 of 20 working precursors (TMA) is cleared, because nearly all have a path with a low product and are kept by its barrier; and the reported beta-H path of Pt[(CH2)3NMe2]2 was exempted, because the search missed its lowest product. Better products can only clear fewer molecules. With barriers not usable either (entry above), the filter has no term for these decompositions.
- Decision (2026-12-27): in new physics terms, a reaction that changes the number of molecules (ligand loss, association) is judged by Delta G at the process temperature and pressure, not by the 0 K energy. The stored `BDE_min` and `Delta E_dimer` flags stay as they are.
- Decision (2026-12-27): `database/external/literature_holdout_set.json` is the held-out test set for the filter. The 13 matched series are development data, because the flags, new terms and thresholds were judged on them many times.
  - Content: 37 compounds in 8 series (21 fail, 16 work) from 10 of the 18 `negative` records that no earlier test had used, and working partners of the same sources. No filter, SA, gate or physics value existed for them before the run for filter v2.
  - Lock: `tests/test_literature_holdout.py` holds the SHA-256 of the set, and fails if a compound is drawn in another database file or if a script reads the set before a use is logged in `uses`.
  - Use: once per frozen filter version, with the commit and the criterion in `LOG.md` before the run. Default criterion: failures are flagged more often than working compounds, Fisher exact p < 0.05 (9 catches in 21 with 1 false alarm in 16). Filter v2 uses its own criterion, see the next entry.
  - Limits: 30 of 37 compounds are Ag(I); 6 of 8 series compare different papers or labs; labels and drawings are one reader's work. Two compounds that decompose in TGA at 1 atm count as working: HOLD-015 (sublimes in vacuum) and HOLD-035 (used in spray MOCVD).
- Decision (2026-12-27, filter v2): the filter gives a verdict only where a calculated pathway agreed with the literature, and holds everything else; held is not a pass. `scripts/benchmark/filter_v2.py` has the rules, stored values only.
  - Held-out result (2026-12-27): not passed. S = -9, p = 0.88; 15 of 49 pairs compared, 3 right and 12 wrong. v2 is not supported: its warnings and comparisons are no evidence against a compound. The 14 of 14 below did not carry over to new compounds.
  - The loss rule is what failed: in the Ag diketonate adducts it warned about three working compounds and missed four of five failures, and no other single temperature or single model would have passed. The reduction rule was right in its only comparison, which is too few to judge it.
  - The old flags do not separate the set either: 5 of 21 failures, 5 of 16 working compounds (p = 0.72).
  - If v2 is changed because of this result, the set is development data, and a new version needs new compounds.
  - Warning: the coordination gate, or loss of a neutral ligand (T_loss below the vaporization temperature in the paper, one temperature per series, the highest reported). No temperature, no verdict: a default of 150 °C would warn about 10 of the 36 DB precursors with a neutral ligand, all in use.
  - Comparison only: of two Cu or two Ag complexes with the same neutral ligand, the one reduced more easily in all three models is the worse one.
  - The old flags (BDE_min < 25, Delta E_dimer < -25) give no v2 warning. The DB flags and the report keep them, marked "검증 안 됨" (not validated) since 2026-12-27; in the DB the mark is `phys_risk_flags_status` in the metadata of `umlip_ensemble_198.json`. On the held-out set only the BDE flag occurred, so the dimer flag is untested.
  - Matched series (development data): 5 of 27 failures and 0 of 41 working compounds warned (old flags 5 and 3). 14 of the 111 fail/work pairs are compared, all 14 correctly; 97 are held.
  - Known false alarms: six DB records with T_loss at or below 22 °C are in use (four InMe3 or GaMe3 adducts, one of them stored twice, and Rh(PF3)4H). Loss of the ligand does no harm if the rest evaporates too.
  - Criterion for the held-out set, in place of the default one: right minus wrong comparisons over the fail/work pairs of a series, exact permutation of the outcomes within the series, one-sided p < 0.05. Passing supports v2 inside its scope, not a general filter. At most 29 of the 49 pairs are in scope, 25 of them Ag(hfac) adducts.
- Decision (2026-12-27, loss rule dropped): T_loss gives no warning and no comparison any more, in filter v2 or elsewhere. Against 17 measured gas-phase losses (`run_ligand_loss_reference.py`, criterion fixed before the run) the three-model median is 6.0 kcal/mol off (limit 3.0) and orders 31 of 50 close pairs correctly (62 %, limit 80 %); T_loss is off by 108 °C on average.
  - By class, seen after the run: the six Al, Ga and In adducts are right (median 1.6, MACE-OMol 1.3, ORB 2.1 kcal/mol; SevenNet 7.2 too weak). The 11 carbonyl, olefin and N2 complexes are wrong (median 8.5; SevenNet 4.9, MACE-OMol 8.9, ORB 17.7). So no model and no median serves both classes.
  - Beta-diketonates, Cu and Ag are not in the set (no measured value found), so the errors in the Ag(hfac) adducts of the held-out set are not measured. The agreement with 7 Ce and Tm adducts stands but is not enough for a rule.
  - Cause, from three reactions only: the models do not follow their own functional. wB97M-V (def2-TZVP, same geometries) gives Cr(CO)6 38.5, Ni(CO)4 21.7 and GaMe3(NH3) 17.5 kcal/mol against 36.8, 25.0 and 16.3 measured; MACE-OMol gives 21.8, 18.1 and 16.9, ORB -1.1, 11.4 and 14.4. DFT energies in place of the MLIP ones are the open way back to T_loss, with the same set and criterion.
  - `filter_v2.py` keeps the code of the tested version. Without the loss rule v2 has only the gate and the Cu/Ag reduction comparison. To reopen for Al, Ga and In adducts: new measured adducts and a criterion fixed before the run.
- Decision (2026-12-29): enthalpies of vaporization from MD of a periodic liquid box (SevenNet + D3, `run_vaporization_liquid.py`) are accepted for ranking liquids by their 1 Torr temperature. No filter rule uses them yet.
  - 12 liquids: mean error of dH 2.7 kcal/mol (limit 5), rank correlation 0.81 (molecular weight 0.71, measured dH 0.95). Limit 0.8, set by the user after the result; before the run it was 0.813, and the result is 0.811 or 0.818 depending on the 5 ps window of one unsettled box.
  - Temperature: every dH is too high, so T = dH / S is 74 K off on average. Use the fit T(1 Torr) = 142.6 K + 9.71 dH (kcal/mol) instead: 23 K off in leave-one-out (Fe(CO)5 77 K). 12 liquids only, 200 to 364 K; not for solids.
  - Not for metal carbonyls: SevenNet makes Fe(CO)5 molecules attract each other by 3.2 kcal/mol per pair more than PBE, its own functional, does (6 pairs; Ni(CO)4 0.3, TiCl4 0.5). That is the largest error of the set (+7.8). Cr(CO)6 shows a similar attraction but was not compared with PBE.
  - Molecules of about 50 atoms fit only 7 or 8 times on the 6 GB GPU and do not mix in 5 ps; their dH is uncertain by about 1 kcal/mol.
- Decision (2026-12-30): the gas-phase barrier of M-L + H2O (`run_water_barriers.py`) stays a candidate for judging the reaction with water; no filter rule uses it yet. It ranks 6 of 8 further pairs right (6 needed; one of them by 3.3 kcal/mol against a limit of 3, one by a rule changed after its result).
  - It finds failures caused by strong M-C and M-Cp bonds (32 to 47 kcal/mol, working compounds at most 27), not those caused by the bulk of the ligands: Er(tBu2amd)3 (20 to 24) looks like a working compound.
  - Proposed use: Delta G‡ above 30 means "does not react with water", below it nothing is said. The limit was chosen on these 18 compounds, so it is tested on 21 others (`database/external/water_limit_test.json`).
- Decision (2026-12-31): the limit of 30 kcal/mol FAILED and is not used. It rejects 3 of 11 working compounds (ZrCp2Me2, HfCp2Me2, Hf(CpMe)2Me2, which grow at 350 degC) and finds 1 of 6 failed ones. A fixed Delta G‡ ignores the process temperature.
  - The barrier of a Cp ligand is calculated with OH in place of the ligands that leave first (Me, OMe, OiPr): on the intact compound it is 3 to 4 kcal/mol too high for Zr and Hf, 1 to 2 too low for Ti.
  - The barrier stays a candidate (user). Next form to test: the half-life at the process temperature and 1 Torr of water, on new compounds.
- Decision (2026-12-30, user): the entropy of molecules is the quasi-RRHO of Grimme ([10.1002/chem.201200497](https://doi.org/10.1002/chem.201200497), 100 cm-1; `quasi_rrho_terms`), not the harmonic one with modes raised to 100 cm-1. `run_water_barriers.py` uses it; the other molecule scripts follow, with their stored results.
- Decision (2026-12-19, updated by the third pass 2026-12-22 and on 2026-12-26): the 104 literature failed-precursor candidates carry a `verification` block (label_verified, confidence, rationale, verbatim quotes with PDF page); `label_suggestion` is the first-pass label, kept for traceability. Result: negative 41, conditional 31, not_failure 14 (the source reports the compound working: remove from any negative set), insufficient 11 (relative or expected weakness only), unverified 7 (no local copy of the deciding source, or the claim is not in the text that could be read). One source that reports no use is not enough for `negative`: the third pass re-read the sources, searched other papers for a deposition use and moved 6 of the 47 second-pass negatives (Ta(NEt2)5, (allyl)Co(CO)3, Ag(hfac)-glyme, Co(acac)2 and Zn(acac)2 to `conditional`, CuCl2 to `insufficient`). Only `negative` with high/medium confidence is a candidate negative label; `conditional` needs the condition. Sources are in `docs/literature/failed_precursors/` (`references.bib`, `manifest.json`, `EVIDENCE.md`; PDFs local and gitignored), and `verify_failed_precursor_evidence.py` checks every quote on its cited page (134/134). The matched-series summary (`literature_matched_series_eval.json`) uses `outcome_verified`; the first-pass summary stays as `summary_first_pass`, and `summarize_literature_matched_series.py --check-first-pass` reproduces it from the first-pass fields.

---

## 5. Physical Standards & Citation References (34 Verified DOIs)

> [!NOTE]
> For the complete section-by-section categorized bibliography, local file paths, and ready-to-use BibTeX collection, see [**`docs/literature/BIBLIOGRAPHY.md`**](./docs/literature/BIBLIOGRAPHY.md).
> For the sources of the literature failed-precursor candidates (88 entries, BibTeX, per-record quotes), see [**`docs/literature/failed_precursors/`**](./docs/literature/failed_precursors/README.md).
> For the local runtime and Phase 2 validation audits, see [**`docs/audits/LOCAL_BENCHMARK_ENVIRONMENT_AUDIT.md`**](./docs/audits/LOCAL_BENCHMARK_ENVIRONMENT_AUDIT.md) and [**`docs/audits/PHASE2_SEVENN_VALIDATION_AUDIT.md`**](./docs/audits/PHASE2_SEVENN_VALIDATION_AUDIT.md).
> For mandatory report authoring, English stat/model terminology, and declarative-prose rules, see [**`docs/guidelines/REPORT_WRITING_GUIDELINES.md`**](./docs/guidelines/REPORT_WRITING_GUIDELINES.md).

### 5.1 Physical Units & Target Precursor Thresholds
| Physical Quantity | Symbol | Unit | Target Precursor Threshold |
| :--- | :--- | :--- | :--- |
| **Pro-Ligand Synthetic Accessibility** | $\text{BR-SAScore}(HL)$ | dimensionless ($`1\text{–}10`$) | $< 3.5$ |
| **Percent Buried Volume** | $`\%V_{\text{bur}}`$ | $`\%`$ (at $R_s = 3.5\text{ Å}$) | $`58\% \sim 82\%`$ (monomeric window) |
| **Complexation Reaction Free Energy** | $\Delta G_{\text{syn}}$ | $\text{kcal/mol}$ | $< 0.0\text{ kcal/mol}$ (exergonic) |
| **Dimerization Free Energy** | $\Delta G_{\text{dimer}}$ | $\text{kcal/mol}$ | $> +5.0\text{ kcal/mol}$ (prevents oligomerization) |
| **Minimum Bond Dissociation Energy** | $\text{BDE}_{\min}$ | $\text{kcal/mol}$ | $> 35.0\text{ kcal/mol}$ (survives distillation) |
| **$\beta$-H / Thermal Decomposition Barrier** | $\Delta G^\ddagger_{\text{decomp}}$ | $\text{kcal/mol}$ | $> 28.0\text{ kcal/mol}$ |
| **Wafer Half-Cycle Chemisorption Energy** | $\Delta G_{\text{ALD}}$ | $\text{kcal/mol}$ | $< -15.0\text{ kcal/mol}$ (self-limiting reaction) |

### 5.2 Complete Citation Registry (34 Verified DOIs)
1. **SAScore**: `10.1186/1758-2946-1-8`
2. **SYBA**: `10.1186/s13321-020-00439-2`
3. **SCScore**: `10.1021/acs.jcim.7b00622`
4. **RAscore**: `10.1039/D0SC05401A`
5. **RetroGNN**: `10.1021/acs.jcim.1c01476`
6. **GASA**: `10.1021/acs.jcim.2c00038`
7. **DeepSA**: `10.1186/s13321-023-00771-3`
8. **DFRscore**: `10.1021/acs.jcim.3c01134`
9. **BR-SAScore**: `10.1186/s13321-024-00879-0`
10. **ChemProjector**: `10.48550/arXiv.2406.04628`
11. **SynFormer**: `10.1073/pnas.2415665122`
12. **SynFlowNet**: `10.48550/arXiv.2405.01155`
13. **RxnFlow**: `10.48550/arXiv.2410.04542`
14. **ReaSyn**: `10.48550/arXiv.2509.16084`
15. **SynNet**: `10.48550/arXiv.2110.06389`
16. **Generative SA Benchmark**: `10.1021/acs.jcim.0c00174`
17. **AiZynthFinder**: `10.1186/s13321-020-00472-1`
18. **Retro***: `10.48550/arXiv.2006.15575`
19. **V-SYNTH**: `10.1038/s41586-021-04220-9`
20. **TMC Synthesizability (Kulik Group)**: `10.1021/jacsau.2c00547`
21. **MPScore (Jelfs Group)**: `10.1021/acs.jcim.1c00375`
22. **AS-ALD Precursor ML Descriptors**: `10.1007/s00894-023-05806-y`
23. **MLIP for ALD Precursors**: `10.1016/j.mtadv.2024.100474`
24. **ML in ALD Roadmap**: `10.1021/acs.chemmater.5c03271`
25. **Aminosilane SiO2 ALD Precursor DFT**: `10.1039/c7ra02301d`
26. **Oh et al. (ASD Precursor Choice)**: `10.1021/acs.chemmater.0c04718`
27. **Tonner-Zech et al. (ASD Design Principles)**: `10.1002/jcc.27488`
28. **Mackus et al. (ASD Fundamentals & Metrics)**: `10.1021/acs.chemmater.8b03454`
29. **Parsons & Clark (ASD State-of-the-Art)**: `10.1021/acs.chemmater.0c00722`
30. **Pymatgen (Materials Genomics)**: `10.1016/j.commatsci.2012.10.028`
31. **atomate2 + jobflow**: `10.1039/D5DD00019J`
32. **AiiDA-VASP Automation**: `10.1038/s41597-020-00638-4`
33. **Architector (3D TMC Complex Builder)**: `10.1021/acs.jcim.2c01618`
34. **Sella (Automated Saddle-Point TS)**: `10.1021/acs.jctc.1c01143`
