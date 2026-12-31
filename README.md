# Synthetic Accessibility (SA) Literature Verification, Open-Source Code & Semiconductor Precursor DFT Repository

[![DOI Verification](https://img.shields.io/badge/DOI_Verification-34%2F34_Passed-emerald.svg)](https://crossref.org)
[![Full-Text Archived](https://img.shields.io/badge/Full_Text_Archived-26_Papers_(76.5%25)-blue.svg)](./downloaded_papers/)
[![Section Bibliography](https://img.shields.io/badge/Bibliography-By_Section_(34_Papers)-purple.svg)](./docs/literature/BIBLIOGRAPHY.md)
[![Open-Source Repos](https://img.shields.io/badge/Open_Source_Code-27_Verified-cyan.svg)](#6-verified-open-source-repositories--python-api)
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

1. **Empirical Literature Audit (34 Papers)**: Verify all DOIs, titles, and author lists across 14 core SA papers, 5 CASP/benchmark works, 6 semiconductor/materials precursor studies, 4 area-selective ALD papers, and 5 DFT automation papers.
2. **Local Corpus Acquisition (26 Full Texts)**: Archive 22 open-access/contributed PDFs and 4 PMC full-text XMLs in `downloaded_papers/` (76.5% of the 34 papers; gitignored).
3. **Open-Source Code & Package Audit (27 Repositories)**: Verify GitHub URLs, PyPI distributions (`BRSAScore==0.1.1`), licenses, and executable Python API snippets across 17 SA models and 10 VASP automation frameworks (list: [section 6](#6-verified-open-source-repositories--python-api)).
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
│   │   ├── expanded_semiconductor_precursors_master.json # 217 entries: 27 baseline + 93 top AtomicLimits + 85 Ir/Rh/As/Ga/In/Ru + 12 Ir/Rh from literature and patents
│   │   ├── literature_failed_precursors_candidates.json # 104 literature-reported failed/conditional precursors: use verification.label_verified (evidence: docs/literature/failed_precursors/); read by no pipeline
│   │   ├── experimental_bde_reference.json # 24 measured bond enthalpies (18 compared, 6 uncertain) with 298 K corrections; read by scripts/benchmark/compare_mlip_experiment.py
│   │   ├── vaporization_reference.json # 38 measured vaporization/sublimation enthalpies and 1 Torr temperatures with sources (32 enthalpies and 21 temperatures usable, 17 both); test: tests/test_vaporization_reference.py
│   │   ├── volatility_window.json     # measured evaporation and decomposition temperatures of the matched series, from the papers; test: tests/test_volatility_window.py
│   │   ├── water_reactivity.json      # whether a precursor grows its oxide by ALD with water alone, from papers (17 no, 13 yes, 7 neither; `read` says if the passage was read in the paper); test: tests/test_water_reactivity.py
│   │   ├── water_limit_test.json      # 21 compounds with their outcome with water from papers, for the test of the 30 kcal/mol limit (11 yes, 9 no, 1 not judged)
│   │   ├── gas_phase_ligand_loss.json # 17 measured gas-phase enthalpies for the loss of one neutral ligand, with sources; read by scripts/benchmark/run_ligand_loss_reference.py
│   │   ├── literature_matched_series_eval.json # 13 same-paper fail/work series (78 SMILES) scored by the current filter; exploratory; use outcome_verified; physics by scripts/benchmark/run_literature_matched_series.py, summary from summarize_literature_matched_series.py
│   │   ├── literature_holdout_set.json # LOCKED test set: 8 fail/work series (21 failures, 16 working), used once, for filter v2 (`derived/holdout_v2.json`); read `protocol` in the file before any use (lock: tests/test_literature_holdout.py)
│   │   └── (atomiclimits_raw.json)     # Raw dump, local only / gitignored (redistribution terms unconfirmed); get with --fetch
│   ├── mlip/                           # Results computed by one MLIP, one folder per model tag (see §4.1 "MLIP results")
│   │   ├── 7net-0/                     # SevenNet-0 archive: element_refs, features_*.json, NEB, Zenodo, redistribution, derived/
│   │   ├── 7net-omni_matpes_pbe/       # SevenNet-Omni, modal matpes_pbe (same file names)
│   │   │   ├── derived/                # analyses built from this MLIP (unified 160 DB, model search, uMLIP ensemble, redistribution, patent expansion)
│   │   │   └── neb_traj/               # ASE .traj with MLIP energy+forces: <rxn>.traj CI-NEB band, <rxn>_stationary.traj resolved path, <rxn>_landscape.traj whole-path band; landscape.png
│   │   ├── mace/                       # MACE-OMol single points (ensemble, ligand redistribution; older MACE-MP-0 values unread)
│   │   └── orb-v3-omol/                # ORB-v3-omol single points
│   ├── metadata/                       # Verification records
│   │   ├── manifest.json               # Metadata of all 34 papers
│   │   ├── bibliography_by_section.json # The same papers by report section
│   │   ├── repos_and_precursors.json   # 17 SA model repositories (license, API snippet) & 6 precursor papers
│   │   └── vasp_frameworks.json        # 10 VASP automation frameworks
│   └── br_sascore_inputs/              # Formatted inputs ready for BR-SAScore dictionary generator
│       ├── semi_bb.csv                 # Commercial semiconductor building block SMILES for BFrag (score = 0.0)
│       └── semi_rxn.csv                # Semiconductor synthesis reactions for RFrag
├── downloaded_papers/                   # Local archive of 26 full-text papers (gitignored)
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
│   ├── Tonner_ASD_Precursor_2024.xml   # Tonner-Zech et al. (J. Comput. Chem. 2024 Full-Text XML)
│   ├── Mackus_ASD_Selectivity_2019.xml # Mackus et al. (Chem. Mater. 2019 Full-Text XML)
│   ├── Ong_Pymatgen_2013.pdf           # Ong et al. (Comput. Mater. Sci. 2013)
│   ├── Uhrin_AiiDA_2021.pdf            # Uhrin et al. (Comput. Mater. Sci. 2021)
│   └── Hermes_Sella_2022.pdf           # Hermes et al. (J. Chem. Theory Comput. 2022)
├── index.html                          # Primary interactive HTML report (KaTeX + Mermaid)
├── synthetic_accessibility_report.html  # Synchronized copy of the HTML report
├── template.html                       # Compact master HTML shell template
├── scripts/
│   ├── data/                           # Database builders, downloaders & VASP/inhibitor verifiers
│   └── benchmark/                      # Modular SA, physical-coordination, CI-NEB, CoOrd-Inv & M+L physics stack
│       ├── html_common.py              # Shared RDKit 2D SVG minifier, HTML/table compressor & chemical normalizers
│       ├── main_report_sections.py     # Tab 1 (Steps 1-5) & Tab 2 (Sections 1-16) data-driven section builders
│       ├── db_explorer_section.py      # Tab 3 canonical DB Explorer payload & dataset Sankey SVG builder
│       ├── templates/                  # Modular CSS, JS, and per-tab HTML shells (report_styles.css, tab_*.html, report_*.js)
│       ├── element_physics.py          # Periodic-property coordination states, ETKDGv3/UFF-guarded 3D, %V_bur^D2, dE_f^std/v_M
│       ├── tmc_sa_scorer.py            # Shared 2D/SMARTS descriptors, coord gates, pro-ligand separation & TMC-SA scorer
│       ├── ml_evaluation.py            # Class-weighted ML CV-5, LOFMO extrapolation, Descriptor 4 audit & PCA/t-SNE
│       ├── run_sevenn_decomp_neb_benchmark.py # 8-channel SevenNet thermal decomposition benchmark: CI-NEB, path resolution (Sella + IRC), landscape
│       ├── neb_html_section.py         # Interactive reaction-coordinate MEP + 3D trajectory visualizer HTML builder
│       ├── ligand_coord_html_section.py # Section 18 CN_eff multi-coordination & 102-precursor ligand statistics builder
│       ├── inverse_design_model.py     # Section 19 CoOrd-Inv compositional inverse-design enumerator & retro benchmark
│       ├── mechanistic_ml_model.py     # Section 20 M+L first-principles physics, 4-regime generalization & kinetic motif map
│       ├── run_patent_lit_expansion.py # 49-candidate KR/JP/CN/US/TW patent & metal-literature TMC-SA screening runner
│       ├── compare_mlip_experiment.py  # the three ensemble MLIPs against each other, measured bond enthalpies and T_dec (stored values only)
│       ├── run_literature_matched_series.py # BDE_min and simple dimer of the 78 matched-series compounds (single model), --write stores them
│       ├── run_fmax_convergence.py     # relaxed monomer energy against the force criterion fmax (30 precursors)
│       ├── run_crest_conformers.py     # CREST (WSL) conformers re-optimized with g-xTB and 7net-omni against the stored structure (35 precursors); not adopted
│       ├── run_neutral_ligand_loss.py  # temperature at which a complex loses a neutral ligand (CO, PF3, amine, ...): frequencies, three-model energies
│       ├── run_fragment_association.py # dimer energy of the fragment left by a neutral ligand (validation not passed, not a criterion)
│       ├── run_redistribution_step.py  # one-step ligand redistribution against the reported Sn, In, Ga cases (low value = possible only; not a DB flag)
│       ├── run_reference_relative.py   # difference to molecules in use (same metal) against the absolute value, matched series; not better, not used
│       ├── run_oligomer_size.py        # free energy of (MX)n against n for Li/Na/K alkoxides and amides (finds the gas nuclearity; does not separate failures, not a DB flag)
│       ├── run_concerted_barriers.py   # barriers of H transfer inside 6 complexes against measured ones (not used)
│       ├── run_concerted_barriers_dft.py # DFT single points on the same geometries (WSL, PySCF)
│       ├── run_path_screen.py          # H-transfer paths exempted by the free energy of their product, 9 decomposing and 20 working precursors (not used)
│       ├── run_vaporization.py         # cluster energies for the enthalpy of vaporization, convergence trial with 4 molecules (no model passed; open)
│       ├── run_vaporization_liquid.py  # the same enthalpy from MD of a periodic liquid box, 12 liquids; accepted for ranking, not yet in the filter
│       ├── run_volatility_window.py    # margin between the two temperatures, failed against working compounds (no verdict: no decided pair)
│       ├── run_water_reactivity.py     # rules for these outcomes and count of the no/yes pairs
│       ├── run_water_hydrolysis.py     # energy of M-L + H2O -> M-OH + H-L for these pairs (failed, not used)
│       ├── run_water_barriers.py       # barrier of the same step (rough NEB, Sella, IRC) (candidate, not a filter rule)
│       ├── run_metal_reduction.py      # reduction of Cu/Ag(NHC)L to the metal by ligand oxidation (ranks L for one metal and one neutral ligand; not a DB flag)
│       ├── run_ligand_loss_reference.py # ligand-loss energies against 17 measured gas-phase values (failed; the loss rule is dropped)
│       ├── filter_v2.py                # filter v2 (its loss rule is dropped): warns only by the gate and by ligand loss, ranks Cu/Ag pairs by reduction, holds the rest; scores the matched series
│       ├── run_holdout_v2.py           # the one logged use of the locked held-out set: values for filter v2 (GPU) and its fixed criterion
│       ├── summarize_literature_matched_series.py # summary of literature_matched_series_eval.json from its stored per-record values
│       ├── run_patent_expansion_sevenn.py # SevenNet (active MLIP) LBFGS relaxation, BDE, Dimer & dEf/vM enrichment for 49 expansion candidates
│       ├── history_and_expansion_html_section.py # Section 21 analysis history & Section 22 / Step 4-5 patent-lit expansion builder
│       ├── br_sascore_theory_section.py # Background Theory tab (Sec 1 2009 SAScore issues + Sec 2 unified BR-SAScore)
│       ├── run_unified_latest_160_analysis.py # Orchestrator generating database/mlip/<tag>/derived/benchmark_unified_latest_160.json (N=160)
│       ├── run_phase1_baseline.py      # Phase 1 pure data-driven SA baseline benchmark (N=55)
│       ├── run_phase2_sevenn_features.py # SevenNet LBFGS monomer, non-overlapping dimer & BDE_min relaxation
│       └── run_model_tuning_comparison.py # Analytical vs CV/LOOCV comparison harness
├── generate_html.py                    # Modular HTML compilation & compression orchestrator
├── report.md                           # Formal verification and audit report
├── DECISIONS.md                        # Long-term memory: decisions and their reasons, by topic
├── LOG.md                              # Short-term memory: dated run results and diagnoses
└── README.md                           # Project specification and documentation
```

### 3.2 Multi-Fidelity Precursor Design & Modular Benchmark Architecture
```mermaid
flowchart LR
    DB["Semiconductor Domain DB<br>(217 Catalog / 160 Eval: 102 Prec + 18 Inhib + 40 Neg)"] --> EP["element_physics.py<br>(Multi-State Coord + Design 1-2 Geometry)"]
    EP --> TS["tmc_sa_scorer.py<br>(SMARTS/Topo Gates + TMC-SA Scorer)"]
    TS --> MLE["ml_evaluation.py<br>(38-Feat CV-5 + LOFMO + D4 Audit + PCA/t-SNE)"]
    MLE --> ORCH["run_unified_latest_160_analysis.py<br>(benchmark_unified_latest_160.json)"]
    ORCH --> MAIN["main_report_sections.py<br>(Steps 1-4 & Sec 1-16 Builders)"]
    MAIN --> DBEX["db_explorer_section.py<br>(Canonical DB + Sankey SVG)"]
    ORCH --> LIG["ligand_coord_html_section.py<br>(CN_eff + 102x51 Compositional Surrogate)"]
    ORCH --> NEB["neb_html_section.py<br>(8-Channel SevenNet-Omni CI-NEB + T_decomp)"]
    LIG --> INV["inverse_design_model.py<br>(CoOrd-Inv 35k Space + 5-CV/LOMO-5 Retro Recall)"]
    LIG --> MECH["mechanistic_ml_model.py<br>(Pauling-HSAB, Spherical %V_bur, 4-Regime & Motif Map)"]
    NEB --> MECH
    ORCH --> EXP["run_patent_lit_expansion.py<br>(39 Prec + 10 ASD Inhib, 26 Elements)"]
    EXP --> EXP7N["run_patent_expansion_sevenn.py<br>(49/49 SevenNet-Omni LBFGS + dEf/vM)"]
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

# 2. Run Phase 1, Phase 2 (stored SevenNet features) & audited CV benchmarks across curated datasets
python scripts/benchmark/run_all_benchmarks.py
python scripts/benchmark/run_phase1_baseline.py
python scripts/benchmark/run_model_tuning_comparison.py

# 3. Execute formal unit test suite (automated CI/CD & peer audit)
python -m unittest discover tests

# 4. Run standalone audit verification script (recalculates SAScore, SCScore, SYBA, RAscore, BR-SAScore)
python scripts/benchmark/audit_reproduce_all.py
```

**Version pins that matter for exact reproduction**
- `scikit-learn==1.8.0`: stored RF metrics (`benchmark_phase2_tuned_comparison.json`, mechanistic ML in `test_22`) reproduce exactly only on 1.8.0.
- Known environment-only test failures on Python 3.12: `test_05` (RAscore model pickled with xgboost 1.7.6) and `test_09` (`aizynthfinder` pins numpy 1.26 / rdkit 2023.9).

**MLIP results (`database/mlip/<tag>/`)**
- `scripts/benchmark/mlip.py` is the registry: tag -> calculator settings, `data_path(name, tag)`, `derived_path(name, tag)`, `element_refs(tag)`, `make_calculator(tag)`. The active model is `PRECURSOR_MLIP` (environment variable), else `mlip.DEFAULT`. Example: `PRECURSOR_MLIP=7net-omni_matpes_pbe python scripts/benchmark/run_phase2_sevenn_features.py`.
- Every file computed with one MLIP goes to its tag folder under the same name for every tag (`element_refs.json`, `features_*.json`, `decomp_neb_benchmark.json`, ...). Analyses built from one MLIP's results go to `database/mlip/<tag>/derived/` (`mlip.derived_path`).
- Element references (isolated atoms, standard states) belong to the MLIP: `python scripts/benchmark/mlip.py refs --mlip <tag>` recomputes them.

**Current method and status**
- The default MLIP is SevenNet-Omni (`7net-omni_matpes_pbe`). The uMLIP ensemble is SevenNet-Omni, MACE-OMol and ORB-v3-omol, all evaluated on the SevenNet geometries; a risk flag needs two of the three models.
- The Ea of a decomposition reaction is the highest point of the resolved IS -> FS path, not the CI-NEB top image.
- The physics flags (`BDE_min` < 25, `Delta E_dimer` < -25 kcal/mol) are not validated, and filter v2 (`filter_v2.py`) did not pass its held-out test, so its warnings are no evidence against a compound.
- No filter rule uses the enthalpies of vaporization or the barriers of the reaction with water yet.

Reasons, history and the numbers behind these choices are in [`DECISIONS.md`](./DECISIONS.md); dated run results are in [`LOG.md`](./LOG.md).

### 4.2 Web Artifact & Literature Compilation
```bash
# 1. Verify DOIs and download open-access PDFs (19 of the 34 papers; overwrites database/metadata/manifest.json with these 19)
python scripts/data/download_literature.py

# 2. Verify GitHub repositories and semiconductor precursor literature
python scripts/data/verify_repos_and_precursors.py

# 3. Compile index.html and synthetic_accessibility_report.html
python generate_html.py

# 4. Check the literature failed-precursor quotes against the local PDFs (--build also regenerates EVIDENCE.md, references.bib, README.md)
python scripts/data/verify_failed_precursor_evidence.py
```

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

---

## 6. Verified Open-Source Repositories & Python API

Licenses and Python API snippets are in `database/metadata/repos_and_precursors.json` (SA models) and `database/metadata/vasp_frameworks.json` (VASP).

- **SA models (17)**: [SAScore](https://github.com/rdkit/rdkit), [SYBA](https://github.com/lich-uct/syba), [SCScore](https://github.com/connorcoley/scscore), [RAscore](https://github.com/reymond-group/RAscore), [GASA](https://github.com/cadd-synthetic/GASA), [DeepSA](https://github.com/Shihang-Wang-58/DeepSA), [DFRscore](https://github.com/Hwoo-Kim/DFRscore), [BR-SAScore](https://pypi.org/project/BRSAScore/), [ChemProjector](https://github.com/luost26/ChemProjector), [SynFormer](https://github.com/wenhao-gao/synformer), [SynFlowNet](https://github.com/mirunacrt/synflownet), [RxnFlow](https://github.com/SeonghwanSeo/RxnFlow), [ReaSyn](https://github.com/NVIDIA-BioNeMo/ReaSyn), [SynNet](https://github.com/wenhao-gao/SynNet), [AiZynthFinder](https://github.com/MolecularAI/aizynthfinder), [Retro*](https://github.com/binghong-ml/retro_star), [MPScore](https://doi.org/10.5281/zenodo.4961161).
- **VASP automation frameworks (10)**: [Pymatgen](https://github.com/materialsproject/pymatgen), [Custodian](https://github.com/materialsproject/custodian), [atomate2 + jobflow](https://github.com/materialsproject/atomate2), [Quacc](https://github.com/Quantum-Accelerators/quacc), [AiiDA-VASP](https://github.com/aiida-vasp/aiida-vasp), [molSimplify](https://github.com/hjkgrp/molSimplify), [Architector](https://github.com/lanl/Architector), [CatKit](https://github.com/SUNCAT-Center/CatKit), [Sella + VTST Tools](https://github.com/zadorlab/sella), [SevenNet](https://github.com/MDIL-SNU/SevenNet).
