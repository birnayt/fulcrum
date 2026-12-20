# Fulcrum (v0.8.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fulcrum/blob/main/paper/FULCRUM.pdf)

**Zero-tuning continuous manifold differential abundance and transcriptional state-shift inference for single-cell genomics.**

https://github.com/user-attachments/assets/1f212a2c-fcda-408e-8a4a-e9fb123a793d

*Fulcrum — Did the cells change in number or in state? (4:45 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fulcrum/releases/download/v0.4.0/FULCRUM_explainer_1080p60.mp4)).*

Fulcrum asks two questions of every region of a single-cell manifold: did these cells become more or less common (differential abundance, DA), and did their gene expression change (intrinsic state shift)? It is cluster-free, has zero dataset-specific tuning knobs, and scales to 10+ million cells and 5,000+ donors on CPU or GPU.

It handles real clinical designs: multiple covariates, splines, 3+ level omnibus tests, arbitrary linear contrasts, and repeated biopsies or timepoints via `block_key`.


## Known issues (0.8.0)

- **Results depend on the random seed (regressed vs. 0.7.0):** Across 5 seeds (0, 1, 2, 7, 42) on the real Wilk clinical cohort (44,721 cells), v0.8.0 flips up to **5,492 of 44,721 cells (12.28%)** in differential-abundance calls between pairs of seeds (total DA calls span **6,131 to 11,613**, a 1.89× range; plus 854 state-shift flips) — a **5.4× regression** compared with v0.7.0 (**1,013 of 44,721 cells, 2.27%**, total DA calls **21,651 to 22,664**, a 1.05× range; 603 state-shift flips).
- **DO NOT trust intrinsic state-shift calls between groups of different sequencing depth:** Even when using **identical unthinned `X_pca` coordinates** (zero embedding shift, and **0 of 15,170** false abundance calls on both 0.7.0 and 0.8.0), `test_intrinsic=True` falsely calls **12,769 of 15,170 cells (84.2%)** as state-shifted at **2-fold** thinning and **14,327 of 15,170 (94.4%)** at **5-fold** thinning in v0.8.0 (v0.7.0: 12,812 and 14,227).
- **Abundance test loses power and sign when most cells change (>50% majority expansion):** On a 15,170-cell ~66%-majority expansion stress test, every tested method suffers severe unchanged-cell false-positive inflation (Fulcrum 0.8.0: 76.0%, 0.7.0: 87.8%, `miloR`: 80.7%, `propeller`: 100.0%, `cluster_edgeR`: 98.9%), and Fulcrum 0.8.0 also collapses in **TPR (0.0071)** and **sign accuracy (0.167)** vs. `miloR` (**TPR 0.331, sign 0.990**), `propeller` (TPR 0.947, sign 1.000), and `cluster_edgeR` (TPR 0.916, sign 1.000).

## Why Fulcrum?

- **Clusters hide biology.** Cluster-based pseudobulk (DESeq2/edgeR, scCODA) misses sub-cluster rare states, continuous gradients and transitional cells.
- **Neighborhood DA breaks under closure (when a minority expands).** On the internal 5× expansion fixture (50% → 83.3% of a single minority-anchored block), Milo and CNA call 98.6–99.5% of unchanged cells falsely depleted while Fulcrum calls 0.82% (note: when a ~66% majority expands, Fulcrum also suffers closure inflation and loses TPR/sign; see Known issues).
- **Abundance and expression get conflated.** Fulcrum reports both separately, with gene-level attribution for state shifts.

## How it works

1. **Quantize the manifold.** Cells are split recursively along donor-balanced principal axes with one Schwarz-BIC split rule, then softly assigned to the resulting leaves.
2. **Anchor the composition.** Label-blind spectral weights favor leaves that are distinct and replicated across donors, so an expanding population cannot shift the baseline of unchanged ones:

$$
\tilde{v}_m \propto \left(1 - e^{-N_{\text{eff}} \omega_m}\right) \frac{D_{\text{eff}}(m)}{D} \left(e^{-\tau_{\text{comp}} L}\right)_{mm}
$$

3. **Robust gauge and shrinkage.** A Cauchy-weighted gauge fixes donor offsets, and a symmetric empirical-Bayes mixture shrinks log fold changes without bias toward expansion or depletion.
4. **Align before testing.** With `align="auto"`, each sample is matched to a leave-one-out barycenter by unbalanced optimal transport, so a pure state shift is not miscalled as abundance change.
5. **Donor-level testing.** A Poisson-lognormal GLMM with heteroscedasticity-robust variance and permutation or bootstrap nulls gives p-values and plain Benjamini–Hochberg q-values.
6. **State shifts and genes.** Streamed sparse statistics test within-leaf expression shifts and rank the genes driving them, with no dense cell × gene matrix.

## What's new in v0.8.0

- **Leaf-local small-stratum routing & local identity exclusion (`intrinsic.py`):** HC2-identifiable leaves with <32 local permutations use orthogonal rotation and permutation leaves drop locally coinciding draws, lifting 3-vs-3 state power to 99.7% and Hagai 2018 state calls to 66.6% (10 genes, 0/10 nulls); singleton-arm leaves stay on exact permutations.
- **Exact Bell–McCaffrey df & sparse CSR block leverage (`calibration.py`, `intrinsic.py`):** Replaces approximate df with closed-form Bell–McCaffrey traces across 1-DoF, omnibus, unblocked, and blocked paths, and accelerates block-key leverage 1.4–2.8× via sparse CSR contraction and bootstrap caching.
- **Grenander cell local FDR & continuous tail `da_score` (`calibration.py`, `api.py`):** Projects Grenander local FDR across cell posteriors and removes permutation p-value ties from `da_score`, nearly halving boundary FDP on rare 0.5% (0.191 → 0.106, AUPRC 0.535 → 0.539) and gradient (0.200 → 0.110, null-branch FP 0.014 → 0.000) and cutting Kang 2018 false DA from 17.8% to 8.2%.
- **Upgrading from v0.7.0:** At the default threshold, v0.8.0 calls roughly half as many cells on real cohorts (18.5% vs 37.0% on colitis, 4.3% vs 11.3% on COVID-19) and lowers rare 0.5% detection from 0.36 to 0.17 while cutting its false-discovery share from 0.19 to 0.11; ranking is unchanged, so cutting `da_score` lower recovers earlier sensitivity at a known FDP cost.

<details><summary>Earlier releases (v0.7.0)</summary>

### What's new in v0.7.0

- **Pivotal state-shift testing & Mundlak residualization:** Exact Box–Satterthwaite F-tail pivot and single-pass within-donor GCV-ridge unlock Hagai 2018 cross-species state shifts (0.0% → 20.8%, 54 leaves, 10 genes at FDR ≤ 0.05; 0/10 state and gene nulls) and lift Kang 2018 state detection from 89.8% to 94.9% (33 genes at FDR ≤ 0.05, up from 13).
- **Stratum-anchored & global-safe gauge:** Stage-1 offsets anchor to each donor's nuisance stratum with scaled NB2 deviance; Stage-2 Cauchy IRWLS initializes at the weighted median; multi-DoF omnibus tests now include a multivariate Cauchy Stage-2 gauge; and WFR uses an O(D M) local Voronoi radius.
- **Exact SURE & GLMM fixes:** Fixed the non-commuting SURE trace and hoisted its sandwich projection; skipped discarded ash EM on null draws (35× faster); added Fisher-scoring W₀² dispersion weighting, exact Mammen log-MGF centering, and design-based Kish df; and preserved exact permutation for pairwise categorical contrasts.
- **Block-design scaling:** Preserved v0.6.1's `block_key` contrast-space leverage and within-block rotation with faster pairwise matrix contractions.
- **Faster scaling:** 10M cells (D = 200) runs in 22.37 s GPU (was 26.45 s) at 2.16 GB VRAM; 100k cells runs in 3.69 s CPU (was 5.60 s).
- **Trade-offs vs v0.6.0 (power):** Rare 0.5% TPR is 0.358 (was 0.485) while FDP drops to 0.191 (was 0.277; AUPRC 0.535 vs 0.544); Kang DA is 17.8% (was 9.7%); Smillie state is 72.6% (was 86.0%, DA 61.1 s vs 19.0 s); Zhang DA is 47.4% (was 59.7%).
- **Trade-offs vs v0.6.0 (nulls):** Real-patient shuffles are 3/40 (was 1/40; Hagai DA 2/10, Smillie 1/10); unequal-variance DA nulls are 9/100 (9v3), 8/100 (20v10), 7/100 (6v6), and 3/100 (9v3 equal).
- Full notes in [CHANGELOG.md](CHANGELOG.md).

</details>

## Installation

```bash
pip install fulcrum-sc
```

Or from source:

```bash
git clone https://github.com/openevidence/fulcrum.git
cd fulcrum
pip install -e .
```

Optional CUDA acceleration, used automatically for N ≥ 50,000 or with `device="cuda"`:

```bash
pip install "fulcrum-sc[gpu]"
```

## Quickstart

```python
import anndata as ad
import fulcrum as fl

adata = ad.read_h5ad("cohort.h5ad")  # also supports backed="r" out-of-core AnnData

res = fl.fit(
    adata,
    design="~ condition + batch + age",
    sample_key="donor_id",
    contrast="condition",       # or omnibus "severity", spline "bs(age, df=3)", or "severity[T.Severe] - severity[T.Mild]"
    block_key=None,             # pass "patient_id" when multiple biopsies/timepoints share a patient!
    use_rep="X_pca",            # or "X_scVI", etc.
    test_intrinsic=True,        # streamed sparse intrinsic state shifts + gene attribution
    align="auto",               # stratum/block-coupled LOO macro-WFR pullback ("none" to disable)
    device="auto",              # auto-uses CUDA GPU on large cohorts, CPU otherwise
)

print(f"DA sig: {res.da_sig.mean():.1%}, State sig: {res.state_sig.mean():.1%}")
print(res.leaf_table.head())     # Leaf-level DA & state-shift statistics
print(res.gene_table(top_n=20))  # Top genes driving intrinsic state shifts
```

For raw arrays without `AnnData`:

```python
res = fl.fit_arrays(
    Z=embedding_float32,         # (N, K)
    sample_ids=donor_array,      # (N,)
    sample_meta=donor_df,        # DataFrame indexed by donor_id
    design="~ condition + batch",
    contrast="condition",
)
```

## Benchmarks

### Independent Open Benchmark (v0.8.0 beside v0.7.0, Audited)

On the independent open benchmark (`fulcrum-sc==0.8.0` and `0.7.0` from PyPI, default `align='auto'`, CPU):

- **Wins — Real donor-label permutation FWER (100 permutations: Wilk 50 + Kong 50):** Both 0.7.0 and 0.8.0 achieve **3 of 100 (0.03**, 95% CI 0.006 to 0.085; Wilk 2/50, Kong 1/50), vs. `miloR` **9 of 40 (0.225**, CI 0.108 to 0.385; Wilk 2/20, Kong 7/20) and `cluster_edgeR` **12 of 40 (0.300**; Wilk 9/20, Kong 3/20), while `propeller` is 0 of 40 (conservative). Mean false-positive cells drop from 0.7.0 to 0.8.0 (Wilk 164.6 to 95.3 vs. `miloR` 1,231.6; Kong 5.3 to 3.1 vs. `miloR` 608.8).
- **Dann 2022 planted-DA benchmark (25,000 cells, 12 donors, 2,236 true DA):** Fulcrum 0.8.0 achieves lower FDP (**0.124**, `unchFP` 0.0105, TPR 0.758) than `miloR` (0.362), `CNA` (0.200 at 10% FDR), `propeller` (0.625), and `cluster_edgeR` (0.593) — note 0.124 is still roughly **2.5× the nominal 5% level** (donor-blind `DAseq`: 0.044; `MELD`: 0.016). Ranking depends on tie-breaking: bare `da_padj` AUPRC is 0.686 vs. `miloR` 0.874; with `-log10(padj) + 1e-3 * |lfc|` tie-breaking, Fulcrum 0.8.0 reaches 0.904 vs. `miloR` 0.879; pure `|lfc|` gives 0.901 vs. `miloR` 0.909.
- **Depth test on recomputed thinned PCA (15,170 cells):** On recomputed PCA, v0.8.0 cuts false DA calls relative to v0.7.0 on both independent splits: Split 1 at 5× thinning **28.2%** (4,278/15,170; exact A-vs-B == B-vs-A swap 4,278) vs. 0.7.0 43.9% (`miloR` 74.3%, `propeller` 35.4%, `cluster_edgeR` 27.3%); Split 2 at 2× **2.1%** (vs. 9.3%) and at 5× **16.4%** (2,489/15,170 vs. 26.6%). (State-shift calls remain 90.0% falsely positive on Split 1 and 88.9% on Split 2; see Known issues.)
- **1.26M-cell clinical atlas (Perez 2022 SLE PBMC, 261 donors, 1,263,676 cells, CPU):** Completes in **116.9 s** (0.8.0, 38.9% DA) and **126.4 s** (0.7.0, 64.0% DA; peak RSS ~122–127 GB), vs. `propeller` 19.1 s (80.2% DA) and `cluster_edgeR` 5.1 s (68.2% DA; `miloR`/`CNA`/`DAseq` not attempted).
- **Other nulls & limits:** Exact 0 false calls on `unequal_50x` (0/15,170), `poisson_redraw` (0/10,000), `N = 60,000` structureless Gaussian (0/60,000, 0.27 s CPU), and gene-column shuffle (0/8,000 DA and state flips). On `Ramachandran` 5v5 cirrhotic liver (10 donors), both 0.7.0 and 0.8.0 call 0.0% DA (vs. `miloR` 51.7%, `cluster_edgeR` 55.5%, `propeller` 0.0%). Passing a literal dense 36,601-dim `obsm` embedding timed out (>300 s) on CUDA (standard 30-dim `X_pca` + 36,601-gene `adata.X` passes in 0.18 s).

---


All Fulcrum numbers below come from the v0.8.0 official benchmark suite (47/47 CPU and CUDA tests passing), using every cell in every dataset.

### Calibration and compositional closure

![Fulcrum Calibration and Closure](figures/fig1_calibration_and_closure.png)

| Null design (α = 0.05) | False-positive runs |
|---|---:|
| Imbalanced + batch, D = 24, 100 seeds | **2/100** (0.020) |
| Small D and continuous covariates, 400 seeds | **3/400** (0.0075) |
| Unequal-variance state nulls, 6 designs, 300 seeds | **6/300** (0.020) |
| Kang 2018, 8 control donors shuffled | **1/15** (0.067) |
| 40 real-patient label shuffles across 4 cohorts | **3/40** (0.075) |

**Extreme closure trap** (one population expands from 50% to 83.3%; 10 seeds Fulcrum, 3 seeds others):

| Method | Unchanged false calls | TPR | AUPRC |
|---|---:|---:|---:|
| **Fulcrum** (1.30s) | **0.82%** | 0.997 | 1.000 |
| Milo (k=30) | 98.6% | 0.008 | 0.431 |
| Milo (k=100) | 99.4% | 0.001 | 0.430 |
| CNA | 99.5% | 0.971 | 0.656 |
| Pseudobulk DESeq2 (Leiden clusters) | 3.2% | 1.000 | 1.000 |
| scCODA (56.6s MCMC) | 0.0% | — | — |

Pseudobulk DESeq2 and scCODA need discrete pre-clustering and miss embedded rare states.

### Power and abundance vs state decomposition

![Fulcrum Power and Decomposition](figures/fig2_power_and_decomposition.png)

| Benchmark (10 seeds Fulcrum, 3 others) | **Fulcrum v0.8.0** | Milo (k=30) | Milo (k=100) | CNA | PB-DESeq2 |
|---|---:|---:|---:|---:|---:|
| Rare 0.5% subpopulation — AUPRC (oracle 0.825) | **0.539** | 0.244 | 0.153 | 0.232 | 0.022 |
| Rare 0.5% subpopulation — TPR | **0.169** | 0.010 | 0.004 | 0.000 | 0.000 |
| Rare 0.5% subpopulation — FDP | **0.106** | 0.033 | 0.000 | 0.000 | 0.000 |
| Continuous gradient — AUPRC | **0.984** | 0.966 | 0.989 | 0.959 | 0.962 |
| Continuous gradient — TPR | **0.944** | 0.526 | 0.908 | 0.914 | 0.985 |
| Continuous gradient — FDP | **0.110** | 0.007 | 0.050 | 0.131 | 0.186 |
| Continuous gradient — Null-branch FP | **0.000** | 0.000 | 0.000 | 0.024 | 0.083 |
| Extreme closure (50% → 83%) — AUPRC | **1.000** | 0.431 | 0.430 | 0.656 | 1.000 |
| Extreme closure (50% → 83%) — TPR | **0.997** | 0.008 | 0.001 | 0.971 | 1.000 |
| Extreme closure (50% → 83%) — Unchanged FP | **0.0082** | 0.9864 | 0.9936 | 0.9951 | 0.0324 |
| Multi-covariate confounded — AUPRC | **1.000** | 0.958 | 0.999 | 0.954 | 1.000 |
| Multi-covariate confounded — TPR | **0.989** | 0.276 | 0.972 | 0.874 | 1.000 |
| Multi-covariate confounded — FDP | **0.000** | 0.003 | 0.011 | 0.117 | 0.116 |

- **Pure abundance change:** DA TPR 0.997 with 0 false genes. **Pure state change:** 0.0000 DA FP, state TPR 0.998, gene AUPRC 1.000.
- **Shift that also moves cells in the embedding (60 seeds):** false DA falls from 96.5% with `align="none"` to 0.01% mean (0.00% median) with `align="auto"`, keeping 100.0% state TPR.
- **Kang 2018 PBMC IFN-β** (24,673 cells, 8 paired donors): 95.2% intrinsic state shift (33 genes at FDR ≤ 0.05) and 8.2% DA calls, recovering LY6E, TMSB10, IFIT3, ISG20, CXCL10, TNFSF10, ISG15, IFI6, IL1RN and GBP4.

### Held-out clinical atlases and scale

![Fulcrum Clinical Atlases and 10M Scaling](figures/fig3_clinical_and_scale.png)

| Cohort | Cells, samples | DA time (GPU) | DA sig | State sig | Shuffled null |
|---|---|---:|---:|---:|---:|
| Stephenson 2021 COVID-19 PBMC | 59,873 (public subset), 113 patients | 6.1s | 4.3% | 96.8% | **0/10** |
| Hagai 2018 4-species LPS | 77,642, 25 samples | 21.1s | 7.9% | 66.6% | **2/10** DA, **0/10** state, **0/10** gene |
| Smillie 2019 ulcerative colitis | 235,229, 56 samples | 19.4s | 18.5% | 70.9% | **1/10** |
| Zhang 2021 breast cancer (TNBC) | 489,490, 78 samples | 11.9s | 35.9% | — | **0/10** |

- **Clinical biology highlights:** Stephenson plasmablasts up (+1.53) and myeloid DCs down (-1.48); Hagai 228 state-shift leaves and 10 genes at FDR ≤ 0.05; Smillie mast cells up (+1.11), M cells up (+1.55), absorptive cells down (-0.64); Zhang tumor vs blood B cells (+2.28) and T cells (+1.24).
- **10M cells** (D = 200) in 13.98s with 2.16 GB VRAM on one GPU; 1M cells in 3.56s; 100k cells in 2.44s CPU / 1.77s GPU.
- **4M cells, 200 donors (v0.6.0):** 71.0s, 5.53 GB RAM, 100.0% TPR, 0.11% wrong-cell-type share.
- **5M cells, 5,000 donors (v0.6.0):** 6.48 GB peak RAM, 0.000% null calls.

## Limitations

- **Cell-level FDP at fuzzy boundaries.** Although Grenander local FDR nearly halves boundary FDP on the official suite (rare 0.106 and gradient 0.110, down from 0.191 and 0.200), cell-level FDP at rare boundaries still exceeds nominal 0.05 (0.106 on the official 0.5% benchmark and 0.382 on our tighter-overlap stress generator); even a Bayes oracle is capped at AUPRC 0.825. Global-null FWER stays calibrated.
- **Very small designs.** HC2-identifiable single-stratum leaves with <32 local permutations route to orthogonal rotation and permutation leaves exclude locally coinciding draws (99.7% 3-vs-3 power at 2.3% fresh-seed null FWER); singleton-arm leaves remain on exact permutations, and extreme small-arm heteroscedasticity stays up to ~9% FWER in the most unbalanced designs.
- **Gene table is exploratory.** It is conservative on small cohorts; for formal pseudobulk DE, pair Fulcrum's leaves with a count-based DE model.
- **Alignment envelope.** Displacements of ≥ 5 SD read as new states, and global staining-intensity changes need per-slide normalization first.
- **Systematic sequencing-depth differences across groups.** When sequencing depth differs systematically between conditions, include per-sample `log_depth` in `design` (e.g., `~ condition + log_depth`) and use depth-regressed embeddings, since unadjusted log1p(CP10K) shifts mean expression via zero-dropout (Jensen's inequality) and depth-confounded embeddings shift PCA coordinates.
- **Identical majority shifts.** If more than 50% of replicated populations shift by the same fold change, this cannot be told apart from a library-size offset without spike-ins.

<details><summary>Fixed internal constants</summary>

Fulcrum exposes zero dataset-specific tuning knobs. The main fixed conventions in `src/fulcrum/` are below, plus routine floating-point floors such as 1e-12 / 1e-30 for safe division and logs.

| Module | Fixed constants | Role |
|---|---|---|
| `quantize.py` | Top min(3, k_act) axes; 256 histogram bins; 3 deterministic EM starts (Ward, q05, q95; 35 iterations); variance floor max(0.05 v₁, 4 dx²); GPU dispatch at N ≥ 50,000 / n ≥ 16,384 | Bonferroni-corrected axis search; GPU thresholds are runtime switches computing identical math |
| `gauge.py` | Cauchy weight w / (1 + z²) with scaled NB2 deviance; 30 / 25 / 20 IRWLS max steps; 11-component (1 + 10) symmetric ash EM, 25 iterations; support weight 1 − exp(−N_eff ω_m); Kish donor fraction | Stratum-anchored Stage-1, weighted-median Stage-2 (plus q-D multivariate Cauchy), and sign-preserving shrinkage |
| `wfr.py` | r_cut(j) = 0.5 d_NN,j (co-occurrence-weighted); ε = max(global_iso, 0.05 τ_KL); 120 log-Sinkhorn iterations (tol 1e-5) | Local Voronoi midpoint scale (O(D M) memory); 5% entropic floor guarantees convergence |
| `glmm.py` | 16 damped IRLS (0.7/0.3) and 8 Laplace Newton steps; σ²₀ in [0.0, 4.0]; φ_raw ≥ 1e-4; φ_min in [1e-3, 1.0]; leverage ≤ 0.90; d₀ ≤ 1e6 | Numerical stability for the Laplace GLMM and Smyth EB |
| `calibration.py`, `intrinsic.py` | b_exact ≥ 32 (and per-leaf b_leaf ≥ 32 on HC2-identifiable leaves with local identity exclusion in intrinsic.py); tie tolerance 1e-12; leverage guards 1 − 1e-4 (HC2) and 1 − 1e-6 (LOO gene); 250 draws by default; 64 MB draw blocks; 4M-elem trace chunks; 8,192-row expression chunks | Exact-permutation support (global and per-leaf), Bell–McCaffrey Satterthwaite traces, and memory tiling |

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026fulcrum,
  author  = {Tarashansky, Alexander},
  title   = {Fulcrum: Zero-Tuning Continuous Manifold Differential Abundance and Transcriptional State-Shift Inference},
  version = {0.8.0},
  year    = {2026},
  url     = {https://github.com/openevidence/fulcrum}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
