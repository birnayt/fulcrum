# Fulcrum (v0.12.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fulcrum/blob/main/paper/FULCRUM.pdf)

**Zero-tuning continuous manifold differential abundance and transcriptional state-shift inference for single-cell genomics.**

https://github.com/user-attachments/assets/1f212a2c-fcda-408e-8a4a-e9fb123a793d

*Fulcrum — Did the cells change in number or in state? (4:45 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fulcrum/releases/download/v0.4.0/FULCRUM_explainer_1080p60.mp4)).*

Fulcrum asks two questions of every region of a single-cell manifold: did these cells become more or less common (differential abundance, DA), and did their gene expression change (intrinsic state shift)? It is cluster-free, has zero dataset-specific tuning knobs, and scales to millions of cells and thousands of donors on CPU or GPU.

It handles real clinical designs: multiple covariates, splines, 3+ level omnibus tests, arbitrary linear contrasts, and repeated biopsies or timepoints via `block_key`.

## What's new in v0.12.0

- **Two-pass pairwise Fréchet WFR (`wfr.py`):** Aligns peer pairs via KL-UOT Sinkhorn with a centered-geometry scale (all pairs D ≤ 512; approximate 64-peer sample D > 512, 2,000 donors 99.1 s / 536 MB; 0 CPU/GPU flips on Dann, Smillie, D = 600; 19 sensitive constants), driving DE-gene gains on Kang (1,429→**1,537**) & pre-logged cohorts (`allow_non_count=True`).
- **Multi-cohort benchmark gains:** On 120 6-cohort development scenarios, lifts AUPRC 0.340 → **0.412** (+7.2 pp) & AUROC 0.634 → **0.694** (driven by `tms_mus` +31 pp & `tms_pan` +7 pp); on 120 unseen seeds, lifts AUPRC 0.358 → **0.423** (+6.5 pp) & AUROC 0.662 → **0.726** across 6/6 cohorts. Mirror 144 AUROC 0.798 → **0.801** & TPR 0.270 → **0.281**.
- **3× depth-null & real-shuffle results:** Across all 70 balanced Kang 3× splits, cuts mean false cells **9.4×** (70/70, 9,041 cells → **53/70**, **964** cells; Kong 3× 0/12; split-donor issue #9 cut **6.4×** unblocked & **3.7×** blocked), keeps Wilk+Kong 100 state FPs near nominal in both versions (**2**/100 vs 6/100; DA 3/100, gene 1/100), and holds 60/60 coupled seeds ≤ 5%.
- **Scale-invariant NB zero-truncation exposure (`intrinsic.py`):** Quantum-normalized Poisson-moment debiasing lowers 18-donor Kong count-thinned nulls (12→**6**/240 state, 6→**5**/240 gene), keeps NB 5× nulls near nominal (**3**/100 vs 6/100), and cuts unequal-variance state nulls (25→**4**/100; gene 1→**5**/100) while staying scale-invariant on raw counts.
- **Structural & dtype fixes:** Exact `q >= 2` orbit-multiplicity `p_min_attainable` (4-1-1 & 2-2-2 = 1/15) without runaway enumeration, zero-support leaf pruning (`gauge.py`) keeping effective rank invariant, principal-angle mixed block rotation (`intrinsic.py`, 29/800 colitis null), `float64` split projections (`quantize.py`), and pandas nullable dtype coercion (`glmm.py`).
- **Runtime & RAM trades (same-host paired):** Perez 1.26M 32-core CPU runs in **299.9 s** vs 154.0 s (**1.95×**) at **2.93 GiB** vs 2.77 GiB (2,996 vs 2,840 MB, **+5.5%** RAM; H200 **75.2 s** vs 52.3 s). Dann lifts `da_fdr` **0.872** & FDP **0.122** while trading `da_score` 0.903 → **0.888** (wall 17.1 → **24.3 s**).
- **Sensitivity trades:** Lowers mirror rare AUPRC 0.495 → **0.473** (FDP 0.167 → **0.206**), raises Wilk COVID DA 23.4% → **49.5%** (mostly depleted; 12.4% `align="none"`), and shifts Smillie 88-biopsy to **27.2%** DA / **17.6%** state (**6.7%** DA with `+ Location`).

<details><summary>Earlier releases (v0.11.1, v0.11.0, v0.9.1, v0.9.0, v0.8.1, v0.8.0, v0.7.0)</summary>

### What's new in v0.11.1

- **Scale-invariant binary numeric target coding:** Binary numeric targets (0/1, 0/5, 0/1e-9) match A/B exact permutations (paired nulls 93→38, 65→40, 92→52, 61→52 per 1,000; 24 donors + 4 text covariates 17→9/200; numeric 0/1 nuisance covariates stay on bootstrap).
- **Named interaction contrasts:** Drops degenerate zero-variation strata on named interaction contrasts (`~ treat * post`, `contrast="treat:post"`), restoring planted interaction detection for both 0/1 and text labels.
- **Abundance omnibus subspace tie matching:** Cuts 4-1-1 3×-heteroscedastic false calls 117→21 per 1,000 and cell-order flips 82→0 (6-1-1 flips 7→0; closed the `q >= 2` tie-tolerance cliff).

### What's new in v0.11.0

- **Converged unregularized SVD null GLMM:** Eliminates equal-proportion depth-cloud false calls (0/32) and cuts Wilk permutation false cells 9,023 → 128.
- **Null-pool trim removed in state testing:** Unified attainable-q Langsrud rotation per HC2-estimable localized leaf dropped 4-species 3-vs-3 nulls 25/200 → 1/200.
- **542 MiB lower 32-core CPU peak RAM & faster CSR scans:** In-place soft-assignment slabs and 4,096-row CSR `reduceat`.

### Earlier releases (v0.9.1 – v0.7.0)

- Full history in [CHANGELOG.md](CHANGELOG.md).

</details>

## Known issues (0.12.0)

- **Depth-confounded embeddings (issue #9):** Under 3× thinning on Kang 2018 controls, v0.12.0 cuts mean false cells **9.4×** across all 70 balanced donor splits (9,041 → **964** cells; 70/70 → **53/70** runs; median 9,046 → **545**) and cuts split-donor thinning **6.4×** unblocked (10,179 → **1,591**) and **3.7×** blocked (10,081 → **2,710**); residual calls remain across 5/5 split-donor runs.
- **Very uneven cells per donor:** When one group's donors have 10–100× fewer cells than the other's, false abundance runs rise to 13–38% (100×: 38/100 no donor SD, 18/100 with SD 0.25; 33× 7-vs-8: 26/100; 10×: 13/100; equal-cell control: 1/100; similar in v0.11.1: 40, 15, 31, 14, and 2 per 100).
- **Equal-proportion depth clouds (v0.11.1):** Converged unregularized weighted-SVD null GLMM eliminates equal-proportion unequal-depth false calls (0/32 forward, 0/32 reverse in v0.11.1); sampled 1:64 multinomial depth clouds remain elevated (39/200 and 28/200 in v0.11.1).
- **Small unbalanced unequal-variance rotation nulls (v0.11.1):** When exact permutations cannot reach `alpha`, donor-coupled Langsrud rotation runs 9–13% on small unbalanced unequal-variance designs (26/200 on 9-vs-3 in v0.11.1) and 4.5–7% on fresh 5-vs-1 seeds (v0.11.1).
- **Single-donor omnibus groups under 3× heteroscedasticity:** In 3-group nulls with 3× variance inflation in a single-donor arm, both abundance (62/200 on 6-1-1; 18/200 on 5-2-1 in v0.11.1, 0 order flips) and state false calls rise.
- **Unobserved global scaling & non-count inputs:** Compositional shifts affecting > 50% of cells cannot be uniquely anchored from proportions alone (`alt_reference_lfc_shift` warns when support < 50%). Pre-logged, binary, and fractional matrices are skipped by default for `test_intrinsic=True` unless `allow_non_count=True`.
- **Ranking vs calling:** `da_score` is a continuous ranking score (non-zero even on nulls with 0 called cells); always use `da_sig` or `da_fdr` to call significance.

## Why Fulcrum?

- **Clusters hide biology.** Cluster-based pseudobulk (DESeq2/edgeR, scCODA) misses sub-cluster rare states, continuous gradients and transitional cells.
- **Neighborhood DA breaks under closure (when a minority expands).** On the internal 5× expansion fixture (50% → 83.3% of one block), Milo and CNA call 98.6–99.5% of unchanged cells falsely depleted while Fulcrum v0.12.0 calls **0.012%** (when >50% expands, Fulcrum warns with `alt_reference_lfc_shift`).
- **Abundance and expression get conflated.** Fulcrum reports both separately, with gene-level attribution for state shifts.

## How it works

1. **Quantize the manifold.** Cells are split recursively along equal-cell-weight (`1 / N`) principal axes with one Schwarz-BIC split rule using vectorized mirror-symmetric 7-start histogram EM and a scale-invariant harmonic-median donor-scale floor (`1 / median_d(1 / n_d)`). Leaf centroids and variances stay equal-cell-weighted, while equal donor weights (`1 / (D * n_d)`) are restored for `leaf_masses`, `gram_leaves`, `cell_weights`, and soft-assignment priors.
2. **Anchor the composition.** Label-blind spectral weights favor leaves that are distinct and replicated across donors, so an expanding population cannot shift the baseline of unchanged ones:

$$
\tilde{v}_m \propto \left(1 - e^{-N_{\text{eff}} \omega_m}\right) \frac{D_{\text{eff}}(m)}{D} \left(e^{-\tau_{\text{comp}} L}\right)_{mm}
$$

3. **Robust gauge and shrinkage.** A Cauchy-weighted gauge fixes donor offsets (including single-leaf common-shift centering), and a symmetric empirical-Bayes mixture shrinks log fold changes without bias toward expansion or depletion.
4. **Two-pass pairwise Fréchet alignment.** With `align="auto"`, each sample is aligned against peer samples via symmetric pairwise KL-UOT Sinkhorn with a smooth centered-geometry coherence scale (keeping novel populations stationary; include sort factors in `design` for sorted fractions) and James–Stein displacement and isotropic log-scale shrinkage across two passes.
5. **Donor-level testing.** A converged unregularized weighted-SVD Poisson-lognormal GLMM with heteroscedasticity-robust variance, row-stochastic Markov SURE smoothing, and exact orbit enumeration or self-stopping permutation/bootstrap nulls gives p-values and Benjamini–Hochberg q-values.
6. **State shifts and genes.** Streamed sparse statistics with quantum-normalized Negative-Binomial zero-truncation exposure debiasing test within-leaf expression shifts and rank driving genes via conservative HC2/CR2 Bell–McCaffrey meta-tests, with no dense cell × gene matrix.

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
    align="auto",               # two-pass pairwise Frechet WFR pullback ("none" to disable)
    device="auto",              # auto-uses CUDA GPU on large cohorts, CPU otherwise
)

print(f"DA sig: {res.da_sig.mean():.1%}")
print(res.leaf_table.head())     # Leaf-level DA & state-shift statistics
if res.state_sig is not None:    # None if non-count X skipped by default guard
    print(f"State sig: {res.state_sig.mean():.1%}")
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

### Multi-Cohort & Open Comparison (Fulcrum v0.12.0)

The full test suite ran on the final release wheel (122/122 on an H200; 119 passed, 3 skipped, 0 failed on CPU without PyTorch). Benchmarks and timings ran on earlier v0.12.0 builds; for 512 donors or fewer the final build gives identical results (2,000-donor scaling ran on the pre-sort-fix build):

- **120 6-cohort development scenarios (`align="auto"`):** Lifts mean AUPRC **0.340 → 0.412 (+7.2 pp)** and AUROC **0.634 → 0.694 (+6.0 pp)** over v0.11.1 (11 → **19** called, TPR 0.017 → **0.035**; 30 3-vs-3 scenarios 0.162 → **0.325**; repeat run 0.352 → 0.412: `tms_mus` +31.2 pp, `tms_pan` +6.8 pp, `kong` −3.9 pp, `kidney` −0.6 pp).
- **120 unseen-seed 6-cohort scenarios (`align="auto"`):** On brand-new unseen seeds across all 6 cohorts, lifts AUPRC **0.358 → 0.423 (+6.5 pp)** and AUROC **0.662 → 0.726 (+6.3 pp)** (8 → **19** called, TPR 0.007 → **0.050**), improving on all 6/6 cohorts (`tms_mus` +21.4 pp, `kidney` +8.7 pp, `wilk` +3.8 pp, `kang` +2.7 pp, `kong` +2.1 pp, `tms_pan` +0.2 pp) and 4/4 regimes.
- **144 multi-cohort mirror development scenarios (`align="auto"`):** Fulcrum v0.12.0 lifts AUROC **0.798 → 0.801** and TPR **0.270 → 0.281** (AUPRC **0.715** vs 0.717, FDP **0.224** vs 0.223; rare AUPRC 0.495 → **0.473**).
- **Real donor-label permutation FWER (100 perms: Wilk 50 + Kong 50):** State FWER stays near nominal in both versions (**2**/100 vs 6/100), with **3/100** DA and **1/100** gene (vs v0.11.1 0/6/0, `miloR` 9/40 [22.5%], `cluster_edgeR` 12/40 [30.0%], `propeller` 0/40).
- **Dann 2022 planted-DA (25k cells):** Fulcrum v0.12.0 raises `1 - da_fdr` AUPRC 0.861 → **0.872** (`-log10 da_fdr` 0.860 → **0.871**) and cuts FDP 0.174 → **0.122** while `da_score` reaches **0.888** (AUROC **0.986**, TPR **0.744**, wall **24.3 s**, VmHWM 1,927 MB, 0 CPU/GPU flips), vs `miloR` FDR 0.874 (FC 0.909), `DAseq` 0.914, `MELD` 0.863, `CNA` 0.823.
- **Perez 1.26M SLE PBMC (274 samples, 1,263,676 cells, same-host paired):** Fulcrum v0.12.0 runs in **75.2 s** on NVIDIA H200 (vs 52.3 s v0.11.1 on same GPU; VmHWM 6,189 vs 5,747 MB) and **299.9 s** at **2.93 GiB** `VmHWM` on 32-core CPU (vs 154.0 s and 2.77 GiB [2,840 MB] v0.11.1 in the same container; **40.7%** SLE DA).
- **Depth & null invariants:** **53/70** (**964** mean cells vs 9,041) on all 70 Kang 3× splits; **0/12** Kong 3×; **6/240** state & **5/240** gene on Kong thinning; **4/100** state (**5/100** gene) on unequal-variance; **3/100** NB r = 0.5 & 2.0; **0** FP on equal-depth Poisson, row shuffles, 5-seed flips, Gaussians (16k–250k), & clustered D = 600.

### Calibration and compositional closure

![Fulcrum Calibration and Closure](figures/fig1_calibration_and_closure.png)

| Null design (α = 0.05) | False-positive runs |
|---|---:|
| Real donor shuffles: Wilk 50 + Kong 50 (v0.12.0, 100 perms) | **3/100** DA, **2/100** state, **1/100** gene (v0.11.1: 0/6/0) |
| Kang 3× recomputed-PCA depth null (v0.12.0, all 70 splits) | **53/70** (mean **964** cells vs 9,041 in v0.11.1; 70/70) |
| Kong 3× recomputed-PCA depth null (v0.12.0, 12 splits) | **0/12** (0 cells) |
| Kong 18-donor 2× & 5× raw-count thinning (v0.12.0, 240 runs) | **6/240** state, **5/240** gene (vs 12/240 & 6/240) |
| Unequal-variance raw counts, sd 0.2 vs 0.5 (v0.12.0, 100 runs) | **4/100** state, **5/100** gene (vs 25/100 & 1/100) |
| Overdispersed NB 5×-thinned nulls (v0.12.0, r = 0.5 & r = 2.0) | **3/100** & **3/100** state (vs 6/100 in v0.11.1) |
| 3× depth ramp, synthetic Poisson (v0.12.0, 20 seeds) | **0/20** DA, **2/20** state, **0/20** gene (v0.11.1: 0/2/0) |
| Structureless Gaussians (16k CPU, 60k/250k GPU) & clustered D = 600 | **0/5** at every scale (clustered D = 600: 6+ leaves, 0/5 CPU/GPU flips) |
| Coupled embedding + state shift (v0.12.0, 60 seeds) | **60/60** ≤ 5% DA (mean **0.001%**, max **0.045%** vs 0.019%) |

**Extreme closure trap** (one population expands from 50% to 83.3%; 5 seeds Fulcrum v0.12.0, 3 seeds others):

| Method | Unchanged false calls | TPR | AUPRC |
|---|---:|---:|---:|
| **Fulcrum v0.12.0** (3.15s) | **0.012%** | **0.999** | **1.000** |
| Milo (k=30) | 98.6% | 0.008 | 0.431 |
| Milo (k=100) | 99.4% | 0.001 | 0.430 |
| CNA | 99.5% | 0.971 | 0.656 |
| Pseudobulk DESeq2 (Leiden clusters) | 3.2% | 1.000 | 1.000 |
| scCODA (56.6s MCMC) | 0.0% | — | — |

Pseudobulk DESeq2 and scCODA need discrete pre-clustering and miss embedded rare states.

### Power and abundance vs state decomposition

![Fulcrum Power and Decomposition](figures/fig2_power_and_decomposition.png)

| Benchmark (10 seeds Rare/Grad, 5 Closure/Multicov; 3 others) | **Fulcrum v0.12.0** | Milo (k=30) | Milo (k=100) | CNA | PB-DESeq2 |
|---|---:|---:|---:|---:|---:|
| Rare 0.5% subpopulation — AUPRC (oracle 0.825) | **0.659** | 0.244 | 0.153 | 0.232 | 0.022 |
| Rare 0.5% subpopulation — TPR | **0.093** | 0.010 | 0.004 | 0.000 | 0.000 |
| Rare 0.5% subpopulation — FDP (10-seed mean) | **0.016** | 0.033 | 0.000 | 0.000 | 0.000 |
| Continuous gradient — AUPRC | **0.986** | 0.966 | 0.989 | 0.959 | 0.962 |
| Continuous gradient — TPR | **0.955** | 0.526 | 0.908 | 0.914 | 0.985 |
| Continuous gradient — FDP | **0.111** | 0.007 | 0.050 | 0.131 | 0.186 |
| Continuous gradient — Null-branch FP | **0.000** | 0.000 | 0.000 | 0.024 | 0.083 |
| Extreme closure (50% → 83%) — AUPRC | **1.000** | 0.431 | 0.430 | 0.656 | 1.000 |
| Extreme closure (50% → 83%) — TPR | **0.999** | 0.008 | 0.001 | 0.971 | 1.000 |
| Extreme closure (50% → 83%) — Unchanged FP | **0.00012** | 0.9864 | 0.9936 | 0.9951 | 0.0324 |
| Multi-covariate confounded — AUPRC | **1.000** | 0.958 | 0.999 | 0.954 | 1.000 |
| Multi-covariate confounded — TPR | **0.995** | 0.276 | 0.972 | 0.874 | 1.000 |
| Multi-covariate confounded — FDP | **0.0002** | 0.003 | 0.011 | 0.117 | 0.116 |

- **Coupled embedding + expression shift (60 seeds, v0.12.0):** `align="auto"` keeps **60/60** seeds ≤ 5% false DA (mean **0.001%**, max **0.045%** vs 0.019% in v0.11.1).
- **Kang 2018 PBMC IFN-β** (24,673 cells, 8 paired donors, v0.12.0): **93.4%** intrinsic state shift (**1,537** genes at FDR ≤ 0.05; **1,738** with `block_key="replicate"`) and **0.59%** DA calls under `~ label + replicate` (**6.1%** with `block_key="replicate"`; 19.7 s full H200 vs 19.0 s v0.11.1).

### Held-out single-cell cohorts and scale

![Fulcrum Clinical Atlases and 10M Scaling](figures/fig3_clinical_and_scale.png)

| Cohort (Fulcrum v0.12.0) | Cells, samples | DA time (GPU) | DA sig | State sig | DE genes | Shuffled null |
|---|---|---:|---:|---:|---:|---:|
| Kang 2018 PBMC IFN-β | 24,673, 16 samples | 19.7s (H200 full) | 0.59% | 93.4% | **1,537** | **0/15** (v0.9.0) |
| Stephenson 2021 COVID-19 PBMC | 59,873 (public subset), 113 patients | 10.6s (H200) | 3.31% | 97.8% | **1,028** | **0/10** (v0.8.0) |
| Hagai 2018 4-species LPS | 77,642, 25 samples | 28.4s (H200) | 2.2% | 78.3% | **821** | **1/10** DA, **0/10** state, **0/10** gene |
| Smillie 2019 ulcerative colitis (88 biopsies, 30 subjects) | 235,229, 88 biopsies | 24.9s (H200) | 27.2% | 17.6% | **67** | **1/10** (v0.8.0) |
| Zhang 2021 breast cancer (TNBC, v0.9.0) | 489,490, 78 samples | 23.1s (H100) | 38.4% | — | — | **0/10** (v0.8.0) |
| Perez 2022 SLE PBMC | 1,263,676, 274 samples | 75.2s (H200) | 40.7% | — | — | — |

- **Pre-logged cohort inputs (`allow_non_count=True`):** Stephenson and Hagai matrices are pre-logged, so their state/gene rows above ran with `allow_non_count=True` (default `allow_non_count=False` skips non-count matrices). Stephenson uses `~ Status + Site + sex` (914 → **1,028** genes, 97.3% → **97.8%** state, 4.19% → **3.31%** DA; 10.6 s vs 7.5 s H200).
- **Recovered raw-count check (default `allow_non_count=False`):** Inverting log-normalization to integer counts reverses Stephenson (**4,954 → 4,788** genes, 77.9% → **76.5%** state; max rounding error 0.011), while Hagai still improves (**133 → 202** genes, 29.3% → **33.4%** state; max error 0.002).
- **Additional cohort checks (v0.12.0):** Hagai within-species unstimulated shuffles give **0/20** DA, **1/20** state, and **0/20** gene (matched 5-seed flip rate cut 2.7×, 0.0112 → **0.0042**); Smillie 88-biopsy blocked by 30 subjects gives **0 / 235,229** CPU-vs-CUDA flips (1.15e-13), shifts DA 30.7% → **27.2%** (**6.7%** with `+ Location`), and lifts state 7.4% → **17.6%** (0 → **67** genes).
- **Large-scale & many-donor scaling (same-host paired):** Perez 1.26M runs in **75.2 s** on NVIDIA H200 (vs 52.3 s v0.11.1) and **299.9 s** / **2.93 GiB** `VmHWM` on 32-core CPU (vs 154.0 s / 2.77 GiB v0.11.1); 2,000 donors on CPU run in **99.1 s** at **536 MB** (vs 7.8 s / 478 MB); Wilk COVID DA rises 23.4% → **49.5%** (12.4% `align="none"`).
- **Synthetic scaling (same NVIDIA H200, 3-rep median):** 100k cells in **0.39 s** (vs 0.20 s v0.11.1); 1M cells in **1.80 s** (vs 0.71 s v0.11.1; historical v0.9.0 H100 10M-cell benchmark: 7.11 s at 1.72 GB VRAM).

## Limitations

- **Cell-level FDP at fuzzy boundaries:** Official rare 0.5% FDP is **0.016** (10 dataset seeds; AUPRC **0.659**, TPR **0.093**), gradient FDP is **0.111**, and Dann 25k FDP is **0.122**.
- **Large single-cluster shifts (`>= 4` units):** Moving one cluster by 4 or more units raises false DA runs (19/24 → 24/24 runs > 5% false cells at 4 units) as the tradeoff for keeping genuine novel case-only states stationary during alignment.
- **Undeclared sorted fractions:** Smillie biopsies are epithelial vs lamina propria sorted fractions (27.2% DA blocked unadjusted vs 6.7% with `+ Location`). When samples contain isolated sorted populations and the sort factor is omitted from `design`, `align="auto"` can pull distinct fractions closer; pass the sort factor in `design` (or `align="none"`).
- **Large-cohort 64-peer shortcut (D > 512):** Above 512 donors, the approximate 64-peer sample can differ from exact all-pairs on individual calls at similar average accuracy against truth; condition-confounded shifts can still raise false calls in both versions, and identical integer cluster-count profiles break ties by donor ID order.
- **Small discrete designs:** DA abstains when `p_min_attainable > alpha` (4-1-1 and 2-2-2 omnibus report exact `p_min_attainable = 1/15 = 0.067`). State rotates when `q_min_attainable > alpha` (`df_resid >= 1`).
- **Pooled-leaf FDR vs weak FWER:** Pooled-leaf permutation + BH targets FDR rather than exact weak FWER on adversarial orthogonal complete nulls; unequal-variance nulls run ~9–13% under global rotation (26/200 on 9-vs-3 in v0.11.1).
- **Non-count & uniform-shift limits:** Depth-shifted `log1p`, binary 0/1, and `sqrt` inputs need raw counts via `layer=` or `log_depth` in `design`. A uniform identical shift across ≥ 60% of genes cannot be separated from library size without spike-ins.
- **Identical majority shifts:** If >50% of replicated populations shift together, Fulcrum flags `reference_weight_share < 0.5` and reports `alt_reference_lfc_shift`, requiring spike-ins or known anchors to fix absolute direction.
- **Unordered nominal omnibus coding:** Unordered categorical omnibus targets written as bare factors (`x`, `Q('x')`, `C(x)`, or `C(Q('x'))`) are coded with sorted levels; ordered factors, scalar or linear contrasts, nuisance references, and explicit Patsy contrast specs keep their requested coding.

<details><summary>Fixed internal constants</summary>

Fulcrum exposes zero dataset-specific tuning knobs. Fixed conventions in `src/fulcrum/` are listed below (19 open sensitive constants remain tracked: 13 existing non-`wfr.py` + 6 sensitive `wfr.py` literals), alongside routine numerical floors (1e-12 / 1e-30) and standard count conventions.

| Module | Fixed constants | Role |
|---|---|---|
| `quantize.py` | Top min(3, k_act) axes; 256 bins; 7-start EM (35-step); var floor max(0.05 v₁, 4 dx²); `lp >= -50`; GPU at N ≥ 50k; `float64` axes; `n_eff_donor = 1 / median_d(1 / n_d)` | Equal-cell tree geometry with harmonic-median donor-scale floor, equal-donor priors/Gram (7 tracked cliffs), CPU/GPU parity |
| `gauge.py` | Cauchy w/(1+z²) with floor `0.25*se_med^2`; 30/25/100 IRWLS; 11-comp ash EM (25 steps, `2.0*se_med`); zero-leaf pruning; 0.5 breakdown | Robust Stage-1/2 gauge, active-masked omnibus Cauchy, sign-preserving shrinkage |
| `wfr.py` | Two-pass KL-UOT (`n_passes = 2`, tol 1e-6); coherence `r_pair` (`q25`, `0.5*d_intra`, `2*r_pair`, `4*global_iso` floor, `0.1*tau`); `dm_counts >= 4`; ±1.5 clip; D > 512 64-peer | Pairwise Fréchet alignment breaking self-matching traps (6 sensitive constants) |
| `glmm.py` | Unregularized thin-SVD PQL (tol 1e-10, cap 500, damp 0.5); `eta` in [-12, 18]; ±10.0 resid clip & `sigma2_0` cap 4.0; 8 Laplace steps; `φ_raw >= 1e-4`; lev ≤ 0.90; nullable dtype coercion | Converged nuisance GLMM, Laplace score residuals, Smyth EB moderation |
| `calibration.py`, `intrinsic.py` | Orbit `p_min` (raw-gated enum); `mc_tol = 0.05*alpha` (32,768 cap, 16 groups); 15-pt SURE; 36-pt GCV; NB zero-truncation (`q_pos_min`, 10 slabs, `it <= 1` `v0_g`); principal-angle block rotation | Sequential calibration, attainable-q rotation, scale-invariant NB exposure debiasing |

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026fulcrum,
  author  = {Tarashansky, Alexander},
  title   = {Fulcrum: Zero-Tuning Continuous Manifold Differential Abundance and Transcriptional State-Shift Inference},
  version = {0.12.0},
  year    = {2026},
  url     = {https://github.com/openevidence/fulcrum}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
