# Fulcrum (v0.10.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fulcrum/blob/main/paper/FULCRUM.pdf)

**Zero-tuning continuous manifold differential abundance and transcriptional state-shift inference for single-cell genomics.**

https://github.com/user-attachments/assets/1f212a2c-fcda-408e-8a4a-e9fb123a793d

*Fulcrum — Did the cells change in number or in state? (4:45 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fulcrum/releases/download/v0.4.0/FULCRUM_explainer_1080p60.mp4)).*

Fulcrum asks two questions of every region of a single-cell manifold: did these cells become more or less common (differential abundance, DA), and did their gene expression change (intrinsic state shift)? It is cluster-free, has zero dataset-specific tuning knobs, and scales to 10+ million cells and 5,000+ donors on CPU or GPU.

It handles real clinical designs: multiple covariates, splines, 3+ level omnibus tests, arbitrary linear contrasts, and repeated biopsies or timepoints via `block_key`.

Unordered categorical omnibus targets use sorted target levels for reproducible
floating-point coding. This can change the displayed target design-column names
relative to category storage order. Ordered factors, scalar and explicit linear
contrasts, nuisance-factor references, and explicit Patsy reference/level choices
retain their requested meaning. This does not claim invariance to every possible
contrast coding or cure all floating-point permutation ties.

## What's new in v0.10.0

- **EB-shrunk `da_score`:** Default `da_score` is now `|da_lfc|` (`q = 1`) and inverse-free `O(q)`-invariant `||P @ (shrink * u_m)||_2 / ln 2` (`q >= 2`); `-log10(p)` stays in `da_neglog10_p` (`da_sig` unchanged). Lifts Dann AUPRC 0.815 → **0.898**, Rare 0.610 → **0.649**, and 36-scenario mean 0.678 → **0.730** (3-vs-3: 0.836 → **0.946**), span 4.4e-15.
- **Default non-count guard (`test_intrinsic=True`):** Exact streaming check warns and skips intrinsic testing on non-integer, negative, binary 0/1, or `uns["log1p"]` (`layer=None`) matrices (`allow_non_count=False`; pass `allow_non_count=True` to opt in). Cuts 2×-thinned Kong false state/gene calls from 16,717/2 (`log1p`), 14,699/5,816 (binary 0/1), and 1,641/0 (`sqrt`) to **0 / 0 / 0**.
- **Exact `float64` CUDA permutations & parallel CPU:** CUDA 1-DoF permutations + SURE cut Perez H100 **75.5 → 43.2 s** (`align="auto"`, **40.6 → 21.6 s** `align="none"`, 0 repeat/fixed-tree flips). 16-chunk CPU tiling cuts 32-core Perez **220.3 → 163.4 s** (4.21 GiB, 0 flips / ≤ 3e-14 across threads), plus 2-pass covariance.

## Known issues (0.10.0)

- **Non-count inputs (guarded in v0.10.0):** Pre-logged (`log1p`), binary 0/1, and non-integer matrices now warn and skip intrinsic state testing by default (`allow_non_count=False`, 0/0/0 on 2×-thinned Kong). Pass raw integer counts via `layer=`, or set `allow_non_count=True` for pre-normalized matrices (such as pre-logged Hagai or Stephenson, with `log_depth` in `design` if depths differ).
- **Equal-proportion & depth-confounded clouds:** Noise-free equal-proportion unequal-depth tables still trigger spurious calls when depth follows group (14/32 `~ group`, 6/8 `~ batch + sex + group`, |lfc| ~ 1e-21) due to `calibration.py:515`'s 1e-12 tie rule vs PQL residue; sampled 1:64 depth clouds call 39/200 (19.5%). Label reversal gives 0 role flips (forward 18→14, reversed 7→14).
- **Underpowered small designs:** DA abstains strictly when `p_min_attainable > alpha` (3-vs-3 at 0.05: 0.0 TPR, 0% flips); in `[p_min_attainable, q_min_attainable)`, isolated leaves cannot clear BH while multi-leaf shifts remain detectable. State rotates when `q_min_attainable > alpha` and `df_resid >= 1` (paired/3-vs-3 nulls 1–4%, 5-vs-1 fresh seeds 4.5–7%).
- **Majority expansion (>50%) & bimodal gauges (Wilk COVID):** When >50% of populations shift together, proportions cannot fix the reference. Fulcrum warns when `reference_weight_share < 0.5` and reports `alt_reference_lfc_shift`; on Wilk (share 0.005–0.14), the warning fires every run and the mode flips across host PCA builds (+0.74/19% vs -0.86..-1.19/38–45%).
- **Disconnected-stack gauge & float32 shift sensitivity:** Appending an unchanged cohort B beside an expanding cohort A shifts the joint gauge while keeping B at 0 false calls. Symmetric 7-start EM hits 0 flips across 8 orientations on Dann/Rare (0–4 on Kong, 0–96 on Wilk), though arbitrary float32 shifts or rescalings can still flip up to 12% of cells on Wilk (0 on Dann/Kong).
- **Remaining Monte Carlo variance on very large designs (> 4,000 orbits):** Self-stopping cuts Rare dataset 5 10-seed flips from 8.0% to **0.02%** (7/28,455) and Perez 1.26M 3-seed flips from 0.41% to **0.31%** (3,898/1,263,676); Stephenson 10-seed flips are **0.18%** (107/59,873).

## Why Fulcrum?

- **Clusters hide biology.** Cluster-based pseudobulk (DESeq2/edgeR, scCODA) misses sub-cluster rare states, continuous gradients and transitional cells.
- **Neighborhood DA breaks under closure (when a minority expands).** On the internal 5× expansion fixture (50% → 83.3% of one block), Milo and CNA call 98.6–99.5% of unchanged cells falsely depleted while Fulcrum v0.10.0 calls **0.03%** (when >50% expands, Fulcrum warns with `alt_reference_lfc_shift`).
- **Abundance and expression get conflated.** Fulcrum reports both separately, with gene-level attribution for state shifts.

## How it works

1. **Quantize the manifold.** Cells are split recursively along donor-balanced principal axes with one Schwarz-BIC split rule using vectorized mirror-symmetric 7-start histogram EM, then softly assigned to the resulting leaves.
2. **Anchor the composition.** Label-blind spectral weights favor leaves that are distinct and replicated across donors, so an expanding population cannot shift the baseline of unchanged ones:

$$
\tilde{v}_m \propto \left(1 - e^{-N_{\text{eff}} \omega_m}\right) \frac{D_{\text{eff}}(m)}{D} \left(e^{-\tau_{\text{comp}} L}\right)_{mm}
$$

3. **Robust gauge and shrinkage.** A Cauchy-weighted gauge fixes donor offsets (including single-leaf common-shift centering), and a symmetric empirical-Bayes mixture shrinks log fold changes without bias toward expansion or depletion.
4. **Align before testing.** With `align="auto"`, each sample is matched to a leave-one-out barycenter by unbalanced optimal transport, so a pure state shift is not miscalled as abundance change.
5. **Donor-level testing.** A Poisson-lognormal GLMM with heteroscedasticity-robust variance, row-stochastic Markov SURE smoothing, and exact orbit enumeration or self-stopping permutation/bootstrap nulls gives p-values and plain Benjamini–Hochberg q-values.
6. **State shifts and genes.** Streamed sparse statistics with fixed-point invariant-gene exposure normalization test within-leaf expression shifts and rank driving genes via stratified HC2/CR2 Bell–McCaffrey meta-tests, with no dense cell × gene matrix.

## What's new in v0.9.0

- **Single-leaf donor-ramp fix (`gauge.py`, `calibration.py`):** Removed the `M <= 1` bypass on common-shift centering and added `M == 0` / zero-SE guards. All 12/12 structureless Gaussian donor ramps (1.2k, 12k, 60k; scalar and omnibus; forward and reverse) drop to **0 false calls** (`|da_lfc| = 0.0`, `min_fdr = 1.0`).
- **Mirror-symmetric 7-start EM & CPU/GPU parity (`quantize.py`):** Vectorized 7-start EM (matching v0.8.1 per-call EM speed) with float64 projections eliminates orientation flips across 8 orientations on Dann and Rare (0–4 on Kong, 0–96 on Wilk vs 17,501 in v0.8.1) and matches CPU == GPU leaves on Perez 1.26M (1,031 == 1,031).
- **Self-stopping orbits, small designs & `(N, 0)` latents (`calibration.py`, `intrinsic.py`, `api.py`):** Removed 32 and `4 * B` cutoffs via exact orbit enumeration and mass-weighted `q`-BH stopping (0.00% flips on 3-vs-3/Wilk/Kang; 0.02% Rare 5). State with `q_min > alpha` rotates (`df_resid >= 1`); DA abstains when `p_min > alpha`; `(N, 0)` warns.
- **Markov SURE `H_rw` & ambiguity warning (`calibration.py`, `gauge.py`):** Constant-preserving `H_rw` cuts Rare 0.5% FDP 6.8× (**0.137 → 0.020**, non-parent **0.0005**, AUPRC **0.610**, TPR 0.095), extreme closure unchanged FP 28× (**0.79% → 0.03%**), and Kang DA 8.2% → **5.8%**, while exposing `reference_weight_share` and `alt_reference_lfc_shift`.
- **Fixed-point exposure & HC2/CR2 `gene_table()` (`intrinsic.py`, `api.py`):** Cuts 30% constant-4× FPs 15.3 → **1.2/210**, 60% `unif[2,8]` 118.8 → **1.7/120** (180/180 TP), and Kong 78-run thinning 7/78 → **5/78** (0/78 gene); lifts Kang genes 33 → **1,429** and Hagai 10 → **532** (0/10 nulls) at **1/100** Wilk+Kong gene perm FWER.

<details><summary>Earlier releases (v0.9.1, v0.8.1, v0.8.0, v0.7.0)</summary>

### What's new in v0.9.1

- **Small-design rotation calibration:** Fixed `df_den_obs` cuts paired/3-vs-3 state nulls to 1–4% across M = 1..40 (27→4, 62→3; 25→6, 50→4 of 200); trades are 5-vs-1 null 0→3.5% (fresh seeds 4.5–7%, TPR 0.896→1.000) and M ≈ 40 TPR 0.979→0.943 / 0.972→0.860.
- **Exact 24-order omnibus & label-reversal symmetry:** Shared orthonormal contrast basis, zero-iteration H0-PCA weighted-median Cauchy gauge, and weighted thin-SVD nuisance projection give 0 flips across 24 ABCD orders (span 4.6e-14) and 0.0 Wilk label-reversal |Δp|; PR #6 drops unused categorical levels and validates `Q()` covariates.

### What's new in v0.8.1

- **Exact finite permutation enumeration & 1,000 default draws:** Enumerated stratified permutations deterministically for 32 ≤ b_exact ≤ 4,000, eliminating abundance seed flips on Wilk, Dann, and Kang.
- **Median-of-ratios exposure normalization & `uns["log1p"]` guard:** Cut Kong count-thinning state FPs from 12,706–14,805 to ≤ 2.1% across 78 splits and skipped ratio scaling with a warning when `adata.uns["log1p"]` was declared.

### What's new in v0.8.0

- **Leaf-local small-stratum routing, exact Bell–McCaffrey df, sparse CSR block leverage & Grenander cell local FDR.**

### What's new in v0.7.0

- **Pivotal state-shift testing, Mundlak residualization, stratum-anchored Cauchy gauge, exact SURE & O(D M) WFR radius.**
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

### Open Benchmark Comparison (PyPI v0.8.1 Baseline + v0.9.0 Head-to-Head)

Comparing published PyPI baselines (`fulcrum-sc==0.8.1` and 0.8.0, CPU) beside same-suite v0.9.0 runs:

- **Real donor-label permutation FWER (100 perms: Wilk 50 + Kong 50):** Fulcrum v0.9.0 achieves **5/100** DA FWER (Wilk 1/50, Kong 4/50; state 3/100, gene **1/100**), beside v0.8.0 (3/100) vs. `miloR` **9/40 (0.225)**, `cluster_edgeR` **12/40 (0.300)**, and `propeller` 0/40.
- **Dann 2022 planted-DA (25k cells):** By `-log10(da_fdr)` (9,597 unique), v0.9.0 hits AUPRC **0.8430** (AUROC **0.9801**; `da_score` **0.8153**, `|da_lfc|` **0.8980**), TPR **0.7062**, FDP **0.1223**, 0/25k flips across 8 orientations (v0.8.1 worst: 0.000 TPR). Incumbents: `DAseq` 0.9142, `miloR` 0.8738 (FDP 0.362), `MELD` 0.8629, `CNA` 0.8230.
- **Perez 1.26M SLE PBMC (261 donors, CPU):** Out-of-core backed v0.8.1 runs in **132.3 s / 2.80 GiB** vs. end-to-end `leiden(igraph) + cluster_edgeR` (**176.9 s / 7.75 GiB**). On 32 cores, v0.9.0 runs in **191.2–248.0 s** (3.17 GiB `VmHWM`, 0.31% flips, 1,031 == 1,031 CPU/GPU leaves) vs. v0.8.1 **152.6–174.2 s** (2.86 GiB, 0.41% flips).
- **Depth, null & shuffle invariants:** **0** false state/gene calls on Kong Split 0 2× thinning, ×1.3 fractional, Poisson redraw, and stale-`log1p` override (5/78 state [≤ 1.7%] and 0/78 gene across 78 splits); **0/60k** and **0/250k** on Gaussians; **0/12** on donor ramps; **0/24,673** flips under Kang row + column shuffling.

---

All Fulcrum v0.10.0 figure plates and refreshed metrics below come from **Fulcrum v0.10.0** (76/76 CPU + NVIDIA H100 CUDA tests passing, 74/2/0 CPU-only CI passing); unchanged calibration/cohort cells retain exact v0.9.0/v0.9.1 parity (0 call changes), and three shuffled-null cells retain prior v0.8.0 runs where labeled.

- **Independent 56-scenario multi-cohort benchmark (v0.9.0):** #1 non-oracle AUROC (**0.7383**; #1 moderate 0.6172, rare 0.3346/0.3587, 5-vs-5 0.6089, gradient Spearman 0.5512), 0/12 nulls, 1/60 FWER, 0.0018 5-seed flips; beats miloR (0.4822 vs 0.2046, 19.1× faster, 11.2× less RAM), CNA (0.2753), and DAseq (10/10 nulls).
- **36-scenario open multi-cohort ranking (v0.10.0):** New `da_score` lifts mean AUPRC 0.678 → **0.730** (3-vs-3: 0.836 → **0.946**), ahead of propeller (0.659) and edgeR (0.663).

### Calibration and compositional closure

![Fulcrum Calibration and Closure](figures/fig1_calibration_and_closure.png)

| Null design (α = 0.05, v0.9.0 official suite) | False-positive runs |
|---|---:|
| Imbalanced + batch, D = 24, 100 seeds | **4/100** (0.040) |
| Small D & continuous covariates, 400 seeds | **4/400** (0.0100) |
| Unequal-variance state nulls, 6 designs, 300 seeds | **5/300** (0.017) |
| Kang 2018, 8 control donors shuffled (15 splits) | **0/15** (0.000) |
| Real donor shuffles: Wilk 50 + Kong 50 (100 perms) | **5/100** DA, **3/100** state, **1/100** gene |

**Extreme closure trap** (one population expands from 50% to 83.3%; 10 seeds Fulcrum, 3 seeds others):

| Method | Unchanged false calls | TPR | AUPRC |
|---|---:|---:|---:|
| **Fulcrum v0.10.0** (1.23s) | **0.03%** | 0.998 | 0.999 |
| Milo (k=30) | 98.6% | 0.008 | 0.431 |
| Milo (k=100) | 99.4% | 0.001 | 0.430 |
| CNA | 99.5% | 0.971 | 0.656 |
| Pseudobulk DESeq2 (Leiden clusters) | 3.2% | 1.000 | 1.000 |
| scCODA (56.6s MCMC) | 0.0% | — | — |

Pseudobulk DESeq2 and scCODA need discrete pre-clustering and miss embedded rare states.

### Power and abundance vs state decomposition

![Fulcrum Power and Decomposition](figures/fig2_power_and_decomposition.png)

| Benchmark (10 seeds Fulcrum, 3 others) | **Fulcrum v0.10.0** | Milo (k=30) | Milo (k=100) | CNA | PB-DESeq2 |
|---|---:|---:|---:|---:|---:|
| Rare 0.5% subpopulation — AUPRC (oracle 0.825) | **0.649** | 0.244 | 0.153 | 0.232 | 0.022 |
| Rare 0.5% subpopulation — TPR | **0.095** | 0.010 | 0.004 | 0.000 | 0.000 |
| Rare 0.5% subpopulation — FDP (10-seed mean) | **0.020** | 0.033 | 0.000 | 0.000 | 0.000 |
| Continuous gradient — AUPRC | **0.985** | 0.966 | 0.989 | 0.959 | 0.962 |
| Continuous gradient — TPR | **0.956** | 0.526 | 0.908 | 0.914 | 0.985 |
| Continuous gradient — FDP | **0.112** | 0.007 | 0.050 | 0.131 | 0.186 |
| Continuous gradient — Null-branch FP | **0.000** | 0.000 | 0.000 | 0.024 | 0.083 |
| Extreme closure (50% → 83%) — AUPRC | **0.999** | 0.431 | 0.430 | 0.656 | 1.000 |
| Extreme closure (50% → 83%) — TPR | **0.998** | 0.008 | 0.001 | 0.971 | 1.000 |
| Extreme closure (50% → 83%) — Unchanged FP | **0.0003** | 0.9864 | 0.9936 | 0.9951 | 0.0324 |
| Multi-covariate confounded — AUPRC | **0.996** | 0.958 | 0.999 | 0.954 | 1.000 |
| Multi-covariate confounded — TPR | **0.995** | 0.276 | 0.972 | 0.874 | 1.000 |
| Multi-covariate confounded — FDP | **0.0002** | 0.003 | 0.011 | 0.117 | 0.116 |

- **Coupled 2.5-SD embedding + expression shift (60 seeds, official fixture):** `align="auto"` keeps **59/60** seeds ≤ 5% false DA (mean **1.62%**, median **0.00%**, max 97.2%; v0.8.1: 60/60, mean 0.01%, max 0.8%).
- **Kang 2018 PBMC IFN-β** (24,673 cells, 8 paired donors): **96.2%** intrinsic state shift (**1,429** genes at FDR ≤ 0.05, GBP4 FDR 5.0e-06) and **5.8%** DA calls, with 0/24,673 DA and state flips across 10 seeds (median 17.6s CPU, 127.4 MB fit peak memory).

### Held-out single-cell cohorts and scale

![Fulcrum Clinical Atlases and 10M Scaling](figures/fig3_clinical_and_scale.png)

| Cohort | Cells, samples | DA time (H100) | DA sig | State sig | Shuffled null |
|---|---|---:|---:|---:|---:|
| Stephenson 2021 COVID-19 PBMC | 59,873 (public subset), 113 patients | 13.5s | 4.2% | 97.3% | **0/10** (v0.8.0) |
| Hagai 2018 4-species LPS | 77,642, 25 samples | 27.0s | 3.6% | 76.1% | **0/10** DA, **0/10** state, **0/10** gene |
| Smillie 2019 ulcerative colitis (2k HVG) | 235,229, 56 samples | 24.7s | 16.2% | 68.9% | **1/10** (v0.8.0) |
| Zhang 2021 breast cancer (TNBC) | 489,490, 78 samples | 23.1s | 38.4% | — | **0/10** (v0.8.0) |

- **Cohort highlights:** Hagai (pre-logged, `allow_non_count=True`) recovers 329 state leaves and 532 genes (`exposure_norm="none"`; 76.0% / 394 genes); Stephenson (pre-logged, `allow_non_count=True`) recovers 914 genes; Smillie (raw counts) recovers 188 genes. Wilk COVID is bimodal across host PCA builds (1,545–2,764 state cells, 0% 10-seed flips).
- **Perez 1.26M scaling (261 donors, 1,031 leaves, 1,024 draws):** **43.2 s** `align="auto"` (**21.6 s** `align="none"`) on H100 (1.75×/1.88× faster than v0.9.1) and **163.4 s** / **4.21 GiB** on 32-core CPU (vs 220.3 s; 3.0× faster, 2.25× less RAM than Leiden+edgeR).
- **Simulated 10M-cell scaling (NVIDIA H100):** 10M cells (D = 200) in **7.11s** at **1.72 GB** VRAM; 1M cells in 0.99s; 100k cells in 0.98s CPU / 0.53s GPU.

## Limitations

- **Cell-level FDP at fuzzy boundaries:** Official rare 0.5% 10-fit-seed FDP is **0.020** (non-parent 0.0005, v0.10.0 `da_score` AUPRC 0.649, TPR 0.095; tighter stress FDP 0.313, TPR 0.304), while gradient FDP is 0.112 and Dann FDP is 0.122.
- **Small discrete designs:** DA abstains when `p_min_attainable > alpha` (in `[p_min_attainable, q_min_attainable)`, only multi-leaf shifts can clear BH). State rotates when `q_min_attainable > alpha` (`df_resid >= 1`; paired/3-vs-3 nulls 1–4%).
- **Pooled-leaf FDR vs weak FWER:** Pooled-leaf permutation + BH targets FDR rather than exact weak FWER on adversarial orthogonal complete nulls; unequal-variance rotation nulls run ~9–13% on small unbalanced designs (26/200 on 9-vs-3).
- **Alignment envelope:** Displacements ≥ 5 SD read as new states, and global staining-intensity changes need per-slide normalization first.
- **Non-count & uniform-shift limits:** Depth-shifted `log1p`, binary 0/1, and `sqrt` inputs need raw counts via `layer=` or `log_depth` in `design`. A uniform identical shift across ≥ 60% of genes (`60%_const4`) cannot be separated from library size without spike-ins (heterogeneous 60% `unif[2,8]` gets 180/180 TP at 1.7/120 FP).
- **Identical majority shifts:** If >50% of replicated populations shift together, Fulcrum flags `reference_weight_share < 0.5` and reports `alt_reference_lfc_shift`, but spike-ins or known anchors are required to fix absolute direction.

<details><summary>Fixed internal constants</summary>

Fulcrum exposes zero dataset-specific tuning knobs. The main fixed conventions in `src/fulcrum/` are below, plus routine floating-point floors such as 1e-12 / 1e-30 for safe division and logs.

| Module | Fixed constants | Role |
|---|---|---|
| `quantize.py` | Top min(3, k_act) axes; 256 histogram bins; vectorized mirror-symmetric 7-start EM (Ward, q05/q95, q15/q85, q30/q70; 35-iteration cap, tracked open cliff inherited from v0.8.1); variance floor max(0.05 v₁, 4 dx²); sparse assignment `q_cand = min(M, max(16, ceil(2 log2(M + 2))))`, `lp >= -50`, `mass_cut = 1 - 1/max(n_eff_donor, 2)`; GPU quantize at N ≥ 50,000 / n ≥ 16,384; CPU 16-chunk tiling (`nw <= 16`, 2,048-row inner tile) | Orientation-invariant axis search, sparse soft assignment (`mass_cut` tracked open), and identical CPU/GPU split math |
| `gauge.py` | Cauchy weight w / (1 + z²) with scaled NB2 deviance; 30 / 25 / 100 (active-masked tol 1e-12, binds on 2.0% of signal draws with identical wrong-ref/TPR across 50–400; zero-iteration H0-PCA weighted-median start) IRWLS max steps; 11-component (1 + 10) symmetric scalar & inverse-free omnibus ash EM (25 iterations; lower slab scale 2.0 × se_med tracked open, ranking-only); support weight 1 − exp(−N_eff ω_m); 0.5 breakdown threshold for ambiguity warning | Stratum-anchored Stage-1, weighted-median Stage-2, active-masked O(q)-equivariant omnibus Cauchy, and sign-preserving shrinkage |
| `wfr.py` | r_cut(j) = 0.5 d_NN,j (co-occurrence-weighted, exponent 2); ε = max(global_iso, 0.05 τ_KL); 120 log-Sinkhorn iterations (tol 1e-5) | Local Voronoi midpoint scale (O(D M) memory); 5% entropic floor guarantees convergence |
| `glmm.py` | 16 damped IRLS (0.7/0.3) steps and ±10.0 working-residual clip (both tracked open cliffs); 8 Laplace Newton steps; σ²₀ in [0.0, 4.0]; φ_raw ≥ 1e-4; φ_min in [1e-3, 1.0]; leverage ≤ 0.90; d₀ ≤ 1e6 | Numerical stability for the Laplace GLMM and Smyth EB |
| `calibration.py`, `intrinsic.py` | Exact deduplicated orbit enumeration (`b_orbit`); internal sequential tolerance `mc_tol = 0.05 * alpha` (safety cap `max_draws = 32,768`, 16 jackknife groups, `delta_mc = 0.01`, `K_tot >= 5`); tie tolerance 1e-12 (tracked open cliff); exposure mixture (10 slabs, 0.5 null weight, `0.25 * v0_med`, `eb_min_genes = 10`, `h_tol = 1e-4`); CUDA 1-DoF permutation dispatch at M ≥ 16 (exact CPU parity); 128 MB leaf cache; 64 MB draw blocks; 8,192-row expression chunks | Anytime-valid sequential calibration, fixed-point exposure, HC2/CR2 gene tests, and memory tiling |

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026fulcrum,
  author  = {Tarashansky, Alexander},
  title   = {Fulcrum: Zero-Tuning Continuous Manifold Differential Abundance and Transcriptional State-Shift Inference},
  version = {0.10.0},
  year    = {2026},
  url     = {https://github.com/openevidence/fulcrum}
}
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
