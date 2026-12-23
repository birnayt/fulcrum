"""Regression tests for ultra-low-count donor collapse in manifold quantization (issue #14)."""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

import fulcrum as fl
from fulcrum.quantize import (
    _1d_exact_gmm_bic_cpu,
    _1d_exact_gmm_bic_cuda,
    _streaming_accumulate_cpu,
    _streaming_accumulate_cuda,
    _weighted_moments_chunked,
    build_quantized_manifold,
)


def _make_100_clusters(extra_counts: list[int], seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    K, n_cl = 20, 100
    centers = rng.normal(0.0, 1.0, (n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 12.0
    counts = [600] * 8 + list(extra_counts)
    Zl, dl = [], []
    for d, nd in enumerate(counts):
        ass = rng.integers(0, n_cl, size=nd)
        Zl.append((centers[ass] + rng.normal(0.0, 0.5, (nd, K))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
    return np.vstack(Zl), np.concatenate(dl)


@pytest.mark.parametrize(
    ("extra_counts", "min_leaves"),
    [
        ([8], 100),
        ([1], 100),
        ([3, 4], 100),
        ([1, 1], 100),
    ],
)
def test_low_count_donors_do_not_collapse_quantization_or_mass_cut(
    extra_counts: list[int], min_leaves: int
) -> None:
    """One or multiple ultra-low-count donors must not collapse leaf count or mass_cut."""
    Z, donors = _make_100_clusters(extra_counts, seed=0)
    qm = build_quantized_manifold(Z, donors, device="cpu")
    assert len(qm.leaf_masses) >= min_leaves
    assert qm.n_eff_donor == pytest.approx(600.0, rel=0.0, abs=1e-12)
    assert qm.mass_cut == pytest.approx(1.0 - 1.0 / 600.0, rel=0.0, abs=1e-12)
    assert np.isclose(np.sum(qm.leaf_masses), 1.0, rtol=0.0, atol=1e-12)

    # Downstream cell_weights and leaf_masses remain exact equal-donor weighted.
    expected_w = 1.0 / (float(len(qm.donor_names)) * qm.donor_counts[qm.donor_codes].astype(np.float64))
    np.testing.assert_allclose(qm.cell_weights, expected_w, rtol=0.0, atol=1e-15)
    assert np.isclose(np.sum(qm.cell_weights), 1.0, rtol=0.0, atol=1e-12)

    # Equal-cell tree nodes record cell counts in n_eff_node, not collapsed harmonic ESS.
    assert qm.nodes[0].n_eff_node == pytest.approx(float(len(donors)), rel=0.0, abs=1e-10)
    assert qm.nodes[0].mass == pytest.approx(1.0, rel=0.0, abs=1e-12)


def test_donor_support_count_scale_invariance_and_monotonicity() -> None:
    """Harmonic median donor support is exact scale-invariant, monotone, and 50%-breakdown."""
    from fulcrum.quantize import _donor_support_count
    assert _donor_support_count(np.array([], dtype=np.int64)) == 0.0
    base = np.array([100, 100, 100, 100, 10000, 10000, 10000, 10000], dtype=np.int64)
    # Harmonic median of 1/100 and 1/10000 matches v0.12.0's harmonic mean on 4x100 vs 4x10,000.
    assert _donor_support_count(base) == pytest.approx(2.0 / (1.0 / 100.0 + 1.0 / 10000.0), rel=0.0, abs=1e-12)
    for scale in (2, 5, 10):
        assert _donor_support_count(base * scale) == pytest.approx(_donor_support_count(base) * scale, rel=1e-12, abs=0.0)

    # Adding a tiny donor to 8 balanced donors cannot decrease support below 600,
    # and raising any donor count never decreases _donor_support_count.
    tnbc = np.array([600] * 8, dtype=np.int64)
    for extra in (1, 8, 32, 128, 600):
        assert _donor_support_count(np.append(tnbc, extra)) == pytest.approx(600.0, rel=0.0, abs=1e-12)
    prev = _donor_support_count(np.array([1, 500, 500, 500, 500]))
    for v in (10, 100, 500, 2000):
        cur = _donor_support_count(np.array([v, 500, 500, 500, 500]))
        assert cur >= prev - 1e-12
        prev = cur

    # Balanced donors keep multi-leaf resolution and exact harmonic-median donor support.
    rng = np.random.default_rng(1)
    centers = rng.normal(0.0, 1.0, (6, 8)) * 6.0
    Zl, dl = [], []
    for d in range(8):
        ass = rng.integers(0, 6, size=200)
        Zl.append((centers[ass] + rng.normal(0.0, 0.8, (200, 8))).astype(np.float32))
        dl.append(np.full(200, f"D{d:02d}"))
    qm = build_quantized_manifold(np.vstack(Zl), np.concatenate(dl), device="cpu")
    assert len(qm.leaf_masses) >= 6
    assert qm.n_eff_donor == pytest.approx(200.0, rel=0.0, abs=1e-12)


def test_rare_population_ranking_preserved_with_single_1cell_or_8cell_donor_align_auto() -> None:
    """Rare 0.75% subpopulation keeps leaf resolution and AUPRC >= 0.70 with align='auto' despite a 1-cell or 8-cell donor."""
    for extra in (1, 8):
        rg = np.random.default_rng(302)
        K, n_cl = 20, 10
        cen = rg.normal(0.0, 1.0, (n_cl, K))
        cen = cen / np.linalg.norm(cen, axis=1, keepdims=True) * 8.0
        rd = rg.normal(0.0, 1.0, K)
        rd /= np.linalg.norm(rd)
        rc = cen[0] + 3.0 * rd
        rf = 0.0075
        ac = np.full(n_cl + 1, 0.10)
        ac[0] = 0.10 - rf
        ac[n_cl] = rf
        ak = ac.copy()
        ak[n_cl] = 5.0 * rf
        Zl, dl, cl, bl, ir = [], [], [], [], []
        for d, (nd, cond) in enumerate(zip([1500] * 16 + [extra], ["ctrl"] * 8 + ["case"] * 9)):
            p = (ak if cond == "case" else ac) * np.exp(rg.normal(0.0, 0.18, n_cl + 1))
            p /= p.sum()
            ass = rg.choice(n_cl + 1, size=nd, p=p)
            Zl.append((np.vstack([cen, rc[None, :]])[ass] + rg.normal(0.0, 1.0, (nd, K))).astype(np.float32))
            dl.append(np.full(nd, f"D{d:02d}"))
            cl.append(np.full(nd, cond))
            bl.append(np.full(nd, f"B{d % 2}"))
            ir.append(ass == n_cl)
        obs = pd.DataFrame({
            "donor": np.concatenate(dl),
            "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
            "batch": pd.Categorical(np.concatenate(bl)),
        })
        adata = ad.AnnData(X=np.zeros((len(obs), 2), dtype=np.float32), obs=obs)
        adata.obsm["X_pca"] = np.vstack(Zl)
        rm = np.concatenate(ir)
        res = fl.fit(
            adata, design="~ condition + batch", sample_key="donor", contrast="condition",
            align="auto", alpha=0.05, seed=0, device="cpu", copy=True,
        )
        assert res.n_leaves >= 18
        assert average_precision_score(rm, res.da_score) >= 0.70


def test_seed94_shallow_pair_and_uneven_intrinsic_align_auto() -> None:
    """Seed-specific [100, 150] vs 13x10,000 regression check and uneven-donor test_intrinsic=True smoke test."""
    # Seed 94 on [100, 150] vs 13x10,000 triggered 15k FP calls under donor-weighted clipping (v4/v5).
    rng = np.random.default_rng(94)
    n_cl, K = 8, 10
    centers = rng.normal(0.0, 1.0, (n_cl, K))
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True) * 6.0
    Zl, dl, cl = [], [], []
    for d, (nd, cond) in enumerate(zip([100, 150] + [10000] * 13, ["ctrl"] * 2 + ["case"] * 13)):
        p = np.full(n_cl, 1.0 / n_cl, dtype=np.float64) * np.exp(rng.normal(0.0, 0.18, n_cl))
        p /= p.sum()
        ass = rng.choice(n_cl, size=nd, p=p)
        Zl.append((centers[ass] + rng.normal(0.0, 1.0, (nd, K))).astype(np.float32))
        dl.append(np.full(nd, f"D{d:02d}"))
        cl.append(np.full(nd, cond))
    obs = pd.DataFrame({
        "donor": np.concatenate(dl),
        "condition": pd.Categorical(np.concatenate(cl), categories=["ctrl", "case"]),
    })
    adata = ad.AnnData(X=np.zeros((len(obs), 2), dtype=np.float32), obs=obs)
    adata.obsm["X_pca"] = np.vstack(Zl)
    res_150 = fl.fit(
        adata, design="~ condition", sample_key="donor", contrast="condition",
        align="auto", alpha=0.05, seed=0, device="cpu", copy=True,
    )
    assert int(res_150.da_sig.sum()) == 0
    assert res_150.manifold.n_eff_donor == pytest.approx(10000.0, rel=0.0, abs=1e-12)
    assert res_150.manifold.mass_cut == pytest.approx(1.0 - 1.0 / 10000.0, rel=0.0, abs=1e-12)

    # Uneven cohort with 1-cell donor and intrinsic count matrix runs cleanly end-to-end.
    rng2 = np.random.default_rng(17)
    G = 40
    cen2 = np.array([[-5.0, 0.0], [5.0, 0.0], [0.0, 5.0]], dtype=np.float64)
    counts = [120] * 6 + [1, 120, 120, 120, 120, 120]
    conds = ["ctrl"] * 6 + ["case"] * 6
    Zl2, dl2, cl2, Xl2 = [], [], [], []
    for d, (nd, cond) in enumerate(zip(counts, conds)):
        ass = rng2.integers(0, 3, size=nd)
        Zl2.append((cen2[ass] + rng2.normal(0.0, 0.6, (nd, 2))).astype(np.float32))
        dl2.append(np.full(nd, f"D{d:02d}"))
        cl2.append(np.full(nd, cond))
        lam = np.full((nd, G), 2.0, dtype=np.float64)
        if cond == "case":
            lam[ass == 0, :6] *= 4.0
        Xl2.append(rng2.poisson(lam).astype(np.float32))
    obs2 = pd.DataFrame({
        "donor": np.concatenate(dl2),
        "condition": pd.Categorical(np.concatenate(cl2), categories=["ctrl", "case"]),
    })
    ad2 = ad.AnnData(X=np.vstack(Xl2), obs=obs2)
    ad2.obsm["X_pca"] = np.vstack(Zl2)
    r2 = fl.fit(
        ad2, design="~ condition", sample_key="donor", contrast="condition",
        align="auto", test_intrinsic=True, alpha=0.05, seed=0, device="cpu", copy=True,
    )
    assert r2.n_leaves >= 3
    assert r2.intrinsic is not None
    assert np.isfinite(r2.da_fdr).all()
    assert r2.manifold.n_eff_donor == pytest.approx(120.0, rel=0.0, abs=1e-12)


def test_empty_latent_fallback_uses_harmonic_median_support() -> None:
    """The (N, 0) fallback keeps n_eff_donor, n_eff_node, and mass_cut consistent with quantize.py."""
    counts = [100] * 6 + [1, 2]
    donor_ids = np.repeat([f"D{d:02d}" for d in range(len(counts))], counts)
    meta = pd.DataFrame(
        {"condition": ["ctrl"] * 4 + ["case"] * 4},
        index=[f"D{d:02d}" for d in range(len(counts))],
    )
    Z0 = np.zeros((sum(counts), 0), dtype=np.float32)
    with pytest.warns(UserWarning, match="0 latent dimensions"):
        res = fl.fit_arrays(Z=Z0, sample_ids=donor_ids, sample_meta=meta, design="~ condition", contrast="condition")
    assert res.manifold.n_eff_donor == pytest.approx(100.0, rel=0.0, abs=1e-12)
    assert res.manifold.mass_cut == pytest.approx(1.0 - 1.0 / 100.0, rel=0.0, abs=1e-12)
    assert res.manifold.nodes[0].n_eff_node == pytest.approx(float(sum(counts)), rel=0.0, abs=1e-10)
    assert res.manifold.nodes[0].mass == pytest.approx(1.0, rel=0.0, abs=1e-12)


def test_equal_cell_tree_and_equal_donor_accumulate_torch_cpu_parity() -> None:
    """Torch helper path matches NumPy CPU moments, 1D BIC split, and donor-weighted accumulation."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(11)
    counts = [4100, 4100, 4100, 4100, 3, 4]  # N = 16,407 exercises the >= 16384 torch moments path
    N, K = sum(counts), 6
    donor_codes = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    Z = rng.normal(0.0, 0.8, (N, K)).astype(np.float32)
    Z[: N // 2, 0] += 5.0
    dc_f = np.asarray(counts, dtype=np.float64)
    w_tree = np.full(N, 1.0 / float(N), dtype=np.float64)
    w_donor = 1.0 / (float(len(counts)) * dc_f[donor_codes])

    dev = torch.device("cpu")
    Z_t = torch.as_tensor(Z, dtype=torch.float32, device=dev)
    wt_t = torch.as_tensor(w_tree, dtype=torch.float64, device=dev)
    wd_t = torch.as_tensor(w_donor, dtype=torch.float64, device=dev)
    idx = np.arange(N, dtype=np.int32)
    idx_t = torch.as_tensor(idx, dtype=torch.long, device=dev)

    mu_c, cov_c, m_c, ne_c = _weighted_moments_chunked(Z, w_tree, idx)
    mu_g, cov_g, m_g, ne_g = _weighted_moments_chunked(Z, w_tree, idx, Z_t, wt_t, dev)
    np.testing.assert_allclose(mu_g, mu_c, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(cov_g, cov_c, rtol=0.0, atol=1e-12)
    assert m_g == pytest.approx(m_c, rel=0.0, abs=1e-12)
    assert ne_g == pytest.approx(ne_c, rel=0.0, abs=1e-10)
    assert ne_c == pytest.approx(float(N), rel=0.0, abs=1e-10)

    from fulcrum.quantize import _donor_support_count

    axes = np.eye(K, 3, dtype=np.float64)
    min_cm = 1.0 / _donor_support_count(np.asarray(counts, dtype=np.int64))
    projs = (Z.astype(np.float64) - mu_c[None, :]) @ axes
    best_c = max(
        (res[0], j, res[1])
        for j in range(3)
        if (res := _1d_exact_gmm_bic_cpu(projs[:, j], w_tree, ne_c, min_cm, 3)) is not None
    )
    best_g = _1d_exact_gmm_bic_cuda(
        Z_t, wt_t, idx_t, torch.as_tensor(mu_c, dtype=torch.float64, device=dev),
        axes, m_c, ne_c, min_cm, dev,
    )
    assert best_g is not None
    assert best_g[0] == best_c[1]
    assert best_g[1] == pytest.approx(best_c[0], rel=1e-10, abs=1e-10)
    assert best_g[2] == pytest.approx(best_c[2], rel=1e-10, abs=1e-10)

    qm = build_quantized_manifold(Z, np.array([f"D{d}" for d in donor_codes]), device="cpu")
    C_c, C2_c, G_c, h_c = _streaming_accumulate_cpu(
        Z, qm.leaf_centroids, qm.leaf_iso_vars, qm.leaf_masses, w_donor,
        donor_codes, len(counts), qm.q_cand, qm.mass_cut, leaf_k_eff=qm.leaf_k_eff,
    )
    C_g, C2_g, G_g, h_g = _streaming_accumulate_cuda(
        Z_t, qm.leaf_centroids, qm.leaf_iso_vars, qm.leaf_masses, wd_t,
        donor_codes, len(counts), qm.q_cand, qm.mass_cut, dev, leaf_k_eff=qm.leaf_k_eff,
    )
    np.testing.assert_allclose(C_g, C_c, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(C2_g, C2_c, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(G_g, G_c, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(h_g, h_c)
