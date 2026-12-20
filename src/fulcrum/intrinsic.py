"""Streamed Sparse Sufficient-Statistic Intrinsic Transcriptional State-Shift & Gene Attribution."""
from __future__ import annotations
from dataclasses import dataclass
import math
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.stats import t as student_t, f as f_dist
from .quantize import QuantizedManifold, project_leaf_values_streaming
from .glmm import smyth_eb_shrink
from .calibration import (
    _encode_target_rows,
    count_exact_permutations,
    generate_stratified_permutations,
    weighted_bh_qvals,
    _empirical_pvals_pooled,
)


def _block_contrast_leverage_ortho(
    G_loc: np.ndarray,
    Q0: np.ndarray,
    U_mat: np.ndarray,
    j_col: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Contrast-space Rayleigh-quotient block leverage for orthonormal residualized basis U_mat.

    For direction U_mat[:, j_col], let w_g = G_loc[g] * U_mat[:, j_col]. Under H_full = Q0 Q0^T + U U^T:
      h_g = (||Q0^T w_g||^2 + ||U_mat^T w_g||^2) / ||w_g||^2 in [0, 1].
    Returns (active_mask, W_active, h_active) restricted to blocks with ||w_g||^2 > 1e-12.
    """
    W_g = G_loc * U_mat[:, j_col][None, :]
    w_n2 = np.sum(W_g * W_g, axis=1)
    act = w_n2 > 1e-12
    if not np.any(act):
        return act, W_g[:0], np.empty(0, dtype=np.float64)
    W_a = W_g[act]
    Q0W = W_a @ Q0
    UW = W_a @ U_mat
    h_a = np.clip((np.sum(Q0W * Q0W, axis=1) + np.sum(UW * UW, axis=1)) / w_n2[act], 0.0, 1.0)
    return act, W_a, h_a


def _satterthwaite_df_unblocked(
    Q0: np.ndarray,
    h0_d: np.ndarray,
    U_b: np.ndarray,
    d_b: np.ndarray,
    om_n: np.ndarray,
    df_m: float,
) -> np.ndarray:
    """
    Exact Bell-McCaffrey / Satterthwaite df = tr(A)^2 / tr(A^2) for A = M D M Omega,
    where M = I - Q0 Q0^T - U U^T, D = diag(d), Omega = diag(om_n) is strictly contrast-blind.
    Reduces identically to homoscedastic Bell-McCaffrey (2002) when om_n = 1 and to Welch's
    Satterthwaite df under two-sample heteroscedasticity, evaluated in O(B * n * (r0 + q)^2).
    """
    B_n, n_p, n_q = U_b.shape
    r0 = Q0.shape[1]
    r = r0 + n_q
    out = np.empty(B_n, dtype=np.float64)
    b_step = max(1, int(4_000_000 // max(n_p * max(r * r, n_p), 1)))
    for b0 in range(0, B_n, b_step):
        b1 = min(b0 + b_step, B_n)
        nb = b1 - b0
        u_s = U_b[b0:b1]
        d_s = d_b[b0:b1]
        Q_s = np.empty((nb, n_p, r), dtype=np.float64)
        if r0 > 0:
            Q_s[:, :, :r0] = Q0[None, :, :]
        Q_s[:, :, r0:] = u_s
        h_s = h0_d[None, :] + np.sum(u_s * u_s, axis=2)
        dw = d_s * om_n[None, :]
        Qt = np.swapaxes(Q_s, 1, 2)
        Ed = np.matmul(Qt, d_s[:, :, None] * Q_s)
        Ew = np.matmul(Qt, om_n[None, :, None] * Q_s)
        F_m = np.matmul(Qt, dw[:, :, None] * Q_s)
        Ed2w = np.matmul(Qt, (d_s * dw)[:, :, None] * Q_s)
        Edw2 = np.matmul(Qt, (om_n[None, :] * dw)[:, :, None] * Q_s)
        EdEw = np.matmul(Ed, Ew)
        t1 = np.sum(dw * (1.0 - 2.0 * h_s), axis=1) + np.sum(Ed * Ew, axis=(1, 2))
        t2 = (
            np.sum(dw * dw * (1.0 - 4.0 * h_s), axis=1)
            + 2.0 * (
                np.sum(Ed2w * Ew, axis=(1, 2))
                + np.sum(Ed * Edw2, axis=(1, 2))
                + np.sum(F_m * F_m, axis=(1, 2))
            )
            - 4.0 * np.sum(F_m * EdEw, axis=(1, 2))
            + np.sum(EdEw * np.swapaxes(EdEw, 1, 2), axis=(1, 2))
        )
        out[b0:b1] = np.clip((t1 * t1) / np.maximum(t2, 1e-30), 1.0, df_m)
    return out


@dataclass
class IntrinsicShiftResult:
    """Result of intrinsic transcriptional state-shift testing conditioned on the manifold."""
    leaf_f_stat: np.ndarray        # (M,) observed full-spectrum HC2-studentized leaf statistic
    leaf_pval: np.ndarray          # (M,) pooled empirical p-value
    leaf_fdr: np.ndarray           # (M,) BH FDR per leaf
    leaf_sig: np.ndarray           # (M,) bool significant leaves
    leaf_shift_mag: np.ndarray     # (M,) RMS residualized expression shift magnitude
    cell_score: np.ndarray         # (N,) smooth -log10(p) cell score
    cell_fdr: np.ndarray           # (N,) exact MAP-leaf BH q-value
    cell_sig: np.ndarray           # (N,) bool significant cells
    cell_shift_mag: np.ndarray     # (N,) smooth expression shift magnitude
    gene_tstat: np.ndarray         # (G,) peak signed moderated LOO+HC3 t-statistic across active leaves
    gene_lfc: np.ndarray           # (G,) contrast expression shift at peak leaf
    gene_pval: np.ndarray          # (G,) Simes combined p-value across active leaves
    gene_fdr: np.ndarray           # (G,) BH FDR across genes
    q_star: float                  # significance threshold alpha
    calibration_regime: str        # exact_stratified_permutation or donor_coupled_orthogonal_rotation
    exposure_norm_applied: bool = False  # True when median-of-ratios donor exposure normalization ran


def _scan_expression_exposure(
    X_expr,
    donor_codes: np.ndarray,
    cell_leaf_hard: np.ndarray,
    D: int,
    M: int,
    exposure_norm: str = "median_ratio",
    chunk_size: int = 8192,
) -> tuple[np.ndarray | None, np.ndarray, bool]:
    """
    Single streamed O(nnz) scan over X_expr (backed-AnnData & CSR/CSC/dense safe):
      - validates finiteness and computes per-cell total L_cell[i] = sum_g X_expr[i, g],
      - when exposure_norm == 'median_ratio', estimates one composition-invariant donor exposure
        factor sf_d via within-leaf pooled DESeq2 median-of-ratios (Anders & Huber 2010) for ANY
        non-negative expression matrix (integer or fractional counts — zero integer-sniffing cliff),
        warning and leaving X_expr unscaled if negative entries are present.
    Returns (donor_sf_or_None (D,), L_cell (N,), exposure_norm_applied).
    """
    N, G = int(X_expr.shape[0]), int(X_expr.shape[1])
    L_cell = np.zeros(N, dtype=np.float64)
    if exposure_norm == "none":
        return None, L_cell, False

    min_val = np.inf
    any_nonzero = False
    for c0 in range(0, N, chunk_size):
        c1 = min(c0 + chunk_size, N)
        blk = X_expr[c0:c1]
        if sp.issparse(blk):
            if not sp.isspmatrix_csr(blk):
                blk = blk.tocsr()
            if blk.nnz > 0:
                dat = np.asarray(blk.data, dtype=np.float64)
                if not np.all(np.isfinite(dat)):
                    raise ValueError("X_expr contains NaN or infinite values.")
                min_val = min(min_val, float(np.min(dat)))
                any_nonzero = True
            L_cell[c0:c1] = np.asarray(blk.sum(axis=1, dtype=np.float64), dtype=np.float64).ravel()
        else:
            arr = np.asarray(blk, dtype=np.float64)
            if arr.size > 0:
                if not np.all(np.isfinite(arr)):
                    raise ValueError("X_expr contains NaN or infinite values.")
                min_val = min(min_val, float(np.min(arr)))
                if np.any(arr != 0.0):
                    any_nonzero = True
            L_cell[c0:c1] = np.sum(arr, axis=1)

    if not any_nonzero or float(np.sum(L_cell)) <= 0.0:
        return None, L_cell, False
    if min_val < -1e-7:
        warnings.warn(
            "exposure_norm='median_ratio' skipped because X_expr contains negative values "
            "(pass exposure_norm='none' to silence this warning for centered/signed expression).",
            UserWarning,
            stacklevel=3,
        )
        return None, L_cell, False

    leaf_order = np.argsort(cell_leaf_hard, kind="mergesort")
    leaf_sorted = cell_leaf_hard[leaf_order]
    leaf_starts = np.searchsorted(leaf_sorted, np.arange(M), side="left")
    leaf_ends = np.searchsorted(leaf_sorted, np.arange(M), side="right")

    log_sf_lists: list[list[tuple[float, float]]] = [[] for _ in range(D)]
    for m in range(M):
        ls, le = int(leaf_starts[m]), int(leaf_ends[m])
        if le - ls < 2:
            continue
        idx_m = leaf_order[ls:le]
        d_m = donor_codes[idx_m]
        pres_d, d_loc, n_sub_i = np.unique(d_m, return_inverse=True, return_counts=True)
        if len(pres_d) < 2:
            continue
        order_m = np.argsort(idx_m, kind="mergesort")
        idx_ms = idx_m[order_m]
        dl_ms = d_loc[order_m]
        S_don = np.zeros((len(pres_d), G), dtype=np.float64)
        for c0 in range(0, len(idx_ms), chunk_size):
            c1 = min(c0 + chunk_size, len(idx_ms))
            blk = X_expr[idx_ms[c0:c1]]
            dc = dl_ms[c0:c1]
            if sp.issparse(blk):
                if not sp.isspmatrix_csr(blk):
                    blk = blk.tocsr()
                Sc = sp.csr_matrix(
                    (np.ones(c1 - c0, dtype=np.float64), (dc, np.arange(c1 - c0, dtype=np.int32))),
                    shape=(len(pres_d), c1 - c0),
                )
                S_don += np.asarray((Sc @ blk.astype(np.float64)).toarray(), dtype=np.float64)
            else:
                np.add.at(S_don, dc, np.asarray(blk, dtype=np.float64))
        Y_don = S_don / np.maximum(n_sub_i.astype(np.float64)[:, None], 1.0)
        all_pos = np.all(Y_don > 1e-12, axis=0)
        n_pos = int(np.sum(all_pos))
        if n_pos >= 1:
            log_Y = np.log(Y_don[:, all_pos])
            lr = np.median(log_Y - np.mean(log_Y, axis=0)[None, :], axis=1)
            for li, d_id in enumerate(pres_d):
                log_sf_lists[int(d_id)].append((float(lr[li]), float(n_pos) * float(n_sub_i[li])))

    E_global = np.zeros(D, dtype=np.float64)
    N_global = np.zeros(D, dtype=np.float64)
    np.add.at(E_global, donor_codes, L_cell)
    np.add.at(N_global, donor_codes, 1.0)
    E_mean = E_global / np.maximum(N_global, 1.0)
    pos_e = E_mean > 1e-12
    e_med = float(np.median(E_mean[pos_e])) if np.any(pos_e) else 1.0

    sf = np.ones(D, dtype=np.float64)
    for d in range(D):
        pairs = log_sf_lists[d]
        if pairs:
            vals = np.array([p[0] for p in pairs], dtype=np.float64)
            wts = np.array([p[1] for p in pairs], dtype=np.float64)
            ord_v = np.argsort(vals)
            cw = np.cumsum(wts[ord_v])
            sf[d] = math.exp(float(vals[ord_v[min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(vals) - 1)]]))
        elif E_mean[d] > 1e-12:
            sf[d] = E_mean[d] / max(e_med, 1e-12)
    pos_sf = sf > 1e-12
    if np.any(pos_sf):
        sf /= max(float(np.median(sf[pos_sf])), 1e-12)
    return np.maximum(sf, 1e-6), L_cell, True

def _stream_leaf_sufficient_stats(
    X_expr,
    idx_m: np.ndarray,
    Z_m: np.ndarray,
    d_local: np.ndarray,
    n_pres: int,
    n_sub: np.ndarray,
    chunk_size: int = 8192,
    donor_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    Exact streamed sparse sufficient-statistic GCV-ridge residualization & donor means.
    NEVER materializes a dense (n_m, G) array — peak memory is O((K + n_pres) * G) even at N=10M x 30k!
    Supports scipy.sparse CSR/CSC, dense np.ndarray, and backed ('r') AnnData/h5py datasets.
    Returns:
      R_bar:     (n_pres, G) exact donor-level residualized expression means
      ss_within: float exact total within-donor residual sum-of-squares across all cells & genes
    """
    n_m, K = Z_m.shape
    G = int(X_expr.shape[1])
    # Single-pass Mundlak within-donor GCV-ridge: center Z within each donor so between-donor
    # unaligned intrinsic shifts cannot be absorbed into the within-leaf slope B_w.
    S_don_Z = np.zeros((n_pres, K), dtype=np.float64)
    np.add.at(S_don_Z, d_local, Z_m)
    Z_bar = S_don_Z / np.maximum(n_sub[:, None], 1.0)
    zbar = np.sum(S_don_Z, axis=0) / float(n_m)
    Zw = Z_m - Z_bar[d_local]
    U, s, Vt = np.linalg.svd(Zw, full_matrices=False)
    s2 = s * s
    r_k = len(s2)

    # Sort indices for sequential I/O on backed AnnData / CSR while keeping alignment with U & d_local
    order = np.argsort(idx_m, kind="mergesort")
    idx_sorted = idx_m[order]
    U_sorted = U[order]
    d_sorted = d_local[order]

    y_sum = np.zeros(G, dtype=np.float64)
    sum_y2 = 0.0
    UtY_raw = np.zeros((r_k, G), dtype=np.float64)
    S_don_Y = np.zeros((n_pres, G), dtype=np.float64)

    for c0 in range(0, n_m, chunk_size):
        c1 = min(c0 + chunk_size, n_m)
        sl_idx = idx_sorted[c0:c1]
        Uc = U_sorted[c0:c1]       # (nc, r_k)
        dc = d_sorted[c0:c1]       # (nc,)
        nc = c1 - c0
        blk = X_expr[sl_idx]
        if sp.issparse(blk):
            if not sp.isspmatrix_csr(blk):
                blk = blk.tocsr()
            if blk.dtype != np.float64:
                blk = blk.astype(np.float64)
            if blk.nnz > 0 and not np.all(np.isfinite(blk.data)):
                raise ValueError("X_expr contains NaN or infinite values.")
            if donor_scale is not None:
                blk = sp.diags(donor_scale[dc]) @ blk
            y_sum += np.asarray(blk.sum(axis=0, dtype=np.float64), dtype=np.float64).ravel()
            sum_y2 += float(np.dot(blk.data, blk.data))
            if r_k > 0:
                UtY_raw += np.asarray(Uc.T @ blk, dtype=np.float64)
            S_ch = sp.csr_matrix(
                (np.ones(nc, dtype=np.float64), (dc, np.arange(nc, dtype=np.int32))),
                shape=(n_pres, nc),
            )
            S_don_Y += np.asarray((S_ch @ blk).toarray() if sp.issparse(S_ch @ blk) else (S_ch @ blk), dtype=np.float64)
        else:
            arr = np.asarray(blk, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError("X_expr contains NaN or infinite values.")
            if donor_scale is not None:
                arr = arr * donor_scale[dc, None]
            y_sum += np.sum(arr, axis=0)
            sum_y2 += float(np.sum(arr * arr))
            if r_k > 0:
                UtY_raw += Uc.T @ arr
            np.add.at(S_don_Y, dc, arr)

    ybar = y_sum / float(n_m)
    Y_bar = S_don_Y / np.maximum(n_sub[:, None], 1.0)
    ss_y_within = max(sum_y2 - float(np.sum(n_sub[:, None] * (Y_bar * Y_bar))), 0.0)

    if r_k == 0 or s2[0] <= 1e-12 or n_m <= n_pres + 1:
        return Y_bar - ybar[None, :], ss_y_within

    pos_s = s > 1e-10 * s[0]
    if not np.any(pos_s):
        return Y_bar - ybar[None, :], ss_y_within
    s_p = s[pos_s]
    s2_p = s2[pos_s]
    Vt_p = Vt[pos_s]
    S_don_Up = np.zeros((n_pres, int(np.sum(pos_s))), dtype=np.float64)
    np.add.at(S_don_Up, d_local, U[:, pos_s])
    UtYw = UtY_raw[pos_s] - S_don_Up.T @ Y_bar
    proj_ss = np.sum(UtYw * UtYw, axis=1)

    df_w_tot = float(n_m - n_pres)
    lams = np.concatenate([np.geomspace(1e-3 * s2_p[0], 1e4 * s2_p[0], 36), [np.inf]])
    best_lam = np.inf
    best_gcv = np.inf
    for lam in lams:
        if np.isinf(lam):
            filt = np.zeros_like(s2_p)
            eff_df = 0.0
        else:
            filt = s2_p / (s2_p + lam)
            eff_df = float(np.sum(filt))
        rss = max(ss_y_within - float(np.sum((2.0 * filt - filt * filt) * proj_ss)), 0.0)
        denom = max(1.0 - eff_df / df_w_tot, 1e-6)
        gcv = rss / (denom * denom)
        if gcv < best_gcv:
            best_gcv = gcv
            best_lam = float(lam)

    if np.isinf(best_lam):
        return Y_bar - ybar[None, :], ss_y_within

    filt = s2_p / (s2_p + best_lam)
    coef_s = s_p / (s2_p + best_lam)
    Z_bar_proj = ((Z_bar - zbar[None, :]) @ Vt_p.T) * coef_s[None, :]
    R_bar = (Y_bar - ybar[None, :]) - Z_bar_proj @ UtYw
    ss_within = max(ss_y_within - float(np.sum((2.0 * filt - filt * filt) * proj_ss)), 0.0)
    return R_bar, ss_within


def test_intrinsic_state_shift(
    Z: np.ndarray,
    X_expr,
    qm: QuantizedManifold,
    X_design: np.ndarray,
    target_cols: int | list[int],
    batch_strata: np.ndarray | None,
    target_is_categorical: bool,
    alpha: float = 0.05,
    n_draws: int = 1000,
    seed: int = 0,
    device: str = "auto",
    sample_blocks: np.ndarray | None = None,
    exposure_norm: str = "median_ratio",
) -> IntrinsicShiftResult:
    """
    Streamed Sparse Sufficient-Statistic Intrinsic State-Shift & Gene Attribution:
      - Plain unweighted Benjamini-Hochberg q-values across leaves.
      - Zero (n_m, G) dense materialization, zero stored (M, D, D) leaf Grams, backed AnnData safe!
      - Full sample_blocks exchangeability (block permutations, block-shared Langsrud rotation, cluster HC2).
      - Direct Smyth EB variance moderation (df >= 2) of LOO+HC3 per-gene variances.
      - Full multi-DoF omnibus state-shift test when len(target_cols) >= 2.
    """
    N, G = int(X_expr.shape[0]), int(X_expr.shape[1])
    M = len(qm.leaf_masses)
    D = len(qm.donor_names)
    tcols = [target_cols] if isinstance(target_cols, (int, np.integer)) else list(target_cols)
    q = len(tcols)
    tset = set(tcols)
    nuis_cols = [j for j in range(X_design.shape[1]) if j not in tset]
    X0 = X_design[:, nuis_cols]
    Xp_obs = X_design[:, tcols]  # (D, q)

    has_blocks = sample_blocks is not None
    if has_blocks:
        _, blk_inv_all = np.unique(np.asarray(sample_blocks), return_inverse=True)
        n_blks_all = int(blk_inv_all.max()) + 1
        t_codes_all = _encode_target_rows(Xp_obs[:, 0] if q == 1 else Xp_obs)
        target_const_in_blk = all(
            len(np.unique(t_codes_all[blk_inv_all == g])) == 1 for g in range(n_blks_all)
        )
    else:
        blk_inv_all = np.arange(D, dtype=np.int64)
        n_blks_all = D
        target_const_in_blk = False

    # Pre-generate unified global null draws ONCE before leaf loop -> ZERO stored (M, D, D) Grams!
    rng = np.random.default_rng(seed + 17)
    x_target_for_perm = Xp_obs[:, 0] if q == 1 else Xp_obs
    b_exact = count_exact_permutations(x_target_for_perm, batch_strata, target_is_categorical, sample_blocks=sample_blocks)
    use_perm = b_exact >= 32
    B = int(n_draws)

    if use_perm:
        regime = "exact_stratified_permutation"
        enum_cap = 4 * B
        B_target = max(b_exact - 2, 1) if b_exact <= enum_cap else B
        perm_draws = generate_stratified_permutations(
            x_target_for_perm, batch_strata, B_target, rng, sample_blocks=sample_blocks, exact_enum_cap=enum_cap
        )
        B_eff = int(perm_draws.shape[0])
        if q == 1:
            perm_Xp = perm_draws[:, :, None]  # (B_eff, D, 1)
        else:
            perm_Xp = perm_draws  # (B_eff, D, q)
        rot_mat = None
        rot_blk_units = None
        rot_samp_raw = None
    else:
        regime = "donor_coupled_orthogonal_rotation"
        B_eff = B
        if has_blocks:
            # Pre-generate coupled between-block and within-block Gaussian rotations
            # (valid under sphericity for between-block repeated biopsies and within-block paired/longitudinal designs).
            rot_blk_units = rng.standard_normal((B_eff, n_blks_all, q))
            rot_samp_raw = rng.standard_normal((B_eff, D, q))
            rot_mat = None
        else:
            # Langsrud (2005) donor-coupled Gaussian rotation directions: (B_eff, D, q)
            rot_mat = rng.standard_normal((B_eff, D, q))
            rot_blk_units = None
            rot_samp_raw = None
        perm_Xp = None

    leaf_obs_F = np.zeros(M, dtype=np.float64)
    leaf_obs_T = np.zeros(M, dtype=np.float64)
    leaf_shift_mag = np.zeros(M, dtype=np.float64)
    null_T = np.full((B_eff, M), np.nan, dtype=np.float64)
    active_leaves: list[int] = []

    gene_leaf_pvals: list[np.ndarray] = []
    gene_best_p = np.ones(G, dtype=np.float64)
    gene_best_t = np.zeros(G, dtype=np.float64)
    gene_best_lfc = np.zeros(G, dtype=np.float64)
    gene_best_abs = np.zeros(G, dtype=np.float64)

    # Pre-group cell indices by leaf in O(N) once (avoids M scans of length N!)
    leaf_order = np.argsort(qm.cell_leaf_hard, kind="mergesort")
    leaf_sorted = qm.cell_leaf_hard[leaf_order]
    leaf_starts = np.searchsorted(leaf_sorted, np.arange(M), side="left")
    leaf_ends = np.searchsorted(leaf_sorted, np.arange(M), side="right")

    donor_sf, L_cell, exposure_norm_applied = _scan_expression_exposure(
        X_expr, qm.donor_codes, qm.cell_leaf_hard, D, M, exposure_norm=exposure_norm
    )

    for m in range(M):
        ls, le = int(leaf_starts[m]), int(leaf_ends[m])
        if le - ls < 2:
            continue
        idx_m = leaf_order[ls:le]
        d_m = qm.donor_codes[idx_m]
        pres_donors, d_local, n_sub_int = np.unique(d_m, return_inverse=True, return_counts=True)
        donor_scale = None
        if donor_sf is not None:
            T_don = np.zeros(len(pres_donors), dtype=np.float64)
            np.add.at(T_don, d_local, L_cell[idx_m])
            pos_don = T_don > 1e-12
            if not np.all(pos_don):
                keep_cell = pos_don[d_local]
                idx_m = idx_m[keep_cell]
                if len(idx_m) < 2:
                    continue
                d_m = qm.donor_codes[idx_m]
                pres_donors, d_local, n_sub_int = np.unique(d_m, return_inverse=True, return_counts=True)
            sf_loc = donor_sf[pres_donors]
            donor_scale = float(np.median(sf_loc)) / sf_loc
        n_pres = len(pres_donors)
        if n_pres < q + 2:
            continue
        n_sub = n_sub_int.astype(np.float64)

        U0_raw, s0_raw, _ = np.linalg.svd(X0[pres_donors], full_matrices=False)
        r0_raw = int(np.sum(s0_raw > (1e-10 * float(s0_raw[0]) if len(s0_raw) > 0 else 0.0)))
        if n_pres - r0_raw - q < 1:
            continue

        # Exact streamed sparse sufficient statistics (ZERO dense n_m x G allocation!)
        Z_m = Z[idx_m].astype(np.float64, copy=False)
        R_bar, ss_within = _stream_leaf_sufficient_stats(
            X_expr, idx_m, Z_m, d_local, n_pres, n_sub, donor_scale=donor_scale
        )

        # Contrast-blind Gauss-Markov WLS precision weights w_d = 1 / (bio_ratio + 1 / n_prec_d).
        # For exposure-normalized matrices, technical variance scales with donor_scale / n_d,
        # so effective sample precision is n_prec = n_sub / donor_scale (reduces identically
        # to n_sub when donor_scale is None or depths are equal).
        n_prec = (n_sub / donor_scale) if donor_scale is not None else n_sub
        n_cells_m = len(idx_m)
        if n_cells_m > n_pres:
            # Expected mean of donor_scale across within-donor cells scales ss_within by mean(donor_scale)
            scale_mean = float(np.sum(n_sub * donor_scale) / float(n_cells_m)) if donor_scale is not None else 1.0
            sum_s2_w = (ss_within / max(scale_mean, 1e-12)) / float(n_cells_m - n_pres)
            sw0 = np.sqrt(n_prec)
            X0_0 = X0[pres_donors] * sw0[:, None]
            U0_0, s0_0, _ = np.linalg.svd(X0_0, full_matrices=False)
            r0_0 = int(np.sum(s0_0 > (1e-10 * float(s0_0[0]) if len(s0_0) > 0 else 0.0)))
            Q0_0 = U0_0[:, :r0_0]
            R_w0 = R_bar * sw0[:, None]
            R_n0 = R_w0 - Q0_0 @ (Q0_0.T @ R_w0)
            ss_n0 = float(np.sum(R_n0 * R_n0))
            df_n0 = max(float(n_pres - r0_0), 1.0)
            tr_n_proj = max(float(np.sum(n_prec)) - float(np.sum((sw0[:, None] * Q0_0) ** 2)), 1.0)
            bio_ratio = max((ss_n0 - df_n0 * sum_s2_w) / max(tr_n_proj * max(sum_s2_w, 1e-12), 1e-12), 0.0)
        else:
            bio_ratio = 0.0
        w_sub = 1.0 / (bio_ratio + 1.0 / n_prec)
        w_sub /= max(float(np.mean(w_sub)), 1e-12)
        sw = np.sqrt(w_sub)

        X0_sub = X0[pres_donors] * sw[:, None]
        U0, s0_sv, _ = np.linalg.svd(X0_sub, full_matrices=False)
        tol_sv = 1e-10 * (float(s0_sv[0]) if len(s0_sv) > 0 else 0.0)
        r0 = int(np.sum(s0_sv > tol_sv))
        df_m = float(n_pres - r0 - q)
        if df_m < 1.0:
            continue

        Q0 = U0[:, :r0]
        Xp_sub = Xp_obs[pres_donors] * sw[:, None]  # (n_pres, q)
        Xp_orth = Xp_sub - Q0 @ (Q0.T @ Xp_sub)
        Ux, sx, _ = np.linalg.svd(Xp_orth, full_matrices=False)
        if len(sx) < q or float(sx[-1]) < 1e-8:
            continue
        U_xp = Ux[:, :q]  # (n_pres, q) orthonormal contrast basis in span(Q0)^perp!

        R_w = R_bar * sw[:, None]
        R_tilde = R_w - Q0 @ (Q0.T @ R_w)
        G_sub = R_tilde @ R_tilde.T  # (n_pres, n_pres) — computed locally and discarded right after null draws!

        # Helper to compute exact (cluster-robust when has_blocks) Chung-Romano HC2 leaf F-stat for a basis U (n_pres, q)
        diag_G = np.diag(G_sub)
        h0_d = np.sum(Q0 * Q0, axis=1)
        ss_tot = max(float(np.trace(G_sub)), 1e-12)

        # Exact homoscedastic Bell-McCaffrey (2002) Satterthwaite df (om_n = 1)
        om_n = np.ones(n_pres, dtype=np.float64)
        if has_blocks:
            _, b_loc = np.unique(blk_inv_all[pres_donors], return_inverse=True)
            n_bl = int(b_loc.max()) + 1
            G_loc = np.zeros((n_bl, n_pres), dtype=np.float64)
            G_loc[b_loc, np.arange(n_pres)] = 1.0
        else:
            G_loc = None

        # Strictly contrast-blind Srivastava (2005) unbiased effective gene rank p_eff for Box-Satterthwaite F-tail pivot
        df0_m = float(n_pres - r0)
        if df0_m >= 2.0:
            tr1 = float(np.trace(G_sub))
            tr2 = float(np.sum(G_sub * G_sub))
            a1 = tr1 / df0_m
            a2 = max(tr2 - (tr1 * tr1) / df0_m, 0.0) / ((df0_m - 1.0) * (df0_m + 2.0))
            p_eff_m = float(np.clip((a1 * a1) / max(a2, 1e-30), 1.0, float(G))) if a1 > 1e-30 else 1.0
        else:
            p_eff_m = 1.0

        def _hc2_stat_from_U(U_mat: np.ndarray) -> tuple[float, float, float]:
            # U_mat: (n_pres, q) orthonormal
            GU = G_sub @ U_mat  # (n_pres, q)
            ss_c = max(float(np.sum(U_mat * GU)), 0.0)
            h_p = np.sum(U_mat * U_mat, axis=1)
            h_f = h0_d + h_p
            if G_loc is not None:
                # Cluster-summed HC2 with contrast-space Rayleigh-quotient block leverage (capped at 0.90)
                # and exact Pustejovsky-Tipton (2018) / Bell-McCaffrey (2002) Satterthwaite df_BM = tr(G)^2 / tr(G^2).
                UG = U_mat.T @ G_sub
                UtGU = UG @ U_mat
                E_sub = G_sub - U_mat @ UG - GU @ U_mat.T + (U_mat @ UtGU) @ U_mat.T
                v_sum = 0.0
                inv_sq_caps = np.zeros((G_loc.shape[0], q), dtype=np.float64)
                has_any_blk = False
                max_h_blk = 0.0
                for j_q in range(q):
                    act_j, W_a, h_a = _block_contrast_leverage_ortho(G_loc, Q0, U_mat, j_col=j_q)
                    if len(h_a) == 0:
                        continue
                    has_any_blk = True
                    max_h_blk = max(max_h_blk, float(np.max(h_a)))
                    h_cap = np.minimum(h_a, 0.90)
                    inv_1mh = 1.0 / (1.0 - h_cap)
                    inv_sq_caps[act_j, j_q] = np.sqrt(inv_1mh)
                    diag_w = np.sum((W_a @ E_sub) * W_a, axis=1)
                    v_sum += float(np.sum(np.maximum(diag_w, 0.0) * inv_1mh))
                if v_sum > 0.0:
                    v_eff = max(v_sum, 1e-12 * ss_tot)
                else:
                    v_eff = max((ss_tot - ss_c) * float(q) / df_m, 1e-12 * ss_tot)
                if has_any_blk:
                    Q_full = np.hstack([Q0, U_mat]) if r0 > 0 else U_mat
                    L_all = U_mat * inv_sq_caps[b_loc]  # (n_pres, q)
                    if q == 1:
                        ell_v = L_all[:, 0]
                        QL_b = G_loc @ (Q_full * ell_v[:, None])  # (n_bl, r0+1)
                        s_g = G_loc @ (ell_v * ell_v)
                        q_g = np.sum(QL_b * QL_b, axis=1)
                        tr_bm = float(np.sum(np.maximum(s_g - q_g, 0.0)))
                        FQ = QL_b.T @ QL_b
                        tr2_bm = float(np.sum(s_g * (s_g - 2.0 * q_g)) + np.sum(FQ * FQ))
                    else:
                        tr_l2 = 0.0
                        tr_s2 = 0.0
                        tr_sq = 0.0
                        FQ = np.zeros((r0 + q, r0 + q), dtype=np.float64)
                        for g_i in range(G_loc.shape[0]):
                            if not np.any(inv_sq_caps[g_i] > 0.0):
                                continue
                            idx_g = b_loc == g_i
                            Lg = L_all[idx_g]
                            Sg = Lg.T @ Lg
                            QLg = Q_full[idx_g].T @ Lg
                            tr_l2 += float(np.trace(Sg))
                            tr_s2 += float(np.sum(Sg * Sg))
                            tr_sq += float(np.sum(Sg * (QLg.T @ QLg)))
                            FQ += QLg @ QLg.T
                        tr_bm = max(tr_l2 - float(np.trace(FQ)), 0.0)
                        tr2_bm = tr_s2 - 2.0 * tr_sq + float(np.sum(FQ * FQ))
                    df_den_l = float(np.clip((tr_bm * tr_bm) / max(tr2_bm, 1e-30), 1.0, df_m))
                    hc2_ok_l = max_h_blk < (1.0 - 1e-4)
                else:
                    df_den_l = 1.0
                    hc2_ok_l = False
            else:
                act_u = h_p > 1e-12
                good_h = bool(np.any(act_u)) and (float(np.max(h_f[act_u])) < 1.0 - 1e-4)
                if good_h:
                    # Exact e_d^2 = ||R_tilde_d - U_d (U^T R_tilde)||^2
                    UtGU = U_mat.T @ GU  # (q, q)
                    e2_d = np.maximum(
                        diag_G - 2.0 * np.sum(U_mat * GU, axis=1) + np.sum((U_mat @ UtGU) * U_mat, axis=1),
                        0.0,
                    )
                    d_w = np.where(act_u, h_p / np.maximum(1.0 - h_f, 1e-4), 0.0)
                    v_eff = max(float(np.sum(d_w * e2_d)), 1e-12 * ss_tot)
                    df_den_l = float(_satterthwaite_df_unblocked(Q0, h0_d, U_mat[None, :, :], d_w[None, :], om_n, df_m)[0])
                    hc2_ok_l = True
                else:
                    v_eff = max((ss_tot - ss_c) * float(q) / df_m, 1e-12 * ss_tot)
                    df_den_l = 1.0
                    hc2_ok_l = False
            return ss_c / v_eff, ss_c, df_den_l, hc2_ok_l

        F_m, ss_cond, df_den_obs, hc2_ok_obs = _hc2_stat_from_U(U_xp)
        d1_m = float(q) * p_eff_m
        leaf_obs_F[m] = F_m
        leaf_obs_T[m] = float(-f_dist.logsf(max(F_m, 0.0), d1_m, df_den_obs * p_eff_m))
        leaf_shift_mag[m] = math.sqrt(ss_cond / max(float(G), 1.0))
        active_leaves.append(m)

        # Leaf-local permutation support routing: HC2-identifiable leaves (hc2_ok_obs) with
        # fewer than 32 exact local stratified permutations route to donor-coupled orthogonal
        # rotation on the identical Srivastava F-tail scale. Leaves where HC2 is unidentifiable
        # (singleton contrast arm/block) remain on exact permutations.
        if use_perm:
            b_leaf = count_exact_permutations(
                x_target_for_perm[pres_donors],
                batch_strata[pres_donors] if batch_strata is not None else None,
                target_is_categorical,
                sample_blocks=blk_inv_all[pres_donors] if has_blocks else None,
            )
            use_perm_m = (not hc2_ok_obs) or (b_leaf >= 32)
        else:
            use_perm_m = False
        if (not use_perm_m) and (rot_mat is None) and (rot_blk_units is None):
            if has_blocks:
                rot_blk_units = rng.standard_normal((B_eff, n_blks_all, q))
                rot_samp_raw = rng.standard_normal((B_eff, D, q))
            else:
                rot_mat = rng.standard_normal((B_eff, D, q))

        # Evaluate all B_eff null draws INSIDE the leaf loop (zero stored M x D x D Grams!)
        if q == 1 and not has_blocks:
            # Fast vectorized path for standard 1-DoF unblocked leaves!
            if use_perm_m:
                Z_b = perm_Xp[:, pres_donors, 0] * sw[None, :]
            else:
                Z_b = rot_mat[:, pres_donors, 0]
            Z_o = Z_b - (Z_b @ Q0) @ Q0.T
            nrm = np.linalg.norm(Z_o, axis=1)
            valid_b = nrm > 1e-8
            if use_perm_m and hc2_ok_obs and np.any(valid_b):
                # Exclude global permutation draws whose local contrast coincides with +/- U_xp
                # (exact local analogue of the global permutation generator's identity exclusion).
                v_idx = np.flatnonzero(valid_b)
                U_tmp = Z_o[v_idx] / nrm[v_idx, None]
                coinc = np.abs(U_tmp @ U_xp[:, 0]) >= (1.0 - 1e-10)
                valid_b[v_idx[coinc]] = False
            if np.any(valid_b):
                U_b = Z_o[valid_b] / nrm[valid_b, None]
                GU_b = U_b @ G_sub
                ss_c_b = np.maximum(np.sum(U_b * GU_b, axis=1), 0.0)
                u2 = U_b * U_b
                h_f_b = h0_d[None, :] + u2
                act_b = u2 > 1e-12
                good_h = np.max(np.where(act_b, h_f_b, 0.0), axis=1) < (1.0 - 1e-4)
                e2_b = np.maximum(diag_G[None, :] - 2.0 * U_b * GU_b + u2 * ss_c_b[:, None], 0.0)
                d_b = np.where(act_b, u2 / np.maximum(1.0 - h_f_b, 1e-4), 0.0)
                v_hc2_b = np.sum(d_b * e2_b, axis=1)
                v_pool_b = np.maximum(ss_tot - ss_c_b, 1e-12 * ss_tot) / df_m
                v_eff_b = np.where(good_h, np.maximum(v_hc2_b, 1e-12 * ss_tot), v_pool_b)
                F_b = ss_c_b / v_eff_b
                df_den_b = np.ones(len(U_b), dtype=np.float64)
                if np.any(good_h):
                    df_den_b[good_h] = _satterthwaite_df_unblocked(
                        Q0, h0_d, U_b[good_h, :, None], d_b[good_h], om_n, df_m
                    )
                null_T[valid_b, m] = -f_dist.logsf(np.maximum(F_b, 0.0), d1_m, df_den_b * p_eff_m)
        else:
            # General multi-DoF (q >= 2) or block-clustered HC2 null draws (identical _hc2_stat_from_U studentization)
            target_const_in_blk_m = target_const_in_blk
            if (not use_perm_m) and has_blocks and G_loc is not None:
                blk_pres = blk_inv_all[pres_donors]
                if not target_const_in_blk_m:
                    tc_pres = t_codes_all[pres_donors]
                    target_const_in_blk_m = all(len(np.unique(tc_pres[b_loc == g_i])) == 1 for g_i in range(n_bl))
                if not target_const_in_blk_m:
                    # Expression-blind between-block vs within-block energy decomposition of U_xp
                    B_sw = G_loc * sw[None, :]  # (n_bl, n_pres)
                    b_n2 = np.maximum(np.sum(B_sw * B_sw, axis=1), 1e-30)
                    proj_B_xp = (B_sw @ U_xp) / np.sqrt(b_n2)[:, None]
                    f_bet = float(np.clip(np.sum(proj_B_xp * proj_B_xp) / float(q), 0.0, 1.0))
                    f_wit = max(1.0 - f_bet, 0.0)
                    # Energy-matched scaling for genuinely mixed between/within contrasts without block fixed effects
                    scale_bet = math.sqrt(f_bet / max(float(np.sum(sw * sw)), 1e-12))
                    scale_wit = math.sqrt(f_wit / max(float(n_pres - G_loc.shape[0]), 1.0))
            for bi in range(B_eff):
                if use_perm_m:
                    Z_b = perm_Xp[bi, pres_donors, :] * sw[:, None]
                elif has_blocks and G_loc is not None:
                    if target_const_in_blk_m:
                        # Between-block contrast (including with within-block-varying nuisance covariates):
                        # pure block-level rotation weighted by sw, projected orthogonal to Q0 below.
                        Z_b = rot_blk_units[bi, blk_pres, :] * sw[:, None]
                    elif f_wit >= 1.0 - 1e-6:
                        # Pure within-block contrast (paired/longitudinal, with or without block fixed effects)
                        Z_r = rot_samp_raw[bi, pres_donors, :]
                        Z_b = Z_r - B_sw.T @ ((B_sw @ Z_r) / b_n2[:, None])
                    elif f_bet >= 1.0 - 1e-6:
                        Z_b = rot_blk_units[bi, blk_pres, :] * sw[:, None]
                    else:
                        Z_bet = rot_blk_units[bi, blk_pres, :] * sw[:, None]
                        Z_r = rot_samp_raw[bi, pres_donors, :]
                        Z_wit = Z_r - B_sw.T @ ((B_sw @ Z_r) / b_n2[:, None])
                        Z_b = scale_bet * Z_bet + scale_wit * Z_wit
                elif rot_mat is not None:
                    Z_b = rot_mat[bi, pres_donors, :]
                else:
                    Z_b = rot_samp_raw[bi, pres_donors, :]
                Z_o = Z_b - Q0 @ (Q0.T @ Z_b)
                Ub_i, sb_i, _ = np.linalg.svd(Z_o, full_matrices=False)
                if len(sb_i) >= q and float(sb_i[-1]) > 1e-8:
                    Ub_q = Ub_i[:, :q]
                    if use_perm_m and hc2_ok_obs:
                        if float(np.sum((Ub_q.T @ U_xp) ** 2)) >= float(q) - 1e-8:
                            continue
                    F_bi, _, df_den_bi, _ = _hc2_stat_from_U(Ub_q)
                    null_T[bi, m] = float(-f_dist.logsf(max(F_bi, 0.0), d1_m, df_den_bi * p_eff_m))

        # Per-gene attribution (1-DoF signed LOO+HC3 with cluster-robust block SE when block_key is set + Smyth EB moderation)
        if q == 1:
            u_xp = U_xp[:, 0]
            if float(np.dot(u_xp, Xp_orth[:, 0])) < 0.0:
                u_xp = -u_xp
            nrm_x = float(np.linalg.norm(Xp_orth[:, 0]))
            proj_g = u_xp @ R_tilde
            beta_g = proj_g / max(nrm_x, 1e-12)
            ss_tot_g = np.sum(R_tilde * R_tilde, axis=0)
            active_g = ss_tot_g > 1e-12
            if np.any(active_g):
                ss_err_g = np.maximum(ss_tot_g - proj_g * proj_g, 0.0)
                s2_g = ss_err_g / df_m
                h_full = h0_d + u_xp * u_xp
                e_mat = R_tilde - np.outer(u_xp, proj_g)
                if G_loc is not None:
                    # Cluster-summed (block-level) HC3 + leave-one-block-out contrast with
                    # contrast-space Rayleigh-quotient block leverage in [0, 1]
                    _, W_act, h_g_act = _block_contrast_leverage_ortho(G_loc, Q0, u_xp[:, None], j_col=0)
                    n_act_blk = len(h_g_act)
                    estimable = (n_act_blk >= 3) and (float(np.max(h_g_act)) < 1.0 - 1e-6)
                    if estimable:
                        df_gene = max(float(n_act_blk - 2), 1.0)
                        inv_1mh_g = 1.0 / (1.0 - h_g_act)
                        delta_mat = (inv_1mh_g[:, None]) * (W_act @ e_mat)
                        s2_hc3 = np.sum(delta_mat * delta_mat, axis=0)
                        s2_eff = np.maximum(s2_g, s2_hc3)
                else:
                    estimable = float(np.max(h_full)) < 1.0 - 1e-6
                    if estimable:
                        df_gene = df_m
                        inv_1mh = 1.0 / (1.0 - h_full)
                        delta_mat = (u_xp * inv_1mh)[:, None] * e_mat
                        s2_hc3 = np.sum(delta_mat * delta_mat, axis=0)
                        s2_eff = np.maximum(s2_g, s2_hc3)
                if estimable:
                    loo_projs = proj_g[None, :] - delta_mat
                    sgn = np.sign(proj_g)
                    min_same_sign = np.min(sgn[None, :] * loo_projs, axis=0)
                    proj_rob = sgn * np.maximum(min_same_sign, 0.0)
                    valid_var = s2_eff[active_g] > 1e-12 * np.maximum(ss_tot_g[active_g], 1e-12)
                    t_g = np.zeros(G, dtype=np.float64)
                    p_g_leaf = np.ones(G, dtype=np.float64)
                    act_idx = np.where(active_g)[0][valid_var]
                    if len(act_idx) > 0:
                        # Smyth EB variance moderation (df >= 2), floored at raw s2_eff so true signals are never shrunk upward
                        if df_gene >= 2.0 and len(act_idx) >= 10:
                            s2_post, _, _, _ = smyth_eb_shrink(s2_eff[act_idx], np.full(len(act_idx), df_gene, dtype=np.float64))
                            s2_mod = np.maximum(s2_post, s2_eff[act_idx])
                        else:
                            s2_mod = s2_eff[act_idx]
                        t_g[act_idx] = proj_rob[act_idx] / np.sqrt(np.maximum(s2_mod, 1e-30))
                        p_g_leaf[act_idx] = np.clip(2.0 * student_t.sf(np.abs(t_g[act_idx]), df=df_gene), 1e-300, 1.0)
                    gene_leaf_pvals.append(p_g_leaf)
                    abs_t = np.abs(t_g)
                    upd = (p_g_leaf < gene_best_p) | ((p_g_leaf == gene_best_p) & (abs_t > gene_best_abs))
                    gene_best_p[upd] = p_g_leaf[upd]
                    gene_best_abs[upd] = abs_t[upd]
                    gene_best_t[upd] = t_g[upd]
                    gene_best_lfc[upd] = beta_g[upd]

    # Exact pooled empirical p-values + plain unweighted BH q-values across active leaves
    leaf_pval = np.ones(M, dtype=np.float64)
    leaf_fdr = np.ones(M, dtype=np.float64)
    if len(active_leaves) > 0:
        act_arr = np.array(active_leaves, dtype=np.int64)
        p_act = _empirical_pvals_pooled(leaf_obs_T[act_arr], null_T[:, act_arr])
        leaf_pval[act_arr] = p_act
        leaf_fdr[act_arr] = weighted_bh_qvals(p_act)

    leaf_sig = leaf_fdr <= alpha
    leaf_score = -np.log10(np.clip(leaf_pval, 1e-16, 1.0))

    proj_mat = np.column_stack([leaf_score, leaf_shift_mag])
    cell_proj = project_leaf_values_streaming(Z, qm, proj_mat, device=device)
    cell_score = cell_proj[:, 0]
    cell_shift_mag = cell_proj[:, 1]
    cell_fdr = np.clip(leaf_fdr[qm.cell_leaf_hard], 0.0, 1.0)
    cell_sig = cell_fdr <= alpha

    if len(gene_leaf_pvals) > 0:
        P_mat = np.vstack(gene_leaf_pvals)
        n_l = P_mat.shape[0]
        P_sorted = np.sort(P_mat, axis=0)
        ranks = np.arange(1, n_l + 1, dtype=np.float64)[:, None]
        gene_pval = np.clip(np.min((n_l / ranks) * P_sorted, axis=0), 1e-300, 1.0)
        gene_fdr = weighted_bh_qvals(gene_pval)
    else:
        gene_pval = np.ones(G, dtype=np.float64)
        gene_fdr = np.ones(G, dtype=np.float64)

    return IntrinsicShiftResult(
        leaf_f_stat=leaf_obs_F,
        leaf_pval=leaf_pval,
        leaf_fdr=leaf_fdr,
        leaf_sig=leaf_sig,
        leaf_shift_mag=leaf_shift_mag,
        cell_score=cell_score,
        cell_fdr=cell_fdr,
        cell_sig=cell_sig,
        cell_shift_mag=cell_shift_mag,
        gene_tstat=gene_best_t,
        gene_lfc=gene_best_lfc,
        gene_pval=gene_pval,
        gene_fdr=gene_fdr,
        q_star=float(alpha),
        calibration_regime=regime,
        exposure_norm_applied=bool(exposure_norm_applied),
    )
