"""Dual-Regime Exchangeable Calibration, Correlated-Noise SURE Witness, and Exact BH."""
from __future__ import annotations
import itertools
import math
import numpy as np
import scipy.sparse as sp
from scipy.stats import t as student_t, f as f_dist
from .glmm import NullOnlyFit, laplace_score_newton, smyth_eb_shrink
from .gauge import stage2_asymmetric_eb_gauge_batch, _cauchy_mode_batch, _multivariate_cauchy_mode_batch


def _encode_target_rows(x_target: np.ndarray) -> np.ndarray:
    """Encode 1D or 2D categorical target rows into integer level codes."""
    arr = np.asarray(x_target, dtype=np.float64)
    if arr.ndim == 1:
        _, inv = np.unique(np.round(arr, 6), return_inverse=True)
        return inv.astype(np.int64)
    keys = [tuple(np.round(arr[i], 6)) for i in range(arr.shape[0])]
    ka = np.empty(len(keys), dtype=object)
    ka[:] = keys
    _, inv = np.unique(ka, return_inverse=True)
    return inv.astype(np.int64)


def _block_permutation_plan(
    x_target: np.ndarray,
    batch_strata: np.ndarray | None,
    sample_blocks: np.ndarray | None,
) -> tuple[str, list[np.ndarray], np.ndarray]:
    """
    Determine exact exchangeable permutation units respecting optional sample_blocks (e.g. patient_id):
      - No blocks: permute samples within each batch stratum ('sample').
      - Target constant within every block (between-block contrast, e.g. disease with repeated biopsies):
        permute whole blocks within block-level strata ('between_block') if strata are also constant within blocks.
      - Target varies within blocks (within-block contrast, e.g. paired biopsies per patient):
        permute samples strictly within each block ('within_block').
    Returns (mode, unit_groups, blk_inv_or_range).
    """
    D = x_target.shape[0]
    t_codes = _encode_target_rows(x_target)
    if sample_blocks is None:
        if batch_strata is None:
            return "none", [], np.arange(D, dtype=np.int64)
        groups = [np.where(batch_strata == s)[0] for s in np.unique(batch_strata)]
        return "sample", groups, np.arange(D, dtype=np.int64)

    _, blk_inv = np.unique(np.asarray(sample_blocks), return_inverse=True)
    n_blks = int(blk_inv.max()) + 1
    blk_members = [np.where(blk_inv == g)[0] for g in range(n_blks)]
    const_in_blk = all(len(np.unique(t_codes[idx])) == 1 for idx in blk_members)
    if const_in_blk:
        if batch_strata is None:
            return "none", [], blk_inv
        # Check whether batch_strata is constant within every block
        if not all(len(np.unique(batch_strata[idx])) == 1 for idx in blk_members):
            return "none", [], blk_inv
        blk_strata = np.array([int(batch_strata[idx[0]]) for idx in blk_members], dtype=np.int64)
        groups = [np.where(blk_strata == s)[0] for s in np.unique(blk_strata)]
        return "between_block", groups, blk_inv
    else:
        # Target varies within blocks: if batch_strata exists, stratify within (block, stratum)
        if batch_strata is None:
            return "none", [], blk_inv
        keys = [(int(blk_inv[d]), int(batch_strata[d])) for d in range(D)]
        ka = np.empty(D, dtype=object); ka[:] = keys
        _, g_inv = np.unique(ka, return_inverse=True)
        groups = [np.where(g_inv == g)[0] for g in range(int(g_inv.max()) + 1)]
        return "within_block", groups, blk_inv


def count_exact_permutations(
    x_target: np.ndarray,
    batch_strata: np.ndarray | None,
    target_is_categorical: bool,
    sample_blocks: np.ndarray | None = None,
) -> int:
    """Count distinct exact stratified permutations (capped at 100,000); respects sample_blocks."""
    if not target_is_categorical or batch_strata is None:
        return 0
    mode, groups, blk_inv = _block_permutation_plan(x_target, batch_strata, sample_blocks)
    if mode == "none" or len(groups) == 0:
        return 0
    t_codes = _encode_target_rows(x_target)
    if mode == "between_block":
        n_blks = int(blk_inv.max()) + 1
        unit_codes = np.array([int(t_codes[np.where(blk_inv == g)[0][0]]) for g in range(n_blks)], dtype=np.int64)
    else:
        unit_codes = t_codes

    total = 1
    for grp in groups:
        xs = unit_codes[grp]
        _, counts = np.unique(xs, return_counts=True)
        if len(counts) <= 1:
            continue
        num = math.factorial(len(xs))
        den = 1
        for c in counts:
            den *= math.factorial(int(c))
        total *= num // den
        if total > 100000:
            return 100000
    return total


def _unique_multiset_perms(vals_codes: np.ndarray):
    """Yield all distinct permutations of a 1D integer code array in deterministic lexicographic order."""
    uniq, counts = np.unique(vals_codes, return_counts=True)
    n = len(vals_codes)
    if len(uniq) <= 1:
        yield tuple(vals_codes.tolist())
        return
    if len(uniq) == 2:
        u0, u1 = int(uniq[0]), int(uniq[1])
        c1 = int(counts[1])
        for idxs in itertools.combinations(range(n), c1):
            arr = [u0] * n
            for idx in idxs:
                arr[idx] = u1
            yield tuple(arr)
        return
    rem = {int(u): int(c) for u, c in zip(uniq, counts)}
    keys_sorted = sorted(rem.keys())
    buf = [0] * n

    def _rec(pos: int):
        if pos == n:
            yield tuple(buf)
            return
        for k in keys_sorted:
            if rem[k] > 0:
                rem[k] -= 1
                buf[pos] = k
                yield from _rec(pos + 1)
                rem[k] += 1

    yield from _rec(0)


def generate_stratified_permutations(
    x_target: np.ndarray,
    batch_strata: np.ndarray,
    B_target: int,
    rng: np.random.Generator,
    sample_blocks: np.ndarray | None = None,
    exact_enum_cap: int = 0,
) -> np.ndarray:
    """
    Generate distinct non-trivial stratified permutations of x_target (1D or 2D).
    When the complete stratified permutation space has size <= exact_enum_cap, enumerates every
    distinct non-trivial permutation deterministically (zero Monte Carlo variance across seeds).
    """
    arr = np.asarray(x_target, dtype=np.float64)
    is_1d = arr.ndim == 1
    X2 = arr[:, None] if is_1d else arr
    D, q = X2.shape
    mode, groups, blk_inv = _block_permutation_plan(x_target, batch_strata, sample_blocks)

    if mode == "between_block":
        n_blks = int(blk_inv.max()) + 1
        blk_first = np.array([np.where(blk_inv == g)[0][0] for g in range(n_blks)], dtype=np.int64)
        U_base = X2[blk_first]  # (n_blks, q)
    else:
        U_base = X2

    obs_key = tuple(np.round(U_base.ravel(), 6).tolist())
    seen: set[tuple] = {obs_key}
    if is_1d:
        # Also exclude exact global negation for 1-DoF symmetric binary contrasts
        c_u = U_base[:, 0] - np.mean(U_base[:, 0])
        seen.add(tuple(np.round((-c_u + np.mean(U_base[:, 0])).ravel(), 6).tolist()))

    if exact_enum_cap > 0 and mode != "none" and len(groups) > 0:
        b_exact = count_exact_permutations(x_target, batch_strata, True, sample_blocks=sample_blocks)
        if 0 < b_exact <= exact_enum_cap:
            t_codes = _encode_target_rows(U_base)
            code_to_row: dict[int, np.ndarray] = {}
            for idx_u, cd in enumerate(t_codes):
                icd = int(cd)
                if icd not in code_to_row:
                    code_to_row[icd] = U_base[idx_u].copy()
            per_grp_lists = [list(_unique_multiset_perms(t_codes[grp])) for grp in groups]
            plist_ex: list[np.ndarray] = []
            for combo in itertools.product(*per_grp_lists):
                Up = U_base.copy()
                for grp, perm_codes in zip(groups, combo):
                    for pos_j, cd in enumerate(perm_codes):
                        Up[grp[pos_j]] = code_to_row[cd]
                key = tuple(np.round(Up.ravel(), 6).tolist())
                if key not in seen:
                    seen.add(key)
                    Xp_draw = Up[blk_inv] if mode == "between_block" else Up
                    plist_ex.append(Xp_draw[:, 0] if is_1d else Xp_draw)
            if len(plist_ex) > 0:
                return np.stack(plist_ex, axis=0)

    plist: list[np.ndarray] = []
    for _ in range(max(B_target * 25, 2000)):
        Up = U_base.copy()
        for grp in groups:
            if len(grp) > 1:
                Up[grp] = U_base[rng.permutation(grp)]
        key = tuple(np.round(Up.ravel(), 6).tolist())
        if key not in seen:
            seen.add(key)
            Xp_draw = Up[blk_inv] if mode == "between_block" else Up
            plist.append(Xp_draw[:, 0] if is_1d else Xp_draw)
            if len(plist) >= B_target:
                break
    if len(plist) == 0:
        for _ in range(B_target):
            Up = U_base.copy()
            for grp in groups:
                if len(grp) > 1:
                    Up[grp] = U_base[rng.permutation(grp)]
            Xp_draw = Up[blk_inv] if mode == "between_block" else Up
            plist.append(Xp_draw[:, 0] if is_1d else Xp_draw)
    return np.stack(plist, axis=0)


def weighted_bh_qvals(pvals: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (standard plain BH when weights=None)."""
    p = np.clip(np.asarray(pvals, dtype=np.float64), 0.0, 1.0)
    M = len(p)
    if M == 0:
        return np.array([], dtype=np.float64)
    if weights is not None:
        w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
        w = w * (M / float(np.sum(w)))
        p_eff = np.clip(p / w, 0.0, 1.0)
    else:
        p_eff = p
    order = np.argsort(p_eff, kind="mergesort")
    ranks = np.arange(1, M + 1, dtype=np.float64)
    q_sorted = np.minimum.accumulate((p_eff[order] * M / ranks)[::-1])[::-1]
    q = np.empty(M, dtype=np.float64)
    q[order] = np.clip(q_sorted, 0.0, 1.0)
    return q


def grenander_lfdr(pvals: np.ndarray) -> np.ndarray:
    """
    Monotone Grenander local FDR estimator from the least concave majorant (LCM) of the empirical
    p-value CDF: lfdr_m = min(1, 1 / f_G(p_m)), where f_G is the left derivative of the LCM.
    Strictly alpha-independent and monotone; by concavity of the LCM, f_G(p_(k)) <= F_LCM(p_(k)) / p_(k)
    = 1 / q_(k)^BH, so lfdr_m >= q_m^BH for every leaf m (guaranteeing zero global-null FWER inflation
    under any convex cell-level posterior projection sum_m P_im * lfdr_m).
    """
    raw = np.asarray(pvals, dtype=np.float64)
    p = np.where(np.isfinite(raw), np.clip(raw, 0.0, 1.0), 1.0)
    M = len(p)
    if M == 0:
        return np.array([], dtype=np.float64)
    if M == 1:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    xs = [0.0]
    ys = [0.0]
    i = 0
    while i < M:
        j = i + 1
        while j < M and ps[j] == ps[i]:
            j += 1
        x_cur = float(ps[i])
        y_cur = float(j) / float(M)
        if x_cur > 0.0:
            while len(xs) >= 2 and (ys[-1] - ys[-2]) * (x_cur - xs[-1]) <= (y_cur - ys[-1]) * (xs[-1] - xs[-2]):
                xs.pop()
                ys.pop()
            xs.append(x_cur)
            ys.append(y_cur)
        else:
            ys[0] = y_cur
        i = j
    if xs[-1] < 1.0:
        while len(xs) >= 2 and (ys[-1] - ys[-2]) * (1.0 - xs[-1]) <= (1.0 - ys[-1]) * (xs[-1] - xs[-2]):
            xs.pop()
            ys.pop()
        xs.append(1.0)
        ys.append(1.0)

    lfdr_s = np.empty(M, dtype=np.float64)
    seg = 0
    n_seg = len(xs) - 1
    for k in range(M):
        pk = ps[k]
        if pk <= 0.0:
            lfdr_s[k] = 0.0
            continue
        while seg < n_seg - 1 and pk > xs[seg + 1]:
            seg += 1
        slope = (ys[seg + 1] - ys[seg]) / max(xs[seg + 1] - xs[seg], 1e-30)
        lfdr_s[k] = min(1.0, 1.0 / max(slope, 1e-30))
    out = np.empty(M, dtype=np.float64)
    out[order] = np.clip(lfdr_s, 0.0, 1.0)
    return out


def _empirical_pvals_pooled(obs_vals: np.ndarray, null_mat: np.ndarray) -> np.ndarray:
    """
    Exact Phipson-Smyth pooled empirical p-values with IEEE-754 tie tolerance (1e-12):
      p_m = (1 + #{T_null >= T_obs - 1e-12}) / (1 + B * M)
    Strictly alpha-independent and monotone.
    """
    raw_pool = np.asarray(null_mat, dtype=np.float64).ravel()
    pool = np.sort(raw_pool[~np.isnan(raw_pool)])
    n_pool = len(pool)
    if n_pool == 0:
        return np.ones_like(obs_vals, dtype=np.float64)
    idx = np.searchsorted(pool, obs_vals - 1e-12, side="left")
    exceed = n_pool - idx
    p = (1.0 + exceed.astype(np.float64)) / (1.0 + float(n_pool))
    return np.clip(p, 0.0, 1.0)


def correlated_sure_witness_batch(
    beta_mat: np.ndarray,      # (B, M)
    se_mat: np.ndarray,        # (B, M)
    Psi_mat: np.ndarray,       # (B, n_units, M) exact donor/block sandwich score contributions
    eigvals_L: np.ndarray,     # (M,)
    eigvecs_L: np.ndarray,     # (M, M)
    tau_cap: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Correlated-Noise SURE Spectral Witness across a block of B draws simultaneously.
    Preserves EB dispersion scaling under spatial smoothing:
      se_s = se_eb * sqrt(var_sandwich_smoothed / var_sandwich_raw).
    """
    B, M = beta_mat.shape
    if M <= 2 or tau_cap <= 1e-6:
        t_raw = np.abs(beta_mat / np.maximum(se_mat, 1e-12))
        return np.zeros(B, dtype=np.float64), beta_mat.copy(), se_mat.copy(), t_raw

    pos_mu = eigvals_L[eigvals_L > 1e-8]
    if len(pos_mu) == 0:
        t_raw = np.abs(beta_mat / np.maximum(se_mat, 1e-12))
        return np.zeros(B, dtype=np.float64), beta_mat.copy(), se_mat.copy(), t_raw

    lam_min = min(0.05 / float(np.max(pos_mu)), 0.1 * tau_cap)
    lam_grid = np.concatenate([[0.0], np.geomspace(max(lam_min, 1e-4), max(tau_cap, 2e-4), 15)])

    beta_u = beta_mat @ eigvecs_L
    inv_se2 = 1.0 / np.maximum(se_mat * se_mat, 1e-12)
    Psi_u = np.einsum("bdm,mk->bdk", Psi_mat, eigvecs_L, optimize=True)
    # Exact non-commuting trace tr(D_se^{-2} H_lam Sigma) = sum_k h_k * sum_d (Psi D_se^{-2} V)_{dk} (Psi V)_{dk}
    Psi_w2u = np.einsum("bdm,mk->bdk", Psi_mat * inv_se2[:, None, :], eigvecs_L, optimize=True)
    cross_ev = np.sum(Psi_w2u * Psi_u, axis=1)  # (B, M)

    best_sure = np.full(B, np.inf, dtype=np.float64)
    best_lam = np.zeros(B, dtype=np.float64)
    best_beta = beta_mat.copy()

    for lam in lam_grid:
        h_ev = 1.0 / (1.0 + lam * eigvals_L)
        b_s = (beta_u * h_ev[None, :]) @ eigvecs_L.T
        diff = b_s - beta_mat
        rss = np.sum((diff * diff) * inv_se2, axis=1)
        cov_tr = cross_ev @ h_ev
        sure = rss + 2.0 * cov_tr
        imp = sure < best_sure
        if np.any(imp):
            best_sure[imp] = sure[imp]
            best_lam[imp] = lam
            best_beta[imp] = b_s[imp]

    # Hoist Psi_s O(B D M^2) projection out of the lam loop (evaluate once per draw at its final best_lam)
    best_se = se_mat.copy()
    nz_lam = best_lam > 0.0
    if np.any(nz_lam):
        var_raw = np.maximum(np.sum(Psi_mat[nz_lam] * Psi_mat[nz_lam], axis=1), 1e-12)
        h_best = 1.0 / (1.0 + best_lam[nz_lam, None] * eigvals_L[None, :])  # (Bn, M)
        Psi_s = np.einsum("bdk,mk->bdm", Psi_u[nz_lam] * h_best[:, None, :], eigvecs_L, optimize=True)
        var_s = np.sum(Psi_s * Psi_s, axis=1)
        ratio = np.sqrt(np.maximum(var_s, 1e-12) / var_raw)
        best_se[nz_lam] = se_mat[nz_lam] * ratio

    t_sure = np.abs(best_beta / np.maximum(best_se, 1e-12))
    return best_lam, best_beta, best_se, t_sure


def _as_block_csr(G_mat):
    """Convert a dense or sparse (n_units, D) block-incidence matrix to CSR for O(D * M) aggregation."""
    return G_mat if sp.isspmatrix_csr(G_mat) else sp.csr_matrix(G_mat, dtype=np.float64)


def _trace_k_c0_sq(
    Wd: np.ndarray,            # (D, M)
    X0: np.ndarray,            # (D, P0)
    X0W0X0_inv: np.ndarray,    # (M, P0, P0)
    X0_pairs: np.ndarray | None = None,
) -> np.ndarray:
    """Compute tr((K (X0^T diag(Wd) X0))^2) for every leaf m in [0, M) without forming (D, D) matrices."""
    _, M = Wd.shape
    P0 = X0.shape[1]
    if P0 == 0:
        return np.zeros(M, dtype=np.float64)
    if X0_pairs is not None:
        C0 = (Wd.T @ X0_pairs).reshape(M, P0, P0)
        KC0 = np.matmul(X0W0X0_inv, C0)
        return np.sum(KC0 * np.swapaxes(KC0, 1, 2), axis=(1, 2))
    out = np.empty(M, dtype=np.float64)
    for m in range(M):
        c_m = (X0 * Wd[:, m : m + 1]).T @ X0
        kc_m = X0W0X0_inv[m] @ c_m
        out[m] = float(np.sum(kc_m * kc_m.T))
    return out


def _bell_mccaffrey_df_wls_1dof(
    W0: np.ndarray,            # (D, M)
    x_orth: np.ndarray,        # (Bb, D, M)
    X0: np.ndarray,            # (D, P0)
    X0W0X0_inv: np.ndarray,    # (M, P0, P0)
    info: np.ndarray,          # (Bb, M)
    h0_raw: np.ndarray,        # (D, M)
    w_hc: np.ndarray,          # (Bb, D, M)
    inv_1mh: np.ndarray,       # (Bb, D, M)
    df_cap: float,
    X0_pairs: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Bell-McCaffrey (2002) Satterthwaite df_BM = tr(G)^2 / tr(G^2) for unblocked 1-DoF HC2."""
    Bb, _, M = w_hc.shape
    d_val = w_hc * inv_1mh
    h_raw = np.clip(h0_raw[None, :, :] + w_hc, 0.0, 1.0)
    tr_g = np.sum(d_val * (1.0 - h_raw), axis=1)  # (Bb, M)
    df_bm = np.empty((Bb, M), dtype=np.float64)
    for bi in range(Bb):
        d_b = d_val[bi]
        wd_b = W0 * d_b
        tr_c0 = _trace_k_c0_sq(wd_b, X0, X0W0X0_inv, X0_pairs=X0_pairs)
        v0 = (wd_b * x_orth[bi]).T @ X0 / np.sqrt(info[bi])[:, None]  # (M, P0)
        kv0 = np.matmul(X0W0X0_inv, v0[:, :, None])[:, :, 0]
        v0kv0 = np.sum(v0 * kv0, axis=1)
        tu = np.sum(d_b * w_hc[bi], axis=0) ** 2
        tr2_g = np.sum(d_b * d_b * (1.0 - 2.0 * h_raw[bi]), axis=0) + tr_c0 + 2.0 * v0kv0 + tu
        df_bm[bi] = np.clip((tr_g[bi] * tr_g[bi]) / np.maximum(tr2_g, 1e-30), 1.0, df_cap)
    return df_bm


def _bell_mccaffrey_df_wls_omnibus(
    W0: np.ndarray,            # (D, M)
    Xp_orth: np.ndarray,       # (Bb, D, q, M)
    X0: np.ndarray,            # (D, P0)
    X0W0X0_inv: np.ndarray,    # (M, P0, P0)
    Info_inv: np.ndarray,      # (Bb, M, q, q)
    h0_raw: np.ndarray,        # (D, M)
    h_p: np.ndarray,           # (Bb, D, M)
    inv_1mh: np.ndarray,       # (Bb, D, M)
    df_cap: float,
    X0_pairs: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Bell-McCaffrey (2002) Satterthwaite df_BM = tr(G)^2 / tr(G^2) for unblocked q-DoF HC2."""
    Bb, _, n_q, M = Xp_orth.shape
    P0 = X0.shape[1]
    d_val = h_p * inv_1mh
    h_raw = np.clip(h0_raw[None, :, :] + h_p, 0.0, 1.0)
    tr_g = np.sum(d_val * (1.0 - h_raw), axis=1)
    df_bm = np.empty((Bb, M), dtype=np.float64)
    for bi in range(Bb):
        d_b = d_val[bi]
        wd_b = W0 * d_b
        xp_b = Xp_orth[bi]
        tr_c0 = _trace_k_c0_sq(wd_b, X0, X0W0X0_inv, X0_pairs=X0_pairs)
        C01 = np.empty((M, P0, n_q), dtype=np.float64)
        for jq in range(n_q):
            C01[:, :, jq] = (wd_b * xp_b[:, jq, :]).T @ X0
        KC01 = np.matmul(X0W0X0_inv, C01)
        C01I = np.matmul(C01, Info_inv[bi])
        tr_01 = np.sum(KC01 * C01I, axis=(1, 2))
        C1 = np.empty((M, n_q, n_q), dtype=np.float64)
        for jq in range(n_q):
            wd_j = wd_b * xp_b[:, jq, :]
            for kq in range(jq, n_q):
                val = np.sum(wd_j * xp_b[:, kq, :], axis=0)
                C1[:, jq, kq] = val
                C1[:, kq, jq] = val
        IC1 = np.matmul(Info_inv[bi], C1)
        tr_c1 = np.sum(IC1 * np.swapaxes(IC1, 1, 2), axis=(1, 2))
        tr2_g = np.sum(d_b * d_b * (1.0 - 2.0 * h_raw[bi]), axis=0) + tr_c0 + 2.0 * tr_01 + tr_c1
        df_bm[bi] = np.clip((tr_g[bi] * tr_g[bi]) / np.maximum(tr2_g, 1e-30), 1.0, df_cap)
    return df_bm


def _block_contrast_leverage_1dof(
    G_mat,
    W0: np.ndarray,
    x_orth: np.ndarray,
    X0: np.ndarray,
    X0W0X0_inv: np.ndarray,
    info: np.ndarray,
    w_blk: np.ndarray,
    return_bm: bool = False,
    df_cap: float | None = None,
):
    """
    Contrast-space Rayleigh-quotient block leverage in [0, 0.90] for 1-DoF cluster HC2.

    For block g with contrast weight vector c_g = W_g x_{orth,g}, under working independence
    Var(c_g^T e_g) = sigma^2 * info * w_g * (1 - h_g), where
      h_g = (A_g^T (X0^T W0 X0)^{-1} A_g / info) / w_g + w_g,  A_g = sum_{d in g} W0_d x_{orth,d} X0_d.
    This is the scalar contrast-specific analogue of Pustejovsky & Tipton (2018) CR2 handling
    of absorbed fixed effects: it equals G_mat @ h_full when X0 and x are block-constant, and
    remains bounded in [0, 1] when X0 includes block fixed effects.

    Uses sparse CSR block aggregation (O(D * M * P0) instead of dense O(n_units * D * M * P0))
    and pairwise batched matmul. When return_bm=True, also returns exact Bell-McCaffrey /
    Pustejovsky-Tipton Satterthwaite df_BM = tr(G)^2 / tr(G^2).
    """
    Bb, _, M = x_orth.shape
    G_sp = _as_block_csr(G_mat)
    n_units = G_sp.shape[0]
    P0 = X0.shape[1]
    cap_df = max(float(n_units - 2), 1.0) if df_cap is None else float(df_cap)
    h_cap = np.empty((Bb, n_units, M), dtype=np.float64)
    df_bm = np.empty((Bb, M), dtype=np.float64) if return_bm else None
    m_step = max(1, int(2_000_000 // max(n_units * max(P0, 1), 1)))
    for bi in range(Bb):
        for m0 in range(0, M, m_step):
            m1 = min(m0 + m_step, M)
            mc = m1 - m0
            Wx_sub = W0[:, m0:m1] * x_orth[bi, :, m0:m1]  # (D, mc)
            A_p = np.empty((P0, n_units, mc), dtype=np.float64)
            for p in range(P0):
                A_p[p] = G_sp @ (Wx_sub * X0[:, p : p + 1])
            A_t = np.ascontiguousarray(A_p.transpose(2, 1, 0))  # (mc, n_units, P0)
            K_sub = X0W0X0_inv[m0:m1]  # (mc, P0, P0)
            QA = np.matmul(A_t, K_sub)  # (mc, n_units, P0)
            h0_sub = np.maximum(np.sum(A_t * QA, axis=2), 0.0).T / info[bi, None, m0:m1]  # (n_units, mc)
            w_sub = w_blk[bi, :, m0:m1]
            act = w_sub > 1e-12
            h_raw_sub = np.where(act, h0_sub / np.maximum(w_sub, 1e-12) + w_sub, 0.0)
            h_cap_sub = np.clip(h_raw_sub, 0.0, 0.90)
            h_cap[bi, :, m0:m1] = h_cap_sub
            if return_bm and df_bm is not None:
                inv_sub = np.where(act, 1.0 / (1.0 - h_cap_sub), 0.0)  # (n_units, mc)
                s_sub = w_sub * inv_sub
                h_raw_c = np.clip(h_raw_sub, 0.0, 1.0)
                tr_g = np.sum(s_sub * (1.0 - h_raw_c), axis=0)
                wt_a = inv_sub.T / info[bi, m0:m1, None]  # (mc, n_units)
                C0_b = np.matmul(np.swapaxes(A_t, 1, 2), A_t * wt_a[:, :, None])  # (mc, P0, P0)
                KC0 = np.matmul(K_sub, C0_b)
                tr_c0 = np.sum(KC0 * np.swapaxes(KC0, 1, 2), axis=(1, 2))
                wt_v = s_sub.T / np.sqrt(info[bi, m0:m1, None])
                v0_b = np.sum(A_t * wt_v[:, :, None], axis=1)  # (mc, P0)
                kv0 = np.matmul(K_sub, v0_b[:, :, None])[:, :, 0]
                v0kv0 = np.sum(v0_b * kv0, axis=1)
                tu = np.sum(s_sub * w_sub, axis=0) ** 2
                tr2_g = np.sum(s_sub * s_sub * (1.0 - 2.0 * h_raw_c), axis=0) + tr_c0 + 2.0 * v0kv0 + tu
                df_bm[bi, m0:m1] = np.clip((tr_g * tr_g) / np.maximum(tr2_g, 1e-30), 1.0, cap_df)
    if return_bm:
        return h_cap, df_bm
    return h_cap


def _block_contrast_leverage_omnibus(
    G_mat,
    W0: np.ndarray,
    Xp_orth: np.ndarray,
    X0: np.ndarray,
    X0W0X0_inv: np.ndarray,
    Info_inv: np.ndarray,
    w_g: np.ndarray,
    return_bm: bool = False,
    df_cap: float | None = None,
):
    """
    Trace-averaged contrast-space block leverage in [0, 0.90] for q-DoF omnibus cluster HC2.

    Satisfies E[u_g^T I^{-1} u_g] = sigma^2 * (q * w_g) * (1 - h_g), where
      h_g = (tr(I^{-1} A_g^T (X0^T W0 X0)^{-1} A_g) + tr((I^{-1} S_g)^2)) / (q * w_g),
    matching the 1-DoF Rayleigh quotient when q = 1 and remaining in [0, 1] under block fixed effects.

    Uses sparse CSR block aggregation and pairwise batched matmul. When return_bm=True, also
    returns exact Bell-McCaffrey / Pustejovsky-Tipton Satterthwaite df_BM = tr(G)^2 / tr(G^2).
    """
    Bb, _, n_q, M = Xp_orth.shape
    G_sp = _as_block_csr(G_mat)
    n_units = G_sp.shape[0]
    P0 = X0.shape[1]
    qw_g = float(n_q) * w_g
    cap_df = max(float(n_units - n_q - 1), 1.0) if df_cap is None else float(df_cap)
    h_cap = np.empty((Bb, n_units, M), dtype=np.float64)
    df_bm = np.empty((Bb, M), dtype=np.float64) if return_bm else None
    m_step = max(1, int(2_000_000 // max(n_units * n_q * max(P0, n_q), 1)))
    for bi in range(Bb):
        for m0 in range(0, M, m_step):
            m1 = min(m0 + m_step, M)
            mc = m1 - m0
            K_sub = X0W0X0_inv[m0:m1]        # (mc, P0, P0)
            Ii_sub = Info_inv[bi, m0:m1]     # (mc, q, q)
            xp_sub = Xp_orth[bi, :, :, m0:m1]  # (D, q, mc)
            w_sub = W0[:, m0:m1]
            # Build A_m (mc, n_units, P0, q) and S_m (mc, n_units, q, q) via sparse CSR O(D * mc)
            A_buf = np.empty((P0, n_q, n_units, mc), dtype=np.float64)
            S_buf = np.empty((n_q, n_q, n_units, mc), dtype=np.float64)
            for jq in range(n_q):
                wxp_j = w_sub * xp_sub[:, jq, :]  # (D, mc)
                for p in range(P0):
                    A_buf[p, jq] = G_sp @ (wxp_j * X0[:, p : p + 1])
                for kq in range(jq, n_q):
                    s_jk = G_sp @ (wxp_j * xp_sub[:, kq, :])
                    S_buf[jq, kq] = s_jk
                    S_buf[kq, jq] = s_jk
            A_m = np.ascontiguousarray(A_buf.transpose(3, 2, 0, 1))  # (mc, n_units, P0, q)
            S_m = np.ascontiguousarray(S_buf.transpose(3, 2, 0, 1))  # (mc, n_units, q, q)
            QA = np.matmul(K_sub[:, None], A_m)                      # (mc, n_units, P0, q)
            B_m = np.matmul(np.swapaxes(A_m, 2, 3), QA)              # (mc, n_units, q, q)
            IB = np.matmul(Ii_sub[:, None], B_m)
            t0 = np.maximum(np.trace(IB, axis1=2, axis2=3), 0.0)     # (mc, n_units)
            IS = np.matmul(Ii_sub[:, None], S_m)                     # (mc, n_units, q, q)
            IS2 = np.matmul(IS, IS)
            tp = np.maximum(np.trace(IS2, axis1=2, axis2=3), 0.0)    # (mc, n_units)
            h_num_t = t0 + tp                                        # (mc, n_units)
            qw_t = qw_g[bi, :, m0:m1].T                              # (mc, n_units)
            act_t = qw_t > 1e-12
            h_raw_t = np.where(act_t, h_num_t / np.maximum(qw_t, 1e-12), 0.0)
            h_cap_t = np.clip(h_raw_t, 0.0, 0.90)
            h_cap[bi, :, m0:m1] = h_cap_t.T
            if return_bm and df_bm is not None:
                inv_t = np.where(act_t, 1.0 / (1.0 - h_cap_t), 0.0)  # (mc, n_units)
                tr_g = np.sum(inv_t * np.maximum(qw_t - h_num_t, 0.0), axis=1)
                inv2 = inv_t * inv_t
                tr_s2 = np.sum(inv2 * tp, axis=1)
                tr_is_ib = np.sum(IS * np.swapaxes(IB, 2, 3), axis=(2, 3))
                tr_is3 = np.sum(IS2 * np.swapaxes(IS, 2, 3), axis=(2, 3))
                tr_sq = np.sum(inv2 * (tr_is_ib + tr_is3), axis=1)
                AI = np.matmul(A_m, Ii_sub[:, None]) * inv_t[:, :, None, None]  # (mc, n_units, P0, q)
                AI_f = np.swapaxes(AI, 1, 2).reshape(mc, P0, n_units * n_q)
                A_f = np.swapaxes(A_m, 1, 2).reshape(mc, P0, n_units * n_q)
                C0_b = np.matmul(AI_f, np.swapaxes(A_f, 1, 2))
                KC0 = np.matmul(K_sub, C0_b)
                tr_c0 = np.sum(KC0 * np.swapaxes(KC0, 1, 2), axis=(1, 2))
                S_f = S_m.reshape(mc, n_units * n_q, n_q)
                C01_b = np.matmul(AI_f, S_f)
                KC01 = np.matmul(K_sub, C01_b)
                C01I = np.matmul(C01_b, Ii_sub)
                tr_01 = np.sum(KC01 * C01I, axis=(1, 2))
                C1_b = np.matmul(np.swapaxes(S_f, 1, 2), (IS * inv_t[:, :, None, None]).reshape(mc, n_units * n_q, n_q))
                IC1 = np.matmul(Ii_sub, C1_b)
                tr_c1 = np.sum(IC1 * np.swapaxes(IC1, 1, 2), axis=(1, 2))
                tr2_g = tr_s2 - 2.0 * tr_sq + tr_c0 + 2.0 * tr_01 + tr_c1
                df_bm[bi, m0:m1] = np.clip((tr_g * tr_g) / np.maximum(tr2_g, 1e-30), 1.0, cap_df)
    if return_bm:
        return h_cap, df_bm
    return h_cap


def run_exchangeable_da_inference(
    null_leaf: NullOnlyFit,
    C_leaf: np.ndarray,
    log_offset: np.ndarray,
    kappa_leaf: np.ndarray,
    X: np.ndarray,
    target_cols: int | list[int],
    batch_strata: np.ndarray | None,
    target_is_categorical: bool,
    leaf_masses: np.ndarray,
    v_tilde: np.ndarray,
    eigvals_L: np.ndarray,
    eigvecs_L: np.ndarray,
    tau_comp: float,
    n_draws: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    sample_blocks: np.ndarray | None = None,
) -> dict:
    """
    Block-streamed, heteroscedasticity-robust, block-exchangeable DA calibration:
      - Plain unweighted Benjamini-Hochberg q-values (eliminates mega-scale mass-weighted BH inflation!).
      - MacKinnon-White HC2 + Smyth EB moderation + Welch-Satterthwaite Student-t/F tail pivot
              (calibrates unbalanced unequal-variance DA nulls identically across permutation & bootstrap regimes!).
      - Block-streamed over draws (O(B_blk * D * M) RAM instead of O(B * D * M) -> < 2 GB at 5k x 3k!).
      - Full sample_blocks support (block-level permutations, cluster wild bootstrap, cluster-summed HC2).
      - Full multi-DoF omnibus score quadratic form when len(target_cols) >= 2.
    """
    D, M = C_leaf.shape
    tcols = [target_cols] if isinstance(target_cols, (int, np.integer)) else list(target_cols)
    q = len(tcols)
    tset = set(tcols)
    nuis_cols = [j for j in range(X.shape[1]) if j not in tset]
    X0 = X[:, nuis_cols]
    Xp_obs = X[:, tcols]  # (D, q)
    P0 = X0.shape[1]
    df_full = max(float(D - X.shape[1]), 1.0)

    W0 = null_leaf.W0
    sr_obs = null_leaf.score_resid
    phi_min = null_leaf.phi_min

    # Precompute nuisance projection (X0^T W0 X0)^{-1} and null leverages h0_mat (D, M)
    XtWX0 = np.einsum("dp,dm,dq->mpq", X0, W0, X0, optimize=True)
    tr_s = np.maximum(np.trace(XtWX0, axis1=1, axis2=2) / max(P0, 1), 1.0)
    X0W0X0_inv = np.linalg.inv(XtWX0 + (1e-7 * tr_s)[:, None, None] * np.eye(P0)[None, :, :])
    h0_raw = np.maximum(np.einsum("dp,mpq,dq->dm", X0, X0W0X0_inv, X0, optimize=True) * W0, 0.0)
    h0_mat = np.clip(h0_raw, 0.0, 0.90)
    X0_pairs = (X0[:, :, None] * X0[:, None, :]).reshape(D, P0 * P0) if (0 < P0 and P0 * P0 <= 4096) else None

    # Precompute sparse CSR cluster summation matrix when sample_blocks is provided
    has_blocks = sample_blocks is not None
    if has_blocks:
        _, blk_inv = np.unique(np.asarray(sample_blocks), return_inverse=True)
        n_units = int(blk_inv.max()) + 1
        G_mat = sp.csr_matrix(
            (np.ones(D, dtype=np.float64), (blk_inv, np.arange(D, dtype=np.int64))),
            shape=(n_units, D),
        )
    else:
        blk_inv = np.arange(D, dtype=np.int64)
        n_units = D
        G_mat = None

    def _agg_blocks(arr: np.ndarray) -> np.ndarray:
        """Sum (Bb, D, ...) along axis 1 into (Bb, n_units, ...) via sparse CSR G_mat."""
        assert G_mat is not None
        Bb_a = arr.shape[0]
        tail = arr.shape[2:]
        flat = int(np.prod(tail)) if tail else 1
        out = np.empty((Bb_a, n_units, flat), dtype=np.float64)
        for bi in range(Bb_a):
            out[bi] = G_mat @ np.ascontiguousarray(arr[bi]).reshape(D, flat)
        return out.reshape((Bb_a, n_units) + tail)

    # Precompute nuisance-projected observed score residual r0_obs (D, M)
    X0sr_obs = np.einsum("dp,dm->mp", X0, sr_obs, optimize=True)
    g0_obs = np.einsum("mpq,mq->mp", X0W0X0_inv, X0sr_obs, optimize=True)
    r0_obs = sr_obs - W0 * (X0 @ g0_obs.T)  # (D, M)

    def _prepare_1dof_design(x_blk: np.ndarray) -> tuple:
        X0Wx = np.einsum("dp,dm,bd->bmp", X0, W0, x_blk, optimize=True)
        gamma = np.einsum("mpq,bmq->bmp", X0W0X0_inv, X0Wx, optimize=True)
        x_orth = x_blk[:, :, None] - np.einsum("dp,bmp->bdm", X0, gamma, optimize=True)
        wx_orth = W0[None, :, :] * x_orth
        info = np.maximum(np.sum(wx_orth * x_orth, axis=1), 1e-12)  # (Bb, M)
        w_hc = (wx_orth * x_orth) / info[:, None, :]
        if has_blocks and G_mat is not None:
            w_blk = _agg_blocks(w_hc)
            h_blk, df_des = _block_contrast_leverage_1dof(
                G_mat, W0, x_orth, X0, X0W0X0_inv, info, w_blk, return_bm=True, df_cap=df_full
            )
            inv_1mh = 1.0 / (1.0 - h_blk)
            sqrt_inv_1mh = np.sqrt(inv_1mh)
        else:
            h_full = np.clip(h0_mat[None, :, :] + w_hc, 0.0, 0.90)
            inv_1mh = 1.0 / (1.0 - h_full)
            sqrt_inv_1mh = np.sqrt(inv_1mh)
            df_des = _bell_mccaffrey_df_wls_1dof(
                W0, x_orth, X0, X0W0X0_inv, info, h0_raw, w_hc, inv_1mh, df_full, X0_pairs=X0_pairs
            )
        return x_orth, wx_orth, info, inv_1mh, sqrt_inv_1mh, df_des

    def _eval_1dof_block(
        x_blk: np.ndarray,        # (Bb, D)
        r0_blk: np.ndarray,       # (Bb, D, M)
        sr_blk: np.ndarray,       # (Bb, D, M)
        cached_design: tuple | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate 1-DoF Smyth-HC2 + Bell-McCaffrey Satterthwaite score statistics on a block of Bb draws."""
        if cached_design is not None:
            x_orth, wx_orth, info, inv_1mh, sqrt_inv_1mh, df_des = cached_design
            nb_d = sr_blk.shape[0]
            if df_des.shape[0] == 1 and nb_d > 1:
                df_des = np.broadcast_to(df_des, (nb_d, M))
        else:
            x_orth, wx_orth, info, inv_1mh, sqrt_inv_1mh, df_des = _prepare_1dof_design(x_blk)

        score = np.sum(x_orth * sr_blk, axis=1)
        beta = score / info
        r_full = r0_blk - beta[:, None, :] * wx_orth

        if has_blocks and G_mat is not None:
            u_blk = _agg_blocks(x_orth * r_full)  # (Bb, n_units, M)
            a_hc = (u_blk * u_blk) * inv_1mh / info[:, None, :]
            Psi = (u_blk * sqrt_inv_1mh) / info[:, None, :]
        else:
            a_hc = (x_orth * x_orth) * (r_full * r_full) * inv_1mh / info[:, None, :]
            Psi = (x_orth * r_full * sqrt_inv_1mh) / info[:, None, :]

        phi_hc_raw = np.maximum(np.sum(a_hc, axis=1), 1e-4)
        phi_post = np.empty_like(phi_hc_raw)
        df_tot = np.empty_like(phi_hc_raw)
        for bi in range(phi_hc_raw.shape[0]):
            sp_hc, d0_b, _, _ = smyth_eb_shrink(phi_hc_raw[bi], df_des[bi])
            phi_post[bi] = np.maximum(sp_hc, phi_min)
            df_tot[bi] = np.minimum(d0_b, 1e4) + df_des[bi]

        se = np.sqrt(phi_post / info)
        Psi -= np.mean(Psi, axis=1, keepdims=True)
        return beta, se, Psi, df_tot

    def _prepare_omnibus_design(Xp_blk: np.ndarray) -> tuple:
        X0Wp = np.einsum("dp,dm,bdj->bmpj", X0, W0, Xp_blk, optimize=True)
        gam = np.einsum("mpq,bmqj->bmpj", X0W0X0_inv, X0Wp, optimize=True)
        Xp_orth = Xp_blk[:, :, :, None] - np.einsum("dp,bmpj->bdjm", X0, gam, optimize=True)  # (Bb, D, q, M)
        Info_mat = np.einsum("dm,bdjm,bdkm->bmjk", W0, Xp_orth, Xp_orth, optimize=True)
        tr_i = np.maximum(np.trace(Info_mat, axis1=2, axis2=3) / float(q), 1e-12)
        Info_inv = np.linalg.inv(Info_mat + (1e-7 * tr_i)[:, :, None, None] * np.eye(q)[None, None, :, :])
        Ix = np.einsum("bmjk,bdkm->bdjm", Info_inv, Xp_orth, optimize=True)
        h_p = np.maximum(W0[None, :, :] * np.einsum("bdjm,bdjm->bdm", Xp_orth, Ix, optimize=True), 0.0)
        if has_blocks and G_mat is not None:
            w_g = _agg_blocks(h_p / float(q))
            h_g, df_des = _block_contrast_leverage_omnibus(
                G_mat, W0, Xp_orth, X0, X0W0X0_inv, Info_inv, w_g, return_bm=True, df_cap=df_full
            )
            inv_1mh = 1.0 / (1.0 - h_g)
        else:
            h_full = np.clip(h0_mat[None, :, :] + h_p, 0.0, 0.90)
            inv_1mh = 1.0 / (1.0 - h_full)
            df_des = _bell_mccaffrey_df_wls_omnibus(
                W0, Xp_orth, X0, X0W0X0_inv, Info_inv, h0_raw, h_p, inv_1mh, df_full, X0_pairs=X0_pairs
            )
        return Xp_orth, Info_mat, Info_inv, inv_1mh, df_des

    def _eval_omnibus_block(
        Xp_blk: np.ndarray,       # (Bb, D, q)
        r0_blk: np.ndarray,       # (Bb, D, M)
        sr_blk: np.ndarray,       # (Bb, D, M)
        cached_design: tuple | None = None,
    ) -> np.ndarray:
        """Evaluate exact q-DoF Smyth-HC2 omnibus Rao score F-tail pivot on a block of Bb draws."""
        Bb = sr_blk.shape[0]
        if cached_design is not None:
            Xp_orth, Info_mat, Info_inv, inv_1mh, df_des = cached_design
            if Xp_orth.shape[0] == 1 and Bb > 1:
                Xp_orth = np.broadcast_to(Xp_orth, (Bb, D, q, M))
                Info_mat = np.broadcast_to(Info_mat, (Bb, M, q, q))
                Info_inv = np.broadcast_to(Info_inv, (Bb, M, q, q))
                df_des = np.broadcast_to(df_des, (Bb, M))
        else:
            Xp_orth, Info_mat, Info_inv, inv_1mh, df_des = _prepare_omnibus_design(Xp_blk)

        sc_vec = np.einsum("bdjm,bdm->bmj", Xp_orth, sr_blk, optimize=True)
        beta_vec = np.einsum("bmjk,bmk->bmj", Info_inv, sc_vec, optimize=True)  # (Bb, M, q)
        r_full = r0_blk - W0[None, :, :] * np.einsum("bdjm,bmj->bdm", Xp_orth, beta_vec, optimize=True)

        u_raw = Xp_orth * r_full[:, :, None, :]  # (Bb, D, q, M)
        if has_blocks and G_mat is not None:
            u_g = _agg_blocks(u_raw)
            Iu_g = np.einsum("bmjk,bgkm->bgjm", Info_inv, u_g, optimize=True)
            a_hc = np.maximum(np.einsum("bgjm,bgjm->bgm", u_g, Iu_g, optimize=True), 0.0) * inv_1mh / float(q)
        else:
            Iu = np.einsum("bmjk,bdkm->bdjm", Info_inv, u_raw, optimize=True)
            a_hc = np.maximum(np.einsum("bdjm,bdjm->bdm", u_raw, Iu, optimize=True), 0.0) * inv_1mh / float(q)

        phi_hc_raw = np.maximum(np.sum(a_hc, axis=1), 1e-4)
        phi_post = np.empty_like(phi_hc_raw)
        df_tot = np.empty_like(phi_hc_raw)
        for bi in range(Bb):
            sp_hc, d0_b, _, _ = smyth_eb_shrink(phi_hc_raw[bi], df_des[bi])
            phi_post[bi] = np.maximum(sp_hc, phi_min)
            df_tot[bi] = np.minimum(d0_b, 1e4) + df_des[bi]

        c_q = _multivariate_cauchy_mode_batch(beta_vec, Info_mat, phi_post, v_tilde)
        beta_adj = beta_vec + c_q[:, None, :]
        Q_adj = np.maximum(np.einsum("bmj,bmjk,bmk->bm", beta_adj, Info_mat, beta_adj, optimize=True), 0.0)
        F_omni = Q_adj / (float(q) * phi_post)
        return -f_dist.logsf(F_omni, float(q), df_tot)

    # Decide exact permutation vs cluster/sample wild-residual bootstrap
    rng = np.random.default_rng(seed)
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
    else:
        regime = "latent_wild_mammen_pln_bootstrap"
        B_eff = B
        phi_g = (1.0 + math.sqrt(5.0)) / 2.0
        p_neg = (math.sqrt(5.0) + 1.0) / (2.0 * math.sqrt(5.0))
        m_neg = -(phi_g - 1.0)
        m_pos = phi_g
        # Pre-generate (B_eff, n_units) Mammen multipliers (1 multiplier per biological block -> wild-cluster bootstrap!)
        xi_units = np.where(rng.random((B_eff, n_units)) < p_neg, m_neg, m_pos)
        u_neg = np.clip(m_neg * null_leaf.u_resid, -4.0, 4.0)
        u_pos = np.clip(m_pos * null_leaf.u_resid, -4.0, 4.0)
        log_mgf_u = np.log(p_neg * np.exp(u_neg) + (1.0 - p_neg) * np.exp(u_pos))

    # Memory-bounded block size over B_eff draws (~64 MB working buffer per block!)
    bytes_per_draw = max(D * M * 8, 1)
    B_blk = max(1, min(B_eff, 64, int(64_000_000 // bytes_per_draw)))

    if q == 1:
        xp_obs = Xp_obs[:, 0]
        w_g_norm = v_tilde / max(float(np.sum(v_tilde)), 1e-12)
        # 1. Observed draw (cache fixed design quantities when bootstrap reuses xp_obs across all draws)
        obs_design_1 = _prepare_1dof_design(xp_obs[None, :])
        b_obs, se_obs, Psi_obs, df_obs = _eval_1dof_block(
            xp_obs[None, :], r0_obs[None, :, :], sr_obs[None, :, :], cached_design=obs_design_1
        )
        c_obs, pi0_obs, eb_obs = stage2_asymmetric_eb_gauge_batch(b_obs, se_obs, null_leaf.df_total, v_tilde)
        beta_obs_adj = b_obs[0] + float(c_obs[0])
        t_leaf_obs = np.abs(beta_obs_adj / np.maximum(se_obs[0], 1e-12))
        lam_obs_arr, _, _, t_sure_obs = correlated_sure_witness_batch(
            beta_obs_adj[None, :], se_obs, Psi_obs, eigvals_L, eigvecs_L, tau_cap=tau_comp
        )
        obs_max_abs = -student_t.logsf(np.maximum(t_leaf_obs, t_sure_obs[0]), df=df_obs[0])

        # 2. Block-streamed null draws (peak RAM strictly bounded by B_blk * D * M!)
        null_max_abs = np.empty((B_eff, M), dtype=np.float64)
        for s0 in range(0, B_eff, B_blk):
            s1 = min(s0 + B_blk, B_eff)
            nb = s1 - s0
            if use_perm:
                x_b = perm_draws[s0:s1]
                r0_b = np.broadcast_to(r0_obs[None, :, :], (nb, D, M))
                sr_b = np.broadcast_to(sr_obs[None, :, :], (nb, D, M))
            else:
                xi_b = xi_units[s0:s1][:, blk_inv]  # (nb, D)
                eta_b = np.log(np.maximum(null_leaf.mu0, 1e-8))[None, :, :] + np.clip(
                    xi_b[:, :, None] * null_leaf.u_resid[None, :, :], -4.0, 4.0
                ) - log_mgf_u[None, :, :]
                lam_b = np.clip(np.exp(eta_b) / np.maximum(kappa_leaf[None, :, :], 1e-4), 0.0, 1e9)
                C_b = rng.poisson(lam_b).astype(np.float64) * kappa_leaf[None, :, :]
                sr_b = laplace_score_newton(C_b, null_leaf.mu0[None, :, :], kappa_leaf[None, :, :], null_leaf.sigma2_0[None, None, :])
                X0sr_b = np.einsum("dp,bdm->bmp", X0, sr_b, optimize=True)
                g0_b = np.einsum("mpq,bmq->bmp", X0W0X0_inv, X0sr_b, optimize=True)
                r0_b = sr_b - W0[None, :, :] * np.einsum("dp,bmp->bdm", X0, g0_b, optimize=True)
                x_b = np.broadcast_to(xp_obs[None, :], (nb, D))

            b_b, se_b, Psi_b, df_b = _eval_1dof_block(
                x_b, r0_b, sr_b, cached_design=None if use_perm else obs_design_1
            )
            c_b = _cauchy_mode_batch(b_b, np.maximum(se_b, 1e-8), w_g_norm) if M > 1 else np.zeros(nb, dtype=np.float64)
            b_adj_b = b_b + c_b[:, None]
            t_leaf_b = np.abs(b_adj_b / np.maximum(se_b, 1e-12))
            _, _, _, t_sure_b = correlated_sure_witness_batch(
                b_adj_b, se_b, Psi_b, eigvals_L, eigvecs_L, tau_cap=tau_comp
            )
            null_max_abs[s0:s1] = -student_t.logsf(np.maximum(t_leaf_b, t_sure_b), df=df_b)

        c_hat = float(c_obs[0])
        pi0_hat = float(pi0_obs[0])
        lam_obs = float(lam_obs_arr[0])
        h_ev = 1.0 / (1.0 + lam_obs * eigvals_L)
        leaf_beta_eb_smooth = ((eb_obs[0] @ eigvecs_L) * h_ev) @ eigvecs_L.T
        leaf_beta_raw = beta_obs_adj
        leaf_se = se_obs[0]
    else:
        # Multi-DoF omnibus score test (q >= 2 columns, e.g. 3+ level factor or spline)
        obs_design_q = _prepare_omnibus_design(Xp_obs[None, :, :])
        obs_max_abs = _eval_omnibus_block(
            Xp_obs[None, :, :], r0_obs[None, :, :], sr_obs[None, :, :], cached_design=obs_design_q
        )[0]
        null_max_abs = np.empty((B_eff, M), dtype=np.float64)
        for s0 in range(0, B_eff, B_blk):
            s1 = min(s0 + B_blk, B_eff)
            nb = s1 - s0
            if use_perm:
                Xp_b = perm_draws[s0:s1]
                r0_b = np.broadcast_to(r0_obs[None, :, :], (nb, D, M))
                sr_b = np.broadcast_to(sr_obs[None, :, :], (nb, D, M))
            else:
                xi_b = xi_units[s0:s1][:, blk_inv]
                eta_b = np.log(np.maximum(null_leaf.mu0, 1e-8))[None, :, :] + np.clip(
                    xi_b[:, :, None] * null_leaf.u_resid[None, :, :], -4.0, 4.0
                ) - log_mgf_u[None, :, :]
                lam_b = np.clip(np.exp(eta_b) / np.maximum(kappa_leaf[None, :, :], 1e-4), 0.0, 1e9)
                C_b = rng.poisson(lam_b).astype(np.float64) * kappa_leaf[None, :, :]
                sr_b = laplace_score_newton(C_b, null_leaf.mu0[None, :, :], kappa_leaf[None, :, :], null_leaf.sigma2_0[None, None, :])
                X0sr_b = np.einsum("dp,bdm->bmp", X0, sr_b, optimize=True)
                g0_b = np.einsum("mpq,bmq->bmp", X0W0X0_inv, X0sr_b, optimize=True)
                r0_b = sr_b - W0[None, :, :] * np.einsum("dp,bmp->bdm", X0, g0_b, optimize=True)
                Xp_b = np.broadcast_to(Xp_obs[None, :, :], (nb, D, q))
            null_max_abs[s0:s1] = _eval_omnibus_block(
                Xp_b, r0_b, sr_b, cached_design=None if use_perm else obs_design_q
            )

        c_hat = 0.0
        pi0_hat = float(np.mean(obs_max_abs < np.median(null_max_abs)))
        lam_obs = 0.0
        leaf_beta_raw = np.zeros(M, dtype=np.float64)
        leaf_beta_eb_smooth = np.zeros(M, dtype=np.float64)
        leaf_se = np.zeros(M, dtype=np.float64)

    # Exact pooled empirical p-values + plain unweighted BH q-values (eliminates mega-scale mass-weighted BH explosion!)
    leaf_pval = _empirical_pvals_pooled(obs_max_abs, null_max_abs)
    leaf_fdr = weighted_bh_qvals(leaf_pval)
    leaf_lfdr = np.maximum(grenander_lfdr(leaf_pval), leaf_fdr)
    leaf_sig = leaf_fdr <= alpha

    return {
        "c_hat": c_hat,
        "pi0_hat": pi0_hat,
        "lam_sure": lam_obs,
        "q_star": float(alpha),
        "calibration_regime": regime,
        "n_draws_used": int(B_eff),
        "leaf_beta_raw": leaf_beta_raw,
        "leaf_beta_eb": leaf_beta_eb_smooth,
        "leaf_se": leaf_se,
        "leaf_pval": leaf_pval,
        "leaf_fdr": leaf_fdr,
        "leaf_lfdr": leaf_lfdr,
        "leaf_sig": leaf_sig,
        "obs_max_abs": obs_max_abs,
    }
