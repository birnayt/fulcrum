"""Nominal omnibus coding must not depend on category storage order."""
import itertools
import numpy as np
import pandas as pd
import patsy
from fulcrum.glmm import build_design_matrix


def test_omnibus_design_is_exact_across_all_nominal_orders():
    reference = None
    for order in itertools.permutations("ABCD"):
        meta = pd.DataFrame({
            "batch": pd.Categorical([0, 0, 0, 1, 1, 1, 2, 2]),
            "condition": pd.Categorical(list("ACBDABDC"), categories=order, ordered=False),
        })
        before = meta.copy(deep=True)
        design = build_design_matrix(meta, "~ batch + condition", "condition")
        pd.testing.assert_frame_equal(meta, before)
        if reference is None:
            reference = design
        else:
            np.testing.assert_array_equal(design[0], reference[0])
            assert design[1:3] == reference[1:3]
            assert design[4:] == reference[4:]
            np.testing.assert_array_equal(design[3], reference[3])


def test_scalar_explicit_contrast_and_ordered_factors_keep_requested_coding():
    for order in [("B", "A", "D", "C"), ("D", "C", "B", "A")]:
        for ordered in [False, True]:
            meta = pd.DataFrame({"condition": pd.Categorical(list("ABCDABCD"), categories=order, ordered=ordered)})
            expected = patsy.dmatrix("~ condition", meta, return_type="dataframe")
            # Explicit one-column effects must retain the user's reference.
            column = expected.columns[1]
            result = build_design_matrix(meta, "~ condition", column)
            np.testing.assert_array_equal(result[0], expected.to_numpy())
            assert result[1] == list(expected.columns)
            if ordered:
                omnibus = build_design_matrix(meta, "~ condition", "condition")
                np.testing.assert_array_equal(omnibus[0], expected.to_numpy())
    binary = pd.DataFrame({"group": pd.Categorical(["case", "ctrl"] * 4, categories=["ctrl", "case"])})
    actual = build_design_matrix(binary, "~ group", "group")
    expected = patsy.dmatrix("~ group", binary, return_type="dataframe")
    np.testing.assert_array_equal(actual[0], expected.to_numpy())
    assert actual[1] == list(expected.columns)


def test_omnibus_preserves_nuisance_reference_with_interactions():
    meta = pd.DataFrame({
        "condition": pd.Categorical(list("ABCD") * 4, categories=list("ABCD")),
        "batch": pd.Categorical(["late"] * 8 + ["early"] * 8, categories=["late", "early"]),
    })
    before = meta.copy(deep=True)
    expected = patsy.dmatrix("~ condition * batch", meta, return_type="dataframe")
    actual = build_design_matrix(meta, "~ condition * batch", "condition")
    np.testing.assert_array_equal(actual[0], expected.to_numpy())
    assert actual[1] == list(expected.columns)
    pd.testing.assert_frame_equal(meta, before)


def test_quoted_and_wrapped_nominal_targets_have_canonical_coding():
    for design, contrast in [
        ("~ Q('disease severity')", "Q('disease severity')"),
        ("~ C(Q('disease severity'))", "C(Q('disease severity'))"),
    ]:
        reference = None
        for order in itertools.permutations("ABCD"):
            meta = pd.DataFrame({"disease severity": pd.Categorical(list("ACBDABDC"), categories=order)})
            actual = build_design_matrix(meta, design, contrast)
            if reference is None:
                reference = actual
            else:
                np.testing.assert_array_equal(actual[0], reference[0])
                assert actual[1:3] == reference[1:3]


def test_unsorted_target_preserves_interaction_null_and_target_subspaces():
    for design, contrast in [
        ("~ condition * batch", "condition"),
        ("~ condition:batch", "condition:batch"),
        ("~ condition + condition:batch", "condition"),
        ("~ batch + condition:batch", "condition:batch"),
    ]:
        meta = pd.DataFrame({
            "condition": pd.Categorical(list("ABCD") * 6, categories=list("BDCA")),
            "batch": pd.Categorical(["late"] * 12 + ["early"] * 12, categories=["late", "early"]),
        })
        original = patsy.dmatrix(design, meta, return_type="dataframe")
        x = original.to_numpy()
        target = original.design_info.term_name_slices[contrast]
        baseline_target = list(range(target.start, target.stop))
        actual = build_design_matrix(meta, design, contrast)
        projectors = []
        for matrix, columns in [(x, baseline_target), (actual[0], actual[2])]:
            nuisance = np.delete(matrix, columns, axis=1)
            nuisance_projection = nuisance @ np.linalg.pinv(nuisance)
            residual = matrix[:, columns] - nuisance_projection @ matrix[:, columns]
            projectors.append((nuisance_projection, residual @ np.linalg.pinv(residual)))
        for left, right in zip(projectors[0], projectors[1]):
            np.testing.assert_allclose(left, right, atol=2e-13, rtol=2e-13)


def _column_space_projector(matrix, columns):
    nuisance = np.delete(matrix, columns, axis=1)
    nuisance_proj = nuisance @ np.linalg.pinv(nuisance)
    residual = matrix[:, columns] - nuisance_proj @ matrix[:, columns]
    return residual @ np.linalg.pinv(residual)


def test_order_dependent_patsy_expressions_keep_exact_original_coding():
    cats = ["Healthy", "Mild", "Moderate", "Critical"]
    meta = pd.DataFrame({
        "batch": pd.Categorical([0, 0, 0, 0, 1, 1, 1, 1]),
        "severity": pd.Categorical(cats * 2, categories=cats, ordered=False),
        "x": np.linspace(-1.0, 1.0, 8),
    })
    before = meta.copy(deep=True)
    cases = [
        ("~ batch + C(severity, [[0,0],[1,0],[0,1],[0,1]])", "severity"),
        ("~ batch + C(np.minimum(severity.cat.codes, 2))", "C(np.minimum(severity.cat.codes, 2))"),
        ("~ severity + x:I(severity.cat.codes >= 2)", "severity"),
        ("~ batch + C(severity, Treatment(reference='Mild'))", "severity"),
        ("~ batch + C(severity, levels=['Moderate', 'Healthy', 'Critical', 'Mild'])", "severity"),
    ]
    for design, contrast in cases:
        expected = patsy.dmatrix(design, meta, return_type="dataframe")
        actual = build_design_matrix(meta, design, contrast)
        np.testing.assert_array_equal(actual[0], expected.to_numpy())
        assert actual[1] == list(expected.columns)
        pd.testing.assert_frame_equal(meta, before)

    # Confirm the reduced-rank explicit contrast projector matches original order, not sorted order.
    rr_design = "~ batch + C(severity, [[0,0],[1,0],[0,1],[0,1]])"
    expected_rr = patsy.dmatrix(rr_design, meta, return_type="dataframe")
    sorted_meta = meta.copy(deep=True)
    sorted_meta["severity"] = sorted_meta["severity"].cat.reorder_categories(sorted(cats))
    sorted_rr = patsy.dmatrix(rr_design, sorted_meta, return_type="dataframe")
    actual_rr = build_design_matrix(meta, rr_design, "severity")
    orig_cols = list(range(2, 4))
    p_orig = _column_space_projector(expected_rr.to_numpy(), orig_cols)
    p_actual = _column_space_projector(actual_rr[0], actual_rr[2])
    p_sorted = _column_space_projector(sorted_rr.to_numpy(), orig_cols)
    np.testing.assert_allclose(p_actual, p_orig, atol=1e-13, rtol=1e-13)
    assert float(np.max(np.abs(p_actual - p_sorted))) > 0.05

    # Confirm the .cat.codes grouping projector matches original order, not sorted order.
    cc_design = "~ batch + C(np.minimum(severity.cat.codes, 2))"
    expected_cc = patsy.dmatrix(cc_design, meta, return_type="dataframe")
    sorted_cc = patsy.dmatrix(cc_design, sorted_meta, return_type="dataframe")
    actual_cc = build_design_matrix(meta, cc_design, "C(np.minimum(severity.cat.codes, 2))")
    pc_orig = _column_space_projector(expected_cc.to_numpy(), orig_cols)
    pc_actual = _column_space_projector(actual_cc[0], actual_cc[2])
    pc_sorted = _column_space_projector(sorted_cc.to_numpy(), orig_cols)
    np.testing.assert_allclose(pc_actual, pc_orig, atol=1e-13, rtol=1e-13)
    assert float(np.max(np.abs(pc_actual - pc_sorted))) > 0.05

    # Quoted column names in explicit Treatment/levels specs are also left untouched.
    meta_q = pd.DataFrame({
        "batch": pd.Categorical([0, 0, 0, 0, 1, 1, 1, 1]),
        "disease severity": pd.Categorical(cats * 2, categories=cats, ordered=False),
    })
    for design in [
        "~ batch + C(Q('disease severity'), Treatment(reference='Mild'))",
        "~ batch + C(Q('disease severity'), levels=['Moderate', 'Healthy', 'Critical', 'Mild'])",
        "~ batch + C(Q('disease severity'), [[0,0],[1,0],[0,1],[0,1]])",
    ]:
        expected_q = patsy.dmatrix(design, meta_q, return_type="dataframe")
        actual_q = build_design_matrix(meta_q, design, "Q('disease severity')")
        np.testing.assert_array_equal(actual_q[0], expected_q.to_numpy())
        assert actual_q[1] == list(expected_q.columns)

    # Whole-design check also covers Q()-quoted column names inside non-bare nuisance factors.
    meta_qx = meta_q.copy()
    meta_qx["x"] = np.linspace(-1.0, 1.0, 8)
    qx_design = "~ Q('disease severity') + x:I(Q('disease severity').cat.codes >= 2)"
    expected_qx = patsy.dmatrix(qx_design, meta_qx, return_type="dataframe")
    actual_qx = build_design_matrix(meta_qx, qx_design, "Q('disease severity')")
    np.testing.assert_array_equal(actual_qx[0], expected_qx.to_numpy())
    assert actual_qx[1] == list(expected_qx.columns)


def test_mixed_type_nominal_categories_sort_deterministically():
    levels = [10, 2, "a", "b"]
    reference = None
    for order in itertools.permutations(levels):
        meta = pd.DataFrame({
            "batch": pd.Categorical([0, 0, 0, 0, 1, 1, 1, 1]),
            "condition": pd.Categorical(levels * 2, categories=list(order), ordered=False),
        })
        before = meta.copy(deep=True)
        actual = build_design_matrix(meta, "~ batch + condition", "condition")
        pd.testing.assert_frame_equal(meta, before)
        if reference is None:
            reference = actual
        else:
            np.testing.assert_array_equal(actual[0], reference[0])
            assert actual[1:3] == reference[1:3]
            np.testing.assert_array_equal(actual[3], reference[3])
            assert actual[4:] == reference[4:]


def test_fit_arrays_nominal_omnibus_end_to_end():
    import fulcrum as fl

    rg = np.random.default_rng(1042)
    ids = np.array([f"S{i}" for i in range(8)])
    cells = np.repeat(np.arange(8), 64)
    Z = rg.normal(0.0, 1.0, (len(cells), 3)).astype(np.float32)
    ref = None
    for order in [("A", "B", "C", "D"), ("D", "B", "A", "C"), ("C", "D", "B", "A")]:
        meta = pd.DataFrame({
            "batch": pd.Categorical([0, 0, 0, 1, 1, 1, 2, 2]),
            "condition": pd.Categorical(list("ACBDABDC"), categories=list(order), ordered=False),
        }, index=ids)
        before = meta.copy(deep=True)
        res = fl.fit_arrays(Z, ids[cells], meta, design="~ batch + condition", contrast="condition", align="none", n_draws=64, seed=0, device="cpu")
        pd.testing.assert_frame_equal(meta, before)
        assert np.all(np.isfinite(res.da_fdr)) and np.all(np.isfinite(res.da_score))
        if ref is None:
            ref = res
        else:
            np.testing.assert_array_equal(res.da_sig, ref.da_sig)
            np.testing.assert_array_equal(res.da_fdr, ref.da_fdr)
            np.testing.assert_array_equal(res.da_score, ref.da_score)

    # Explicit Treatment(reference=...) runs cleanly end-to-end as well.
    meta_t = pd.DataFrame({
        "batch": pd.Categorical([0, 0, 0, 1, 1, 1, 2, 2]),
        "condition": pd.Categorical(list("ACBDABDC"), categories=["C", "B", "D", "A"], ordered=False),
    }, index=ids)
    res_t = fl.fit_arrays(
        Z, ids[cells], meta_t,
        design="~ batch + C(condition, Treatment(reference='B'))",
        contrast="condition", align="none", n_draws=64, seed=0, device="cpu",
    )
    assert np.all(np.isfinite(res_t.da_fdr)) and np.all(np.isfinite(res_t.da_score))
    np.testing.assert_array_equal(res_t.da_sig, ref.da_sig)
    np.testing.assert_allclose(res_t.da_score, ref.da_score, atol=1e-10, rtol=1e-10)
