"""Nominal omnibus coding must not depend on category storage order."""
import itertools
import numpy as np
import pandas as pd
import patsy
from fulcrum.glmm import build_design_matrix


def test_omnibus_design_is_exact_across_all_nominal_orders():
    reference=None
    for order in itertools.permutations('ABCD'):
        meta=pd.DataFrame({'batch':pd.Categorical([0,0,0,1,1,1,2,2]),
            'condition':pd.Categorical(list('ACBDABDC'),categories=order,ordered=False)})
        before=meta.copy(deep=True)
        design=build_design_matrix(meta,'~ batch + condition','condition')
        pd.testing.assert_frame_equal(meta,before)
        if reference is None:reference=design
        else:
            np.testing.assert_array_equal(design[0],reference[0])
            assert design[1:3]==reference[1:3]
            assert design[4:]==reference[4:]
            np.testing.assert_array_equal(design[3],reference[3])


def test_scalar_explicit_contrast_and_ordered_factors_keep_requested_coding():
    for order in [('B','A','D','C'),('D','C','B','A')]:
        for ordered in [False,True]:
            meta=pd.DataFrame({'condition':pd.Categorical(list('ABCDABCD'),categories=order,ordered=ordered)})
            expected=patsy.dmatrix('~ condition',meta,return_type='dataframe')
            # Explicit one-column effects must retain the user's reference.
            column=expected.columns[1]
            result=build_design_matrix(meta,'~ condition',column)
            np.testing.assert_array_equal(result[0],expected.to_numpy())
            assert result[1]==list(expected.columns)
            if ordered:
                omnibus=build_design_matrix(meta,'~ condition','condition')
                np.testing.assert_array_equal(omnibus[0],expected.to_numpy())
    binary=pd.DataFrame({'group':pd.Categorical(['case','ctrl']*4,categories=['ctrl','case'])})
    actual=build_design_matrix(binary,'~ group','group')
    expected=patsy.dmatrix('~ group',binary,return_type='dataframe')
    np.testing.assert_array_equal(actual[0],expected.to_numpy())
    assert actual[1]==list(expected.columns)


def test_omnibus_preserves_nuisance_reference_with_interactions():
    meta=pd.DataFrame({"condition":pd.Categorical(list("ABCD")*4,categories=list("ABCD")),
        "batch":pd.Categorical(["late"]*8+["early"]*8,categories=["late","early"])})
    before=meta.copy(deep=True)
    expected=patsy.dmatrix("~ condition * batch",meta,return_type="dataframe")
    actual=build_design_matrix(meta,"~ condition * batch","condition")
    np.testing.assert_array_equal(actual[0],expected.to_numpy())
    assert actual[1]==list(expected.columns)
    pd.testing.assert_frame_equal(meta,before)


def test_quoted_and_wrapped_nominal_targets_have_canonical_coding():
    for design,contrast in [("~ Q('disease severity')","Q('disease severity')"),
                            ("~ C(Q('disease severity'))","C(Q('disease severity'))")]:
        reference=None
        for order in itertools.permutations("ABCD"):
            meta=pd.DataFrame({"disease severity":pd.Categorical(list("ACBDABDC"),categories=order)})
            actual=build_design_matrix(meta,design,contrast)
            if reference is None:reference=actual
            else:
                np.testing.assert_array_equal(actual[0],reference[0])
                assert actual[1:3]==reference[1:3]


def test_unsorted_target_preserves_interaction_null_and_target_subspaces():
    for design,contrast in [("~ condition * batch","condition"),
                            ("~ condition:batch","condition:batch"),
                            ("~ condition + condition:batch","condition"),
                            ("~ batch + condition:batch","condition:batch")]:
        meta=pd.DataFrame({"condition":pd.Categorical(list("ABCD")*6,categories=list("BDCA")),
            "batch":pd.Categorical(["late"]*12+["early"]*12,categories=["late","early"])})
        original=patsy.dmatrix(design,meta,return_type="dataframe")
        x=original.to_numpy();target=original.design_info.term_name_slices[contrast]
        baseline_target=list(range(target.start,target.stop))
        actual=build_design_matrix(meta,design,contrast)
        projectors=[]
        for matrix,columns in [(x,baseline_target),(actual[0],actual[2])]:
            nuisance=np.delete(matrix,columns,axis=1)
            nuisance_projection=nuisance@np.linalg.pinv(nuisance)
            residual=matrix[:,columns]-nuisance_projection@matrix[:,columns]
            projectors.append((nuisance_projection,residual@np.linalg.pinv(residual)))
        for left,right in zip(projectors[0],projectors[1]):
            np.testing.assert_allclose(left,right,atol=2e-13,rtol=2e-13)
