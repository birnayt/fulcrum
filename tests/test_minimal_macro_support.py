"""Minimal support refinement; preserve published partitions and empty-leaf parity.

The rejected forest and global metric tests remain in their experiment worktrees.
This policy refines mixed macros instead of reallocating a fixed macro budget.
"""
from types import SimpleNamespace
import numpy as np
import pytest
from fulcrum.gauge import compute_heat_trace_weights
from fulcrum.wfr import normal_bundle_macro_wfr_pullback

def _separate_populations(diffuse_leaves, batch_shift=0.):
    # Three compact populations and one finely partitioned continuous population.
    # Disconnected normalized heat coordinates put the compact populations at
    # equal angular distances; Ward can merge them before the diffuse leaves.
    m=diffuse_leaves+3
    centroids=np.zeros((m,3))
    centroids[:3]=[[-10,0,0],[10,0,0],[0,-10,0]]
    centroids[3:,0]=np.linspace(-.5,.5,diffuse_leaves)
    centroids[3:,1]=10
    gram=np.eye(m)
    for j in range(3,m-1):
        gram[j,j+1]=gram[j+1,j]=.5

    points=[];donors=[];leaves=[]
    sample_mass=[]
    for d in range(8):
        counts=[100,25 if d<4 else 200,100]+[4]*diffuse_leaves
        sample_mass.append(np.array(counts)/sum(counts))
        for j,n in enumerate(counts):
            phase=2*np.pi*np.arange(n)/n
            noise=.01*np.column_stack([np.cos(phase),np.sin(phase),np.zeros(n)])
            offset=np.array([0,batch_shift if d>=4 else 0,0])
            points.append(centroids[j]+noise+offset)
            donors.extend([d]*n);leaves.extend([j]*n)
    z=np.vstack(points).astype(np.float32)
    qm=SimpleNamespace(
        donor_names=list(range(8)),leaf_masses=np.mean(sample_mass,axis=0),
        gram_leaves=gram,
        leaf_centroids=centroids,leaf_iso_vars=np.full(m,.0001),
        donor_codes=np.array(donors),cell_leaf_hard=np.array(leaves),
    )
    _,ev,U,tau=compute_heat_trace_weights(gram,qm.leaf_masses,500.)
    return z,qm,ev,U,tau



def _assert_published_macro_spans_components(qm, ev, U, tau):
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import pdist
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    m=len(qm.leaf_masses)
    target=int(np.clip(round(np.exp(-tau*ev).sum()),2,m))
    assert target<m
    coords=U*np.exp(-.5*tau*ev)[None,:]
    coords/=np.maximum(np.linalg.norm(coords,axis=1,keepdims=True),1e-12)
    labels=fcluster(linkage(pdist(coords),method='ward'),t=target,criterion='maxclust')-1
    _,component=connected_components(csr_matrix(qm.gram_leaves),directed=False)
    assert any(len(np.unique(component[labels==j]))>1 for j in np.unique(labels))
    return labels


def test_close_disconnected_populations_do_not_translate():
    z,qm,ev,U,tau=_separate_populations(24)
    for leaf in [0,1]:
        delta=qm.leaf_centroids[leaf,0]*(-.99)
        z[qm.cell_leaf_hard==leaf,0]+=delta
        qm.leaf_centroids[leaf,0]+=delta
    for leaf in range(3,27):
        delta=qm.leaf_centroids[leaf,0]*3
        z[qm.cell_leaf_hard==leaf,0]+=delta
        qm.leaf_centroids[leaf,0]+=delta
    _assert_published_macro_spans_components(qm,ev,U,tau)
    aligned,_,displacement=normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device='cpu')
    compact=qm.cell_leaf_hard<3
    np.testing.assert_array_equal(displacement[compact],0.)
    np.testing.assert_array_equal(aligned[compact],z[compact])


@pytest.mark.parametrize('diffuse_leaves',[12,24,48])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_pure_abundance_change_does_not_translate_separate_populations(diffuse_leaves,device):
    if device=='cuda':
        torch=pytest.importorskip('torch')
        if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    z,qm,ev,U,tau=_separate_populations(diffuse_leaves)
    # Ensure this is a coarsening regression, not the no-coarsening early path.
    assert 2<round(np.exp(-tau*ev).sum())<len(qm.leaf_masses)
    _assert_published_macro_spans_components(qm,ev,U,tau)
    aligned,_,displacement=normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device=device)
    compact=qm.cell_leaf_hard<3
    np.testing.assert_array_equal(displacement[compact],0.)
    np.testing.assert_array_equal(aligned[compact],z[compact])


def test_real_coordinate_shift_is_still_corrected():
    z,qm,ev,U,tau=_separate_populations(12,batch_shift=.25)
    aligned,_,displacement=normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device='cpu')
    stable=qm.cell_leaf_hard==0
    left=stable&(qm.donor_codes<4);right=stable&(qm.donor_codes>=4)
    before=np.linalg.norm(z[right].mean(axis=0)-z[left].mean(axis=0))
    after=np.linalg.norm(aligned[right].mean(axis=0)-aligned[left].mean(axis=0))
    assert before>.24
    assert after<.1
    assert displacement[stable].mean()>.05



def test_minimal_refinement_keeps_unmixed_labels_and_appends_pieces():
    from fulcrum.wfr import _refine_macro_support
    labels=np.array([0,1,1,2,2,0,1,2])
    gram=np.zeros((8,8));gram[:5,:5]=1;gram[5:,5:]=1
    actual=_refine_macro_support(labels,gram)
    np.testing.assert_array_equal(actual,[0,1,1,2,2,3,4,5])
    np.testing.assert_array_equal(labels,[0,1,1,2,2,0,1,2])


def test_ghost_components_do_not_spend_real_macro_budget():
    from fulcrum.wfr import _refine_macro_support
    gram=np.zeros((25,25));gram[:20,:20]=1
    labels=np.r_[np.arange(20)%6,np.zeros(5,dtype=int)]
    actual=_refine_macro_support(labels,gram)
    np.testing.assert_array_equal(actual[:20],labels[:20])
    assert len(np.unique(actual[:20]))==6
    assert len(np.unique(actual[20:]))==5
    assert set(actual[:20]).isdisjoint(actual[20:])


def test_common_refinement_splits_exactly_the_mixed_original_macros():
    from fulcrum.wfr import _refine_macro_support
    from scipy.sparse.csgraph import connected_components
    rng=np.random.default_rng(413)
    for _ in range(10):
        n=37;component=rng.integers(0,6,n);labels=rng.integers(0,9,n)
        gram=(component[:,None]==component[None,:]).astype(float)
        actual=_refine_macro_support(labels,gram)
        count,found=connected_components(gram,directed=False)
        expected_equivalence=(labels[:,None]==labels[None,:])&(found[:,None]==found[None,:])
        np.testing.assert_array_equal(actual[:,None]==actual[None,:],expected_equivalence)
        for label in np.unique(labels):
            first=np.flatnonzero(labels==label)[0]
            assert actual[first]==label


@pytest.mark.parametrize('bridge',[1e-4,1e-8,1e-12])
def test_connected_pullback_is_bit_exact(monkeypatch,bridge):
    import fulcrum.wfr as wfr
    z,qm,ev,U,tau=_separate_populations(24)
    for leaf in range(3):qm.gram_leaves[leaf,3]=qm.gram_leaves[3,leaf]=bridge
    _,ev,U,tau=compute_heat_trace_weights(qm.gram_leaves,qm.leaf_masses,500.)
    with monkeypatch.context() as context:
        context.setattr(wfr,'_refine_macro_support',lambda labels,gram:labels)
        expected=wfr.normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device='cpu')
    actual=wfr.normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device='cpu')
    for got,before in zip(actual,expected):np.testing.assert_array_equal(got,before)


def test_disconnected_unmixed_coarsening_keeps_published_outputs(monkeypatch):
    import fulcrum.wfr as wfr
    from scipy.cluster.hierarchy import linkage,fcluster
    from scipy.spatial.distance import pdist
    z,qm,ev,U,tau=_separate_populations(12)
    m=len(qm.leaf_masses)
    groups=np.arange(m)//5
    qm.gram_leaves=(groups[:,None]==groups[None,:]).astype(float)
    _,ev,U,_=compute_heat_trace_weights(qm.gram_leaves,qm.leaf_masses,500.)
    tau=100.
    target=round(np.exp(-tau*ev).sum())
    assert 2<=target<m
    coords=U*np.exp(-.5*tau*ev)[None,:]
    coords/=np.linalg.norm(coords,axis=1,keepdims=True)
    labels=fcluster(linkage(pdist(coords),method='ward'),t=target,criterion='maxclust')-1
    assert all(len(np.unique(groups[labels==j]))==1 for j in np.unique(labels))
    np.testing.assert_array_equal(wfr._refine_macro_support(labels,qm.gram_leaves),labels)
    with monkeypatch.context() as context:
        context.setattr(wfr,'_refine_macro_support',lambda labels,gram:labels)
        expected=wfr.normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device='cpu')
    actual=wfr.normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device='cpu')
    for got,before in zip(actual,expected):np.testing.assert_array_equal(got,before)



def test_ghost_only_splits_preserve_full_pullback_bit_exact(monkeypatch):
    import fulcrum.wfr as wfr
    z,qm,_,_,_=_separate_populations(24)
    n=len(qm.leaf_masses);ghosts=3
    qm.leaf_masses=np.r_[qm.leaf_masses,np.zeros(ghosts)]
    qm.leaf_iso_vars=np.r_[qm.leaf_iso_vars,np.full(ghosts,.0001)]
    qm.leaf_centroids=np.vstack([qm.leaf_centroids,np.zeros((ghosts,3))])
    qm.gram_leaves=np.zeros((n+ghosts,n+ghosts))
    qm.gram_leaves[:n,:n]=1
    qm.gram_leaves[n:,n:]=np.eye(ghosts)
    _,ev,U,tau=compute_heat_trace_weights(qm.gram_leaves,qm.leaf_masses,500.)
    target=int(np.clip(round(np.exp(-tau*ev).sum()),2,n+ghosts))
    assert 4<=target<n+ghosts
    # A controlled valid tied Ward cut with unused slots and mixed ghost leaves.
    labels=np.r_[np.arange(n)%4,np.zeros(ghosts,dtype=int)]
    monkeypatch.setattr(wfr,'fcluster',lambda *args,**kwargs:labels+1)
    refined=wfr._refine_macro_support(labels,qm.gram_leaves)
    np.testing.assert_array_equal(refined[:n],labels[:n])
    assert np.all(refined[n:]!=labels[n:])
    assert int(refined.max())+1>target
    with monkeypatch.context() as context:
        context.setattr(wfr,'_refine_macro_support',lambda labels,gram:labels)
        expected=wfr.normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device='cpu')
    actual=wfr.normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device='cpu')
    for got,before in zip(actual,expected):np.testing.assert_array_equal(got,before)


def test_active_refinement_tensor_statistics_on_cpu(monkeypatch):
    torch=pytest.importorskip('torch')
    import fulcrum.wfr as wfr
    z,qm,ev,U,tau=_separate_populations(12)
    _assert_published_macro_spans_components(qm,ev,U,tau)
    repeats=int(np.ceil(50000/len(z)))
    z=np.tile(z,(repeats,1))
    qm.donor_codes=np.tile(qm.donor_codes,repeats)
    qm.cell_leaf_hard=np.tile(qm.cell_leaf_hard,repeats)
    assert len(z)>=50000
    with monkeypatch.context() as context:
        context.setattr(wfr,'_resolve_torch_device',lambda _:None)
        expected=wfr.normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device='cpu')
    original=wfr._collect_stats_cuda
    calls=[]
    def checked(*args):
        calls.append(args[-1].type)
        return original(*args)
    monkeypatch.setattr(wfr,'_collect_stats_cuda',checked)
    # The public CPU resolver normally selects NumPy. Explicitly exercise the
    # tensor implementation on CPU here; this is not GPU coverage.
    monkeypatch.setattr(wfr,'_resolve_torch_device',lambda _:torch.device('cpu'))
    actual=wfr.normal_bundle_macro_wfr_pullback(z,qm,ev,U,tau,device='cpu')
    assert calls==['cpu']
    for got,before in zip(actual,expected):
        np.testing.assert_allclose(got,before,atol=8*np.finfo(np.float32).eps,rtol=8*np.finfo(np.float32).eps)


def test_asymmetric_gram_and_zero_diagonal_isolated_leaf():
    from fulcrum.wfr import _refine_macro_support
    gram=np.array([[1.,1.,0.],[0.,1.,0.],[0.,0.,0.]])
    np.testing.assert_array_equal(_refine_macro_support(np.zeros(3,dtype=int),gram),[0,0,1])
