import numpy as np
import pytest
import torch
from scipy import sparse

from cs_arrivals.availability import acquisitions, classify, correction, operator, smooth, tune
from cs_arrivals.propagation import corrected, frozen, normalize, select, smoothed


def test_acquisition_without_labels():
    # Ties and a narrow candidate set exercise redistribution when bands run out.
    old = np.arange(200) * 2
    degree = np.repeat([0, 1, 3, 19], [70, 55, 60, 15])
    pool_ids = old[::2]
    thresholds = np.quantile(degree, [.25,.5,.75])
    arms = acquisitions(old, pool_ids, degree, thresholds, 4012, 10)
    again = acquisitions(old, pool_ids, degree, thresholds, 4012, 10)
    assert len(arms) == 9
    for arm, repeat in zip(arms, again):
        assert len(np.unique(arm["train"])) == 20
        assert len(np.unique(arm["pool"])) == 40
        assert np.isin(arm["pool"], pool_ids).all()
        assert np.isin(arm["train"], arm["pool"]).all()
        np.testing.assert_array_equal(arm["train"], repeat["train"])
        peers = [other for other in arms if other["contact"] == arm["contact"]]
        for peer in peers:
            np.testing.assert_array_equal(arm["pool"], peer["pool"])
        if arm["policy"] == "degree_coverage":
            available = arm["train_bands"] < arm["pool_bands"]
            assert arm["train_bands"].max() <= arm["train_bands"][available].min() + 1
    ranks = [arm["pool_rank"] for arm in arms if arm["policy"] == "random"]
    assert ranks[0] < ranks[1] < ranks[2]


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_batched_propagation_matches_scalar_reference(device):
    edges = np.array([[0,1],[0,2],[1,3],[2,3],[3,4],[4,5],[5,6],[6,1]])
    graph = sparse.coo_matrix((np.ones(len(edges),dtype=np.float32),edges.T), shape=(8,8)).tocsr()
    graph = graph + graph.T
    op = operator(graph,device)
    ref = normalize(graph)
    probabilities = np.random.default_rng(77).dirichlet([1,1,1],size=(8,3)).astype("float32")
    train = np.array([[0,4],[1,2],[2,6]])
    y = np.array([2,0,1,1,0,1,0,2])
    val = np.array([3,5])
    # One arm has zero error at all seeds; node 7 is isolated.
    probabilities[train[2],2] = np.eye(3)[y[train[2]]]
    p, ids, labels = [torch.as_tensor(a,device=device) for a in (probabilities,train,y[train])]
    cfg = {"correction_grid":[0.,.5,.9], "smoothing_grid":[0.,.5,.9], "steps":50}
    best, acc = tune(op,p,ids,labels,val,torch.as_tensor(y[val],device=device),cfg)
    pred = classify(op,p,ids,labels,best,cfg["steps"])
    c = correction(op,p,labels,ids,.9,50)
    s = smooth(op,c,labels,ids,.5,50)
    for k, tr in enumerate(train):
        expected_c = corrected(ref,probabilities[:,k],tr,y[tr],.9,50)
        expected_s = smoothed(ref,expected_c,tr,y[tr],.5,50)
        np.testing.assert_allclose(c[:,k].cpu(), expected_c, atol=3e-6)
        np.testing.assert_allclose(s[:,k].cpu(), expected_s, atol=3e-6)
        pars = select(ref,probabilities[:,k],tr,y[tr],val,y[val],cfg)
        np.testing.assert_allclose(best[k],[pars["ac"],pars["asm"]])
        assert acc[k] == pars["validation_accuracy"]
        out = frozen(pars)(ref,probabilities[:,k],tr,y[tr])["cs"]
        np.testing.assert_array_equal(pred[:,k],out.argmax(1))


def test_appendix_g_reported_results():
    import json
    import pandas as pd
    from cs_arrivals.availability_rebuild import (
        ARCHIVE, SPLITS, availability_summaries, findings, read_panel, table_17,
    )

    data = read_panel(SPLITS)
    summary, repair, purchases = availability_summaries(data)
    assert (len(data), len(summary), len(repair), len(purchases)) == (10800, 108, 24, 72)
    expected = pd.read_csv(ARCHIVE / "availability_table_17.csv")
    pd.testing.assert_frame_equal(table_17(repair).round(2), expected)
    observed = findings(data, repair, purchases)
    saved = json.loads((ARCHIVE / "findings.json").read_text(encoding="utf-8"))
    for key in ("fits", "fits_missing_classes", "joint_repair", "purchases"):
        assert observed[key] == saved[key]
    case = "roman_empire_10_high_contact"
    assert observed[case] == pytest.approx(saved[case])
