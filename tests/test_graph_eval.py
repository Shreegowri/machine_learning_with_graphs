import numpy as np
from scipy import sparse

from correct_smooth.propagation import normalize
from cs_arrivals.graph_eval import GraphStudy, stratified_panel
from cs_arrivals.propagation import frozen


def test_episode_classifications_equal_complete_graph_and_seed_placement():
    # Two old components; each small episode can attach to both, one, or neither.
    rng = np.random.default_rng(234)
    nold, nnew = 48, 35
    a = np.zeros((nold + nnew,)*2,np.float32)
    for s,t in [(0,24),(24,48),(48,nold+nnew)]:
        a[s:t,s:t] = rng.random((t-s,t-s)) < .15
    a[nold:, :nold] = rng.random((nnew,nold)) < .04
    a = np.maximum(a,a.T)
    np.fill_diagonal(a,0)
    y = np.arange(len(a)) % 3
    p = rng.uniform(size=(len(a),3)).astype("f")
    p /= p.sum(1,keepdims=True)
    target = stratified_panel(y[nold:],32,123)
    study = GraphStudy(sparse.csr_matrix(a),np.arange(nold),nold+np.arange(nnew),
                       np.arange(10,15),target,123,native_communities=np.arange(len(a)) % 5)
    train = np.arange(10)
    predict = frozen(dict(ac=.5,asm=.9,steps=9))
    results = study.evaluate(y,p,train,predict,budget=30,policy="random",accept_sigma=True)
    assert len(results["structure"]) == 15
    cs_records = {(r["batch_size"],r["retention"],bool(r["peers"]),r["cohort"]):r
                  for r in results["scores"] if r["method"]=="cs"}
    for size in (0,16,1):
        for frac in (0.,.25,1.):
            for peers in ((False,) if size==1 else (False,True)):
                episodes = [np.arange(nnew)] if size==0 else [target[j:j+size] for j in range(0,len(target),size)]
                predictions = []
                for arr in episodes:
                    cross = study.links[frac][arr]
                    peer = study.peers[arr][:,arr] if peers else sparse.csr_matrix((len(arr),len(arr)))
                    full = sparse.bmat([[study.old_a,cross.T],[cross,peer]],format="csr",dtype=np.float32)
                    ref = predict(normalize(full),p[np.r_[np.arange(nold),nold+arr]],train,y[train])["cs"].argmax(1)
                    predictions.append(ref[nold:])
                    if size == 0:
                        assert cs_records[0,frac,peers,"existing_test"]["accuracy"] == (ref[study.test] == y[study.test]).mean()
                pred = np.concatenate(predictions)
                if size == 0:
                    assert cs_records[0,frac,peers,"arriving_all"]["accuracy"] == (pred == y[nold:]).mean()
                    pred = pred[target]
                assert cs_records[size,frac,peers,"arriving_matched"]["accuracy"] == (pred == y[nold+target]).mean()
    for summary in results["community_summary"]:
        expected = len(study.test) if summary["cohort"]=="existing_test" else len(study.arrival)
        assert summary["eligible_nodes"] + summary["small_nodes"] + summary["unknown_nodes"] == expected
    strata = [r for r in results["groups"] if r["cohort"]=="arriving_all" and r["batch_size"]==0 and r["retention"]==0 and r["peers"]==0]
    isolate = next(r for r in strata if r["group"]=="isolated")
    assert isolate["n"] == nnew and isolate["mlp_correct"] == isolate["cs_correct"]
    assert set(np.unique(y[nold+target]))==set(np.unique(y[nold:]))
    assert np.array_equal(stratified_panel(y[nold:],32,123),target)


def test_edge_accounting_and_homophily_with_missing_neighbors():
    a = np.zeros((7,7),np.float32)
    for left,right in [(0,1),(2,3),(0,4),(1,5),(4,5)]:
        a[left,right] = a[right,left] = 1
    y = np.array([0,0,1,0,0,1,1])
    s = GraphStudy(sparse.csr_matrix(a),np.arange(4),np.arange(4,7),np.array([3]),np.arange(3),12)
    p = np.tile([.6,.4],(7,1)).astype("f")
    r = s.evaluate(y,p,np.array([0,2]),frozen(dict(ac=.5,asm=.9,steps=5)),budget=30,policy="random",accept_sigma=True)
    main = next(row for row in r["structure"] if row["batch_size"]==0 and row["retention"]==1 and row["peers"])
    assert (main["old_edges"],main["cross_edges"],main["peer_edges"],main["isolates"]) == (2,2,1,1)
    assert main["old_h"]==.5 and main["cross_h"]==.5 and main["peer_h"]==0
    assert main["graph_h_after"]==2/5
    empty = next(row for row in r["structure"] if row["batch_size"]==0 and row["retention"]==0 and not row["peers"])
    assert empty["arriving_node_h"] is None and empty["graph_h_change"]==0
