"""Exact reset-to-existing arrival episodes and evaluation-only network statistics.

All public split arguments use explicit global IDs or local positions as named.
Target labels enter only cohort construction and evaluation. The predictor sees
the symmetric propagation operator, base probabilities and selected train labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata

from correct_smooth.propagation import normalize
from .graph_support.diagnostics import fit_communities


def stratified_panel(arrival_labels, count, seed):
    """Random representative panel, proportional subject to a one-per-class floor."""
    _, inverse, available = np.unique(arrival_labels, return_inverse=True, return_counts=True)
    count = min(int(count), len(inverse))
    if count < len(available):
        raise ValueError("Panel must have a place for every arrival class")
    rng = np.random.default_rng(seed + 890013)
    target = count * available / available.sum()
    quotas = np.ones(len(available), dtype=int)
    order = rng.permutation(len(available))
    while quotas.sum() < count:
        priority = np.where(quotas < available, target - quotas, -np.inf)
        quotas[order[np.argmax(priority[order])]] += 1
    panel = np.concatenate([rng.choice(np.flatnonzero(inverse == c), size=n, replace=False)
                            for c, n in enumerate(quotas)])
    return rng.permutation(panel)


def _div(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b != 0)


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _rho(x, y):
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return None
    x, y = x[valid], y[valid]
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    a, b = rankdata(x), rankdata(y)
    a -= a.mean()
    b -= b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _row_matches(a, left_y, right_y):
    rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    return np.bincount(rows, weights=left_y[rows] == right_y[a.indices], minlength=a.shape[0]).astype(np.int64)


def _majority_community(links, old_membership):
    """Modal old-neighbor membership, smallest ID for ties; no links -> -1."""
    membership = np.full(links.shape[0], -1, dtype=np.int64)
    if links.nnz:
        edges = links.tocoo()
        groups = old_membership[edges.col]
        counts = sparse.csr_matrix((np.ones(len(groups), dtype=np.int32), (edges.row, groups)),
                                   shape=(links.shape[0], int(old_membership.max()) + 1))
        active = np.flatnonzero(np.diff(counts.indptr))
        membership[active] = np.asarray(counts[active].argmax(axis=1)).ravel()
    return membership


def _class_choices(values):
    values = np.asarray(values)
    return values if values.ndim == 1 else values.argmax(axis=1)


def _scores(y, pred, classes):
    conf = np.bincount(y * classes + pred, minlength=classes * classes).reshape(classes, classes)
    denominator = conf.sum(0) + conf.sum(1)
    f1 = np.divide(2 * conf.diagonal(), denominator, out=np.zeros(classes), where=denominator > 0)
    return {"n": len(y), "accuracy": float(np.mean(y == pred)), "macro_f1": float(f1.mean())}


@dataclass
class Episode:
    arrival: np.ndarray
    links: sparse.csr_matrix       # arrivals x old
    peers: sparse.csr_matrix
    old: np.ndarray                # all existing nodes, or exactly the touched components
    operator: sparse.csr_matrix


class GraphStudy:
    def __init__(self, adjacency, existing_ids, arrival_ids, existing_test_local, query_local,
                 seed, *, native_communities=None):
        self.old = np.asarray(existing_ids, dtype=np.int64)
        self.arrival = np.asarray(arrival_ids, dtype=np.int64)
        self.test = np.asarray(existing_test_local, dtype=np.int64)
        self.query = np.asarray(query_local, dtype=np.int64)
        self.seed = int(seed)
        self.native = None if native_communities is None else np.asarray(native_communities)
        self.old_a = adjacency[self.old][:, self.old].tocsr()
        self.old_op = normalize(self.old_a)
        self.cross = adjacency[self.arrival][:, self.old].tocsr()
        self.peers = adjacency[self.arrival][:, self.arrival].tocsr()
        self.cross.sort_indices()
        draws = np.random.default_rng(seed + 890017).random(self.cross.nnz)
        quarter = self.cross.copy()
        quarter.data *= draws < .25
        quarter.eliminate_zeros()
        self.links = {0.: sparse.csr_matrix(self.cross.shape, dtype=np.float32), .25: quarter, 1.: self.cross}
        _, self.components = connected_components(self.old_a, directed=False)
        self.old_degree = np.diff(self.old_a.indptr)
        self.degree_cuts = np.quantile(self.old_degree, [.25, .50, .75])
        self.old_community = None
        self.full = {}
        self.nodes = {}
        self.summaries_seen = set()
        self.selection_full_cache = {}
        self.all_old = np.arange(len(self.old))
        self.all_new = np.arange(len(self.arrival))
        if len(np.unique(self.query)) != len(self.query) or np.any((self.query < 0) | (self.query >= len(self.arrival))):
            raise ValueError("Invalid arrivals panel positions")

    def _episode(self, episode, retention, peers, full):
        key = retention, peers
        if full and key in self.full:
            return self.full[key]
        cross = self.links[retention]
        cross = cross if full else cross[episode]
        size = len(episode)
        peer = (self.peers if full else self.peers[episode][:, episode]) if peers else sparse.csr_matrix((size, size), dtype=np.float32)
        if full:
            old = self.all_old
        else:
            touched = np.unique(self.components[cross.indices])
            old = np.flatnonzero(np.isin(self.components, touched)) if len(touched) else np.empty(0, dtype=int)
        if full and not cross.nnz:
            operator = None  # independent existing and arriving blocks evaluated separately
        elif not full and not len(old):
            operator = normalize(peer)
        else:
            old_a = self.old_a if full else self.old_a[old][:, old]
            c = cross if full else cross[:, old]
            a = sparse.bmat([[old_a, c.T], [c, peer]], format="csr", dtype=np.float32)
            operator = normalize(a)
        out = Episode(episode, cross, peer, old, operator)
        if full:
            self.full[key] = out
        return out

    def _information(self, e, y_old, y_new, full, key):
        if full and key in self.nodes:
            return self.nodes[key]
        if self.old_community is None:
            self.old_community, _ = fit_communities(self.old_a, self.seed)
            self.old_matches = _row_matches(self.old_a, y_old, y_old)
        episode_y = y_new[e.arrival]
        cross_degrees = np.diff(e.links.indptr)
        peer_degrees = np.diff(e.peers.indptr)
        cross_matches = _row_matches(e.links, episode_y, y_old)
        peer_matches = _row_matches(e.peers, episode_y, episode_y)
        community = _majority_community(e.links, self.old_community)
        all_degree = cross_degrees + peer_degrees
        new = dict(degree=all_degree, cross=cross_degrees, h=_div(cross_matches + peer_matches, all_degree),
                   community=community)
        c_t = e.links.T.tocsr()
        degree = self.old_degree + np.diff(c_t.indptr)
        h_old = _div(self.old_matches + _row_matches(c_t, y_old, episode_y), degree)
        old = dict(degree=degree[self.test], cross=np.diff(c_t.indptr)[self.test],
                   h=h_old[self.test], community=self.old_community[self.test])
        old_n, old_k = self.old_a.nnz // 2, self.old_matches.sum() // 2
        cross_n, cross_k = e.links.nnz, cross_matches.sum()
        peer_n, peer_k = e.peers.nnz // 2, peer_matches.sum() // 2
        defined = (self.old_degree > 0) & (degree > 0)
        delta = (h_old - _div(self.old_matches, self.old_degree))[defined]
        struct = {"old_edges": old_n, "old_agree": old_k, "cross_edges": cross_n, "cross_agree": cross_k,
                  "peer_edges": peer_n, "peer_agree": peer_k,
                  "after_h": _div(old_k+cross_k+peer_k,old_n+cross_n+peer_n).item(),
                  "existing_node_h_change": delta.mean() if len(delta) else np.nan,
                  "existing_node_h_change_count": int(len(delta)), "isolates": int((all_degree == 0).sum())}
        if self.native is not None:
            new["native"] = self.native[self.arrival[e.arrival]]
            old["native"] = self.native[self.old[self.test]]
        if full:
            self.nodes[key] = new, old, struct
        return new, old, struct

    def _seed_details(self, e, train, full):
        train_mask = np.zeros(len(self.old), dtype=np.int8)
        train_mask[train] = 1
        nb = np.asarray(e.links @ train_mask).ravel()
        # Seed reachability is exact even when arrivals bridge old components.
        from .graph_support.protocol_diagnostics import _seed_reach
        reach = _seed_reach(self.components, train, e.links, e.peers)
        new = dict(labeled=nb > 0, reachable=reach)
        existing = {}
        if full:
            old_nb = np.asarray(self.old_a[self.test] @ train_mask).ravel()
            if e.links.nnz:
                links = e.links.tocoo()
                count = int(self.components.max()) + 1
                row, col = self.components[links.col], count + links.row
                p = e.peers.tocoo()
                r = np.concatenate([row, col, count + p.row])
                c = np.concatenate([col, row, count + p.col])
                compact = sparse.csr_matrix((np.ones(len(r), dtype=np.int8), (r, c)),
                                            shape=(count + len(e.arrival),)*2)
                _, cc = connected_components(compact, directed=False)
                available = np.isin(cc[self.components[self.test]], cc[self.components[train]])
            else:
                available = np.isin(self.components[self.test], self.components[train])
            existing = dict(labeled=old_nb > 0, reachable=available)
        return new, existing

    def _predictions(self, e, all_p, train, train_y, predict, full, sigma, accept_sigma, old_cache):
        base_new = all_p[self.arrival[e.arrival]]
        selected = np.isin(train, e.old)
        mapped = np.searchsorted(e.old, train[selected])
        def run(op, values, local_train, labels):
            out = predict(op, values, local_train, labels, **({"sigma": sigma} if accept_sigma else {}))
            return {"mlp": values.argmax(1), **{k: _class_choices(v) for k,v in out.items()}}
        def seedless():
            if not e.peers.nnz:
                return {k: base_new.argmax(1) for k in old_cache}
            # Include all training rows as isolated placeholders if the callback requires them.
            if accept_sigma:
                return run(normalize(e.peers), base_new, np.empty(0,dtype=int), train_y[:0])
            pad = len(train)
            op = sparse.block_diag((sparse.csr_matrix((pad,pad)), normalize(e.peers)), format="csr")
            p = np.concatenate([all_p[self.old[train]],base_new])
            out = run(op,p,np.arange(pad),train_y)
            return {k:v[pad:] for k,v in out.items()}
        if not e.links.nnz:
            return seedless(), old_cache if full else {}
        local_p = np.concatenate([all_p[self.old[e.old]],base_new])
        operator = e.operator
        nold = len(e.old)
        if accept_sigma or selected.all():
            outputs = run(operator,local_p,mapped,train_y[selected])
        else:
            # The global training-residual norm must include even disconnected components.
            omitted = train[~selected]
            t = np.concatenate([mapped, np.arange(len(local_p),len(local_p)+len(omitted))])
            operator = sparse.block_diag((operator,sparse.csr_matrix((len(omitted),len(omitted)))),format="csr")
            local_p = np.concatenate([local_p, all_p[self.old[omitted]]])
            outputs = run(operator,local_p,t,np.concatenate([train_y[selected],train_y[~selected]]))
        return ({k:v[nold:nold+len(e.arrival)] for k,v in outputs.items()},
                {k:v[self.test] for k,v in outputs.items()} if full else {})

    def _summarize(self, output, meta, y, predictions, info, classes, detailed):
        for method, pred in predictions.items():
            output["scores"].append(dict(**meta,method=method,**_scores(y,pred,classes)))
        base, cs = predictions["mlp"] == y, predictions["cs"] == y
        degree_group = np.searchsorted(self.degree_cuts,info["degree"],side="left") + 1
        h = info["h"]
        groups = {f"degree_q{q}": degree_group == q for q in range(1,5)}
        if detailed:
            groups.update({"isolated": info["degree"] == 0, "no_seed_path": ~info["reachable"],
                           "seed_path": info["reachable"], "labeled_neighbor": info["labeled"],
                           "no_labeled_neighbor": ~info["labeled"], "cross_0": info["cross"] == 0,
                           "cross_1_2": (info["cross"] >= 1) & (info["cross"] <= 2),
                           "cross_3plus": info["cross"] >= 3, "h_low": h < .25,
                           "h_mid": (h >= .25) & (h < .75), "h_high": h >= .75})
        for group, mask in groups.items():
            output["groups"].append(dict(**meta,group=group,n=int(mask.sum()),
                                         mlp_correct=int(base[mask].sum()),cs_correct=int(cs[mask].sum())))
        gain = cs.astype(int) - base.astype(int)
        for g,mask in [("all",np.ones(len(y),bool))] + [(f"degree_q{q}",degree_group==q) for q in range(1,5)]:
            finite = mask & np.isfinite(h)
            output["correlations"].append(dict(**meta,group=g,n=int(finite.sum()),
                rho_h_error=_rho(h[finite], (~cs[finite]).astype(float)),
                rho_h_mlp_error=_rho(h[finite], (~base[finite]).astype(float)),
                rho_h_gain=_rho(h[finite],gain[finite])))

    def _communities(self, output, meta, e, new_info, y_old, y_new, old_pred, new_pred):
        """Community statistics for each full-batch graph in the 30% random arm.

        Keep separate rows for groups with >=5 test nodes. Smaller groups and
        unknown memberships remain counted explicitly in the aggregate summary.
        IDs are local to a split except for native, externally observed groups.
        """
        for definition, old_ids, new_ids in [
            ("louvain", self.old_community, new_info["community"]),
            *([("observed", self.native[self.old], self.native[self.arrival])]
              if self.native is not None else [])
        ]:
            ids = np.concatenate([old_ids, new_ids])
            labels = np.concatenate([y_old, y_new])
            old_edges = sparse.triu(self.old_a, k=1, format="coo")
            cross = e.links.tocoo()
            pe = sparse.triu(e.peers, k=1,format="coo")
            nold = len(self.old)
            left = np.concatenate([old_edges.row,cross.col,nold+pe.row])
            right = np.concatenate([old_edges.col,nold+cross.row,nold+pe.col])
            groups, group = np.unique(ids,return_inverse=True)
            total = len(groups)
            def ct(ind,weights=None):
                return np.bincount(ind,weights=weights,minlength=total)
            a, b = group[left], group[right]
            same_y = labels[left] == labels[right]
            inner = a == b
            internal = ct(a[inner])
            internal_true = ct(a[inner],same_y[inner])
            before_mask = (right < nold) & inner
            before = ct(a[before_mask])
            before_true = ct(a[before_mask],same_y[before_mask])
            incident = ct(a) + ct(b)
            incident_true = ct(a,same_y) + ct(b,same_y)
            boundary = incident - 2 * internal
            boundary_true = incident_true - 2 * internal_true
            hints = _div(internal_true,internal)
            for cohort, indices, y, pred in [
                ("existing_test",self.test,y_old[self.test],old_pred),
                ("arriving_all",nold+self.all_new,y_new,new_pred)]:
                g = group[indices]
                count = ct(g)
                ok = ct(g, pred["cs"] == y)
                ok_base = ct(g, pred["mlp"] == y)
                eligible = (count >= 5) & (groups >= 0)
                for k in np.flatnonzero(eligible):
                    output["communities"].append(dict(**meta,cohort=cohort,definition=definition,
                        community=int(groups[k]),n=int(count[k]),cs_correct=int(ok[k]),mlp_correct=int(ok_base[k]),
                        internal_edges=int(internal[k]),internal_same=int(internal_true[k]),
                        old_internal_edges=int(before[k]),old_internal_same=int(before_true[k]),
                        boundary_edges=int(boundary[k]),boundary_same=int(boundary_true[k]),
                        incident_endpoints=int(incident[k]),incident_same=int(incident_true[k])))
                use = eligible & np.isfinite(hints)
                error = 1 - _div(ok,count)
                output["community_summary"].append(dict(**meta,cohort=cohort,definition=definition,
                    communities=int((groups>=0).sum()),eligible=int(eligible.sum()),
                    eligible_with_h=int(use.sum()),eligible_nodes=int(count[eligible].sum()),
                    small_nodes=int(count[(~eligible)&(groups>=0)].sum()),unknown_nodes=int(count[groups<0].sum()),
                    rho_internal_h_error=_rho(hints[use],error[use])))

    def evaluate(self, labels_global, probabilities_global, train_local, predict, *, budget, policy,
                 steps=50, protocol_policy="random", protocol_budget=30, accept_sigma=False,
                 old_predictions=None):
        """One fitted model. Labels are accessed as truth only by diagnostics.

        predict(S, probabilities, train_local, train_y) returns class-score
        matrices or argmax vectors, including 'cs'. For efficient exact small
        episodes opt into a fifth keyword sigma (global mean training-residual
        L1 norm); that callback must accept an empty local training set.

        budget is an integer % of existing nodes. batch_size=0 denotes all.
        old_predictions, if supplied, maps method to pre-arrival scores/argmax
        in existing-block row order and must correspond to the frozen model.
        """
        output = {k:[] for k in ["scores","groups","correlations","structure","communities","community_summary"]}
        y = np.asarray(labels_global,dtype=np.int64)
        p = np.asarray(probabilities_global)
        if p.shape[0] != len(y) or p.ndim != 2:
            raise ValueError("Probability rows must match global IDs")
        y_old, y_new = y[self.old], y[self.arrival]
        train = np.asarray(train_local,dtype=np.int64)
        train_y = y_old[train]
        n_classes = p.shape[1]
        train_p = p[self.old[train]]
        residual = -train_p.copy()
        residual[np.arange(len(train)),train_y] += 1
        sigma = float(np.abs(residual).sum() / len(train))
        full_protocols = policy == protocol_policy and budget == protocol_budget
        # Focal budget & placement comparison, plus isolated controls for all arms.
        configs = [(0,1.,True),(0,0.,False)]
        if policy == protocol_policy:
            configs += [(0,.25,True)]
        if full_protocols:
            configs = [(size,frac,peer) for size in (0,16,1) for frac in (0.,.25,1.)
                       for peer in ((False,) if size==1 else (False,True))]
        if old_predictions is None:
            old_predictions = predict(self.old_op, p[self.old],train,train_y,
                                      **({"sigma":sigma} if accept_sigma else {}))
        prev = {"mlp": p[self.old[self.test]].argmax(1)}
        prev.update({m:_class_choices(v)[self.test] for m,v in old_predictions.items()})
        for size,retention,peers in configs:
            full = size == 0
            cases = [self.all_new] if full else [self.query[i:i+size] for i in range(0,len(self.query),size)]
            meta = dict(batch_size=size,retention=retention,peers=int(peers))
            episode_info, episode_preds, structures = [],[],[]
            for episode in cases:
                e = self._episode(episode,retention,peers,full)
                new_pred,old_pred = self._predictions(e,p,train,train_y,predict,full,sigma,accept_sigma,prev)
                new,old,struct = self._information(e,y_old,y_new,full,(retention,peers))
                seeds,old_seeds = self._seed_details(e,train,full)
                episode_info.append({**new,**seeds})
                episode_preds.append(new_pred)
                structures.append(struct)
                if full:
                    self._summarize(output,dict(**meta,cohort="existing_test"),y_old[self.test],
                                    old_pred,{**old,**old_seeds},n_classes,True)
                    if full_protocols:
                        self._communities(output,meta,e,new,y_old,y_new,old_pred,new_pred)
            parts = np.concatenate(cases)
            info = {k:np.concatenate([v[k] for v in episode_info]) for k in episode_info[0]}
            predictions = {k:np.concatenate([v[k] for v in episode_preds]) for k in episode_preds[0]}
            if full:
                self._summarize(output,dict(**meta,cohort="arriving_all"),y_new,predictions,info,n_classes,True)
            if full_protocols:
                idx = self.query if full else np.arange(len(parts))
                self._summarize(output,dict(**meta,cohort="arriving_matched"),y_new[parts[idx]],
                    {k:v[idx] for k,v in predictions.items()},{k:v[idx] for k,v in info.items()},n_classes,True)
            key = (size,retention,peers)
            if key not in self.summaries_seen:
                def total(name):
                    return int(sum(v[name] for v in structures))
                def avg(name):
                    x = np.array([v[name] for v in structures],dtype=float)
                    return _finite(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None
                before = _finite(_div(structures[0]["old_agree"], structures[0]["old_edges"]))
                after = avg("after_h")
                output["structure"].append(dict(**meta,episodes=len(cases),arrivals=len(parts),
                    old_edges=int(structures[0]["old_edges"]),cross_edges=total("cross_edges"),
                    peer_edges=total("peer_edges"),old_h=before,cross_h=_finite(_div(total("cross_agree"),total("cross_edges"))),
                    peer_h=_finite(_div(total("peer_agree"),total("peer_edges"))),graph_h_after=after,
                    graph_h_change=None if before is None or after is None else after-before,
                    existing_node_h_change=avg("existing_node_h_change"),isolates=total("isolates"),
                    arriving_node_h=_finite(info["h"][np.isfinite(info["h"])].mean()) if np.isfinite(info["h"]).any() else None,
                    q25=float(self.degree_cuts[0]),q50=float(self.degree_cuts[1]),q75=float(self.degree_cuts[2])))
                self.summaries_seen.add(key)
        return output

