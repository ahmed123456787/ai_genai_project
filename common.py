# common.py : fonctions partagées par le notebook et l'interface
import re, math, collections
import numpy as np

def tok(s):
    return re.findall(r"\w+", s.lower())

def ranked(d):
    """doc_ids triés du meilleur au moins bon score."""
    return sorted(d, key=d.get, reverse=True)

def rrf_two(run_a, run_b, alpha=0.5, c=60, topk=100):
    """Fusion RRF de deux runs. run_a = BM25, run_b = dense.
    alpha = poids de run_a : un nombre (RRF classique = 0.5) ou un dict {qid: poids} (Adaptive)."""
    out = {}
    for qid in run_a:
        a = alpha[qid] if isinstance(alpha, dict) else alpha
        s = collections.defaultdict(float)
        for r, w in ((run_a[qid], a), (run_b[qid], 1 - a)):
            for rank, d in enumerate(ranked(r), 1):
                s[d] += w / (c + rank)
        out[qid] = dict(sorted(s.items(), key=lambda x: -x[1])[:topk])
    return out

def rrf_multi(runs_list, c=60, topk=100):
    """RRF à poids égaux entre plusieurs runs (ex. BM25 + plusieurs modèles denses)."""
    out = {}
    for qid in runs_list[0]:
        s = collections.defaultdict(float)
        for r in runs_list:
            for rank, d in enumerate(ranked(r[qid]), 1):
                s[d] += 1.0 / (c + rank)
        out[qid] = dict(sorted(s.items(), key=lambda x: -x[1])[:topk])
    return out

def with_tail(run, top_scores):
    """Les documents reclassés (top_scores) passent devant ; les autres candidats de `run`
    restent derrière dans leur ordre d'origine (on ne perd pas le Recall@50/100)."""
    out = {}
    for q, sc in top_scores.items():
        lo = min(sc.values())
        d = dict(sc)
        for i, doc in enumerate(x for x in ranked(run[q]) if x not in sc):
            d[doc] = lo - 1.0 - 0.001 * i
        out[q] = d
    return out

def query_features(q, idf):
    """Caractéristiques simples d'une requête (pour prédire alpha)."""
    t = tok(q)
    idfs = [idf.get(w, 0.0) for w in t] or [0.0]
    raw = q.split() or [""]
    special = sum(1 for w in raw if sum(ch.isupper() for ch in w) >= 2 or any(ch.isdigit() for ch in w))
    return [math.log(max(len(t), 1)), float(np.mean(idfs)), float(np.max(idfs)), special / len(raw)]

def ndcg10(qrel, ranked_ids):
    dcg = sum((2 ** qrel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked_ids[:10]))
    ideal = sorted(qrel.values(), reverse=True)[:10]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0

def fit_alpha_model(X, y, drop_ties=False):
    """Régression logistique avec cibles souples y in [0,1] (duplication + sample_weight)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.asarray(X, float); y = np.asarray(y, float)
    if drop_ties:
        m = y != 0.5
        X, y = X[m], y[m]
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    XX = np.vstack([Xs, Xs])
    yy = np.r_[np.ones(len(Xs)), np.zeros(len(Xs))]
    ww = np.r_[y, 1 - y]
    keep = ww > 0
    clf = LogisticRegression(C=1.0).fit(XX[keep], yy[keep], sample_weight=ww[keep])
    return sc, clf

def predict_alpha(model, X, lo=0.1, hi=0.9):
    sc, clf = model
    return np.clip(clf.predict_proba(sc.transform(np.asarray(X, float)))[:, 1], lo, hi)


if __name__ == "__main__":
    a = {"q": {"d1": 3.0, "d2": 2.0, "d3": 1.0}}
    b = {"q": {"d3": 0.9, "d1": 0.8, "d4": 0.1}}
    assert ranked(rrf_multi([a, b])["q"])[:2] == ["d1", "d3"]
    assert ranked(rrf_two(a, b, 1.0)["q"])[0] == "d1" and ranked(rrf_two(a, b, 0.0)["q"])[0] == "d3"
    t = with_tail(a, {"q": {"d3": 5.0, "d2": 4.0}})["q"]
    assert ranked(t) == ["d3", "d2", "d1"]
    assert abs(ndcg10({"d1": 1}, ["d2", "d1"]) - 1 / math.log2(3)) < 1e-9
    print("common.py : tests OK")
