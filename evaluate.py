# evaluate.py : évaluation avec les 8 métriques du cours
from ranx import Qrels, Run, evaluate as ranx_evaluate

METRICS = ["recall@5", "recall@10", "recall@50", "precision@5", "precision@10",
           "mrr@10", "map", "ndcg@10",
           "recall@15", "recall@20", "precision@15", "precision@20", "ndcg@15", "ndcg@20"]

def evaluate(qrels, run):
    """Évalue TOUTES les requêtes des qrels. Une requête absente du run compte comme un échec."""
    qids = list(qrels.keys())
    missing = [q for q in qids if q not in run]
    if missing:
        print(f"[attention] {len(missing)} requêtes sans résultats : évaluées comme un échec")
    r = {q: (run[q] if run.get(q) else {"__none__": 0.0}) for q in qids}
    res = ranx_evaluate(Qrels.from_dict({q: qrels[q] for q in qids}), Run.from_dict(r), METRICS)
    res = {k: float(v) for k, v in res.items()}
    res["n_queries"] = len(qids)
    return res

def p10_max(qrels):
    """Diagnostic seulement (pas une métrique officielle) : plafond théorique de P@10."""
    return sum(min(sum(1 for s in d.values() if s > 0), 10) / 10 for d in qrels.values()) / len(qrels)

if __name__ == "__main__":
    qrels = {"q1": {"d1": 1, "d3": 1}, "q2": {"d7": 1}}
    run = {"q1": {"d2": .9, "d1": .8, "d4": .7, "d3": .6, "d5": .5}, "q2": {"d7": .9, "d8": .5}}
    expected = {"precision@5": .30, "precision@10": .15, "recall@5": 1., "recall@10": 1., "recall@50": 1.,
                "mrr@10": .75, "map": .75, "ndcg@10": .8255}
    got = evaluate(qrels, run)
    for k, v in expected.items():
        assert abs(got[k] - v) < 1e-3, f"{k}: obtenu {got[k]:.4f}, attendu {v}"
    partial = evaluate(qrels, {"q1": run["q1"]})
    assert partial["ndcg@10"] < got["ndcg@10"] and partial["n_queries"] == 2
    print("Tous les tests passent")
