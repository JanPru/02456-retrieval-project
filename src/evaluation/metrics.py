from math import log2
from src.data_utils.query import Query

# Totes les mètriques reben:
#   relevancies: llista de booleans del rànquing (True si el document és rellevant)
#   n_relevant: nombre de documents rellevants de la query
#   k: tall del top-k

def precision(relevancies: list[bool], n_relevant: int, k: int) -> float:
    return sum(relevancies[:k]) / k

def recall(relevancies: list[bool], n_relevant: int, k: int) -> float:
    return sum(relevancies[:k]) / n_relevant

def hit_rate(relevancies: list[bool], n_relevant: int, k: int) -> float:
    return float(any(relevancies[:k]))

def reciprocal_rank(relevancies: list[bool], n_relevant: int, k: int) -> float:
    for rank, is_relevant in enumerate(relevancies[:k], start=1):
        if is_relevant:
            return 1 / rank                     # Només compta el primer document rellevant
    return 0.0

def ndcg(relevancies: list[bool], n_relevant: int, k: int) -> float:
    dcg = sum(1 / log2(i + 2) for i, is_relevant in enumerate(relevancies[:k]) if is_relevant)
    ideal_dcg = sum(1 / log2(i + 2) for i in range(min(n_relevant, k)))     # Tots els rellevants a dalt de tot. Si n_relevant > k només n'hi caben k
    return dcg / ideal_dcg

METRICS = {
    "P": precision,
    "R": recall,
    "Hit": hit_rate,
    "MRR": reciprocal_rank,
    "nDCG": ndcg,
}

def evaluate_relevancies(relevancies: list[list[bool]], n_relevant: list[int], ks=(1, 5, 10, 100)) -> dict:
    """
    @param relevancies: Per cada query, la llista de booleans del seu rànquing.
    @param n_relevant: Per cada query, el nombre de documents rellevants.
    @param ks: Talls on es calculen les mètriques.

    Returns: Diccionari amb la mitjana de cada mètrica a cada k (ex: "R@10") i el nombre de queries avaluades.
    """
    scores = {f"{name}@{k}": 0.0 for name in METRICS for k in ks}
    n_queries = 0
    for query_relevancies, query_n_relevant in zip(relevancies, n_relevant):
        if query_n_relevant == 0:
            continue                            # Sense rellevants el recall i el nDCG no tenen sentit
        n_queries += 1
        for k in ks:
            for name, metric in METRICS.items():
                scores[f"{name}@{k}"] += metric(query_relevancies, query_n_relevant, k)

    for key in scores:
        scores[key] /= n_queries
    scores["num_queries"] = n_queries
    return scores

def calculateRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def Evaluate(relevancies: list[list[bool]], queries: list[Query], ks=None):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    if ks is None:
        ks = [len(relevancies[0])]
    n_relevant = [query.getNumberOfRelevantDocuments() for query in queries]
    scores = evaluate_relevancies(relevancies, n_relevant, ks)

    # Es manté el recall antic perquè main.py el fa servir (normalitzat per min(k, n_relevant))
    total_recall = sum(calculateRecall(r, q) for r, q in zip(relevancies, queries))
    scores["recall"] = total_recall / len(queries)
    return scores
