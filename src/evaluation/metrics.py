from math import log2
from src.data_utils.query import Query

def calculateRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    scores = {'recall': None}
    n_queries = len(queries)
    total_recall = 0
    
    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
    
    scores['recall'] = total_recall / n_queries
    return scores


# --- New evaluation metrics (P@k, R@k, Hit@k, MRR@k, nDCG@k) ---

def precision(rel: list[bool], k: int) -> float:
    p = sum(rel[:k]) / k
    return p

def recall(rel: list[bool], n_rel: int, k: int) -> float:
    r= sum(rel[:k]) / n_rel

    return r


def hit_rate(rel: list[bool], k: int) -> float:
    hr = float(any(rel[:k]))
    return hr

def reciprocal_rank(rel: list[bool], k: int) -> float:
    for rank, is_relevant in enumerate(rel[:k], start=1):
        if is_relevant:
            rr = 1 / rank
            return rr               
    return 0.0

def ndcg(rel: list[bool], n_rel: int, k: int) -> float:
    dcg = sum(1 / log2(i + 2) for i, is_relevant in enumerate(rel[:k]) if is_relevant)
    ideal_dcg = sum(1 / log2(i + 2) for i in range(min(n_rel, k)))     # Tots els rellevants a dalt de tot. Si n_rel > k només n'hi caben k
    
    n= dcg / ideal_dcg
    return n

def evaluate_relevancies(rel: list[list[bool]], n_rel: list[int], ks=(1, 5, 10, 100)) -> dict:
    scores = {f"{name}@{k}": 0.0 for name in ["P", "R", "Hit", "MRR", "nDCG"] for k in ks}
    n_queries = 0

    for query_relevancies, query_n_relevant in zip(rel, n_rel):
        if query_n_relevant == 0:
            continue                           
        n_queries += 1
        for k in ks:
            scores[f"P@{k}"] += precision(query_relevancies, k)
            scores[f"R@{k}"] += recall(query_relevancies, query_n_relevant, k)
            scores[f"Hit@{k}"] += hit_rate(query_relevancies, k)
            scores[f"MRR@{k}"] += reciprocal_rank(query_relevancies, k)
            scores[f"nDCG@{k}"] += ndcg(query_relevancies, query_n_relevant, k)

    for key in scores:
        scores[key] /= n_queries
    scores["num_queries"] = n_queries
    return scores
