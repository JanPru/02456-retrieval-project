import numpy as np
from src.retrievers.base_retriever import Retriever
from src.data_utils.query import Query

def top_k(scores, k: int):
    """
    @param scores: num_queries x num_documents
    @param k: Nombre de documents a retornar per query.

    Returns: Els índexs dels k documents amb més score de cada query, ordenats de més a menys.
    Si hi ha empats, va primer el document amb l'índex més petit.
    """
    if not isinstance(scores, np.ndarray):
        scores = scores.detach().cpu().numpy()          # El DPR retorna un tensor de torch
    k = min(k, scores.shape[1])

    kth_scores = -np.partition(-scores, k - 1, axis=1)[:, k - 1]        # El k-èssim score més gran de cada fila, sense ordenar-ho tot

    top_indices = []
    for row, threshold in zip(scores, kth_scores):
        candidates = np.flatnonzero(row >= threshold)
        order = np.lexsort((candidates, -row[candidates]))             # Ordena per score i, si empaten, per índex
        top_indices.append(candidates[order[:k]])
    return np.array(top_indices)

def retrieveTopK(model: Retriever, queries: list[Query], k: int, batch_size: int = 256):
    """
    @param model: Retrieval model
    @param queries: A list of queries.
    @param k: Top-k relevant documents to consider.

    Returns: Per cada query, els ids dels k documents recuperats i una llista de booleans que són True si el document és rellevant.
    """
    documents = model.index.GetDocuments()
    retrieved_ids = []
    relevancies = []

    for start in range(0, len(queries), batch_size):
        batch_queries = queries[start : start + batch_size]
        scores = model.CalculateScores([query.getQuery() for query in batch_queries])

        for query, doc_indices in zip(batch_queries, top_k(scores, k)):
            ids = [documents[i].GetId() for i in doc_indices]
            retrieved_ids.append(ids)
            relevancies.append([doc_id in query.relevant_document_ids for doc_id in ids])

    return retrieved_ids, relevancies

def retrieveQueryAndGetRelevancies(model: Retriever, queries: list[Query], k: int):
    """
    @param model: Retrieval model
    @param queries: A list of queries.
    @param k: Top-k relevant documents to consider.

    Returns a list of lists of booleans that are True when the retrieved document matches the ground truth of that query.
    """
    _, relevancies = retrieveTopK(model, queries, k)
    return relevancies
