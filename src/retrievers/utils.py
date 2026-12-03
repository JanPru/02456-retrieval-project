import numpy as np
from src.retrievers.base_retriever import Retriever
from src.data_utils.query import Query

def retrieveQueryAndGetRelevancies(model: Retriever, queries: list[Query], k: int):
    """
    @param model: Retrieval model
    @param queries: A list of queries.
    @param k: Top-k relevant documents to consider.

    Returns a list of lists of booleans that are True when the retrieved document matches the ground truth of that query.
    """
    N = len(queries)
    retrieved_documents = model.Lookup(queries=[query.getQuery() for query in queries], k=k)
    relevancies = []
    for i in range(N):
        query_relevancies = []
        for document in retrieved_documents[i]:
            if queries[i].isDocumentRelevant(document):
                query_relevancies.append(True)
            else:
                query_relevancies.append(False)
        relevancies.append(query_relevancies)
    return relevancies


# --- Batched top-k retrieval (returns retrieved ids and relevancies) ---

def retrieveTopK(model: Retriever, q: list[Query], k: int):

    batch_size = 256
    docs = model.index.GetDocuments()
    ids_retriv = []
    rel = []

    for start in range(0, len(q), batch_size):
        batch = q[start:start + batch_size]

        texts = []
        for query in batch:
            texts.append(query.getQuery())
        punt = model.CalculateScores(texts)

        if not isinstance(punt, np.ndarray): #DPR
            punt = punt.detach().cpu().numpy()
        order = np.argsort(-punt, axis=1, kind="stable")
        top = order[:, :k]

        for i in range(len(batch)):
            ids = []
            r = []
            for j in top[i]:
                doc_id = docs[j].GetId()
                ids.append(doc_id)
                r.append(doc_id in batch[i].relevant_document_ids)
            ids_retriv.append(ids)
            rel.append(r)

    return ids_retriv, rel
