import os
import json
import time
import random
import subprocess
import torch
import numpy as np
import hydra
from omegaconf import OmegaConf
from src.data_utils.corpus import Corpus
from src.data_utils.query import Query
from src.retrievers.bm25 import BM25
from src.retrievers.tf_idf import TFIDF
from src.retrievers.dpr import DPR
from src.retrievers.models.bert_encoder import BertEncoder
from src.retrievers.utils import retrieveTopK
from src.evaluation.metrics import evaluate_relevancies

SEED = 33
KS = [1, 5, 10, 20, 50, 100]

def build_dpr(cfg, documents):
    encoder_type = cfg.model.get("encoder_type", "own")
    query_weights_path = cfg.model.get("query_encoder_weights_path", None)
    document_weights_path = cfg.model.get("document_encoder_weights_path", None)

    if encoder_type != "bert":
        model = DPR(cfg, documents)
    else:
        # DPR carregaria els pesos al seu encoder propi, per això es treuen del config i es carreguen després al BERT
        dpr_cfg = OmegaConf.create(OmegaConf.to_container(cfg))
        dpr_cfg.model.pop("query_encoder_weights_path", None)
        dpr_cfg.model.pop("document_encoder_weights_path", None)
        model = DPR(dpr_cfg, documents)

        model.query_encoder = BertEncoder(cfg.model.pooling_type).to(model.device)
        model.document_encoder = BertEncoder(cfg.model.pooling_type).to(model.device)
        if query_weights_path:
            model.query_encoder.load_state_dict(torch.load(query_weights_path, map_location=model.device))
        if document_weights_path:
            model.document_encoder.load_state_dict(torch.load(document_weights_path, map_location=model.device))

    model.EncodeDocuments()
    name = f"dpr_{encoder_type}_{cfg.model.pooling_type}"
    if query_weights_path is None:
        name += "_untrained"
    return model, name

def build_retriever(cfg, documents):
    method = cfg.retriever.method
    if method == "bm25":
        model = BM25(documents=documents, k1=cfg.retriever.k1, b=cfg.retriever.b)
        name = f"bm25_k1{cfg.retriever.k1}_b{cfg.retriever.b}"
    elif method == "tf-idf":
        model = TFIDF(documents=documents)
        name = "tf-idf"
    elif method == "dpr":
        model, name = build_dpr(cfg, documents)
    else:
        raise ValueError(f"Unknown retrieval method: {method}")
    return model, name

def get_queries(corpus, split: str):
    dataset = {"train": corpus.train, "val": corpus.val, "test": corpus.test}[split]
    if dataset is None:
        return None
    queries = []
    for i in range(dataset.num_rows):
        query_id = dataset["query_id"][i]
        queries.append(Query(dataset["question"][i], id=query_id, relevant_document_ids=corpus.relevant_ids[query_id]))
    return queries

@hydra.main(config_path="config", config_name="fiqa_experiment.yaml", version_base=None)
def main(cfg):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f"{cfg.base_path}/retrieval_data")
    dataset_name = cfg.dataset.name

    start_time = time.time()
    model, name = build_retriever(cfg, corpus.all_documents)
    name = cfg.get("run_name", name)
    index_time = time.time() - start_time
    n_docs = len(model.index.GetDocuments())
    print(f"{name}: indexed {n_docs} documents in {index_time:.1f} s")

    os.makedirs("results/runs", exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()        # Per saber amb quina versió del codi s'ha fet cada resultat

    for split in ["val", "test"]:
        queries = get_queries(corpus, split)
        if queries is None:
            continue

        start_time = time.time()
        retrieved_ids, relevancies = retrieveTopK(model, queries, k=max(KS))
        search_time = time.time() - start_time

        n_relevant = [query.getNumberOfRelevantDocuments() for query in queries]
        scores = evaluate_relevancies(relevancies, n_relevant, KS)
        print(f"{split}: P@1={scores['P@1']:.3f}  R@10={scores['R@10']:.3f}  R@100={scores['R@100']:.3f}  MRR@10={scores['MRR@10']:.3f}")

        # Es guarden els ids recuperats per poder comparar mètodes sense tornar a fer la cerca
        with open(f"results/runs/{dataset_name}_{split}_{name}.json", "w") as f:
            json.dump({query.id: ids for query, ids in zip(queries, retrieved_ids)}, f)

        result = {
            "dataset": dataset_name,
            "split": split,
            "method": name,
            "metrics": scores,
            "n_docs": n_docs,
            "index_time": index_time,
            "search_time": search_time,
            "seed": SEED,
            "commit": commit,
            "config": OmegaConf.to_container(cfg),
        }
        with open(f"results/{dataset_name}_{split}_{name}.json", "w") as f:
            json.dump(result, f, indent=2)

if __name__ == "__main__":
    main()
