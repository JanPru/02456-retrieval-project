import os
import json
import numpy as np
from collections import Counter
from transformers import BertTokenizerFast
from src.data_utils.corpus import Corpus

DATASET = "fiqa"
MAX_TOKENS = 256        # Mateix max_length que fa servir el DPR a encode()

corpus = Corpus(dataset_name=DATASET, base_dir="./retrieval_data")
stats = {"dataset": DATASET}

all_passages = []
for split, dataset in [("train", corpus.train), ("val", corpus.val), ("test", corpus.test)]:
    if dataset is None:
        continue
    passages = [passage for passage_list in dataset["text"] for passage in passage_list]       # Cada query té una llista de passatges, s'aplana
    all_passages += passages
    n_relevant = np.array([len(corpus.relevant_ids[query_id]) for query_id in dataset["query_id"]])

    stats[split] = {
        "n_queries": dataset.num_rows,
        "n_passages": len(passages),
        "avg_query_words": float(np.mean([len(q.split()) for q in dataset["question"]])),
        "avg_passage_words": float(np.mean([len(p.split()) for p in passages])),
        "avg_relevant": float(n_relevant.mean()),
        "max_relevant": int(n_relevant.max()),
        "pct_more_than_1_relevant": 100 * float(np.mean(n_relevant > 1)),
    }
    print(f"{split}: {dataset.num_rows} queries, {len(passages)} passages")

# Textos repetits i buits
counts = Counter(all_passages)
stats["n_docs"] = len(all_passages)
stats["n_unique_texts"] = len(counts)
stats["n_repeated_texts"] = sum(1 for count in counts.values() if count > 1)
stats["n_empty"] = sum(1 for passage in all_passages if not passage.strip())
print(f"docs: {stats['n_docs']}, unique: {stats['n_unique_texts']}, repeated: {stats['n_repeated_texts']}")

# Quants passatges es tallen al tokenitzar amb BERT
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
token_lengths = np.array([len(ids) for ids in tokenizer(all_passages)["input_ids"]])
stats["avg_bert_tokens"] = float(token_lengths.mean())
stats["pct_truncated"] = 100 * float(np.mean(token_lengths > MAX_TOKENS))
print(f"avg tokens: {stats['avg_bert_tokens']:.1f}, truncated: {stats['pct_truncated']:.1f}%")

os.makedirs("results", exist_ok=True)
with open(f"results/stats_{DATASET}.json", "w") as f:
    json.dump(stats, f, indent=2)
