# 02456 Retrieval Project

This is the code for project Dense Passage Retrieval with Transformer Encoders of Deep Learning (02456)

## Summary
Retrieving relevant passages for a query is difficult when the query and the passage use different words. This problem is studied on FiQA, a financial question-answering dataset with little training data. Two lexical methods were implemented, TF-IDF and BM25, and a Dense Passage Retrieval (DPR) model in which two Transformer encoders are trained with a contrastive loss and in-batch negatives. We compared the encoder trained from scratch with a pretrained and fine-tuned BERT, and we analysed the effect of pooling and temperature as well as the attention maps. BM25 is still a very solid baseline: it obtains the best Recall@10 (0.345), tied with DPR-BERT (0.344), while DPR-BERT retrieves more relevant passages for higher $k$ (Recall@100 of 0.64 vs.\ 0.56). The encoder trained from scratch remains far below both (Recall@10 of 0.037), which suggests that, with this amount of data, pretraining is more important than the architecture, pooling or temperature.

## Setup
Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py            # Run TF-IDF on FIQA
python main.py top_k=20   # Override a config value
```

This prints recall@k for the train, validation and test splits. Settings are managed with Hydra in `config/`.

## Structure

```
config/           Experiment, dataset, retriever, and model settings.
main.py           Runs retrieval using TF-IDF and a preliminary evaluation pipeline.
src/
├── data_utils/   Dataset loading, corpus, document and query classes.
├── retrievers/   Retriever base class, TF-IDF, BM25 and DPR.
├── training/     DPR loss and trainer.
└── evaluation/   Recall metric.
```
