import random
import numpy as np
from math import log2
from pytest import approx
from src.data_utils.query import Query
from src.evaluation.metrics import Evaluate, evaluate_relevancies
from src.retrievers.utils import top_k

# Query 1: rellevants a les posicions 2 i 4 (2 rellevants en total)
# Query 2: rellevant a la posició 1 (1 rellevant en total)
RELEVANCIES = [[False, True, False, True, False], [True, False, False, False, False]]
N_RELEVANT = [2, 1]


def test_metrics_computed_by_hand():
    scores = evaluate_relevancies(RELEVANCIES, N_RELEVANT, ks=[1, 3, 5])
    assert scores['P@1'] == approx(0.5)
    assert scores['P@3'] == approx(1 / 3)
    assert scores['P@5'] == approx((2 / 5 + 1 / 5) / 2)
    assert scores['R@1'] == approx(0.5)
    assert scores['R@3'] == approx(0.75)
    assert scores['R@5'] == approx(1.0)
    assert scores['Hit@1'] == approx(0.5)
    assert scores['MRR@1'] == approx(0.5)
    assert scores['MRR@5'] == approx(0.75)
    ndcg_query1 = (1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3))
    assert scores['nDCG@5'] == approx((ndcg_query1 + 1) / 2)


def test_edge_cases():
    assert evaluate_relevancies([[True]], [1], ks=[1])['MRR@1'] == 1.0
    assert evaluate_relevancies([[]], [1], ks=[10])['R@10'] == 0.0
    assert evaluate_relevancies([[True]], [1], ks=[10])['P@10'] == approx(0.1)
    # Les queries sense rellevants no es compten
    scores = evaluate_relevancies([[True], [False]], [1, 0], ks=[1])
    assert scores['num_queries'] == 1


def test_random_ranking_recall():
    # Un rellevant posat a l'atzar entre 100 posicions -> R@10 hauria de ser ~0.1
    random.seed(0)
    n_docs, n_queries = 100, 5000
    relevancies = []
    for _ in range(n_queries):
        ranking = [False] * n_docs
        ranking[random.randrange(n_docs)] = True
        relevancies.append(ranking)
    scores = evaluate_relevancies(relevancies, [1] * n_queries, ks=[10])
    assert scores['R@10'] == approx(0.1, abs=0.02)


def test_evaluate_keeps_old_recall():
    queries = [Query('a', 'q1', ['d2', 'd5']), Query('b', 'q2', ['d3'])]
    scores = Evaluate(RELEVANCIES, queries)
    assert scores['MRR@5'] == approx(0.75)
    assert scores['recall'] == approx(1.0)


def test_top_k_matches_argsort():
    scores = np.random.default_rng(0).normal(size=(20, 500))
    assert (top_k(scores, 10) == np.argsort(-scores, axis=1)[:, :10]).all()


def test_top_k_breaks_ties_by_index():
    scores = np.array([[1.0, 3.0, 3.0, 0.0, 3.0]])
    assert top_k(scores, 3).tolist() == [[1, 2, 4]]
