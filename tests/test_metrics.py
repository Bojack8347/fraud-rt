import pytest

from fraudrt.training.metrics import evaluate, pr_auc, recall_at_fpr

Y = [1, 0, 1, 0]
SCORES = [0.9, 0.8, 0.7, 0.1]


def test_pr_auc_hand_computed():
    assert pr_auc(Y, SCORES) == pytest.approx(5 / 6)


def test_recall_at_fpr_respects_the_budget():
    assert recall_at_fpr(Y, SCORES, target_fpr=0.5) == pytest.approx(1.0)
    assert recall_at_fpr(Y, SCORES, target_fpr=0.4) == pytest.approx(0.5)


def test_perfect_ranking_scores_one():
    y, scores = [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]
    assert pr_auc(y, scores) == pytest.approx(1.0)
    assert recall_at_fpr(y, scores) == pytest.approx(1.0)


def test_evaluate_reports_the_positive_rate():
    assert evaluate(Y, SCORES)["positive_rate"] == pytest.approx(0.5)