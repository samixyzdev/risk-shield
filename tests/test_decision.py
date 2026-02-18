"""Test threshold-based decision logic correctness."""

import pytest


def _make_decision(prob: float, t_review: float = 0.3, t_deny: float = 0.7) -> str:
    if prob >= t_deny:
        return "DENY"
    elif prob >= t_review:
        return "REVIEW"
    else:
        return "APPROVE"


class TestDecisionLogic:
    def test_low_score_approves(self):
        assert _make_decision(0.05) == "APPROVE"
        assert _make_decision(0.0) == "APPROVE"
        assert _make_decision(0.29) == "APPROVE"

    def test_medium_score_reviews(self):
        assert _make_decision(0.30) == "REVIEW"
        assert _make_decision(0.50) == "REVIEW"
        assert _make_decision(0.69) == "REVIEW"

    def test_high_score_denies(self):
        assert _make_decision(0.70) == "DENY"
        assert _make_decision(0.95) == "DENY"
        assert _make_decision(1.0) == "DENY"

    def test_boundary_review_threshold(self):
        assert _make_decision(0.2999) == "APPROVE"
        assert _make_decision(0.3000) == "REVIEW"

    def test_boundary_deny_threshold(self):
        assert _make_decision(0.6999) == "REVIEW"
        assert _make_decision(0.7000) == "DENY"

    def test_custom_thresholds(self):
        assert _make_decision(0.15, t_review=0.1, t_deny=0.5) == "REVIEW"
        assert _make_decision(0.55, t_review=0.1, t_deny=0.5) == "DENY"
        assert _make_decision(0.05, t_review=0.1, t_deny=0.5) == "APPROVE"

    def test_all_decisions_are_valid(self):
        for p in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]:
            assert _make_decision(p) in {"APPROVE", "REVIEW", "DENY"}
