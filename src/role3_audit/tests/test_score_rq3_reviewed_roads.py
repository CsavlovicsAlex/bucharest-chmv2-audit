"""Synthetic review-filter tests; no Bucharest observations or claims."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score_rq3_reviewed_roads import (
    add_third_reviewer_decision,
    conservative_accepted_ids,
    _source_ids,
)


def test_conservative_gate_requires_both_reviewers_and_both_dates():
    decisions = pd.DataFrame(
        {
            "case_id": ["M01", "M02", "M04", "M08"],
            "reviewer_a_decision": ["eligible", "uncertain", "eligible", "eligible"],
            "reviewer_b_decision": ["accepted", "eligible", "ineligible", "true"],
        }
    )
    accepted = conservative_accepted_ids(decisions)
    assert accepted == {"M01", "M08"}
    assert _source_ids(accepted) == {"manual:R01", "manual:R08"}


def test_duplicate_ids_unknown_decisions_and_malformed_case_ids_fail():
    duplicate = pd.DataFrame(
        {"case_id": ["M01", "M01"], "reviewer_a_decision": ["eligible"] * 2,
         "reviewer_b_decision": ["eligible"] * 2}
    )
    with pytest.raises(ValueError, match="unique"):
        conservative_accepted_ids(duplicate)

    bad_decision = pd.DataFrame(
        {"case_id": ["M01"], "reviewer_a_decision": ["maybe"], "reviewer_b_decision": ["eligible"]}
    )
    with pytest.raises(ValueError, match="Unrecognized"):
        conservative_accepted_ids(bad_decision)
    with pytest.raises(ValueError, match="case ID"):
        _source_ids(["R01"])


def test_three_or_more_named_reviewers_must_all_accept():
    decisions = pd.DataFrame(
        {
            "case_id": ["M01", "M02", "M04"],
            "reviewer_a_decision": ["eligible"] * 3,
            "reviewer_b_decision": ["accepted"] * 3,
            "reviewer_c_decision": ["yes", "uncertain", "eligible"],
            "reviewer_notes": ["not a decision field"] * 3,
        }
    )
    assert conservative_accepted_ids(decisions) == {"M01", "M04"}
    decisions.loc[0, "reviewer_c_decision"] = None
    assert conservative_accepted_ids(decisions) == {"M04"}

    with pytest.raises(ValueError, match="at least two"):
        conservative_accepted_ids(pd.DataFrame({"case_id": ["M01"],
                                                "reviewer_a_decision": ["eligible"]}))


def test_three_reviewer_merge_uses_both_visible_pavement_fields_and_keeps_evidence():
    base = pd.DataFrame(
        {
            "case_id": ["M02", "M01"],
            "reviewer_a_decision": ["uncertain", "eligible"],
            "reviewer_b_decision": ["uncertain", "eligible"],
        }
    )
    reviewer_c = pd.DataFrame(
        {
            "case_id": ["M01", "M02"],
            "paved_carriageway_visible_2021": [" YES ", "yes"],
            "paved_carriageway_visible_2022": ["yes", "uncertain"],
            "confidence": ["high", "medium"],
        }
    )
    combined = add_third_reviewer_decision(base, reviewer_c)
    assert combined.case_id.tolist() == ["M02", "M01"]
    assert combined.reviewer_c_decision.tolist() == ["uncertain", "eligible"]
    assert combined.reviewer_c_confidence.tolist() == ["medium", "high"]
    assert conservative_accepted_ids(combined) == {"M01"}


def test_three_reviewer_merge_rejects_nonmatching_or_duplicated_case_ids():
    base = pd.DataFrame({"case_id": ["M01"], "reviewer_a_decision": ["eligible"],
                         "reviewer_b_decision": ["eligible"]})
    mismatched = pd.DataFrame({"case_id": ["M02"],
                               "paved_carriageway_visible_2021": ["yes"],
                               "paved_carriageway_visible_2022": ["yes"]})
    with pytest.raises(ValueError, match="exactly match"):
        add_third_reviewer_decision(base, mismatched)

    duplicated = pd.DataFrame({"case_id": ["M01", "M01"],
                               "paved_carriageway_visible_2021": ["yes", "yes"],
                               "paved_carriageway_visible_2022": ["yes", "yes"]})
    with pytest.raises(ValueError, match="unique"):
        add_third_reviewer_decision(base, duplicated)
