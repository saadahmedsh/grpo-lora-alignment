import json

from zero_critic_rag_alignment.verifier import RuleBasedVerifier


def test_verify_accepts_valid_json_and_citations() -> None:
    verifier = RuleBasedVerifier()
    context = "Revenue grew 10% year over year. Operating margin improved in Q4."
    payload = {
        "answer": "Revenue increased and margins improved.",
        "citations": ["Revenue grew 10% year over year."],
    }

    score = verifier.verify(json.dumps(payload), context)

    assert score == 1.0


def test_verify_rejects_missing_required_keys() -> None:
    verifier = RuleBasedVerifier()
    context = "Any context"
    payload = {"answer": "text"}

    score = verifier.verify(json.dumps(payload), context)

    assert score == 0.0


def test_verify_rejects_non_list_citations() -> None:
    verifier = RuleBasedVerifier()
    context = "Any context"
    payload = {"answer": "text", "citations": "not-a-list"}

    score = verifier.verify(json.dumps(payload), context)

    assert score == 0.0


def test_verify_rejects_citation_not_found_in_context() -> None:
    verifier = RuleBasedVerifier()
    context = "Only this sentence exists."
    payload = {
        "answer": "text",
        "citations": ["A different sentence."],
    }

    score = verifier.verify(json.dumps(payload), context)

    assert score == 0.0


def test_verify_rejects_invalid_json() -> None:
    verifier = RuleBasedVerifier()

    score = verifier.verify("{invalid-json", "context")

    assert score == 0.0
