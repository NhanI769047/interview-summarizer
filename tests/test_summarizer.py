import json
import pytest
from unittest.mock import patch, MagicMock
from summarizer import summarize, SUMMARY_FIELDS


def test_summary_fields_are_defined():
    assert "professional_experience" in SUMMARY_FIELDS
    assert "salary_expectation" in SUMMARY_FIELDS
    assert "overall_impression" in SUMMARY_FIELDS


def test_summarize_returns_all_fields():
    mock_json = {field: "test value" for field in SUMMARY_FIELDS}
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text=json.dumps(mock_json))]

    with patch("summarizer.client") as mock_client:
        mock_client.messages.create.return_value = mock_response
        result = summarize("Interviewer: hello\nCandidate: hello back")

    assert set(result.keys()) == set(SUMMARY_FIELDS)


def test_summarize_returns_error_dict_on_api_failure():
    with patch("summarizer.client") as mock_client:
        mock_client.messages.create.side_effect = Exception("API down")
        result = summarize("some transcript")

    assert "error" in result
    assert "raw_transcript" in result
