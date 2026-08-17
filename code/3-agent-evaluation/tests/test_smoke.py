"""Integration check against the live NVIDIA judge endpoint.

Cheaper than a full evaluate_rag_agent.main() run: no rag_agent import (and
therefore no KB ingestion), just one judge call.
"""

import os

import pytest

pytestmark = pytest.mark.integration

requires_nvidia = pytest.mark.skipif(
    not os.environ.get("NVIDIA_API_KEY"), reason="NVIDIA_API_KEY not set"
)


@requires_nvidia
def test_evaluate_faithfulness_on_trivial_example():
    from evaluation_framework import evaluate_faithfulness

    result = evaluate_faithfulness(
        question="What color is the sky?",
        response="The sky is blue.",
        context="The sky appears blue during the day due to Rayleigh scattering.",
    )

    assert 0.0 <= result.score <= 5.0
    assert result.explanation
