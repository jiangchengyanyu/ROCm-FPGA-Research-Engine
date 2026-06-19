"""Intent router — classifies user input and routes to the correct tool."""

from enum import Enum
from dataclasses import dataclass


class Intent(Enum):
    PAPER_SEARCH = "paper_search"
    CODE_ANALYSIS = "code_analysis"
    DOC_QA = "doc_qa"
    DESIGN_ADVICE = "design_advice"
    CHAT = "chat"


@dataclass
class RouteResult:
    intent: Intent
    confidence: float
    params: dict


def classify(query: str) -> RouteResult:
    """Classify user intent and extract parameters.

    Placeholder — will be replaced with LLM-based classification.
    """
    raise NotImplementedError("Intent classification not yet implemented")
