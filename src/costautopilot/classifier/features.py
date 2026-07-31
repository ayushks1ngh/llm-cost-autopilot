import math
import re

INSTRUCTION_KEYWORDS = [
    "analyze",
    "compare",
    "contrast",
    "evaluate",
    "explain",
    "describe",
    "summarize",
    "classify",
    "categorize",
    "extract",
    "parse",
    "format",
    "rewrite",
    "translate",
    "generate",
    "create",
    "write",
    "draft",
    "brainstorm",
    "reason",
    "think step by step",
    "calculate",
    "solve",
    "debug",
    "refactor",
    "optimize",
    "review",
    "critique",
    "judge",
]


def extract_token_count(text: str) -> int:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return len(text) // 4


def extract_constraints(text: str) -> int:
    constraint_patterns = [
        r"(?i)(?:in\s+at\s+most|no\s+more\s+than|limit\s+to|within|exactly)\s+\d+",
        r"(?i)(?:must|should|need\s+to|required)\s+\w+",
        r"(?i)(?:don'?t|do\s+not|avoid|without|except|excluding|but\s+not)",
        r"(?i)(?:format|style|tone|voice|tense|perspective)",
        r"(?i)(?:as\s+\w+|like\s+\w+|in\s+the\s+style\s+of)",
        r"(?i)(?:list|bullet|numbered|table|csv|json|markdown)",
    ]
    return sum(len(re.findall(p, text)) for p in constraint_patterns)


def extract_instruction_keywords(text: str) -> int:
    text_lower = text.lower()
    return sum(1 for kw in INSTRUCTION_KEYWORDS if kw in text_lower)


def has_provided_context(text: str) -> int:
    context_markers = [
        r"(?i)context:",
        r"(?i)here['\u2019]?s\s+(?:the\s+)?(?:context|text|content|data)",
        r"(?i)given\s+(?:the\s+)?(?:following|below)",
        r"(?i)based\s+on\s+(?:the\s+)?(?:above|following|below)",
        r'(?i)"""[\'"]"""',
        r"(?i)<context>",
    ]
    for marker in context_markers:
        if re.search(marker, text):
            return 1
    return 0


def extract_output_complexity(text: str) -> int:
    score = 0
    if re.search(r"(?i)(?:json|dict|mapping|object)", text):
        score += 1
    if re.search(r"(?i)(?:list|bullet|numbered|enum)", text):
        score += 1
    if re.search(r"(?i)(?:table|grid|matrix|column)", text):
        score += 1
    if re.search(r"(?i)(?:code|function|class|def )", text):
        score += 1
    if re.search(r"(?i)(?:markdown|html|xml|yaml|toml)", text):
        score += 1
    return score


def extract_features(text: str) -> dict[str, float]:
    token_count = extract_token_count(text)
    return {
        "token_count": token_count,
        "token_count_log": math.log10(max(token_count, 1)),
        "instruction_keywords": float(extract_instruction_keywords(text)),
        "constraints": float(extract_constraints(text)),
        "has_context": float(has_provided_context(text)),
        "output_complexity": float(extract_output_complexity(text)),
    }


FEATURE_NAMES = [
    "token_count",
    "token_count_log",
    "instruction_keywords",
    "constraints",
    "has_context",
    "output_complexity",
]


def feature_vector(text: str) -> list[float]:
    feats = extract_features(text)
    return [feats[name] for name in FEATURE_NAMES]
