"""Pure TH-RAG scoring functions. Commit: 6543fc2a8f5aadecd3032352d7d31dcd5791ec73."""
import re
import string
from collections import Counter

def normalize(text: str) -> str:
    lowered = text.lower()
    lowered = re.sub(r"\b(a|an|the)\b", " ", lowered)
    lowered = "".join(character for character in lowered if character not in string.punctuation)
    return " ".join(lowered.split())

def compute_metrics(prediction: str, gold: str) -> tuple[int, float, float, float]:
    prediction_tokens = normalize(prediction).split()
    gold_tokens = normalize(gold).split()

    if not prediction_tokens or not gold_tokens:
        exact_match = int(prediction_tokens == gold_tokens)
        return exact_match, 0.0, 0.0, 0.0

    common = Counter(prediction_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0, 0.0, 0.0, 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(gold_tokens)
    f1_score = 2 * precision * recall / (precision + recall)
    exact_match = int(prediction_tokens == gold_tokens)
    return exact_match, f1_score, precision, recall
