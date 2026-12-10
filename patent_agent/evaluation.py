"""Per-question traces and ranking/grounding metrics for Stage 1 and Stage 2."""

import math
import re
from collections import Counter, defaultdict
from statistics import mean

from .data import normalized

CITATION = re.compile(r"\[([\w.-]+#[\w.-]+)\]")


def ranking_metrics(ids, relevant, k, *, paper=False):
    relevant = set(relevant)
    if not relevant:
        return {}
    hits = [item in relevant for item in ids[:k]]
    ideal = min(k, len(relevant))
    running_hits = 0
    precision_sum = 0.0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            running_hits += 1
            precision_sum += running_hits / rank
    result = {
        f"recall@{k}": running_hits / len(relevant),
        f"ap@{k}": precision_sum / (len(relevant) if paper else ideal),
    }
    if paper:
        return result
    dcg = sum(1 / math.log2(rank + 1) for rank, hit in enumerate(hits, start=1) if hit)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal + 1))
    result[f"ndcg@{k}"] = dcg / idcg
    return result


def answer_metrics(answer, language, reference):
    if language != "zh" or not reference:
        return {}
    actual = Counter(normalized(CITATION.sub("", answer)))
    expected = Counter(normalized(reference))
    overlap = sum((actual & expected).values())
    total = actual.total() + expected.total()
    return {"zh_character_f1": 2 * overlap / total if total else 0.0}


def citation_metrics(answer, shown, relevant):
    cited = set(CITATION.findall(answer))
    shown = set(shown)
    relevant = set(relevant)
    supported_ids = cited & shown
    return {
        "cited_ids": sorted(cited),
        "invalid_cited_ids": sorted(cited - shown),
        "metrics": {
            "citation_id_validity": len(supported_ids) / len(cited) if cited else 0.0,
            "citation_gold_precision": len(supported_ids & relevant) / len(cited) if cited else 0.0,
            "citation_gold_recall": len(supported_ids & relevant) / len(relevant) if relevant else 0.0,
            "evidence_recall": len(shown & relevant) / len(relevant) if relevant else 0.0,
        },
    }


def summarize(rows):
    values = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for group, metrics in row["metrics"].items():
            for name, value in metrics.items():
                values[f"{row['language']}/{group}"][name].append(value)
    return {
        group: {metric: mean(items) for metric, items in metrics.items()}
        for group, metrics in values.items()
    }
