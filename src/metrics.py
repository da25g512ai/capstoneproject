import math
import numpy as np
from collections import defaultdict


def compute_sample_metrics(scores, labels, ks=(1, 3, 5, 10)):

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)

    num_relevant = int(labels.sum())
    if num_relevant == 0:
        return None

    order = np.argsort(-scores, kind="mergesort")
    ranked_labels = labels[order]

    metrics = {}

    rel_positions = np.where(ranked_labels == 1)[0]
    metrics["MRR"] = 1.0 / (rel_positions[0] + 1) if len(rel_positions) > 0 else 0.0

    for k in ks:
        top_k = ranked_labels[:k]
        metrics[f"Recall@{k}"] = float(top_k.sum()) / num_relevant

        dcg = sum(
            rel / math.log2(idx + 2)
            for idx, rel in enumerate(top_k)
            if rel > 0
        )
        ideal_hits = min(k, num_relevant)
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
        metrics[f"nDCG@{k}"] = dcg / idcg if idcg > 0 else 0.0

    return metrics


def aggregate_metrics(sample_results):
    buckets = defaultdict(list)
    for item in sample_results:
        if item["metrics"] is None:
            continue
        buckets["overall"].append(item["metrics"])
        buckets[item["domain"]].append(item["metrics"])

    summary = {}
    for key, metric_list in buckets.items():
        avg = {}
        metric_names = metric_list[0].keys()
        for m in metric_names:
            avg[m] = float(np.mean([x[m] for x in metric_list]))
        avg["count"] = len(metric_list)
        summary[key] = avg
    return summary


def print_metrics_table(title, summary):
    print(f" {title}")
    header = f"{'Domain':<20} {'N':>5} {'R@1':>8} {'R@3':>8} {'R@5':>8} {'MRR':>8} {'nDCG@5':>8} {'nDCG@10':>8}"
    print(header)
    order = ["natural_image", "video", "scientific_paper", "overall"]
    for dom in order:
        if dom not in summary:
            continue
        m = summary[dom]
        print(
            f"{dom:<20} {m['count']:>5d} "
            f"{m['Recall@1']:>8.4f} {m['Recall@3']:>8.4f} {m['Recall@5']:>8.4f} "
            f"{m['MRR']:>8.4f} {m['nDCG@5']:>8.4f} {m['nDCG@10']:>8.4f}"
        )
