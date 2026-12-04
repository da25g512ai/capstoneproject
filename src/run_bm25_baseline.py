import os
import json
import numpy as np
from tqdm import tqdm
from rank_bm25 import BM25Okapi
from collections import defaultdict

from data_parser import load_benchmark_samples, tokenize
from metrics import compute_sample_metrics, aggregate_metrics, print_metrics_table

os.makedirs("outputs", exist_ok=True)


def run_bm25(samples):
    all_results = []
    visual_only_results = []

    domain_stats = defaultdict(lambda: {
        "samples": 0, "total_cands": 0, "text_cands": 0, "vis_cands": 0,
        "rel_text": 0, "rel_vis": 0, "unique_contexts": set(), "unique_images": set()
    })

    for sample in tqdm(samples, desc="Evaluating BM25"):
        dom = sample["domain"]
        cands = sample["candidates"]
        st = domain_stats[dom]
        st["samples"] += 1
        st["total_cands"] += len(cands)
        st["unique_contexts"].add(sample["context_id"])

        for c in cands:
            if c["modality"] == "text":
                st["text_cands"] += 1
                st["rel_text"] += c["is_relevant"]
            else:
                st["vis_cands"] += 1
                st["rel_vis"] += c["is_relevant"]
                if c["image_path"]:
                    st["unique_images"].add(c["image_path"])

        corpus = [tokenize(c["text"]) or ["empty"] for c in cands]
        q_tokens = tokenize(sample["question"])

        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(q_tokens)
        labels = [c["is_relevant"] for c in cands]

        m_all = compute_sample_metrics(scores, labels)
        all_results.append({"id": sample["id"], "domain": dom, "metrics": m_all})

        vis_idxs = [i for i, c in enumerate(cands) if c["modality"] == "visual"]
        if vis_idxs:
            vis_scores = scores[vis_idxs]
            vis_labels = [labels[i] for i in vis_idxs]
            m_vis = compute_sample_metrics(vis_scores, vis_labels)
            visual_only_results.append({"id": sample["id"], "domain": dom, "metrics": m_vis})

    print("\nBenchmark Candidate Pool & Unique Image Statistics")
    print(f"{'Domain':<18} {'N':>5} {'Contexts':>9} {'UniqImgs':>9} {'AvgCands':>9} {'AvgTxt':>7} {'AvgVis':>7} {'AvgRel':>7}")
    print("-" * 78)
    for dom in ["natural_image", "video", "scientific_paper"]:
        st = domain_stats[dom]
        n = max(st["samples"], 1)
        print(
            f"{dom:<18} {n:>5d} {len(st['unique_contexts']):>9d} {len(st['unique_images']):>9d} "
            f"{st['total_cands']/n:>9.1f} {st['text_cands']/n:>7.1f} {st['vis_cands']/n:>7.1f} "
            f"{(st['rel_text']+st['rel_vis'])/n:>7.2f}"
        )

    summary_all = aggregate_metrics(all_results)
    summary_vis = aggregate_metrics(visual_only_results)

    print_metrics_table("Baseline 1: Sparse BM25 — All Multimodal Candidates", summary_all)
    print_metrics_table("Baseline 1: Sparse BM25 — Visual Candidates Only (No OCR yet)", summary_vis)

    out_path = os.path.join("outputs", "bm25_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "all_candidates": summary_all,
            "visual_only": summary_vis,
        }, f, indent=2)
    print(f"\nSaved BM25 baseline results to {out_path}")


if __name__ == "__main__":
    samples = load_benchmark_samples()
    run_bm25(samples)