import os
import json
import argparse
import numpy as np
import torch
from torch_geometric.data import Batch

from feature_store import PROC_DIR, FEAT_DIR
from graph_dataset import CRITStaticContextDataset, CRITQAGraphDataset
from rgat_model import QueryGuidedRGATRanker

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_demo(domain=None, sample_idx=0, top_k=5):
    ckpt_path = os.path.join("outputs", "rgat_full_best.pt")
    static_ds = CRITStaticContextDataset()

    with open(os.path.join(PROC_DIR, "contexts.json"), "r", encoding="utf-8") as f:
        contexts = json.load(f)
    with open(os.path.join(PROC_DIR, "qa_index.json"), "r", encoding="utf-8") as f:
        test_qas = json.load(f)["test"]

    if domain:
        test_qas = [q for q in test_qas if q["domain"] == domain]

    q_blob = torch.load(os.path.join(FEAT_DIR, "query_embeddings.pt"), map_location="cpu", weights_only=False)
    ds = CRITQAGraphDataset("test", static_ds, test_qas, q_blob["qa_to_idx"], q_blob["embeddings"], ablation="none")

    model = QueryGuidedRGATRanker(hidden_dim=256, num_layers=2, heads=4, dropout=0.20, scorer_type="cross_attention").to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()

    qa = test_qas[sample_idx]
    ctx = contexts[qa["context_id"]]
    graph = ds[sample_idx]
    batch = Batch.from_data_list([graph]).to(DEVICE)

    with torch.no_grad():
        scores, _ = model(batch)
    scores = scores.float().cpu().numpy()
    order = np.argsort(-scores, kind="mergesort")

    cands = ctx["candidates"]
    labels = qa["labels"]

    print(f" INFERENCE DEMO | QA ID: {qa['qa_id']} | Domain: {qa['domain']}")
    print(f" Question : {qa['question']}")
    print(f" Answer   : {qa.get('answer', 'N/A')}")
    print(f" Pool Size: {len(cands)} candidates ({sum(labels)} ground-truth evidence items)")
    print(f" Top-{top_k} Ranked Multimodal Evidence Candidates:")

    for rank, idx in enumerate(order[:top_k], 1):
        c = cands[idx]
        gt_tag = "[GT EVIDENCE]" if labels[idx] == 1 else "[distractor] "
        snippet = c["text"].replace("\n", " ")[:140]
        if c["modality"] == "visual":
            snippet = f"{c['label']} ({c['image_path']})"
        print(f"  #{rank:02d} | Score: {scores[idx]:+6.3f} | {gt_tag} | {c['modality'].upper():<6} | {snippet}")
    print("=" * 84)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["natural_image", "video", "scientific_paper"], default=None)
    parser.add_argument("--idx", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    run_demo(domain=args.domain, sample_idx=args.idx, top_k=args.top_k)