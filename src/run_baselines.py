import os
import json
import math
import random
import numpy as np
from tqdm import tqdm
from rank_bm25 import BM25Okapi

import torch
import torch.nn as nn
import torch.nn.functional as F

from data_parser import tokenize
from feature_store import FeatureStore, listnet_loss
from metrics import compute_sample_metrics, aggregate_metrics, print_metrics_table

os.makedirs("outputs", exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def eval_bm25_with_ocr(store):
    all_res, vis_res = [], []
    test_qas = store.qa_splits["test"]

    for qa in tqdm(test_qas, desc="Baseline 1 (BM25 + OCR)"):
        ctx = store.contexts[qa["context_id"]]
        cands = ctx["candidates"]
        labels = qa["labels"]

        corpus = []
        for c in cands:
            if c["modality"] == "text":
                txt = c["text"]
            else:
                ocr = store.ocr_texts.get(c["image_path"], "") if c["image_path"] else ""
                txt = f"{c['label']} {ocr}".strip()
            corpus.append(tokenize(txt) or ["empty"])

        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(tokenize(qa["question"]))

        all_res.append({"id": qa["qa_id"], "domain": qa["domain"], "metrics": compute_sample_metrics(scores, labels)})

        vis_idxs = [i for i, c in enumerate(cands) if c["modality"] == "visual"]
        if vis_idxs:
            vis_scores = scores[vis_idxs]
            vis_labels = [labels[i] for i in vis_idxs]
            vis_res.append({"id": qa["qa_id"], "domain": qa["domain"], "metrics": compute_sample_metrics(vis_scores, vis_labels)})

    sum_all = aggregate_metrics(all_res)
    sum_vis = aggregate_metrics(vis_res)
    print_metrics_table("Baseline 1: Sparse BM25 + Scientific OCR — All Candidates", sum_all)
    print_metrics_table("Baseline 1: Sparse BM25 + Scientific OCR — Visual Only", sum_vis)

    with open(os.path.join("outputs", "bm25_ocr_results.json"), "w", encoding="utf-8") as f:
        json.dump({"all_candidates": sum_all, "visual_only": sum_vis}, f, indent=2)
    return sum_all, sum_vis

class DenseDualEncoder(nn.Module):
    def __init__(self, hidden_dim=256, dropout=0.15):
        super().__init__()
        self.domain_emb = nn.Embedding(3, 16)

        self.text_proj = nn.Sequential(
            nn.Linear(768 + 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.vis_proj = nn.Sequential(
            nn.Linear(1536 + 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, q_raw, text_raw, vis_raw, modalities, domain_id):
        device = q_raw.device
        d_vec = self.domain_emb(torch.tensor(domain_id, device=device))

        q_in = torch.cat([q_raw, d_vec], dim=-1).unsqueeze(0)
        q_proj = F.normalize(self.text_proj(q_in).squeeze(0), p=2, dim=-1)  # [D]

        n_t = text_raw.size(0)
        n_v = vis_raw.size(0)

        t_proj = None
        if n_t > 0:
            d_t = d_vec.unsqueeze(0).expand(n_t, -1)
            t_proj = F.normalize(self.text_proj(torch.cat([text_raw, d_t], dim=-1)), p=2, dim=-1)

        v_proj = None
        if n_v > 0:
            d_v = d_vec.unsqueeze(0).expand(n_v, -1)
            v_proj = F.normalize(self.vis_proj(torch.cat([vis_raw, d_v], dim=-1)), p=2, dim=-1)

        c_list = []
        if t_proj is not None:
            c_list.append(t_proj)
        if v_proj is not None:
            c_list.append(v_proj)
        c_proj = torch.cat(c_list, dim=0)  # [N, D]

        scale = self.logit_scale.exp().clamp(max=50.0)
        scores = torch.matmul(c_proj, q_proj) * scale
        return scores


def prebuild_context_cache(store):
    cache = {}
    for cid in tqdm(store.contexts.keys(), desc="Caching context tensors"):
        cache[cid] = store.get_context_tensors(cid)
    return cache


@torch.no_grad()
def evaluate_dual_encoder(model, qa_list, store, ctx_cache):
    model.eval()
    all_res, vis_res = [], []

    for qa in qa_list:
        cinfo = ctx_cache[qa["context_id"]]
        q_raw = store.get_query_vec(qa["qa_id"]).to(DEVICE, dtype=torch.float32)
        t_raw = cinfo["text_feats"].to(DEVICE, dtype=torch.float32)
        v_raw = cinfo["vis_feats"].to(DEVICE, dtype=torch.float32)

        scores = model(q_raw, t_raw, v_raw, cinfo["modalities"], cinfo["domain_id"]).cpu().numpy()
        labels = qa["labels"]

        all_res.append({"id": qa["qa_id"], "domain": qa["domain"], "metrics": compute_sample_metrics(scores, labels)})

        vis_idxs = [i for i, m in enumerate(cinfo["modalities"]) if m == "visual"]
        if vis_idxs:
            vis_scores = scores[vis_idxs]
            vis_labels = [labels[i] for i in vis_idxs]
            vis_res.append({"id": qa["qa_id"], "domain": qa["domain"], "metrics": compute_sample_metrics(vis_scores, vis_labels)})

    return aggregate_metrics(all_res), aggregate_metrics(vis_res)


def train_and_eval_dual_encoder(store, epochs=12, lr=1e-4, batch_accum=16, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ctx_cache = prebuild_context_cache(store)
    model = DenseDualEncoder(hidden_dim=256, dropout=0.15).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_qas = list(store.qa_splits["train"])
    val_qas = store.qa_splits["val"]
    test_qas = store.qa_splits["test"]

    best_val_ndcg = -1.0
    ckpt_path = os.path.join("outputs", "dense_dual_encoder_best.pt")

    print(f"\nTraining Baseline 2: Dense Dual Encoder ({epochs} epochs, lr={lr}) on {DEVICE}")
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(train_qas)
        optimizer.zero_grad()

        total_loss = 0.0
        steps = 0

        for i, qa in enumerate(train_qas):
            cinfo = ctx_cache[qa["context_id"]]
            q_raw = store.get_query_vec(qa["qa_id"]).to(DEVICE, dtype=torch.float32)
            t_raw = cinfo["text_feats"].to(DEVICE, dtype=torch.float32)
            v_raw = cinfo["vis_feats"].to(DEVICE, dtype=torch.float32)
            labels = torch.tensor(qa["labels"], device=DEVICE, dtype=torch.float32)

            scores = model(q_raw, t_raw, v_raw, cinfo["modalities"], cinfo["domain_id"])
            loss = listnet_loss(scores, labels) / batch_accum
            loss.backward()

            total_loss += loss.item() * batch_accum
            steps += 1

            if (i + 1) % batch_accum == 0 or (i + 1) == len(train_qas):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        val_all, _ = evaluate_dual_encoder(model, val_qas, store, ctx_cache)
        val_ndcg = val_all["overall"]["nDCG@5"]
        val_mrr = val_all["overall"]["MRR"]
        val_r5 = val_all["overall"]["Recall@5"]

        tag = ""
        if val_ndcg > best_val_ndcg:
            best_val_ndcg = val_ndcg
            torch.save(model.state_dict(), ckpt_path)
            tag = " [BEST]"

        print(
            f"Epoch {epoch:02d}/{epochs} | Train Loss: {total_loss/steps:.4f} | "
            f"Val R@5: {val_r5:.4f} | Val MRR: {val_mrr:.4f} | Val nDCG@5: {val_ndcg:.4f}{tag}"
        )

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    test_all, test_vis = evaluate_dual_encoder(model, test_qas, store, ctx_cache)

    print_metrics_table("Baseline 2: Dense Dual Encoder (No Graph) — All Candidates", test_all)
    print_metrics_table("Baseline 2: Dense Dual Encoder (No Graph) — Visual Only", test_vis)

    with open(os.path.join("outputs", "dense_dual_encoder_results.json"), "w", encoding="utf-8") as f:
        json.dump({"all_candidates": test_all, "visual_only": test_vis}, f, indent=2)


if __name__ == "__main__":
    store = FeatureStore()
    eval_bm25_with_ocr(store)
    train_and_eval_dual_encoder(store, epochs=12, lr=1e-4)