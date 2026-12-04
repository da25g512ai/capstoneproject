import os
import json
import time
import random
import argparse
import numpy as np
from tqdm import tqdm

import torch
from torch_geometric.loader import DataLoader

from feature_store import PROC_DIR, FEAT_DIR, listnet_loss
from graph_dataset import CRITStaticContextDataset, CRITQAGraphDataset
from rgat_model import QueryGuidedRGATRanker
from metrics import compute_sample_metrics, aggregate_metrics, print_metrics_table

os.makedirs("outputs", exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def batched_listnet_loss(scores, labels, cand_batch):
    scores = scores.float()
    labels = labels.float()
    num_graphs = int(cand_batch.max().item()) + 1
    losses = []
    for g in range(num_graphs):
        m = (cand_batch == g)
        if m.any():
            losses.append(listnet_loss(scores[m], labels[m]))
    return torch.stack(losses).mean() if losses else scores.sum() * 0.0


@torch.no_grad()
def evaluate_model(model, loader, qa_list, save_preds=False):
    model.eval()
    all_res, vis_res = [], []
    detailed_preds = []

    for batch in loader:
        batch = batch.to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            scores, cand_batch = model(batch)
        scores_cpu = scores.float().cpu().numpy()
        labels_cpu = batch.y.cpu().numpy()
        cand_batch_cpu = cand_batch.cpu().numpy()
        cand_mod_cpu = batch.node_type[batch.node_type != 2].cpu().numpy()
        qa_idxs = batch.qa_idx.cpu().numpy()

        for g in range(len(qa_idxs)):
            m = (cand_batch_cpu == g)
            s_g = scores_cpu[m]
            y_g = labels_cpu[m]
            mod_g = cand_mod_cpu[m]
            qa = qa_list[int(qa_idxs[g])]

            m_all = compute_sample_metrics(s_g, y_g)
            all_res.append({"id": qa["qa_id"], "domain": qa["domain"], "metrics": m_all})

            vis_mask = (mod_g == 1)
            m_vis = None
            if vis_mask.any():
                m_vis = compute_sample_metrics(s_g[vis_mask], y_g[vis_mask])
                vis_res.append({"id": qa["qa_id"], "domain": qa["domain"], "metrics": m_vis})

            if save_preds:
                order = np.argsort(-s_g, kind="mergesort").tolist()
                detailed_preds.append({
                    "qa_id": qa["qa_id"],
                    "domain": qa["domain"],
                    "context_id": qa["context_id"],
                    "question": qa["question"],
                    "num_candidates": int(len(y_g)),
                    "num_relevant": int(y_g.sum()),
                    "top5_indices": order[:5],
                    "top5_modalities": ["text" if mod_g[i] == 0 else "visual" for i in order[:5]],
                    "top5_labels": [int(y_g[i]) for i in order[:5]],
                    "relevant_ranks": [
                        int(rank + 1)
                        for rank, idx in enumerate(order)
                        if y_g[idx] == 1
                    ],
                    "relevant_modalities": [
                        "text" if mod_g[idx] == 0 else "visual"
                        for idx in order
                        if y_g[idx] == 1
                    ],
                    "metrics_all": m_all,
                    "metrics_vis": m_vis,
                })

    return aggregate_metrics(all_res), aggregate_metrics(vis_res), detailed_preds


def run_single_experiment(ablation, args, static_ds, qa_splits, q_map, q_embs):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg_map = {
        "none": ("rgat_full", "cross_attention", "none"),
        "no_spatial": ("ablation_no_spatial", "cross_attention", "no_spatial"),
        "no_knn": ("ablation_no_knn", "cross_attention", "no_knn"),
        "dot_product": ("ablation_dot_product", "dot_product", "none"),
    }
    run_name, scorer_type, edge_ablation = cfg_map[ablation]

    print(f"\n{'#' * 78}")
    print(f"# Running Experiment: {run_name} (scorer={scorer_type}, edges={edge_ablation})")
    print(f"{'#' * 78}")

    train_ds = CRITQAGraphDataset("train", static_ds, qa_splits["train"], q_map, q_embs, ablation=edge_ablation)
    val_ds = CRITQAGraphDataset("val", static_ds, qa_splits["val"], q_map, q_embs, ablation=edge_ablation)
    test_ds = CRITQAGraphDataset("test", static_ds, qa_splits["test"], q_map, q_embs, ablation=edge_ablation)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)

    model = QueryGuidedRGATRanker(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        dropout=args.dropout,
        scorer_type=scorer_type,
    ).to(DEVICE)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Parameters: {num_params:,} | Device: {DEVICE} | Epochs: {args.epochs} | Batch: {args.batch_size}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    best_val_ndcg = -1.0
    ckpt_path = os.path.join("outputs", f"{run_name}_best.pt")
    history = []

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs}", leave=False):
            batch = batch.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
                scores, cand_batch = model(batch)
            loss = batched_listnet_loss(scores, batch.y, cand_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        val_all, _, _ = evaluate_model(model, val_loader, qa_splits["val"], save_preds=False)
        v_ndcg5 = val_all["overall"]["nDCG@5"]
        v_mrr = val_all["overall"]["MRR"]
        v_r5 = val_all["overall"]["Recall@5"]

        tag = ""
        if v_ndcg5 > best_val_ndcg:
            best_val_ndcg = v_ndcg5
            torch.save(model.state_dict(), ckpt_path)
            tag = " [BEST]"

        history.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_r5": v_r5,
            "val_mrr": v_mrr,
            "val_ndcg5": v_ndcg5,
        })
        print(
            f"Epoch {epoch:02d}/{args.epochs} | Train Loss: {avg_loss:.4f} | "
            f"Val R@5: {v_r5:.4f} | Val MRR: {v_mrr:.4f} | Val nDCG@5: {v_ndcg5:.4f}{tag}"
        )

    elapsed = (time.time() - t0) / 60.0
    print(f"\n[{run_name}] Training complete in {elapsed:.1f} min. Evaluating best checkpoint on Test Set...")

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    test_all, test_vis, test_preds = evaluate_model(
        model, test_loader, qa_splits["test"], save_preds=(ablation == "none")
    )

    print_metrics_table(f"{run_name} — All Multimodal Candidates (Test Set)", test_all)
    print_metrics_table(f"{run_name} — Visual Candidates Only (Test Set)", test_vis)

    res_path = os.path.join("outputs", f"{run_name}_results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump({
            "run_name": run_name,
            "config": {**vars(args), "ablation": ablation},
            "all_candidates": test_all,
            "visual_only": test_vis,
            "history": history,
        }, f, indent=2)
    print(f"Saved results -> {res_path}")

    if ablation == "none":
        pred_path = os.path.join("outputs", "rgat_full_test_preds.json")
        with open(pred_path, "w", encoding="utf-8") as f:
            json.dump(test_preds, f, indent=2)
        print(f"Saved detailed test predictions -> {pred_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ablation",
        choices=["none", "no_spatial", "no_knn", "dot_product", "all"],
        default="none",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    static_ds = CRITStaticContextDataset()
    with open(os.path.join(PROC_DIR, "qa_index.json"), "r", encoding="utf-8") as f:
        qa_splits = json.load(f)
    q_blob = torch.load(os.path.join(FEAT_DIR, "query_embeddings.pt"), map_location="cpu", weights_only=False)
    q_map, q_embs = q_blob["qa_to_idx"], q_blob["embeddings"]

    runs = ["none", "no_spatial", "no_knn", "dot_product"] if args.ablation == "all" else [args.ablation]
    for ab in runs:
        run_single_experiment(ab, args, static_ds, qa_splits, q_map, q_embs)


if __name__ == "__main__":
    main()