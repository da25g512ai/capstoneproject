import os
import json
import time
import random
import argparse
import numpy as np
from tqdm import tqdm
from rank_bm25 import BM25Okapi

import torch
from torch_geometric.loader import DataLoader

from data_parser import tokenize
from feature_store import PROC_DIR, FEAT_DIR, FeatureStore, listnet_loss
from graph_dataset import CRITStaticContextDataset, CRITQAGraphDataset
from rgat_model import QueryGuidedRGATRanker
from run_baselines import DenseDualEncoder, prebuild_context_cache
from metrics import compute_sample_metrics, aggregate_metrics, print_metrics_table

os.makedirs("outputs", exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_zscore(arr):
    arr = np.asarray(arr, dtype=np.float64)
    std = arr.std()
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - arr.mean()) / std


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


def compute_exact_table1(store):
    print("\n" + "=" * 78)
    print(" XACT BENCHMARK DATASET STATISTICS")
    print("=" * 78)
    test_qas = store.qa_splits["test"]
    tot_cands, tot_txt, tot_vis, tot_rel = 0, 0, 0, 0
    for qa in test_qas:
        cands = store.contexts[qa["context_id"]]["candidates"]
        tot_cands += len(cands)
        tot_txt += sum(1 for c in cands if c["modality"] == "text")
        tot_vis += sum(1 for c in cands if c["modality"] == "visual")
        tot_rel += int(sum(qa["labels"]))
    n = len(test_qas)
    stats = {
        "total_test_qa": n,
        "avg_cands_overall": round(tot_cands / n, 2),
        "avg_text_overall": round(tot_txt / n, 2),
        "avg_visual_overall": round(tot_vis / n, 2),
        "avg_rel_overall": round(tot_rel / n, 2),
    }
    print(f"  Overall Test (N={n}): Avg Cands = {stats['avg_cands_overall']:.2f} | "
          f"Avg Text = {stats['avg_text_overall']:.2f} | "
          f"Avg Visual = {stats['avg_visual_overall']:.2f} | "
          f"Avg Rel = {stats['avg_rel_overall']:.2f}")
    return stats


def get_bm25_scores(store, qa_list):
    scores_list = []
    for qa in qa_list:
        cands = store.contexts[qa["context_id"]]["candidates"]
        corpus = []
        for c in cands:
            if c["modality"] == "text":
                txt = c["text"]
            else:
                ocr = store.ocr_texts.get(c["image_path"], "") if c["image_path"] else ""
                txt = f"{c['label']} {ocr}".strip()
            corpus.append(tokenize(txt) or ["empty"])
        bm25 = BM25Okapi(corpus)
        scores_list.append(np.asarray(bm25.get_scores(tokenize(qa["question"])), dtype=np.float64))
    return scores_list


@torch.no_grad()
def get_dual_encoder_scores(model, store, ctx_cache, qa_list):
    model.eval()
    scores_list = []
    for qa in qa_list:
        cinfo = ctx_cache[qa["context_id"]]
        q_raw = store.get_query_vec(qa["qa_id"]).to(DEVICE, dtype=torch.float32)
        t_raw = cinfo["text_feats"].to(DEVICE, dtype=torch.float32)
        v_raw = cinfo["vis_feats"].to(DEVICE, dtype=torch.float32)
        sc = model(q_raw, t_raw, v_raw, cinfo["modalities"], cinfo["domain_id"]).cpu().numpy()
        scores_list.append(sc.astype(np.float64))
    return scores_list


@torch.no_grad()
def get_rgat_scores(model, loader, num_samples):
    model.eval()
    scores_list = [None] * num_samples
    for batch in loader:
        batch = batch.to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            scores, cand_batch = model(batch)
        scores_cpu = scores.float().cpu().numpy()
        cb_cpu = cand_batch.cpu().numpy()
        qa_idxs = batch.qa_idx.cpu().numpy()
        for g, qidx in enumerate(qa_idxs):
            scores_list[int(qidx)] = scores_cpu[cb_cpu == g].astype(np.float64)
    return scores_list


def eval_score_arrays(scores_list, qa_list, store):
    all_res, vis_res = [], []
    for sc, qa in zip(scores_list, qa_list):
        labels = qa["labels"]
        dom = qa["domain"]
        all_res.append({"id": qa["qa_id"], "domain": dom, "metrics": compute_sample_metrics(sc, labels)})
        cands = store.contexts[qa["context_id"]]["candidates"]
        vis_idxs = [i for i, c in enumerate(cands) if c["modality"] == "visual"]
        if vis_idxs:
            vis_res.append({
                "id": qa["qa_id"],
                "domain": dom,
                "metrics": compute_sample_metrics(sc[vis_idxs], [labels[i] for i in vis_idxs]),
            })
    return aggregate_metrics(all_res), aggregate_metrics(vis_res)


def run_hybrid_fusion(store, ctx_cache, static_ds, q_map, q_embs):
    print("\n" + "=" * 78)
    print("  VALIDATION-TUNED HYBRID LEXICAL-NEURAL FUSION (BM25 + NEURAL)")
    print("=" * 78)

    val_qas = store.qa_splits["val"]
    test_qas = store.qa_splits["test"]

    bm25_val = get_bm25_scores(store, val_qas)
    bm25_test = get_bm25_scores(store, test_qas)

    dual_model = DenseDualEncoder(hidden_dim=256, dropout=0.15).to(DEVICE)
    dual_model.load_state_dict(
        torch.load(os.path.join("outputs", "dense_dual_encoder_best.pt"), map_location=DEVICE, weights_only=True)
    )
    dual_val = get_dual_encoder_scores(dual_model, store, ctx_cache, val_qas)
    dual_test = get_dual_encoder_scores(dual_model, store, ctx_cache, test_qas)

    val_ds = CRITQAGraphDataset("val", static_ds, val_qas, q_map, q_embs, ablation="none")
    test_ds = CRITQAGraphDataset("test", static_ds, test_qas, q_map, q_embs, ablation="none")
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    rgat_model = QueryGuidedRGATRanker(
        hidden_dim=256, num_layers=2, heads=4, dropout=0.20, scorer_type="cross_attention"
    ).to(DEVICE)
    rgat_model.load_state_dict(
        torch.load(os.path.join("outputs", "rgat_full_best.pt"), map_location=DEVICE, weights_only=True)
    )
    rgat_val = get_rgat_scores(rgat_model, val_loader, len(val_qas))
    rgat_test = get_rgat_scores(rgat_model, test_loader, len(test_qas))

    hybrid_out = {}
    alphas = np.linspace(0.0, 1.0, 21)

    for name, n_val, n_test in [
        ("hybrid_dense_bm25", dual_val, dual_test),
        ("hybrid_rgat_bm25", rgat_val, rgat_test),
    ]:
        best_a, best_v = 0.5, -1.0
        for a in alphas:
            blended = [(1.0 - a) * safe_zscore(ns) + a * safe_zscore(bs) for ns, bs in zip(n_val, bm25_val)]
            v_all, _ = eval_score_arrays(blended, val_qas, store)
            if v_all["overall"]["nDCG@5"] > best_v:
                best_v = v_all["overall"]["nDCG@5"]
                best_a = float(a)

        test_blended_global = [
            (1.0 - best_a) * safe_zscore(ns) + best_a * safe_zscore(bs)
            for ns, bs in zip(n_test, bm25_test)
        ]
        t_all_g, t_vis_g = eval_score_arrays(test_blended_global, test_qas, store)
        print(f"\n[{name} — Global alpha={best_a:.2f} (Val nDCG@5={best_v:.4f})]")
        print_metrics_table(f"{name} (Global alpha={best_a:.2f}) — All Candidates", t_all_g)
        print_metrics_table(f"{name} (Global alpha={best_a:.2f}) — Visual Only", t_vis_g)

        dom_alphas = {}
        for dom in ["natural_image", "video", "scientific_paper"]:
            dom_idxs = [i for i, q in enumerate(val_qas) if q["domain"] == dom]
            dom_qas = [val_qas[i] for i in dom_idxs]
            ba, bv = 0.5, -1.0
            for a in alphas:
                bl = [(1.0 - a) * safe_zscore(n_val[i]) + a * safe_zscore(bm25_val[i]) for i in dom_idxs]
                va, _ = eval_score_arrays(bl, dom_qas, store)
                if va["overall"]["nDCG@5"] > bv:
                    bv = va["overall"]["nDCG@5"]
                    ba = float(a)
            dom_alphas[dom] = ba

        test_blended_dom = [
            (1.0 - dom_alphas[q["domain"]]) * safe_zscore(ns) + dom_alphas[q["domain"]] * safe_zscore(bs)
            for ns, bs, q in zip(n_test, bm25_test, test_qas)
        ]
        t_all_d, t_vis_d = eval_score_arrays(test_blended_dom, test_qas, store)
        print(f"\n[{name} — Domain alphas={dom_alphas}]")
        print_metrics_table(f"{name} (Domain-Tuned) — All Candidates", t_all_d)
        print_metrics_table(f"{name} (Domain-Tuned) — Visual Only", t_vis_d)

        hybrid_out[name] = {
            "global_alpha": best_a,
            "global_val_ndcg5": best_v,
            "global_all_candidates": t_all_g,
            "global_visual_only": t_vis_g,
            "domain_alphas": dom_alphas,
            "domain_all_candidates": t_all_d,
            "domain_visual_only": t_vis_d,
        }

    with open(os.path.join("outputs", "hybrid_fusion_results.json"), "w", encoding="utf-8") as f:
        json.dump(hybrid_out, f, indent=2)

    sci_examples = []
    for idx, qa in enumerate(test_qas):
        if qa["domain"] != "scientific_paper":
            continue
        sc = rgat_test[idx]
        m = compute_sample_metrics(sc, qa["labels"])
        if m and m["Recall@5"] >= 0.99 and sum(qa["labels"]) >= 2:
            order = np.argsort(-sc, kind="mergesort")
            cands = store.contexts[qa["context_id"]]["candidates"]
            sci_examples.append((m["nDCG@5"], idx, qa, sc, order, cands))
    sci_examples.sort(key=lambda x: -x[0])
    if sci_examples:
        nd, idx, qa, sc, order, cands = sci_examples[0]
        print("\nverified scientific paper qualitative example (R-GAT Full) ")
        print(f"QA ID: {qa['qa_id']} | Pool={len(cands)} | Rel={sum(qa['labels'])} | nDCG@5={nd:.4f}")
        print(f"Question: {qa['question']}")
        print(f"Answer  : {qa.get('answer', 'N/A')}")
        for rank, ci in enumerate(order[:5], 1):
            c = cands[ci]
            gt = "[GT]" if qa["labels"][ci] == 1 else "[--]"
            snip = f"{c['label']} ({c['image_path']})" if c["modality"] == "visual" else c["text"].replace("\n", " ")[:140]
            print(f"  #{rank} | {sc[ci]:+6.3f} | {gt} | {c['modality'].upper():<6} | {snip}")

    return hybrid_out


def train_rgat_variant(run_name, num_layers, seed, epochs, static_ds, store, q_map, q_embs):
    set_seed(seed)
    qa_splits = store.qa_splits
    train_ds = CRITQAGraphDataset("train", static_ds, qa_splits["train"], q_map, q_embs, ablation="none")
    val_ds = CRITQAGraphDataset("val", static_ds, qa_splits["val"], q_map, q_embs, ablation="none")
    test_ds = CRITQAGraphDataset("test", static_ds, qa_splits["test"], q_map, q_embs, ablation="none")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    model = QueryGuidedRGATRanker(
        hidden_dim=256, num_layers=num_layers, heads=4, dropout=0.20, scorer_type="cross_attention"
    ).to(DEVICE)

    active_params = sum(
        p.numel() for n, p in model.named_parameters()
        if p.requires_grad and (num_layers > 0 or not n.startswith("rel_emb"))
    )
    print(f"\n### Training {run_name} (num_layers={num_layers}, seed={seed}, active_params={active_params:,}) ###")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    best_val = -1.0
    ckpt_path = os.path.join("outputs", f"{run_name}_best.pt")
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, nb = 0.0, 0
        for batch in tqdm(train_loader, desc=f"{run_name} Ep {ep:02d}/{epochs}", leave=False):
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
            tot_loss += loss.item()
            nb += 1

        scheduler.step()
        val_scores = get_rgat_scores(model, val_loader, len(qa_splits["val"]))
        v_all, _ = eval_score_arrays(val_scores, qa_splits["val"], store)
        v_nd5 = v_all["overall"]["nDCG@5"]
        tag = ""
        if v_nd5 > best_val:
            best_val = v_nd5
            torch.save(model.state_dict(), ckpt_path)
            tag = " [BEST]"
        history.append({"epoch": ep, "train_loss": tot_loss / max(nb, 1), "val_ndcg5": v_nd5})
        print(f"  Ep {ep:02d}/{epochs} | Loss: {tot_loss/max(nb,1):.4f} | Val R@5: {v_all['overall']['Recall@5']:.4f} | Val nDCG@5: {v_nd5:.4f}{tag}")

    elapsed = (time.time() - t0) / 60.0
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    test_scores = get_rgat_scores(model, test_loader, len(qa_splits["test"]))
    t_all, t_vis = eval_score_arrays(test_scores, qa_splits["test"], store)
    print(f"[{run_name}] Done in {elapsed:.1f} min.")
    print_metrics_table(f"{run_name} — All Candidates", t_all)
    print_metrics_table(f"{run_name} — Visual Only", t_vis)

    out = {
        "run_name": run_name,
        "seed": seed,
        "num_layers": num_layers,
        "active_params": active_params,
        "all_candidates": t_all,
        "visual_only": t_vis,
        "history": history,
    }
    with open(os.path.join("outputs", f"{run_name}_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def train_dual_encoder_seed(seed, store, ctx_cache, epochs=12):
    set_seed(seed)
    model = DenseDualEncoder(hidden_dim=256, dropout=0.15).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    train_qas = list(store.qa_splits["train"])
    val_qas = store.qa_splits["val"]
    test_qas = store.qa_splits["test"]

    best_val = -1.0
    ckpt_path = os.path.join("outputs", f"dense_dual_encoder_seed{seed}_best.pt")
    print(f"\n Training Dense Dual Encoder (seed={seed})")
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(train_qas)
        optimizer.zero_grad()
        for i, qa in enumerate(train_qas):
            cinfo = ctx_cache[qa["context_id"]]
            q_raw = store.get_query_vec(qa["qa_id"]).to(DEVICE, dtype=torch.float32)
            t_raw = cinfo["text_feats"].to(DEVICE, dtype=torch.float32)
            v_raw = cinfo["vis_feats"].to(DEVICE, dtype=torch.float32)
            labels = torch.tensor(qa["labels"], device=DEVICE, dtype=torch.float32)
            scores = model(q_raw, t_raw, v_raw, cinfo["modalities"], cinfo["domain_id"])
            loss = listnet_loss(scores, labels) / 16.0
            loss.backward()
            if (i + 1) % 16 == 0 or (i + 1) == len(train_qas):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        v_scores = get_dual_encoder_scores(model, store, ctx_cache, val_qas)
        v_all, _ = eval_score_arrays(v_scores, val_qas, store)
        if v_all["overall"]["nDCG@5"] > best_val:
            best_val = v_all["overall"]["nDCG@5"]
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    t_scores = get_dual_encoder_scores(model, store, ctx_cache, test_qas)
    t_all, t_vis = eval_score_arrays(t_scores, test_qas, store)
    print(f"  [Dense seed={seed}] Test All nDCG@5={t_all['overall']['nDCG@5']:.4f} | "
          f"R@3={t_all['overall']['Recall@3']:.4f} | Vis nDCG@5={t_vis['overall']['nDCG@5']:.4f}")
    return {"seed": seed, "all_candidates": t_all, "visual_only": t_vis}


def summarize_multiseed(label, seed_blobs):
    metrics = ["Recall@1", "Recall@3", "Recall@5", "MRR", "nDCG@5", "nDCG@10"]
    print(f"\n 3-Seed Mean +/- Std: {label}")
    summary = {}
    for subset in ("all_candidates", "visual_only"):
        summary[subset] = {}
        parts = []
        for m in metrics:
            vals = [b[subset]["overall"][m] for b in seed_blobs]
            mean, std = float(np.mean(vals)), float(np.std(vals, ddof=1))
            summary[subset][m] = {"mean": round(mean, 4), "std": round(std, 4), "values": [round(v, 4) for v in vals]}
            parts.append(f"{m}: {mean:.4f}+/-{std:.4f}")
        print(f"  [{subset:<14}] " + " | ".join(parts))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-multiseed", action="store_true")
    args = parser.parse_args()

    store = FeatureStore()
    ctx_cache = prebuild_context_cache(store)
    static_ds = CRITStaticContextDataset()
    q_blob = torch.load(os.path.join(FEAT_DIR, "query_embeddings.pt"), map_location="cpu", weights_only=False)
    q_map, q_embs = q_blob["qa_to_idx"], q_blob["embeddings"]

    t1_stats = compute_exact_table1(store)

    hybrid_out = run_hybrid_fusion(store, ctx_cache, static_ds, q_map, q_embs)

    no_graph_out = train_rgat_variant(
        "ablation_no_graph", num_layers=0, seed=42, epochs=15,
        static_ds=static_ds, store=store, q_map=q_map, q_embs=q_embs
    )

    ms_summary = {}
    if not args.skip_multiseed:
        with open(os.path.join("outputs", "dense_dual_encoder_results.json"), "r", encoding="utf-8") as f:
            dense_42 = json.load(f)
        with open(os.path.join("outputs", "rgat_full_results.json"), "r", encoding="utf-8") as f:
            rgat_42 = json.load(f)

        dense_123 = train_dual_encoder_seed(123, store, ctx_cache, epochs=12)
        dense_2026 = train_dual_encoder_seed(2026, store, ctx_cache, epochs=12)

        rgat_123 = train_rgat_variant("rgat_full_seed123", 2, 123, 15, static_ds, store, q_map, q_embs)
        rgat_2026 = train_rgat_variant("rgat_full_seed2026", 2, 2026, 15, static_ds, store, q_map, q_embs)

        ms_summary["dense_dual_encoder"] = summarize_multiseed(
            "Dense Dual Encoder", [dense_42, dense_123, dense_2026]
        )
        ms_summary["rgat_full"] = summarize_multiseed(
            "R-GAT Full", [rgat_42, rgat_123, rgat_2026]
        )

    with open(os.path.join("outputs", "upgrade_experiments_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "table1_overall": t1_stats,
            "ablation_no_graph_overall": {
                "all_candidates": no_graph_out["all_candidates"]["overall"],
                "visual_only": no_graph_out["visual_only"]["overall"],
            },
            "hybrid_fusion": hybrid_out,
            "multiseed": ms_summary,
        }, f, indent=2)
    print("\nSaved complete upgrade summary -> outputs\\upgrade_experiments_summary.json")


if __name__ == "__main__":
    main()