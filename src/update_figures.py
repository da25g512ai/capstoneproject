import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = "outputs"
CHART_DIR = os.path.join(OUT_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)


def load_json(name):
    with open(os.path.join(OUT_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def draw_architecture_diagram():
    fig, ax = plt.subplots(figsize=(16, 6.2), dpi=300)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc, ec, lw=1.4, fontsize=8.3, bold=False, va="center"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va=va, fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color="#1b263b", linespacing=1.28,
        )

    def draw_zone(x, y, w, h, title, fc, ec):
        zone = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.2, linestyle="--",
        )
        ax.add_patch(zone)
        ax.text(x + 0.14, y + h - 0.18, title, ha="left", va="top",
                fontsize=9.2, fontweight="bold", color=ec)

    def arrow(x1, y1, x2, y2, ls="-", color="#334155", rad=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.22,head_length=0.35",
                color=color, lw=1.4, linestyle=ls,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )

    draw_zone(0.18, 0.35, 5.45, 5.55, "Phase 1: Offline Feature Extraction (float16, Cached)", "#fdf4ff", "#a21caf")
    draw_zone(5.85, 0.85, 2.35, 4.70, "Phase 2: Mapping", "#ecfeff", "#0e7490")
    draw_zone(8.42, 0.85, 3.65, 4.70, "Phase 3: Graph Reasoning", "#fff7ed", "#c2410c")
    draw_zone(12.28, 0.35, 3.55, 5.55, "Phase 4: Ranking & Fusion", "#f0fdf4", "#15803d")

    draw_box(
        0.38, 3.60, 2.15, 1.65,
        "Full-Frame Visual Pool\n(Compressed Zip Archives\nSorted by Byte Offset)\n• 11,519 NI & Video\n• 7,635 Sci. Figures",
        "#ffffff", "#64748b", fontsize=7.8,
    )
    draw_box(
        2.90, 4.05, 2.52, 1.30,
        "Frozen Vision Encoders\n• SigLIP-base (NI & Video)\n• Pix2Struct-base (SciPaper,\n  Masked Mean Pool -> 768d)",
        "#e0f2fe", "#0369a1", fontsize=7.8, bold=False,
    )
    draw_box(
        2.90, 2.35, 2.52, 1.25,
        "Scientific OCR Branch\n• RapidOCR (max 1024px)\n• SciBERT Mean Pool -> 768d\n• Concat [Vis || OCR] = 1536d",
        "#f1f5f9", "#475569", fontsize=7.8,
    )
    draw_box(
        0.38, 0.72, 2.15, 1.35,
        "Text Segments & Queries\n• 149,156 Unique Segments\n• 9,715 QA Pairs\n(Zero-Leakage Splits)",
        "#ffffff", "#64748b", fontsize=7.8,
    )
    draw_box(
        2.90, 0.72, 2.52, 1.35,
        "Frozen Text Encoders\n• all-mpnet-base-v2 (NI/VF)\n• SciBERT (SciPaper)\n-> L2-Norm 768d (float16)",
        "#e0f2fe", "#0369a1", fontsize=7.8,
    )

    draw_box(
        6.03, 3.35, 1.98, 1.50,
        "Visual Projection\nMLP (1536 -> 256)\nLayerNorm + GELU\n+ Structural Bias",
        "#fef3c7", "#b45309", fontsize=8.0,
    )
    draw_box(
        6.03, 1.25, 1.98, 1.50,
        "Shared Text &\nQuery Projection\nMLP (768 -> 256)\n+ Structural Bias",
        "#fef3c7", "#b45309", fontsize=8.0,
    )

    draw_box(
        8.60, 1.25, 1.62, 3.60,
        "Heterogeneous\nContext Graph\n(4,446 Contexts,\nPyG InMemory)\n\n5 Edge Types:\n1. Sequential\n2. Spatial/Temp\n3. Cross-Explicit\n4. Sci k-NN (k=3)\n5. Query (q -> c_i)",
        "#f3e8ff", "#7e22ce", fontsize=7.5,
    )
    draw_box(
        10.42, 1.25, 1.48, 3.60,
        "Gated-Residual\nR-GAT\n\n• 2x GATv2Conv\n  (4 heads,\n  32d Rel Emb)\n• Per-Node Gate\n  Fusing h^(L)\n  with Anchor\n  h^(0)",
        "#fae8ff", "#a21caf", fontsize=7.6,
    )

    draw_box(
        12.48, 3.05, 3.15, 2.15,
        "Cross-Attention Relevance Scorer\n• 4-Head Query-to-Candidate Attn\n• S(q, c_i) = tau * cos(q_hat, c_i)\n  + beta * MLP([q_hat || c_i || q_hat * c_i])\n• Trained via Multi-Positive ListNet\n  (AdamW lr=1e-4, AMP float16)",
        "#dcfce7", "#15803d", fontsize=7.7,
    )
    draw_box(
        12.48, 1.48, 3.15, 1.12,
        "Optional Lexical Fusion (Val-Tuned)\nZ-Score Blend: (1-a)*S_RGAT + a*S_BM25\n(BM25 over Text + RapidOCR)",
        "#ecfccb", "#4d7c0f", fontsize=7.7,
    )
    draw_box(
        12.85, 0.52, 2.40, 0.65,
        "Final Ranked Multimodal Pool",
        "#bbf7d0", "#166534", fontsize=8.4, bold=True,
    )

    arrow(2.53, 4.65, 2.90, 4.70)
    arrow(2.53, 4.00, 2.90, 3.05)
    arrow(2.53, 1.40, 2.90, 1.40)

    arrow(5.42, 4.65, 6.03, 4.30)
    arrow(5.42, 2.98, 6.03, 3.85)
    arrow(5.42, 1.40, 6.03, 1.95)

    arrow(8.01, 4.10, 8.60, 3.70)
    arrow(8.01, 2.00, 8.60, 2.30)

    arrow(10.22, 3.05, 10.42, 3.05)
    arrow(11.90, 3.55, 12.48, 4.10)

    arrow(7.02, 0.85, 11.16, 1.25, ls="--", color="#0e7490", rad=0.16)
    ax.text(9.10, 0.48, "Semantic Anchor Skip h^(0) for Text & Visual Nodes (Prevents Over-Smoothing)",
            ha="center", va="center", fontsize=7.6, color="#0e7490", style="italic")

    arrow(14.05, 3.05, 14.05, 2.60)
    arrow(14.05, 1.48, 14.05, 1.17)

    out_path = os.path.join(CHART_DIR, "00_architecture_final.png")
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated Figure 1 -> {out_path}")


def regenerate_result_charts():
    bm25_ocr = load_json("bm25_ocr_results.json")
    dense = load_json("dense_dual_encoder_results.json")
    rgat = load_json("rgat_full_results.json")
    no_spatial = load_json("ablation_no_spatial_results.json")
    no_knn = load_json("ablation_no_knn_results.json")
    dot_prod = load_json("ablation_dot_product_results.json")
    no_graph = load_json("ablation_no_graph_results.json")
    hybrid = load_json("hybrid_fusion_results.json")
    upgrades = load_json("upgrade_experiments_summary.json")

    hybrid_rgat_dom = {
        "all_candidates": hybrid["hybrid_rgat_bm25"]["domain_all_candidates"],
        "visual_only": hybrid["hybrid_rgat_bm25"]["domain_visual_only"],
    }

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    models_c1 = [
        ("BM25 + Sci OCR", bm25_ocr, "#64748b"),
        ("Dense Dual Encoder", dense, "#457b9d"),
        ("R-GAT Full (Ours)", rgat, "#e63946"),
        ("Hybrid R-GAT + BM25", hybrid_rgat_dom, "#1d3557"),
    ]
    plot_metrics = ["Recall@3", "Recall@5", "MRR", "nDCG@5", "nDCG@10"]
    x = np.arange(len(plot_metrics))
    w = 0.19

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for ax, subset, title in [
        (axes[0], "all_candidates", "All Multimodal Candidates (N = 1,607)"),
        (axes[1], "visual_only", "Visual Candidates Only (N = 1,573)"),
    ]:
        for idx, (mname, blob, col) in enumerate(models_c1):
            vals = [blob[subset]["overall"][m] for m in plot_metrics]
            bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=mname, color=col)
            if mname in ("R-GAT Full (Ours)", "Hybrid R-GAT + BM25"):
                for b in bars:
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        b.get_height() + 0.012,
                        f"{b.get_height():.3f}",
                        ha="center", va="bottom", fontsize=7.0, rotation=90,
                        fontweight="bold", color=col,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(plot_metrics)
        ax.set_ylim(0, 1.06)
        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("Retrieval Performance on CRIT: Baselines, R-GAT, and Hybrid Fusion",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    p1 = os.path.join(CHART_DIR, "01_overall_comparison.png")
    fig.savefig(p1, dpi=300)
    plt.close(fig)

    dom_keys = ["natural_image", "video", "scientific_paper"]
    dom_names = ["Natural Images", "Video Frames", "Scientific Papers"]
    x = np.arange(len(dom_keys))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    for ax, metric_name in [(axes[0], "nDCG@5"), (axes[1], "Recall@5")]:
        for idx, (mname, blob, col) in enumerate(models_c1):
            vals = [blob["all_candidates"][d][metric_name] for d in dom_keys]
            bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=mname, color=col)
            for b in bars:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.012,
                    f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7.6,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(dom_names)
        ax.set_ylim(0, 0.86)
        ax.set_ylabel(metric_name)
        ax.set_title(f"Per-Domain {metric_name} (All Candidates)", fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("Domain-Level Retrieval Performance Across CRIT Modalities",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    p2 = os.path.join(CHART_DIR, "02_domain_breakdown.png")
    fig.savefig(p2, dpi=300)
    plt.close(fig)

    ab_models = [
        ("R-GAT Full", rgat, "#e63946"),
        ("w/o Spatial", no_spatial, "#f4a261"),
        ("w/o k-NN", no_knn, "#2a9d8f"),
        ("No Graph (0-Lyr + CA)", no_graph, "#457b9d"),
        ("Dot-Product (2-Lyr)", dot_prod, "#264653"),
    ]
    ab_metrics = [
        ("All R@3", "all_candidates", "overall", "Recall@3"),
        ("All nDCG@5", "all_candidates", "overall", "nDCG@5"),
        ("SciPaper R@3", "all_candidates", "scientific_paper", "Recall@3"),
        ("Vis R@1", "visual_only", "overall", "Recall@1"),
        ("Vis nDCG@5", "visual_only", "overall", "nDCG@5"),
    ]
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    x = np.arange(len(ab_metrics))
    w = 0.155
    for idx, (mname, blob, col) in enumerate(ab_models):
        vals = [blob[sub][dom][met] for _, sub, dom, met in ab_metrics]
        bars = ax.bar(x + (idx - 2.0) * w, vals, width=w, label=mname, color=col)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.008,
                f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=7.1, rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in ab_metrics])
    ax.set_ylim(0.15, 0.80)
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study: Isolating Graph Propagation, Edge Types, and Cross-Attention",
                 fontsize=12, fontweight="bold", pad=26)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.08), fontsize=8.8)
    fig.tight_layout()
    p3 = os.path.join(CHART_DIR, "03_ablation_study.png")
    fig.savefig(p3, dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))

    for mname, blob, col in ab_models:
        hist = blob.get("history", [])
        if hist:
            ep = [h["epoch"] for h in hist]
            nd = [h["val_ndcg5"] for h in hist]
            axes[0].plot(ep, nd, marker="o", linewidth=1.8, markersize=3.8, label=mname, color=col)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation nDCG@5")
    axes[0].set_title("Validation Convergence Curves (ListNet Loss)", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.2, loc="lower right")

    preds = load_json("rgat_full_test_preds.json")
    mode_order = [
        ("Full Success (All Evidence in Top-5)", "Full Success", "#2a9d8f"),
        ("Downstream Text Hop Missed", "Text Hop Missed", "#e9c46a"),
        ("Visual Hop Missed", "Visual Hop Missed", "#f4a261"),
        ("Mixed Partial Recall", "Mixed Partial", "#457b9d"),
        ("Complete Miss (0 in Top-5)", "Complete Miss", "#e63946"),
    ]
    counts = {d: {m[0]: 0 for m in mode_order} for d in dom_keys}
    totals = {d: 0 for d in dom_keys}
    for p in preds:
        d = p["domain"]
        r5 = p["metrics_all"]["Recall@5"]
        vis_r = [rk for rk, md in zip(p["relevant_ranks"], p["relevant_modalities"]) if md == "visual"]
        txt_r = [rk for rk, md in zip(p["relevant_ranks"], p["relevant_modalities"]) if md == "text"]
        if r5 >= 0.999:
            mode = mode_order[0][0]
        elif r5 == 0.0:
            mode = mode_order[4][0]
        elif vis_r and min(vis_r) > 5 and (not txt_r or min(txt_r) <= 5):
            mode = mode_order[2][0]
        elif txt_r and max(txt_r) > 5 and (not vis_r or max(vis_r) <= 5):
            mode = mode_order[1][0]
        else:
            mode = mode_order[3][0]
        counts[d][mode] += 1
        totals[d] += 1

    bottom = np.zeros(len(dom_keys))
    for full_mode, short_lbl, col in mode_order:
        pcts = np.array([100.0 * counts[d][full_mode] / max(totals[d], 1) for d in dom_keys])
        axes[1].bar(dom_names, pcts, bottom=bottom, label=short_lbl, color=col, width=0.52)
        for i, val in enumerate(pcts):
            if val >= 7.0:
                axes[1].text(
                    i, bottom[i] + val / 2, f"{val:.1f}%",
                    ha="center", va="center", fontsize=8.0,
                    fontweight="bold", color="white" if col in ("#2a9d8f", "#457b9d", "#e63946") else "#1b263b",
                )
        bottom += pcts

    axes[1].set_ylabel("Percentage of Test Queries (%)")
    axes[1].set_ylim(0, 103)
    axes[1].set_title("R-GAT Full Error Mode Distribution by Domain", fontweight="bold", pad=44)
    axes[1].legend(
        frameon=False, fontsize=8.0, ncol=3,
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p4 = os.path.join(CHART_DIR, "04_training_and_errors.png")
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Regenerated charts:\n  {p1}\n  {p2}\n  {p3}\n  {p4}")


if __name__ == "__main__":
    draw_architecture_diagram()
    regenerate_result_charts()