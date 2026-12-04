import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

OUT_DIR = "outputs"
CHART_DIR = os.path.join(OUT_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

MODEL_FILES = [
    ("BM25 (No OCR)", "bm25_results.json"),
    ("BM25 + Sci OCR", "bm25_ocr_results.json"),
    ("Dense Dual Encoder", "dense_dual_encoder_results.json"),
    ("R-GAT Full (Ours)", "rgat_full_results.json"),
    ("R-GAT w/o Spatial", "ablation_no_spatial_results.json"),
    ("R-GAT w/o k-NN", "ablation_no_knn_results.json"),
    ("R-GAT Dot-Product", "ablation_dot_product_results.json"),
]

DOMAINS = ["natural_image", "video", "scientific_paper", "overall"]
DOMAIN_LABELS = {
    "natural_image": "Natural Images",
    "video": "Video Frames",
    "scientific_paper": "Scientific Papers",
    "overall": "Overall",
}
METRICS = ["Recall@1", "Recall@3", "Recall@5", "MRR", "nDCG@5", "nDCG@10"]


def load_all_results():
    results = {}
    for label, fname in MODEL_FILES:
        path = os.path.join(OUT_DIR, fname)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                results[label] = json.load(f)
        else:
            print(f"[WARN] Missing {path}, skipping {label}")
    return results


def export_tables(results):
    rows = []
    for model_name, blob in results.items():
        for subset in ("all_candidates", "visual_only"):
            sub_data = blob.get(subset, {})
            for dom in DOMAINS:
                if dom not in sub_data:
                    continue
                row = {"Model": model_name, "Subset": subset, "Domain": dom, "N": sub_data[dom]["count"]}
                for m in METRICS:
                    row[m] = round(sub_data[dom][m], 4)
                rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "all_metrics.csv")
    df.to_csv(csv_path, index=False)

    md_lines = ["# Quantitative Evaluation Summary\n"]
    for subset, title in [
        ("all_candidates", "Table 1: Overall Performance — All Multimodal Candidates (N = 1,607)"),
        ("visual_only", "Table 2: Overall Performance — Visual Candidates Only (N = 1,573)"),
    ]:
        md_lines.append(f"## {title}\n")
        sub_df = df[(df["Subset"] == subset) & (df["Domain"] == "overall")].drop(columns=["Subset", "Domain"])
        md_lines.append(sub_df.to_markdown(index=False))
        md_lines.append("\n")

    md_lines.append("## Table 3: Per-Domain Breakdown (All Multimodal Candidates)\n")
    dom_df = df[(df["Subset"] == "all_candidates") & (df["Domain"] != "overall")].drop(columns=["Subset"])
    md_lines.append(dom_df.to_markdown(index=False))
    md_lines.append("\n")

    md_path = os.path.join(OUT_DIR, "summary_tables.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    tex_lines = ["% Auto-generated Capstone Result Tables\n"]
    for subset, caption, label_id in [
        ("all_candidates", "Overall retrieval performance across all multimodal candidates on the CRIT benchmark test set.", "tab:overall_all"),
        ("visual_only", "Visual evidence retrieval performance (image\\_to\\_find) on the CRIT benchmark test set.", "tab:overall_vis"),
    ]:
        sub_df = df[(df["Subset"] == subset) & (df["Domain"] == "overall")]
        tex_lines.append("\\begin{table}[htbp]\n\\centering\n\\small")
        tex_lines.append(f"\\caption{{{caption}}}")
        tex_lines.append(f"\\label{{{label_id}}}")
        tex_lines.append("\\begin{tabular}{lcccccc}\n\\toprule")
        tex_lines.append("Model & R@1 & R@3 & R@5 & MRR & nDCG@5 & nDCG@10 \\\\\n\\midrule")
        for _, r in sub_df.iterrows():
            mname = r["Model"].replace("_", "\\_")
            if "R-GAT Full" in mname:
                mname = f"\\textbf{{{mname}}}"
            tex_lines.append(
                f"{mname} & {r['Recall@1']:.4f} & {r['Recall@3']:.4f} & {r['Recall@5']:.4f} "
                f"& {r['MRR']:.4f} & {r['nDCG@5']:.4f} & {r['nDCG@10']:.4f} \\\\"
            )
        tex_lines.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    tex_path = os.path.join(OUT_DIR, "summary_tables.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))

    print(f"Exported tables:\n  {csv_path}\n  {md_path}\n  {tex_path}")
    return df

def run_error_analysis():
    preds_path = os.path.join(OUT_DIR, "rgat_full_test_preds.json")
    ctx_path = os.path.join("data", "processed", "contexts.json")
    ocr_path = os.path.join("data", "features", "sci_ocr_texts.json")

    with open(preds_path, "r", encoding="utf-8") as f:
        preds = json.load(f)
    with open(ctx_path, "r", encoding="utf-8") as f:
        contexts = json.load(f)
    ocr_map = {}
    if os.path.exists(ocr_path):
        with open(ocr_path, "r", encoding="utf-8") as f:
            ocr_map = json.load(f)

    domain_modes = defaultdict(lambda: defaultdict(int))
    pool_size_buckets = defaultdict(list)
    ocr_buckets = {"low_ocr (<20 chars)": [], "rich_ocr (>=20 chars)": []}
    worst_cases = defaultdict(list)

    for p in preds:
        dom = p["domain"]
        m = p["metrics_all"]
        r5 = m["Recall@5"]
        ndcg5 = m["nDCG@5"]
        rel_ranks = p["relevant_ranks"]
        rel_mods = p["relevant_modalities"]

        vis_ranks = [rk for rk, md in zip(rel_ranks, rel_mods) if md == "visual"]
        txt_ranks = [rk for rk, md in zip(rel_ranks, rel_mods) if md == "text"]

        if r5 >= 0.999:
            mode = "Full Success (All Evidence in Top-5)"
        elif r5 == 0.0:
            mode = "Complete Miss (0 Evidence in Top-5)"
        elif vis_ranks and min(vis_ranks) > 5 and (not txt_ranks or min(txt_ranks) <= 5):
            mode = "Visual Hop Missed (Text Found, Image > Rank 5)"
        elif txt_ranks and max(txt_ranks) > 5 and (not vis_ranks or max(vis_ranks) <= 5):
            mode = "Downstream Text Hop Missed (Multi-Hop Chain Break)"
        else:
            mode = "Partial Mixed-Modality Recall (Both Modalities Incomplete)"

        domain_modes[dom][mode] += 1
        domain_modes["overall"][mode] += 1

        nc = p["num_candidates"]
        if nc <= 20:
            b = "Small (<=20)"
        elif nc <= 50:
            b = "Medium (21-50)"
        else:
            b = "Large (>50)"
        pool_size_buckets[b].append((r5, ndcg5, m["MRR"]))

        if dom == "scientific_paper" and p.get("metrics_vis") is not None:
            ctx = contexts[p["context_id"]]
            vis_cands = [c for c in ctx["candidates"] if c["modality"] == "visual"]
            ocr_lens = [len(ocr_map.get(c["image_path"], "").strip()) for c in vis_cands]
            avg_ocr = np.mean(ocr_lens) if ocr_lens else 0.0
            key = "low_ocr (<20 chars)" if avg_ocr < 20 else "rich_ocr (>=20 chars)"
            ocr_buckets[key].append((p["metrics_vis"]["Recall@1"], p["metrics_vis"]["nDCG@5"]))

        if r5 < 0.5:
            worst_cases[dom].append((ndcg5, p))

    lines = ["# Per-Domain Error Analysis — Query-Guided R-GAT (Full)\n"]
    lines.append("## 1. Failure Mode Breakdown by Domain\n")
    mode_order = [
        "Full Success (All Evidence in Top-5)",
        "Downstream Text Hop Missed (Multi-Hop Chain Break)",
        "Visual Hop Missed (Text Found, Image > Rank 5)",
        "Partial Mixed-Modality Recall (Both Modalities Incomplete)",
        "Complete Miss (0 Evidence in Top-5)",
    ]

    header = "| Outcome / Failure Mode | Natural Images | Video Frames | Scientific Papers | Overall |"
    sep = "| :--- | :---: | :---: | :---: | :---: |"
    lines.extend([header, sep])

    dom_totals = {d: sum(domain_modes[d].values()) for d in DOMAINS}
    for mode in mode_order:
        vals = []
        for d in DOMAINS:
            cnt = domain_modes[d][mode]
            pct = 100.0 * cnt / max(dom_totals[d], 1)
            vals.append(f"{cnt} ({pct:.1f}%)")
        lines.append(f"| {mode} | " + " | ".join(vals) + " |")

    lines.append("\n## 2. Impact of Candidate Pool Size (Distractor Overload)\n")
    lines.append("| Pool Size Bucket | Samples | Recall@5 | MRR | nDCG@5 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for b in ["Small (<=20)", "Medium (21-50)", "Large (>50)"]:
        arr = pool_size_buckets[b]
        if not arr:
            continue
        r5_m = np.mean([x[0] for x in arr])
        nd_m = np.mean([x[1] for x in arr])
        mrr_m = np.mean([x[2] for x in arr])
        lines.append(f"| {b} | {len(arr)} | {r5_m:.4f} | {mrr_m:.4f} | {nd_m:.4f} |")

    lines.append("\n## 3. Scientific Paper Visual Retrieval vs. OCR Density\n")
    lines.append("| Paper OCR Density | Samples | Visual R@1 | Visual nDCG@5 |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for k, arr in ocr_buckets.items():
        if not arr:
            continue
        lines.append(
            f"| {k} | {len(arr)} | {np.mean([x[0] for x in arr]):.4f} | {np.mean([x[1] for x in arr]):.4f} |"
        )

    lines.append("\n## 4. Representative Failure Case Studies\n")
    for dom in ["natural_image", "video", "scientific_paper"]:
        lines.append(f"### {DOMAIN_LABELS[dom]}\n")
        cases = sorted(worst_cases[dom], key=lambda x: x[0])[:3]
        for idx, (ndcg, p) in enumerate(cases, 1):
            lines.append(
                f"{idx}. **`{p['qa_id']}`** (Pool={p['num_candidates']}, Rel={p['num_relevant']}, "
                f"nDCG@5={ndcg:.3f}, Rel Ranks={p['relevant_ranks']}, Rel Mods={p['relevant_modalities']})\n"
                f"   * **Question:** {p['question']}\n"
                f"   * **Top-5 Predicted Modalities / Hits:** {list(zip(p['top5_modalities'], p['top5_labels']))}\n"
            )

    report_path = os.path.join(OUT_DIR, "error_analysis_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved error analysis report -> {report_path}")
    return domain_modes, dom_totals

def generate_charts(results, domain_modes, dom_totals):
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    main_models = ["BM25 (No OCR)", "BM25 + Sci OCR", "Dense Dual Encoder", "R-GAT Full (Ours)"]
    colors = ["#8d99ae", "#5c6b73", "#457b9d", "#e63946"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_metrics = ["Recall@3", "Recall@5", "MRR", "nDCG@5", "nDCG@10"]
    x = np.arange(len(plot_metrics))
    w = 0.19

    for ax, subset, title in [
        (axes[0], "all_candidates", "All Multimodal Candidates (Overall)"),
        (axes[1], "visual_only", "Visual Candidates Only (Overall)"),
    ]:
        for idx, mname in enumerate(main_models):
            vals = [results[mname][subset]["overall"][m] for m in plot_metrics]
            bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=mname, color=colors[idx])
            if mname == "R-GAT Full (Ours)":
                for b in bars:
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        b.get_height() + 0.012,
                        f"{b.get_height():.3f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b02a37",
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(plot_metrics)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("Baseline vs. Query-Guided R-GAT Retrieval Performance on CRIT", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p1 = os.path.join(CHART_DIR, "01_overall_comparison.png")
    fig.savefig(p1, dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    dom_keys = ["natural_image", "video", "scientific_paper"]
    dom_names = [DOMAIN_LABELS[d] for d in dom_keys]
    x = np.arange(len(dom_keys))
    w = 0.19

    for ax, metric_name in [(axes[0], "nDCG@5"), (axes[1], "Recall@5")]:
        for idx, mname in enumerate(main_models):
            vals = [results[mname]["all_candidates"][d][metric_name] for d in dom_keys]
            bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=mname, color=colors[idx])
            for b in bars:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.01,
                    f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7.5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(dom_names)
        ax.set_ylim(0, 0.85)
        ax.set_ylabel(metric_name)
        ax.set_title(f"Per-Domain {metric_name} (All Candidates)", fontweight="bold")
        ax.legend(frameon=False, fontsize=8.5)

    fig.suptitle("Domain-Level Retrieval Performance Across CRIT Modalities", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p2 = os.path.join(CHART_DIR, "02_domain_breakdown.png")
    fig.savefig(p2, dpi=220)
    plt.close(fig)

    ab_models = ["R-GAT Full (Ours)", "R-GAT w/o Spatial", "R-GAT w/o k-NN", "R-GAT Dot-Product"]
    ab_colors = ["#e63946", "#f4a261", "#2a9d8f", "#264653"]
    ab_metrics = [
        ("All R@3", "all_candidates", "overall", "Recall@3"),
        ("All nDCG@5", "all_candidates", "overall", "nDCG@5"),
        ("All MRR", "all_candidates", "overall", "MRR"),
        ("SciPaper R@3", "all_candidates", "scientific_paper", "Recall@3"),
        ("Vis nDCG@5", "visual_only", "overall", "nDCG@5"),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(ab_metrics))
    w = 0.19
    for idx, mname in enumerate(ab_models):
        vals = [results[mname][sub][dom][met] for _, sub, dom, met in ab_metrics]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=mname, color=ab_colors[idx])
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.006,
                f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=7.5, rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in ab_metrics])
    ax.set_ylim(0.15, 0.82)
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study: Component Impact on Query-Guided R-GAT", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, ncol=4, loc="upper center")
    fig.tight_layout()
    p3 = os.path.join(CHART_DIR, "03_ablation_study.png")
    fig.savefig(p3, dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    for mname, col in zip(ab_models, ab_colors):
        hist = results[mname].get("history", [])
        if hist:
            ep = [h["epoch"] for h in hist]
            nd = [h["val_ndcg5"] for h in hist]
            axes[0].plot(ep, nd, marker="o", linewidth=2, markersize=4, label=mname, color=col)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation nDCG@5")
    axes[0].set_title("Validation Convergence Curves (ListNet Loss)", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8.5)

    modes = [
        ("Full Success (All Evidence in Top-5)", "Full Success", "#2a9d8f"),
        ("Downstream Text Hop Missed (Multi-Hop Chain Break)", "Text Hop Missed", "#e9c46a"),
        ("Visual Hop Missed (Text Found, Image > Rank 5)", "Visual Hop Missed", "#f4a261"),
        ("Partial Mixed-Modality Recall (Both Modalities Incomplete)", "Mixed Partial", "#457b9d"),
        ("Complete Miss (0 Evidence in Top-5)", "Complete Miss", "#e63946"),
    ]
    bottom = np.zeros(len(dom_keys))
    for full_mode, short_lbl, col in modes:
        pcts = np.array([
            100.0 * domain_modes[d][full_mode] / max(dom_totals[d], 1)
            for d in dom_keys
        ])
        axes[1].bar(dom_names, pcts, bottom=bottom, label=short_lbl, color=col, width=0.55)
        bottom += pcts

    axes[1].set_ylabel("Percentage of Test Queries (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("R-GAT Full Error Mode Distribution by Domain", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.02, 1.0))

    fig.tight_layout()
    p4 = os.path.join(CHART_DIR, "04_training_and_errors.png")
    fig.savefig(p4, dpi=220)
    plt.close(fig)

    print(f"Generated 4 charts in {CHART_DIR}\\:\n  {p1}\n  {p2}\n  {p3}\n  {p4}")


if __name__ == "__main__":
    results = load_all_results()
    export_tables(results)
    domain_modes, dom_totals = run_error_analysis()
    generate_charts(results, domain_modes, dom_totals)