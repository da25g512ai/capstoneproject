import os
import re
import json

RAW_DIR = os.path.join("data", "raw")

BENCHMARK_FILES = {
    "natural_image": "natural_image_benchmark_total_for_eval_refined.json",
    "video": "video_benchmark_total_for_eval_refined.json",
    "scientific_paper": "scientific_paper_benchmark_total_for_eval_refined.json",
}

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "of",
    "for", "by", "with", "and", "or", "as", "from", "that", "this", "it", "be",
    "has", "have", "had", "not", "no", "its", "their", "his", "her", "which",
    "who", "what", "where", "when", "image", "figure", "table", "nan", "none",
}


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def content_tokens(text):
    return {t for t in tokenize(text) if len(t) > 1 and t not in STOPWORDS}


def split_context_to_segments(context):
    raw_blocks = context if isinstance(context, list) else [context]
    segments = []
    for bin_idx, block in enumerate(raw_blocks):
        if not isinstance(block, str):
            continue
        paras = [p.strip() for p in re.split(r"\n\s*\n", block) if p.strip()]
        for p in paras:
            if len(p) < 25:
                continue
            if len(p) > 750:
                sents = re.split(r"(?<=[.!?])\s+", p)
                buf = ""
                for s in sents:
                    if len(buf) + len(s) > 500 and buf:
                        segments.append((buf.strip(), bin_idx))
                        buf = s
                    else:
                        buf = f"{buf} {s}".strip()
                if len(buf) >= 25:
                    segments.append((buf.strip(), bin_idx))
            else:
                segments.append((p, bin_idx))
    return segments


def map_images_to_bins(num_images, image_num_per_bin):
    bins = []
    if isinstance(image_num_per_bin, list):
        for b_idx, count in enumerate(image_num_per_bin):
            bins.extend([b_idx] * int(count))
    while len(bins) < num_images:
        bins.append(len(bins))
    return bins[:num_images]


def extract_subgraph_relevant_text_indices(text_segments, subgraph):

    if not subgraph or not text_segments:
        return set()

    seg_tokens = [content_tokens(seg) for seg, _ in text_segments]
    relevant_idxs = set()

    for hop in subgraph:
        if not isinstance(hop, dict):
            continue
        parts = []
        for field in ("subject", "relation", "object"):
            val = hop.get(field, "")
            if isinstance(val, list):
                parts.extend(str(x) for x in val)
            elif val:
                parts.append(str(val))
        hop_toks = content_tokens(" ".join(parts))
        if len(hop_toks) < 2:
            continue

        best_idx = -1
        best_score = 0.0
        for idx, s_toks in enumerate(seg_tokens):
            if not s_toks:
                continue
            overlap = len(hop_toks & s_toks) / len(hop_toks)
            if overlap > best_score:
                best_score = overlap
                best_idx = idx

        if best_idx >= 0 and best_score >= 0.45:
            relevant_idxs.add(best_idx)

    return relevant_idxs


def extract_relevant_visual_labels(sample):
    rel = set()
    for lbl in sample.get("image_to_find", []):
        if isinstance(lbl, str) and lbl.strip():
            rel.add(lbl.strip().lower())

    for hop in sample.get("subgraph", []):
        if not isinstance(hop, dict):
            continue
        for key in ("figure", "image"):
            val = str(hop.get(key, "")).strip().lower()
            if val and val not in ("nan", "none", ""):
                rel.add(val)
    return rel


def load_benchmark_samples(domains=None, ocr_map=None):

    domains = domains or list(BENCHMARK_FILES.keys())
    ocr_map = ocr_map or {}
    parsed = []

    for domain in domains:
        fpath = os.path.join(RAW_DIR, BENCHMARK_FILES[domain])
        with open(fpath, "r", encoding="utf-8") as f:
            raw_samples = json.load(f)

        for s in raw_samples:
            context_id = (
                s.get("graph_id")
                or s.get("video_id")
                or s.get("paper_id")
                or s["id"]
            )
            text_segs = split_context_to_segments(s.get("context", []))
            rel_text_idxs = extract_subgraph_relevant_text_indices(
                text_segs, s.get("subgraph", [])
            )
            rel_vis_labels = extract_relevant_visual_labels(s)

            images = s.get("images", [])
            img_labels = s.get("image_labels", [f"Image {i+1}" for i in range(len(images))])
            img_bins = map_images_to_bins(len(images), s.get("image_num_per_bin", []))

            candidates = []
            for idx, (seg_text, bin_idx) in enumerate(text_segs):
                candidates.append({
                    "cand_id": f"text_{idx}",
                    "modality": "text",
                    "label": f"Text {idx + 1}",
                    "text": seg_text,
                    "image_path": None,
                    "bin_idx": bin_idx,
                    "seq_idx": idx,
                    "is_relevant": 1 if idx in rel_text_idxs else 0,
                })

            for idx, img_path in enumerate(images):
                lbl = img_labels[idx] if idx < len(img_labels) else f"Image {idx + 1}"
                norm_lbl = lbl.strip().lower()
                is_rel = 1 if norm_lbl in rel_vis_labels else 0
                ocr_txt = ocr_map.get(img_path, "")
                candidates.append({
                    "cand_id": f"vis_{idx}",
                    "modality": "visual",
                    "label": lbl,
                    "text": f"{lbl} {ocr_txt}".strip(),
                    "image_path": img_path,
                    "bin_idx": img_bins[idx],
                    "seq_idx": idx,
                    "is_relevant": is_rel,
                })

            parsed.append({
                "id": s["id"],
                "domain": domain,
                "context_id": f"{domain}::{context_id}",
                "question": s["question"],
                "answer": s.get("answer", ""),
                "interleave_type": s.get("interleave_type", "unknown"),
                "candidates": candidates,
            })

    return parsed