import os
import re
import gc
import json
import random
import argparse
from collections import defaultdict
from tqdm import tqdm

from data_parser import (
    RAW_DIR,
    load_benchmark_samples,
    split_context_to_segments,
    content_tokens,
)

OUT_DIR = os.path.join("data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_FILES = {
    "natural_image": "gqa_train_final_data_cot.json",
    "video": "video_train_final_data_cot.json",
    "scientific_paper": "scientific_paper_train_final_data_cot.json",
}

PROMPT_SPLIT_RE = re.compile(
    r"(?:Based on the provided.*?Question:\s*|Question:\s*)",
    flags=re.IGNORECASE | re.DOTALL,
)


def normalize_visual_label(lbl):
    return re.sub(r"\s+", "", lbl.strip().lower())


def derive_train_image_labels(domain, img_paths):
    labels = []
    for idx, p in enumerate(img_paths):
        if domain == "scientific_paper":
            m = re.search(r"[-_/]((?:Figure|Table)\d+)[-_.]", p, flags=re.IGNORECASE)
            if m:
                labels.append(m.group(1))
            else:
                labels.append(f"Image {idx + 1}")
        else:
            labels.append(f"Image {idx + 1}")
    return labels


def parse_interleaved_train_context(raw_human_turn0, num_images):
    matches = list(PROMPT_SPLIT_RE.finditer(raw_human_turn0))
    if matches:
        split_match = matches[0]
        for m in matches:
            if m.group(0).lower().startswith("based on"):
                split_match = m
                break
        context_raw = raw_human_turn0[:split_match.start()].strip()
        question_0 = raw_human_turn0[split_match.end():].strip()
    else:
        context_raw = raw_human_turn0.strip()
        question_0 = ""

    parts = context_raw.split("<image>")
    text_segments = []
    img_bins = []

    current_bin = 0
    for i, part in enumerate(parts):
        cleaned = part.strip()
        if cleaned:
            segs = split_context_to_segments(cleaned)
            for seg_text, _ in segs:
                text_segments.append((seg_text, current_bin))
            current_bin += 1
        if i < len(parts) - 1:
            img_bins.append(current_bin)

    while len(img_bins) < num_images:
        img_bins.append(max(current_bin - 1, 0))
    img_bins = img_bins[:num_images]

    return text_segments, img_bins, question_0


def extract_cot_supervision(gpt_text, text_candidates, visual_candidates):
    found_vis = set()
    for m in re.finditer(r"\b(image|figure|table)\s*(\d+)\b", gpt_text, flags=re.IGNORECASE):
        found_vis.add(f"{m.group(1).lower()}{m.group(2)}")

    vis_labels = []
    for vc in visual_candidates:
        norm = normalize_visual_label(vc["label"])
        vis_labels.append(1 if norm in found_vis else 0)

    body = re.split(r"Final Answer\s*:", gpt_text, flags=re.IGNORECASE)[0]
    lines = [ln.strip() for ln in re.split(r"[\n]+|(?<=[.!?])\s+", body) if ln.strip()]
    reasoning_lines = [
        ln for ln in lines
        if not ln.lower().startswith("the question asks")
        and not ln.lower().startswith("therefore,")
        and len(ln) >= 20
    ]

    seg_token_sets = [content_tokens(tc["text"]) for tc in text_candidates]
    rel_text_idxs = set()

    for rline in reasoning_lines:
        cleaned_line = re.sub(
            r"from the text context|according to the text context|from image \d+|as stated in",
            " ",
            rline,
            flags=re.IGNORECASE,
        )
        rtoks = content_tokens(cleaned_line)
        if len(rtoks) < 3:
            continue

        best_idx = -1
        best_score = 0.0
        for idx, stoks in enumerate(seg_token_sets):
            if not stoks:
                continue
            overlap = len(rtoks & stoks) / len(rtoks)
            if overlap > best_score:
                best_score = overlap
                best_idx = idx

        if best_idx >= 0 and best_score >= 0.38:
            rel_text_idxs.add(best_idx)

    text_labels = [1 if i in rel_text_idxs else 0 for i in range(len(text_candidates))]
    return text_labels + vis_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-contexts-per-domain",
        type=int,
        default=1000,
        help="Max unique training contexts per domain (0 = use all).",
    )
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    contexts = {}
    qa_splits = {"train": [], "val": [], "test": []}

    print(" Building Test Index from Benchmark Files")
    bench_samples = load_benchmark_samples()
    test_raw_ids = defaultdict(set)

    for s in bench_samples:
        dom = s["domain"]
        ctx_id = f"test::{s['context_id']}"
        raw_base = s["context_id"].split("::")[-1]
        test_raw_ids[dom].add(raw_base)

        if ctx_id not in contexts:
            static_cands = []
            for c in s["candidates"]:
                static_cands.append({
                    "cand_id": c["cand_id"],
                    "modality": c["modality"],
                    "label": c["label"],
                    "text": c["text"],
                    "image_path": c["image_path"],
                    "bin_idx": c["bin_idx"],
                    "seq_idx": c["seq_idx"],
                })
            contexts[ctx_id] = {
                "context_id": ctx_id,
                "domain": dom,
                "split": "test",
                "interleave_type": s["interleave_type"],
                "candidates": static_cands,
            }
        if len(contexts[ctx_id]["candidates"]) != len(s["candidates"]):
            ctx_id = f"test::{s['id']}"
            contexts[ctx_id] = {
                "context_id": ctx_id,
                "domain": dom,
                "split": "test",
                "interleave_type": s["interleave_type"],
                "candidates": [
                    {
                        "cand_id": c["cand_id"],
                        "modality": c["modality"],
                        "label": c["label"],
                        "text": c["text"],
                        "image_path": c["image_path"],
                        "bin_idx": c["bin_idx"],
                        "seq_idx": c["seq_idx"],
                    }
                    for c in s["candidates"]
                ],
            }

        labels = [int(c["is_relevant"]) for c in s["candidates"]]
        if sum(labels) > 0:
            qa_splits["test"].append({
                "qa_id": s["id"],
                "domain": dom,
                "context_id": ctx_id,
                "question": s["question"],
                "answer": s["answer"],
                "labels": labels,
            })

    print(f"  Test QA pairs: {len(qa_splits['test'])} | Unique test contexts: {len(contexts)}")
    print("\nbuilding Deduplicated Train/Val Index from CoT JSONs")
    for domain, fname in TRAIN_FILES.items():
        fpath = os.path.join(RAW_DIR, fname)
        print(f"\nLoading {fname}...")
        with open(fpath, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        print(f"  Total raw contexts in {domain}: {len(raw_data)}")

        clean_items = []
        leaked = 0
        for item in raw_data:
            raw_id = str(item.get("id", ""))
            base_id = raw_id.split("_")[0] if domain == "scientific_paper" else raw_id
            if raw_id in test_raw_ids[domain] or base_id in test_raw_ids[domain]:
                leaked += 1
                continue
            clean_items.append(item)
        print(f"  Removed {leaked} test-overlapping contexts | Remaining: {len(clean_items)}")

        rng.shuffle(clean_items)
        if args.max_contexts_per_domain > 0:
            selected = clean_items[: args.max_contexts_per_domain]
        else:
            selected = clean_items

        n_val = max(1, int(len(selected) * args.val_ratio))
        val_set_idxs = set(range(n_val))

        kept_ctx = 0
        kept_qa = {"train": 0, "val": 0}

        for idx, item in enumerate(tqdm(selected, desc=f"Parsing {domain}")):
            convs = item.get("conversations", [])
            imgs = item.get("image", [])
            if isinstance(imgs, str):
                try:
                    imgs = json.loads(imgs)
                except Exception:
                    imgs = [imgs]
            if len(convs) < 2 or not imgs:
                continue

            split_name = "val" if idx in val_set_idxs else "train"
            raw_id = str(item.get("id", f"{domain}_{idx}"))
            ctx_id = f"{split_name}::{domain}::{raw_id}"

            text_segs, img_bins, q0 = parse_interleaved_train_context(
                convs[0]["value"], len(imgs)
            )
            if not text_segs:
                continue

            img_labels = derive_train_image_labels(domain, imgs)
            text_cands = [
                {
                    "cand_id": f"text_{i}",
                    "modality": "text",
                    "label": f"Text {i + 1}",
                    "text": seg_txt,
                    "image_path": None,
                    "bin_idx": b_idx,
                    "seq_idx": i,
                }
                for i, (seg_txt, b_idx) in enumerate(text_segs)
            ]
            vis_cands = [
                {
                    "cand_id": f"vis_{i}",
                    "modality": "visual",
                    "label": img_labels[i],
                    "text": img_labels[i],
                    "image_path": imgs[i],
                    "bin_idx": img_bins[i],
                    "seq_idx": i,
                }
                for i in range(len(imgs))
            ]

            ctx_qa_list = []
            for turn_i in range(0, len(convs) - 1, 2):
                h_turn = convs[turn_i]
                g_turn = convs[turn_i + 1]
                if h_turn.get("from") != "human" or g_turn.get("from") != "gpt":
                    continue

                question = q0 if turn_i == 0 else h_turn["value"].strip()
                if not question:
                    continue

                labels = extract_cot_supervision(g_turn["value"], text_cands, vis_cands)
                if sum(labels) == 0:
                    continue

                ctx_qa_list.append({
                    "qa_id": f"{ctx_id}::q{turn_i // 2}",
                    "domain": domain,
                    "context_id": ctx_id,
                    "question": question,
                    "answer": "",
                    "labels": labels,
                })

            if ctx_qa_list:
                contexts[ctx_id] = {
                    "context_id": ctx_id,
                    "domain": domain,
                    "split": split_name,
                    "interleave_type": "train_cot",
                    "candidates": text_cands + vis_cands,
                }
                qa_splits[split_name].extend(ctx_qa_list)
                kept_ctx += 1
                kept_qa[split_name] += len(ctx_qa_list)

        print(
            f"  Kept {kept_ctx} contexts | Train QA: {kept_qa['train']} | Val QA: {kept_qa['val']}"
        )
        del raw_data, clean_items, selected
        gc.collect()

    uniq_imgs = defaultdict(set)
    total_text_cands = 0
    for ctx in contexts.values():
        dom = ctx["domain"]
        for c in ctx["candidates"]:
            if c["modality"] == "visual" and c["image_path"]:
                uniq_imgs[dom].add(c["image_path"])
            else:
                total_text_cands += 1

    print("\n" + "=" * 72)
    print(" DEDUPLICATED DATASET INDEX SUMMARY")
    print("=" * 72)
    print(f"  Total Unique Contexts : {len(contexts):,}")
    print(f"  Train QA Pairs        : {len(qa_splits['train']):,}")
    print(f"  Val QA Pairs          : {len(qa_splits['val']):,}")
    print(f"  Test QA Pairs         : {len(qa_splits['test']):,}")
    print(f"  Total Text Segments   : {total_text_cands:,}")
    for dom in ["natural_image", "video", "scientific_paper"]:
        print(f"  Unique Images [{dom:<16}]: {len(uniq_imgs[dom]):,}")
    print("=" * 72)

    ctx_out = os.path.join(OUT_DIR, "contexts.json")
    qa_out = os.path.join(OUT_DIR, "qa_index.json")

    with open(ctx_out, "w", encoding="utf-8") as f:
        json.dump(contexts, f)
    with open(qa_out, "w", encoding="utf-8") as f:
        json.dump(qa_splits, f)

    print(f"\nSaved:\n  {ctx_out}\n  {qa_out}")


if __name__ == "__main__":
    main()