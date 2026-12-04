import os
import json
import zipfile
from collections import defaultdict
from data_parser import load_benchmark_samples

RAW_DIR = os.path.join("data", "raw")
ZIP_DIR = os.path.join("data", "image_zips")

TRAIN_FILES = [
    "gqa_train_final_data_cot.json",
    "video_train_final_data_cot.json",
    "scientific_paper_train_final_data_cot.json",
]


def peek_first_json_item(path):
    decoder = json.JSONDecoder()
    with open(path, "r", encoding="utf-8") as f:
        chunk = f.read(512 * 1024) 
    idx = chunk.find("{")
    obj, _ = decoder.raw_decode(chunk, idx)
    return obj


def inspect_zips():
    print(" 1. indexing image zip archives")
    zip_paths = []
    for root, _, files in os.walk(ZIP_DIR):
        for fn in files:
            if fn.endswith(".zip") and "224px" not in fn:
                zip_paths.append(os.path.join(root, fn))

    by_norm = {}
    by_tail2 = {}
    by_base = {}

    for zp in sorted(zip_paths):
        with zipfile.ZipFile(zp, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
        print(f"  {os.path.relpath(zp, ZIP_DIR):<45} | {len(names):>7d} files | sample: {names[:2]}")
        for n in names:
            norm = n.replace("\\", "/").lstrip("./")
            parts = norm.split("/")
            by_norm[norm] = (zp, n)
            if len(parts) >= 2:
                by_tail2["/".join(parts[-2:])] = (zp, n)
            by_base[parts[-1]] = (zp, n)

    print("\n2. checking benchmark image resolution rate")
    samples = load_benchmark_samples()
    dom_total = defaultdict(set)
    dom_found = defaultdict(set)
    dom_missing = defaultdict(list)

    for s in samples:
        dom = s["domain"]
        for c in s["candidates"]:
            if c["modality"] != "visual" or not c["image_path"]:
                continue
            p = c["image_path"].replace("\\", "/").lstrip("./")
            if p in dom_total[dom]:
                continue
            dom_total[dom].add(p)

            parts = p.split("/")
            tail2 = "/".join(parts[-2:]) if len(parts) >= 2 else p
            base = parts[-1]

            if p in by_norm or tail2 in by_tail2 or base in by_base:
                dom_found[dom].add(p)
            else:
                if len(dom_missing[dom]) < 5:
                    dom_missing[dom].append(p)

    for dom in ["natural_image", "video", "scientific_paper"]:
        tot = len(dom_total[dom])
        fnd = len(dom_found[dom])
        pct = 100.0 * fnd / max(tot, 1)
        print(f"  {dom:<18}: {fnd:>5d} / {tot:<5d} ({pct:6.2f}%)")
        if dom_missing[dom]:
            print(f"    Missing examples: {dom_missing[dom]}")


def inspect_train_jsons():
    print("\n 3. peeking at training CoT JSON schemas")
    for fn in TRAIN_FILES:
        path = os.path.join(RAW_DIR, fn)
        item = peek_first_json_item(path)
        print(f"\n--- {fn} ---")
        print("  Keys:", list(item.keys()))
        print("  id:", item.get("id"))
        imgs = item.get("image", [])
        print(f"  image ({type(imgs).__name__}, len={len(imgs)}):", imgs[:3])
        convs = item.get("conversations", [])
        print(f"  conversations turns: {len(convs)}")
        if len(convs) >= 2:
            h0 = convs[0]["value"]
            g0 = convs[1]["value"]
            print(f"  [turn 0 human head]: {h0[:220].replace(chr(10), ' ')}")
            print(f"  [turn 0 human tail]: {h0[-320:].replace(chr(10), ' ')}")
            print(f"  [turn 0 gpt]:        {g0[:400].replace(chr(10), ' ')}")


if __name__ == "__main__":
    inspect_zips()
    inspect_train_jsons()