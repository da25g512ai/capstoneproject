from datasets import load_dataset

DATASET_ID = "KU-MIIL/CRIT"

def inspect():
    print(f"Streaming {DATASET_ID}...")
    ds = load_dataset(DATASET_ID, streaming=True)
    print("available splits:", list(ds.keys()))

    first_split = list(ds.keys())[0]
    sample = next(iter(ds[first_split]))

    print(f"\n keys in '{first_split}' split")
    for k, v in sample.items():
        v_type = type(v).__name__
        preview = str(v)[:180].replace("\n", " ")
        print(f"  {k} ({v_type}): {preview}")

if __name__ == "__main__":
    inspect()