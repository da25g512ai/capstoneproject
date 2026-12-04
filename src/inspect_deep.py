from huggingface_hub import HfApi
from datasets import load_dataset
import json

DATASET_ID = "KU-MIIL/CRIT"

def main():
    print(" repo files")
    api = HfApi()
    files = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset")
    for f in files:
        print(" ", f)

    print("\n full train sample ")
    ds_train = load_dataset(DATASET_ID, split="train", streaming=True)
    train_sample = next(iter(ds_train))
    print("ID:", train_sample["id"])
    print("IMAGE:", train_sample["image"])
    print("CONVERSATIONS:")
    for turn in train_sample["conversations"]:
        print(f"  [{turn['from']}]: {turn['value']}\n")

    print("\n full test sample ")
    ds_test = load_dataset(DATASET_ID, split="test", streaming=True)
    test_sample = next(iter(ds_test))
    print("ID:", test_sample["id"])
    print("IMAGE:", test_sample["image"])
    print("CONVERSATIONS:")
    for turn in test_sample["conversations"]:
        print(f"  [{turn['from']}]: {turn['value']}\n")

if __name__ == "__main__":
    main()