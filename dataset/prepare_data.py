"""
Dataset cleaning, deduplication, near-duplicate detection, and group-aware splitting.
Adheres strictly to Phase 1 of CodeMentor AI specification.
"""

import os
import shutil
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RAW_FILE = "dataset/raw/all.jsonl"
TRAIN_FILE = "dataset/processed/train.jsonl"
VAL_FILE = "dataset/processed/val.jsonl"
TEST_FILE = "dataset/processed/test.jsonl"
EVAL_TEST_FILE = "evaluation/test_dataset.jsonl"

def clean_and_split():
    if not os.path.exists(RAW_FILE):
        raise FileNotFoundError(f"Raw data file not found at {RAW_FILE}. Run build_dataset.py first.")

    print(f"Loading raw data from {RAW_FILE}...")
    df = pd.read_json(RAW_FILE, lines=True)
    initial_count = len(df)
    print(f"Total raw items loaded: {initial_count}")

    # 1) Drop empty and exact duplicates
    df = df[(df.instruction.str.len() > 5) & (df.output.str.len() > 20)]
    df["key"] = df.instruction.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df.drop_duplicates("key").drop(columns="key").reset_index(drop=True)
    print(f"Items after exact deduplication: {len(df)}")

    # 2) Near-duplicate detection
    try:
        from sentence_transformers import SentenceTransformer, util
        print("Checking near-duplicates using SentenceTransformer (all-MiniLM-L6-v2)...")
        st = SentenceTransformer("all-MiniLM-L6-v2")
        emb = st.encode(df.instruction.tolist(), convert_to_tensor=True)
        sim = util.cos_sim(emb, emb)
        
        to_drop = set()
        for i in range(len(df)):
            if i in to_drop:
                continue
            for j in range(i + 1, len(df)):
                if j in to_drop:
                    continue
                if sim[i, j] > 0.90:
                    to_drop.add(j)
                    
        if to_drop:
            print(f"Dropping {len(to_drop)} near-duplicate pairs (cosine > 0.90)")
            df = df.drop(index=list(to_drop)).reset_index(drop=True)
        else:
            print("No near-duplicates found above 0.90 cosine similarity.")
    except Exception as e:
        print(f"SentenceTransformers near-duplicate check skipped or fallback: {e}")

    # 3) Group-aware split 80/10/10
    print("Performing group-aware split (80/10/10) by group_id...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, hold = next(gss.split(df, groups=df.group_id))
    train, hold_df = df.iloc[tr].reset_index(drop=True), df.iloc[hold].reset_index(drop=True)

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    va, te = next(gss2.split(hold_df, groups=hold_df.group_id))
    val, test = hold_df.iloc[va].reset_index(drop=True), hold_df.iloc[te].reset_index(drop=True)

    os.makedirs("dataset/processed", exist_ok=True)
    os.makedirs("evaluation", exist_ok=True)

    train.to_json(TRAIN_FILE, orient="records", lines=True)
    val.to_json(VAL_FILE, orient="records", lines=True)
    test.to_json(TEST_FILE, orient="records", lines=True)

    # Mirror test set to evaluation/test_dataset.jsonl
    shutil.copyfile(TEST_FILE, EVAL_TEST_FILE)

    print(f"Dataset successfully split and saved:")
    print(f"  Train: {len(train)} records -> {TRAIN_FILE}")
    print(f"  Val:   {len(val)} records -> {VAL_FILE}")
    print(f"  Test:  {len(test)} records -> {TEST_FILE} (and mirrored to {EVAL_TEST_FILE})")

    # Verify no group leakage between train, val, and test
    train_groups = set(train["group_id"].unique())
    val_groups = set(val["group_id"].unique())
    test_groups = set(test["group_id"].unique())
    leak_train_val = train_groups.intersection(val_groups)
    leak_train_test = train_groups.intersection(test_groups)
    leak_val_test = val_groups.intersection(test_groups)

    assert not leak_train_val, f"Group leakage detected between Train and Val: {leak_train_val}"
    assert not leak_train_test, f"Group leakage detected between Train and Test: {leak_train_test}"
    assert not leak_val_test, f"Group leakage detected between Val and Test: {leak_val_test}"
    print("Integrity check PASSED: Zero group leakage across train/val/test splits!")

if __name__ == "__main__":
    clean_and_split()

