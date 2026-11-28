"""
Fine-tune T5 for text simplification on a LARGE dataset (run on Google Colab with GPU).

Data (all merged):
  1. ASSET validation split   ~20,000 pairs  (2000 sentences x 10 human simplifications)
  2. WikiAuto / WikiLarge     up to EXTRA pairs (default 60,000), sampled + quality-filtered
  3. your data.csv            repeated 2-5x (depends on size) so the model learns your study-material style
Test  : ASSET test split (359 sentences) -> test.csv, never used for training.

Usage : pip install -r requirements-train.txt
        python train.py                 # t5-small, fast, recommended with ~80k pairs
        python train.py t5-base         # better but slow (use EXTRA=20000)
        EXTRA=100000 python train.py    # even more data
        HF_REPO=yourname/simplifier-t5 python train.py   # upload model to Hugging Face
"""
import os, sys
import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

PREFIX = "simplify: "                  # must match PREFIX in app.py
BASE = sys.argv[1] if len(sys.argv) > 1 else "t5-small"
EXTRA = int(os.environ.get("EXTRA", "60000"))
OUT = "model_dump"

COLS = [("normal_sentence", "simple_sentence"), ("Normal", "Simple"), ("original", "simple"), ("complex", "simple")]
EXTRA_SOURCES = [("chaojiang06/wiki_auto", "auto_acl"), ("chaojiang06/wiki_auto", "auto_full_no_split"),
                 ("bogdancazan/wikilarge-text-simplification", None)]


def clean(df):
    """Keep only useful simplification pairs."""
    df = df.dropna().astype(str)
    sw, tw = df["source"].str.split().str.len(), df["target"].str.split().str.len()
    keep = (sw.between(6, 40)) & (tw.between(3, 40)) & (df["source"] != df["target"]) & ((tw / sw).between(0.2, 1.2))
    return df[keep].drop_duplicates().reset_index(drop=True)


def normalize(ds):
    """Take a loaded dataset (or DatasetDict), return a DataFrame with columns source,target."""
    if isinstance(ds, DatasetDict):
        ds = ds[max(ds.keys(), key=lambda k: len(ds[k]))]
    for a, b in COLS:
        if a in ds.column_names and b in ds.column_names:
            return pd.DataFrame({"source": ds[a], "target": ds[b]})
    raise ValueError(f"Unknown columns: {ds.column_names}")


def load_extra(n):
    for name, cfg in EXTRA_SOURCES:
        try:
            ds = load_dataset(name, cfg) if cfg else load_dataset(name)
            df = clean(normalize(ds))
            print(f"[extra] {name} ({cfg}): {len(df)} clean pairs")
            return df.sample(min(n, len(df)), random_state=42), name
        except Exception as e:
            print(f"[extra] {name} failed: {type(e).__name__}: {str(e)[:120]}")
    print("[extra] no extra dataset could be loaded; continuing with ASSET + data.csv only")
    return pd.DataFrame(columns=["source", "target"]), "none"


if __name__ == "__main__":
    own = pd.read_csv("data.csv").dropna()[["source", "target"]]
    REP = 5 if len(own) < 200 else 3 if len(own) < 600 else 2      # repeat own data less when there is more of it
    try:
        asset = load_dataset("facebook/asset", "simplification")
    except Exception:
        asset = load_dataset("asset", "simplification")
    asset_df = pd.DataFrame([(r["original"], s) for r in asset["validation"] for s in r["simplifications"]],
                            columns=["source", "target"]).drop_duplicates()
    test_df = pd.DataFrame([(r["original"], r["simplifications"][0]) for r in asset["test"]],
                           columns=["source", "target"])
    test_df.to_csv("test.csv", index=False)
    extra_df, extra_name = load_extra(EXTRA) if EXTRA > 0 else (pd.DataFrame(columns=["source", "target"]), "none")

    # never train on test sentences
    test_src = set(test_df["source"])
    extra_df = extra_df[~extra_df["source"].isin(test_src)]
    df = pd.concat([asset_df, extra_df] + [own] * REP).sample(frac=1, random_state=42).reset_index(drop=True)

    print("=" * 50)
    print(f"ASSET pairs        : {len(asset_df)}")
    print(f"Extra ({extra_name}): {len(extra_df)}")
    print(f"Own data.csv x{REP}    : {len(own) * REP}")
    print(f"TOTAL training     : {len(df)}   | held-out test: {len(test_df)}")
    print("=" * 50)

    parts = Dataset.from_pandas(df).train_test_split(test_size=0.02, seed=42)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE)

    def prep(batch):
        enc = tok([PREFIX + s for s in batch["source"]], max_length=128, truncation=True)
        enc["labels"] = tok(text_target=batch["target"], max_length=128, truncation=True)["input_ids"]
        return enc

    cols = parts["train"].column_names
    parts = parts.map(prep, batched=True, remove_columns=cols)

    big = len(df) > 40000
    args = Seq2SeqTrainingArguments(
        output_dir="checkpoints",
        num_train_epochs=2 if big else 3,
        per_device_train_batch_size=32 if BASE == "t5-small" else 16,
        per_device_eval_batch_size=64,
        learning_rate=3e-4 if BASE == "t5-small" else 1e-4,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=100,
        group_by_length=True,
        report_to="none",
    )
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=parts["train"], eval_dataset=parts["test"],
                             data_collator=DataCollatorForSeq2Seq(tok, model=model))
    trainer.train()
    print("Validation:", trainer.evaluate())
    trainer.save_model(OUT)
    tok.save_pretrained(OUT)
    print("Saved to", OUT)

    repo = os.environ.get("HF_REPO")
    if repo:
        from huggingface_hub import HfApi
        api = HfApi()                      # run notebook_login() / huggingface-cli login first
        api.create_repo(repo, exist_ok=True)
        api.upload_folder(folder_path=OUT, repo_id=repo)
        print("Uploaded to https://huggingface.co/" + repo)
