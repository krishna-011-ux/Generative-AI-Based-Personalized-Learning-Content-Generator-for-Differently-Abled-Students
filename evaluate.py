"""
Evaluate the simplifier on a held-out test set.
Usage: pip install evaluate rouge_score sari-metric (or `evaluate` + `easse`) ; python evaluate.py
test.csv must have columns: source,target  (pairs NOT used in training)
"""
import re
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

PATH = "model_dump"   # or "Ankit99716/simplifier-t5"
PREFIX = "simplify: "

def syl(w):
    n = len(re.findall(r"[aeiouy]+", w.lower()))
    return max(n - 1 if w.lower().endswith("e") and n > 1 else n, 1)

def flesch(t):
    ws = re.findall(r"[A-Za-z']+", t)
    ss = max(len(re.findall(r"[.!?]+", t)), 1)
    return 206.835 - 1.015 * len(ws) / ss - 84.6 * sum(map(syl, ws)) / max(len(ws), 1)

df = pd.read_csv("test.csv").dropna()
tok = AutoTokenizer.from_pretrained(PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(PATH).eval()
preds = []
for s in df["source"]:
    enc = tok(PREFIX + s, return_tensors="pt", truncation=True, max_length=256)
    ids = model.generate(**enc, max_new_tokens=100, num_beams=4, no_repeat_ngram_size=3)
    preds.append(tok.decode(ids[0], skip_special_tokens=True))

df["pred"] = preds
print("Avg Flesch  source :", round(df["source"].map(flesch).mean(), 1))
print("Avg Flesch  model  :", round(df["pred"].map(flesch).mean(), 1))
print("Avg Flesch  target :", round(df["target"].map(flesch).mean(), 1))
print("Avg words/sentence : source", round(df["source"].str.split().str.len().mean(), 1),
      "| model", round(df["pred"].str.split().str.len().mean(), 1))

try:
    import evaluate
    rouge = evaluate.load("rouge")
    print("ROUGE-L:", round(rouge.compute(predictions=preds, references=list(df["target"]))["rougeL"], 3))
    sari = evaluate.load("sari")
    r = sari.compute(sources=list(df["source"]), predictions=preds, references=[[t] for t in df["target"]])
    print("SARI:", round(r["sari"], 2))
except Exception as e:
    print("ROUGE/SARI skipped:", e)

df.to_csv("evaluation_output.csv", index=False)
print("Saved evaluation_output.csv (use it for your report table)")
