# emotion_analysis.py  — Step 1: Emotion classification (HF model)
from pathlib import Path
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"  # silence Windows symlink warning

import pandas as pd
import torch
from transformers import pipeline

# ---------- Paths (project-relative) ----------
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT  = BASE / "outputs"
FIG  = BASE / "figures"
DOC  = BASE / "docs"
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True); DOC.mkdir(exist_ok=True)

# ---------- Columns & files ----------
INPUT_CSV  = DATA / "reviews.csv"                 # put your raw translated input here
TEXT_COL   = "Review_en"
BRAND_COL  = "Brand"
MODEL_COL  = "Model"
OUTPUT_CSV = OUT  / "reviews_with_emotions.csv"   # output of step 1

# ---------- 1) Load ----------
df = pd.read_csv(INPUT_CSV, encoding="utf-8")

# Check required columns
required = [TEXT_COL, BRAND_COL, MODEL_COL]
missing  = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}. Available: {list(df.columns)}")

# Basic cleaning
df = df.dropna(subset=[TEXT_COL]).copy()
df[TEXT_COL] = df[TEXT_COL].astype(str).str.strip()
df = df[df[TEXT_COL].str.len() > 1].copy()

# ---------- 2) Load model ----------
MODEL_NAME = "nateraw/bert-base-uncased-emotion"
DEVICE = 0 if torch.cuda.is_available() else -1  # 0: GPU, -1: CPU

emo_pipe = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    truncation=True,
    max_length=256,
    top_k=None,   # return all labels & scores (preferred over deprecated return_all_scores)
    device=DEVICE
)

EMO_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]

# ---------- 3) Predict (batched) ----------
def predict_emotions(texts, batch_size=16):
    texts = list(texts)
    best_labels, all_scores = [], []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        outputs = emo_pipe(batch)  # list[list[dict(label, score)]]
        for o in outputs:
            smap = {d["label"].lower(): float(d["score"]) for d in o}
            best_labels.append(max(smap, key=smap.get))
            all_scores.append([smap.get(l, 0.0) for l in EMO_LABELS])

    scores_df = pd.DataFrame(all_scores, columns=[f"score_{l}" for l in EMO_LABELS])
    return best_labels, scores_df

best_labels, scores_df = predict_emotions(df[TEXT_COL], batch_size=16)

# ---------- 4) Combine & Save ----------
df_out = df.reset_index(drop=True).copy()
df_out["predicted_emotion"] = best_labels
df_out = pd.concat([df_out, scores_df], axis=1)

df_out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
print(f"✅ Saved: {OUTPUT_CSV}")

# ---------- 5) Quick console summaries ----------
print("\n--- Emotion distribution (overall) ---")
print(df_out["predicted_emotion"].value_counts(normalize=True).mul(100).round(1).astype(str) + "%")

if BRAND_COL in df_out.columns:
    print("\n--- Emotion % by brand ---")
    pct = pd.crosstab(df_out[BRAND_COL], df_out["predicted_emotion"])
    pct = (pct.div(pct.sum(axis=1), axis=0) * 100).round(1)
    print(pct)

if MODEL_COL in df_out.columns:
    print("\n--- Emotion % by model ---")
    pct = pd.crosstab(df_out[MODEL_COL], df_out["predicted_emotion"])
    pct = (pct.div(pct.sum(axis=1), axis=0) * 100).round(1)
    print(pct)
