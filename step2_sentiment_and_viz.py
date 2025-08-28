# step2_sentiment_and_viz.py — Step 2: Sentiment + visuals
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline

# ----- paths -----
BASE = Path(__file__).resolve().parent
OUT  = BASE / "outputs"
FIG  = BASE / "figures"
DOC  = BASE / "docs"
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True); DOC.mkdir(exist_ok=True)

# ----- files & columns -----
INPUT_FILE = OUT / "reviews_with_emotions.csv"
FINAL_CSV  = OUT / "final_results.csv"

df = pd.read_csv(INPUT_FILE, encoding="utf-8")
c  = {x.lower().strip(): x for x in df.columns}
TEXT  = c.get("review_en", "Review_en")
BRAND = c.get("brand", "Brand")
MODEL = c.get("model", "Model")
EMO   = c.get("predicted_emotion", "predicted_emotion")

# ----- sentiment model -----
sent_pipe = pipeline(
    "text-classification",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    truncation=True, max_length=256
)

pred = sent_pipe(df[TEXT].astype(str).tolist(), batch_size=16)
df["predicted_sentiment"] = [p["label"].upper() for p in pred]  # POSITIVE / NEGATIVE

# ----- save final results -----
df.to_csv(FINAL_CSV, index=False, encoding="utf-8")
print(f"✅ Saved: {FINAL_CSV}")

# ====== figures ======
# 1) overall emotions
emo_counts = df[EMO].value_counts().sort_index()
plt.figure()
emo_counts.plot(kind="bar")
plt.title("Overall Emotions (all reviews)")
plt.ylabel("Count")
plt.tight_layout(); plt.savefig(FIG / "overall_emotions.png", dpi=200); plt.close()

# 2) emotions by brand (%)
emo_brand = pd.crosstab(df[BRAND], df[EMO])
emo_brand_pct = (emo_brand.div(emo_brand.sum(axis=1), axis=0) * 100)
plt.figure()
emo_brand_pct.T.plot(kind="bar")
plt.title("Emotions by Brand (%)")
plt.ylabel("%")
plt.tight_layout(); plt.savefig(FIG / "emotions_by_brand.png", dpi=200); plt.close()

# 3) sentiment by brand (%)
sent_brand = pd.crosstab(df[BRAND], df["predicted_sentiment"])
sent_brand_pct = (sent_brand.div(sent_brand.sum(axis=1), axis=0) * 100)
plt.figure()
sent_brand_pct.T.plot(kind="bar")
plt.title("Sentiment by Brand (%)")
plt.ylabel("%")
plt.tight_layout(); plt.savefig(FIG / "sentiment_by_brand.png", dpi=200); plt.close()

print("📊 Figures saved to figures/: overall_emotions.png, emotions_by_brand.png, sentiment_by_brand.png")
