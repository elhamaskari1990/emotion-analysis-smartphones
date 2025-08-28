# Emotion Analysis of Smartphone Reviews  

This project analyzes Amazon.de customer reviews of Apple and Samsung smartphones, focusing on **emotion classification** and **sentiment analysis**.  

We applied pretrained Transformer models:  
- [`nateraw/bert-base-uncased-emotion`](https://huggingface.co/nateraw/bert-base-uncased-emotion) for multi-label emotion classification (joy, sadness, anger, fear, love, surprise).  
- [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english) for binary sentiment (positive vs. negative).  

---

##  Project Structure  

```
emotion-analysis-smartphones/
│
├── emotion_analysis.py            # Step 1: Run emotion detection
├── step2_sentiment_and_viz.py     # Step 2: Sentiment analysis + visualization
│
├── outputs/
│   ├── reviews_with_emotions.csv  # Raw predictions
│   └── final_results.csv          # Aggregated results
│
├── figures/
│   ├── aspects_top10_counts.png
│   ├── emotions_by_brand.png
│   ├── overall_emotions.png
│   └── sentiment_by_brand.png
```

---

##  How to Run  

1. Clone the repository:  
   ```bash
   git clone https://github.com/elhamaskari1990/emotion-analysis-smartphones.git
   cd emotion-analysis-smartphones
   ```
2. Create a virtual environment and install dependencies:  
   ```bash
   pip install -r requirements.txt
   ```
3. Run the analysis:  
   ```bash
   python emotion_analysis.py
   python step2_sentiment_and_viz.py
   ```

---

## Results  

- **Joy** dominates customer reviews (>90%).  
- Samsung reviews are overall slightly more positive than Apple reviews.  
- Figures and CSV files in `/outputs` and `/figures` show detailed results.  

---

##  License  
This project is for academic purposes only.  
