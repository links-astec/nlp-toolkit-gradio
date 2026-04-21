# NLP Toolkit

A multi-tabbed Gradio web application demonstrating core NLP techniques, with two models per tab for comparison.

## Tabs

| Tab | Feature | Models |
|-----|---------|--------|
| 1 | Tokenization | NLTK · BERT (WordPiece) · GPT-2 (BPE) |
| 2 | Sentiment Analysis | DistilBERT (SST-2) · RoBERTa (Twitter) |
| 3 | Semantic Similarity | all-MiniLM-L6-v2 · paraphrase-MiniLM-L3-v2 |
| 4 | Zero-Shot Classification | BART-large-MNLI · NLI-MiniLM2 Cross-Encoder |
| 5 | Named Entity Recognition | BERT-base-NER · RoBERTa-large-NER |
| 6 | Language Detection | langdetect · XLM-RoBERTa |
| 7 | Summarization | BART-large-CNN · T5-small |
| 8 | Question Answering | DistilBERT (SQuAD) · RoBERTa-base (SQuAD2) |

## Setup & Run

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python app.py
```

The app will open in your browser at **http://localhost:7860**

> **Note:** On first run, models are downloaded automatically (~3–4 GB total). Subsequent runs use the local cache and start instantly.