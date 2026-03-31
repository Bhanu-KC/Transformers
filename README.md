# Coding with Transformers (spaCy Transformers)

This project demonstrates three NLP tasks using transformer-based models:

1. Named Entity Recognition (NER)
2. Sentiment Analysis
3. Topic Classification

It uses real-world datasets and generates output visualizations.

## What are transformers?

Transformers are deep learning models based on a self-attention mechanism. Instead of processing words one by one like older RNNs, transformers look at all tokens in parallel and learn contextual relationships between them. This helps models understand meaning based on surrounding words and perform strongly on NLP tasks.

In this project:

- spaCy transformer model (`en_core_web_trf`) is used for NER.
- Hugging Face transformer pipelines are used for sentiment and topic classification.

## Datasets used

- `imdb` for sentiment analysis
- `ag_news` for topic classification

NER is run on real AG News article text samples (inference-only), which avoids legacy CoNLL dataset loader issues in newer `datasets` versions.

## Project files

- `spacy_transformers_nlp_demo.py`: main script
- `requirements.txt`: dependencies
- `outputs/`: generated CSVs and visualizations after execution

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Download the spaCy transformer model:

```bash
python -m spacy download en_core_web_trf
```

## Run

```bash
python spacy_transformers_nlp_demo.py
```

## Expected outputs

After running, the script creates these files in `outputs/`:

- `ner_predictions.csv`
- `sentiment_predictions.csv`
- `classification_predictions.csv`
- `viz_ner_entity_distribution.png`
- `viz_sentiment_distribution.png`
- `viz_sentiment_confidence.png`
- `viz_classification_confusion.png`

It also prints quick sample metrics (accuracy and extracted entity counts).

## Notes

- First run may take longer because datasets and models are downloaded.
- You can reduce or increase sample sizes in the script for faster/slower runs.

 ## Team Memebers
 - Bhanu Praakash KC
 - Rajjupriya Singh
 - Bistrt Pandey
 - Bibisha Adhikari

