

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from datasets import load_dataset
import spacy
from transformers import pipeline


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_real_world_data() -> Dict[str, object]:
    """Load small slices from public datasets for quick demo runs."""
    imdb = load_dataset("imdb", split="test[:100]")
    ag_news = load_dataset("ag_news", split="test[:100]")
    return {"imdb": imdb, "ag_news": ag_news}


def prepare_ner_texts(ag_news_ds, max_rows: int = 30) -> List[str]:
    """Use real news text for NER inference without requiring token-level labels."""
    texts: List[str] = []
    for row in ag_news_ds.select(range(min(max_rows, len(ag_news_ds)))):
        texts.append(row["text"])
    return texts


def run_spacy_ner(texts: List[str]) -> pd.DataFrame:
    """Run NER with spaCy's transformer model and return entity table."""
    nlp = spacy.load("en_core_web_trf")
    rows = []

    for i, text in enumerate(texts, start=1):
        doc = nlp(text)
        for ent in doc.ents:
            rows.append(
                {
                    "sample_id": i,
                    "entity_text": ent.text,
                    "entity_label": ent.label_,
                    "start_char": ent.start_char,
                    "end_char": ent.end_char,
                }
            )

    ner_df = pd.DataFrame(rows)
    ner_df.to_csv(OUTPUT_DIR / "ner_predictions.csv", index=False)
    return ner_df


def run_sentiment(imdb_ds, sample_size: int = 60) -> pd.DataFrame:
    """Run transformer sentiment model on IMDB reviews."""
    sentiment_model = pipeline(
        task="sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True,
    )

    rows = []
    subset = imdb_ds.select(range(min(sample_size, len(imdb_ds))))
    for i, row in enumerate(subset, start=1):
        text = row["text"]
        pred = sentiment_model(text[:1200])[0]
        rows.append(
            {
                "sample_id": i,
                "true_label": "POSITIVE" if row["label"] == 1 else "NEGATIVE",
                "pred_label": pred["label"],
                "score": float(pred["score"]),
            }
        )

    sentiment_df = pd.DataFrame(rows)
    sentiment_df.to_csv(OUTPUT_DIR / "sentiment_predictions.csv", index=False)
    return sentiment_df


def run_topic_classification(ag_news_ds, sample_size: int = 60) -> pd.DataFrame:
    """Run zero-shot transformer classification on AG News."""
    topic_labels = ["World", "Sports", "Business", "Sci/Tech"]
    label_id_to_name = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

    classifier = pipeline(
        task="zero-shot-classification",
        model="facebook/bart-large-mnli",
        truncation=True,
    )

    rows = []
    subset = ag_news_ds.select(range(min(sample_size, len(ag_news_ds))))
    for i, row in enumerate(subset, start=1):
        text = row["text"]
        pred = classifier(
            sequences=text[:1000],
            candidate_labels=topic_labels,
            hypothesis_template="This news is about {}.",
        )

        rows.append(
            {
                "sample_id": i,
                "true_label": label_id_to_name[row["label"]],
                "pred_label": pred["labels"][0],
                "score": float(pred["scores"][0]),
            }
        )

    class_df = pd.DataFrame(rows)
    class_df.to_csv(OUTPUT_DIR / "classification_predictions.csv", index=False)
    return class_df


def plot_ner_distribution(ner_df: pd.DataFrame) -> None:
    label_counts = ner_df["entity_label"].value_counts().sort_values(ascending=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=label_counts.index, y=label_counts.values, palette="crest")
    plt.title("NER Entity Label Distribution (spaCy en_core_web_trf)")
    plt.xlabel("Entity Label")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "viz_ner_entity_distribution.png", dpi=150)
    plt.close()


def plot_sentiment_distribution(sentiment_df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.countplot(data=sentiment_df, x="pred_label", palette="mako")
    plt.title("Sentiment Prediction Distribution (IMDB)")
    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "viz_sentiment_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(sentiment_df["score"], bins=12, kde=True, color="#2E86AB")
    plt.title("Sentiment Confidence Scores")
    plt.xlabel("Confidence")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "viz_sentiment_confidence.png", dpi=150)
    plt.close()


def plot_classification_confusion(class_df: pd.DataFrame) -> None:
    confusion = pd.crosstab(class_df["true_label"], class_df["pred_label"])
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues")
    plt.title("AG News: True vs Predicted Labels")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "viz_classification_confusion.png", dpi=150)
    plt.close()


def print_quick_metrics(sentiment_df: pd.DataFrame, class_df: pd.DataFrame, ner_df: pd.DataFrame) -> None:
    sentiment_acc = (sentiment_df["true_label"] == sentiment_df["pred_label"]).mean()
    class_acc = (class_df["true_label"] == class_df["pred_label"]).mean()

    print("\n=== QUICK METRICS ===")
    print(f"Sentiment accuracy (sample): {sentiment_acc:.2%}")
    print(f"Classification accuracy (sample): {class_acc:.2%}")
    print(f"Total entities extracted: {len(ner_df)}")

    top_entities = Counter(ner_df["entity_label"]).most_common(5)
    print("Top entity labels:")
    for label, count in top_entities:
        print(f"  - {label}: {count}")


def main() -> None:
    sns.set_theme(style="whitegrid")

    print("Loading real-world datasets...")
    data = load_real_world_data()

    print("Running NER with spaCy transformer model...")
    ner_texts = prepare_ner_texts(data["ag_news"], max_rows=30)
    ner_df = run_spacy_ner(ner_texts)

    print("Running sentiment analysis on IMDB...")
    sentiment_df = run_sentiment(data["imdb"], sample_size=60)

    print("Running AG News topic classification...")
    class_df = run_topic_classification(data["ag_news"], sample_size=60)

    print("Creating visualizations...")
    plot_ner_distribution(ner_df)
    plot_sentiment_distribution(sentiment_df)
    plot_classification_confusion(class_df)

    print_quick_metrics(sentiment_df, class_df, ner_df)

    print("\nSaved outputs to ./outputs")
    print("- ner_predictions.csv")
    print("- sentiment_predictions.csv")
    print("- classification_predictions.csv")
    print("- viz_ner_entity_distribution.png")
    print("- viz_sentiment_distribution.png")
    print("- viz_sentiment_confidence.png")
    print("- viz_classification_confusion.png")


if __name__ == "__main__":
    main()
