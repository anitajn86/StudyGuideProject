"""
02_combine_and_clean.py
-----------------------

Responsibilities:
- Load all three CSVs via read_csv_robust
- Standardize their schemas (Topic, Question, Score)
- Merge into one dataframe
- Clean text (lowercase, punctuation removal, strip spaces)
- Tokenize questions using nltk
- Save combined cleaned CSV to data/combined_content.csv
"""

import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
import logging

from src.setup import DATA_PATHS
from src.reader import read_csv_robust

logger = logging.getLogger("studyguide.combine")


# --------------------------
# TEXT CLEANING UTILITIES
# --------------------------

def clean_text(text):
    """Lowercase, remove punctuation, strip whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.strip().lower()
    text = re.sub(r"[^\w\s]", " ", text)  # remove punctuation
    text = re.sub(r"\s+", " ", text)       # normalize spaces
    return text


def tokenize(text):
    """Tokenize using nltk word_tokenize."""
    try:
        return word_tokenize(text)
    except Exception:
        return []


# --------------------------
# MAIN PIPELINE FUNCTION
# --------------------------

def combine_and_clean():
    logger.info("Loading datasets...")

    df1 = read_csv_robust(DATA_PATHS["data_structure"])
    df2 = read_csv_robust(DATA_PATHS["intro_computers"])
    df3 = read_csv_robust(DATA_PATHS["irrelevant"])

    # Irrelevant has no Topic → add one
    if "Topic" not in df3.columns:
        df3["Topic"] = "Irrelevant"

    # Standardize schema
    needed_cols = ["Topic", "Question", "Score"]
    for df in [df1, df2, df3]:
        for col in needed_cols:
            if col not in df.columns:
                df[col] = None  # fill missing

    # Combine
    df = pd.concat([df1[needed_cols], df2[needed_cols], df3[needed_cols]], 
                   ignore_index=True)

    logger.info(f"Combined dataframe shape: {df.shape}")

    # Clean text
    logger.info("Cleaning text...")
    df["question_clean"] = df["Question"].map(clean_text)

    # Tokenize
    logger.info("Tokenising...")
    df["tokens"] = df["question_clean"].map(tokenize)

    # Save result
    output_path = DATA_PATHS["combined_content"]
    df.to_csv(output_path, index=False)

    logger.info(f"Saved combined and cleaned dataset → {output_path}")
    return df


if __name__ == "__main__":
    df = combine_and_clean()
    print(df.head())
