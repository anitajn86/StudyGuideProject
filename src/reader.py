"""
01_reader.py
------------
Robust CSV reader for StudyGuideProject.

Responsibilities:
- Detect encoding (mac-roman, latin-1, utf-8-sig)
- Remove BOM markers (Ôªø, \ufeff)
- Standardize column names
- Return a clean pandas DataFrame

Usage:
    from src.reader import read_csv_robust
    df = read_csv_robust(DATA_PATHS["data_structure"])
"""

import pandas as pd
import chardet
import logging

logger = logging.getLogger("studyguide.reader")


def detect_encoding(path, num_bytes=50000):
    """Detect encoding using chardet."""
    with open(path, "rb") as f:
        raw = f.read(num_bytes)
        result = chardet.detect(raw)
    enc = result.get("encoding", "latin-1")
    logger.info(f"Detected encoding for {path}: {enc}")
    return enc


def clean_bom(text):
    """Remove BOM or weird Ôªø prefix."""
    if isinstance(text, str):
        return text.replace("\ufeff", "").replace("Ôªø", "").strip()
    return text


def read_csv_robust(path):
    """
    Read CSV files with mac-roman BOM issues.

    Steps:
        1. Detect encoding
        2. Read with fallback encodings
        3. Remove BOM markers
        4. Standardize column names
    """
    # 1. Detect encoding
    enc = detect_encoding(path)

    # 2. Try reading
    try:
        df = pd.read_csv(path, encoding=enc)
    except Exception as e:
        logger.warning(f"Primary encoding failed for {path}: {e}. Retrying with latin-1.")
        df = pd.read_csv(path, encoding="latin-1")

    # 3. Clean BOMs from column names
    df.columns = [clean_bom(c) for c in df.columns]

    # 4. Clean BOMs from text fields
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).map(clean_bom)

    # 5. Standardize expected columns
    rename_map = {
        "Questions": "Question",
        "questions": "Question",
        "Topic": "Topic",
        "Score": "Score"
    }
    df = df.rename(columns=rename_map)

    logger.info(f"Loaded CSV: {path} — {df.shape[0]} rows, {df.shape[1]} cols.")
    return df


if __name__ == "__main__":
    # Manual test (run: python src/01_reader.py)
    from src.setup import DATA_PATHS

    for k, p in DATA_PATHS.items():
        if p.suffix == ".csv" and p.exists():
            logger.info(f"\nTesting: {p}")
            df = read_csv_robust(p)
            print(df.head())
