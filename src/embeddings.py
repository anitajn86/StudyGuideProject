# src/embeddings.py

import os
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from sentence_transformers import SentenceTransformer

# ----------------------------
# Paths
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

COMBINED_CSV = DATA_DIR / "combined_content.csv"
VIDEOS_JSON = DATA_DIR / "raw/videos_raw.json"
ARTICLES_JSON = DATA_DIR / "raw/articles_raw.json"

EMB_Q_PATH = ARTIFACTS_DIR / "embeddings_questions.pt"
EMB_Q_PATH_NP = ARTIFACTS_DIR / "embeddings_questions.npy"  # NumPy format
EMB_R_PATH = ARTIFACTS_DIR / "embeddings_resources.pt"
EMB_R_PATH_NP = ARTIFACTS_DIR / "embeddings_resources.npy"  # NumPy format
RESOURCE_META_PATH = ARTIFACTS_DIR / "resource_meta.json"

# ----------------------------
# Load embedding model (once)
# ----------------------------
_model = None

def get_model():
    """Lazy load the model only when needed."""
    global _model
    if _model is None:
        print("🔹 Loading SentenceTransformer model...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("✅ Model loaded.")
    return _model

# ----------------------------
# Helper: batching with tqdm
# ----------------------------
def batchify(lst, batch_size=64):
    """Yield batches with progress tracking."""
    for i in range(0, len(lst), batch_size):
        yield lst[i:i+batch_size]

# ----------------------------
# Embed texts with progress and resume capability
# ----------------------------
def embed_texts(texts, batch_size=128, desc="Embedding"):
    """
    Embed texts efficiently with progress bar and memory optimization.
    Returns numpy array for better compatibility.
    """
    model = get_model()
    embeddings = []
    
    # Use tqdm for progress bar
    for batch in tqdm(batchify(texts, batch_size=batch_size), 
                     desc=desc, 
                     total=len(texts)//batch_size + (1 if len(texts) % batch_size else 0)):
        batch_emb = model.encode(batch, 
                                show_progress_bar=False,
                                normalize_embeddings=True,  # Normalize for cosine similarity
                                convert_to_numpy=True)      # Save memory
        embeddings.append(batch_emb)
    
    # Stack all batches
    if embeddings:
        return np.vstack(embeddings).astype(np.float32)
    return np.array([])

# ----------------------------
# Embed questions with caching
# ----------------------------
def embed_questions(force_recompute=False):
    """
    Embed questions efficiently with caching.
    
    Args:
        force_recompute: If True, recompute even if cached
    """
    # Check if embeddings already exist
    if not force_recompute and EMB_Q_PATH_NP.exists():
        print(f"📁 Loading cached question embeddings from {EMB_Q_PATH_NP}")
        embeddings = np.load(EMB_Q_PATH_NP)
        print(f"✅ Loaded {len(embeddings)} question embeddings")
        return embeddings
    
    # Load questions
    if not COMBINED_CSV.exists():
        print(f"❌ Combined CSV not found: {COMBINED_CSV}")
        return None
    
    df = pd.read_csv(COMBINED_CSV)
    
    # Check for required column
    if "question_clean" not in df.columns:
        print("❌ 'question_clean' column not found in CSV")
        # Try to use 'Question' column instead
        if "Question" in df.columns:
            print("🔄 Using 'Question' column instead")
            questions = df["Question"].fillna("").astype(str).tolist()
        else:
            print("❌ No suitable question column found")
            return None
    else:
        questions = df["question_clean"].fillna("").astype(str).tolist()
    
    print(f"🔹 Embedding {len(questions)} questions...")
    
    # Filter out empty questions
    valid_questions = [q for q in questions if q.strip()]
    print(f"   ({len(questions) - len(valid_questions)} empty questions skipped)")
    
    if not valid_questions:
        print("❌ No valid questions to embed")
        return None
    
    # Embed with progress bar
    embeddings = embed_texts(valid_questions, batch_size=128, desc="Embedding questions")
    
    # Save in multiple formats for compatibility
    np.save(EMB_Q_PATH_NP, embeddings)
    torch.save(torch.from_numpy(embeddings), EMB_Q_PATH)
    
    print(f"✅ Saved question embeddings → {EMB_Q_PATH_NP}")
    print(f"   Shape: {embeddings.shape}, Size: {embeddings.nbytes / (1024**2):.2f} MB")
    return embeddings

# ----------------------------
# Embed resources with caching
# ----------------------------
def embed_resources(force_recompute=False):
    """
    Embed resources efficiently with caching.
    
    Args:
        force_recompute: If True, recompute even if cached
    """
    # Check if embeddings already exist
    if not force_recompute and EMB_R_PATH_NP.exists() and RESOURCE_META_PATH.exists():
        print(f"📁 Loading cached resource embeddings from {EMB_R_PATH_NP}")
        embeddings = np.load(EMB_R_PATH_NP)
        with open(RESOURCE_META_PATH, "r", encoding="utf-8") as f:
            resources = json.load(f)
        print(f"✅ Loaded {len(embeddings)} resource embeddings")
        return embeddings, resources
    
    resources = []
    resource_texts = []
    
    # Load videos
    videos_loaded = False
    if VIDEOS_JSON.exists():
        try:
            with open(VIDEOS_JSON, "r", encoding="utf-8") as f:
                videos = json.load(f)
            for v in videos:
                resources.append({
                    "type": "video",
                    "title": v.get("title", ""),
                    "url": v.get("url", ""),
                    "query": v.get("query", ""),
                    "channel": v.get("channel", ""),
                    "publish_time": v.get("publish_time", "")
                })
                # Create searchable text
                text = f"{v.get('title', '')} {v.get('query', '')} {v.get('channel', '')}"
                resource_texts.append(text.strip())
            videos_loaded = True
            print(f"📹 Loaded {len(videos)} videos")
        except Exception as e:
            print(f"⚠️ Failed to load videos: {e}")
    
    # Load articles
    articles_loaded = False
    if ARTICLES_JSON.exists():
        try:
            with open(ARTICLES_JSON, "r", encoding="utf-8") as f:
                articles = json.load(f)
            for a in articles:
                resources.append({
                    "type": "article",
                    "title": a.get("title", ""),
                    "url": a.get("url", ""),
                    "query": a.get("query", ""),
                    "snippet": a.get("snippet", "")
                })
                # Create searchable text
                text = f"{a.get('title', '')} {a.get('query', '')} {a.get('snippet', '')}"
                resource_texts.append(text.strip())
            articles_loaded = True
            print(f"📄 Loaded {len(articles)} articles")
        except Exception as e:
            print(f"⚠️ Failed to load articles: {e}")
    
    if not videos_loaded and not articles_loaded:
        print("❌ No resources found to embed")
        return None, None
    
    print(f"🔹 Embedding {len(resource_texts)} resources...")
    
    # Filter out empty texts
    valid_texts = [t for t in resource_texts if t.strip()]
    print(f"   ({len(resource_texts) - len(valid_texts)} empty resources skipped)")
    
    if not valid_texts:
        print("❌ No valid resource texts to embed")
        return None, None
    
    # Embed with progress bar
    embeddings = embed_texts(valid_texts, batch_size=128, desc="Embedding resources")
    
    # Save in multiple formats
    np.save(EMB_R_PATH_NP, embeddings)
    torch.save(torch.from_numpy(embeddings), EMB_R_PATH)
    
    # Save metadata
    with open(RESOURCE_META_PATH, "w", encoding="utf-8") as f:
        json.dump(resources, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Saved resource embeddings → {EMB_R_PATH_NP}")
    print(f"✅ Saved resource metadata → {RESOURCE_META_PATH}")
    print(f"   Shape: {embeddings.shape}, Size: {embeddings.nbytes / (1024**2):.2f} MB")
    
    return embeddings, resources

# ----------------------------
# Quick test function
# ----------------------------
def test_embeddings():
    """Test if embeddings work correctly."""
    print("🧪 Testing embeddings...")
    
    # Test question embeddings
    q_embeddings = embed_questions()
    if q_embeddings is not None:
        print(f"✓ Question embeddings: {q_embeddings.shape}")
    
    # Test resource embeddings
    r_embeddings, resources = embed_resources()
    if r_embeddings is not None:
        print(f"✓ Resource embeddings: {r_embeddings.shape}")
        print(f"✓ Number of resources: {len(resources) if resources else 0}")
    
    print("✅ Embedding test complete")

# ----------------------------
# Run all embeddings
# ----------------------------
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate embeddings for questions and resources")
    parser.add_argument("--force", action="store_true", help="Force recompute embeddings")
    parser.add_argument("--test", action="store_true", help="Run quick test only")
    
    args = parser.parse_args()
    
    if args.test:
        test_embeddings()
    else:
        print("=" * 60)
        print("🚀 EMBEDDING GENERATION")
        print("=" * 60)
        
        # Embed questions
        print("\n📝 Processing questions...")
        q_emb = embed_questions(force_recompute=args.force)
        
        # Embed resources
        print("\n🔗 Processing resources...")
        r_emb, resources = embed_resources(force_recompute=args.force)
        
        print("\n" + "=" * 60)
        print("✅ EMBEDDING GENERATION COMPLETE")
        print("=" * 60)
        
        if q_emb is not None:
            print(f"📝 Questions: {q_emb.shape[0]} embeddings ({q_emb.shape[1]} dimensions)")
        
        if r_emb is not None and resources is not None:
            print(f"🔗 Resources: {r_emb.shape[0]} embeddings ({r_emb.shape[1]} dimensions)")
            print(f"   Videos: {sum(1 for r in resources if r['type'] == 'video')}")
            print(f"   Articles: {sum(1 for r in resources if r['type'] == 'article')}")