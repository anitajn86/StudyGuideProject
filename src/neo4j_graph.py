# src/06_neo4j_graph.py

import os
import json
import time
from pathlib import Path
import pandas as pd
import numpy as np
from neo4j import GraphDatabase
from tqdm import tqdm
from dotenv import load_dotenv

# ----------------------------
# Project Paths
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
COMBINED_CSV = DATA_DIR / "combined_content.csv"
VIDEOS_JSON = RAW_DIR / "videos_raw.json"
ARTICLES_JSON = RAW_DIR / "articles_raw.json"
EMB_Q_PATH_NP = ARTIFACTS_DIR / "embeddings_questions.npy"

# ----------------------------
# Load Neo4j Credentials
# ----------------------------
load_dotenv(PROJECT_ROOT / ".env")

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

if not (NEO4J_URI and NEO4J_USER and NEO4J_PASSWORD):
    raise ValueError("Neo4j credentials missing in .env")

# ----------------------------
# Driver with better configuration
# ----------------------------
driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASSWORD),
    max_connection_lifetime=60 * 60 * 2,
    max_connection_pool_size=50,
    connection_acquisition_timeout=120
)

# ----------------------------
# Helper functions
# ----------------------------
def execute_with_retry(tx_func, max_retries=3, initial_delay=1):
    """Execute a transaction function with retry logic."""
    for attempt in range(max_retries):
        try:
            return tx_func()
        except Exception as e:
            if attempt == max_retries - 1:
                raise e
            wait_time = initial_delay * (2 ** attempt)
            print(f"⚠️ Attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
            time.sleep(wait_time)

# ----------------------------
# Erase existing graph (AUTOMATIC when called)
# ----------------------------
def erase_graph():
    """
    Erase the entire graph WITHOUT confirmation.
    """
    print("🧹 Erasing existing graph...")
    
    # First, count nodes to show what we're deleting
    with driver.session() as session:
        try:
            result = session.run("MATCH (n) RETURN count(n) as count")
            count = result.single()["count"]
            print(f"   Found {count} nodes to delete")
        except:
            pass
    
    # Delete all nodes and relationships
    queries = [
        "MATCH (n) DETACH DELETE n",
        "CALL apoc.schema.assert({}, {})"  # Clear all indexes/constraints
    ]
    
    with driver.session() as session:
        for query in queries:
            try:
                session.run(query)
            except Exception as e:
                if "apoc" not in str(e):
                    print(f"⚠️ Warning: {e}")
    
    print("✅ Graph erased successfully.")

# ----------------------------
# Create indexes for performance
# ----------------------------
def create_indexes():
    """Create indexes for better query performance."""
    print("🔧 Creating indexes...")
    
    index_queries = [
        "CREATE INDEX IF NOT EXISTS FOR (t:Topic) ON (t.name)",
        "CREATE INDEX IF NOT EXISTS FOR (q:Question) ON (q.text)",
        "CREATE INDEX IF NOT EXISTS FOR (v:Video) ON (v.url)",
        "CREATE INDEX IF NOT EXISTS FOR (a:Article) ON (a.url)",
    ]
    
    with driver.session() as session:
        for query in index_queries:
            try:
                session.run(query)
            except Exception as e:
                print(f"   ⚠️ {e}")

# ----------------------------
# Load questions with embeddings
# ----------------------------
def load_questions(csv_path, batch_size=500):
    """
    Load questions with their embeddings into Neo4j.
    """
    print("\n📝 Loading questions...")
    
    # Load data
    df = pd.read_csv(csv_path).fillna("")
    
    # Load embeddings if available
    embeddings = None
    if EMB_Q_PATH_NP.exists():
        try:
            embeddings = np.load(EMB_Q_PATH_NP)
            print(f"   Loaded {len(embeddings)} question embeddings")
        except Exception as e:
            print(f"⚠️ Could not load embeddings: {e}")
    
    # Prepare records
    records = []
    for idx, row in df.iterrows():
        record = {
            "topic": str(row["Topic"])[:200],
            "question": str(row["Question"])[:500],
            "score": float(row["Score"]) if row["Score"] != "" else None,
            "clean_text": str(row["question_clean"])[:500],
            "index": idx
        }
        
        # Add embedding if available
        if embeddings is not None and idx < len(embeddings):
            record["embedding"] = embeddings[idx].tolist()
        
        records.append(record)
    
    print(f"   Prepared {len(records)} question records")
    
    # Insert in batches
    def insert_batch(tx, batch):
        query = """
        UNWIND $batch AS row
        MERGE (t:Topic {name: row.topic})
            ON CREATE SET t.id = randomUUID()
        
        CREATE (q:Question {
            id: randomUUID(),
            text: row.question,
            score: row.score,
            clean_text: row.clean_text,
            created_at: datetime()
        })
        
        FOREACH (_ IN CASE WHEN row.embedding IS NOT NULL THEN [1] ELSE [] END |
            SET q.embedding = row.embedding
        )
        
        MERGE (t)-[:HAS_QUESTION {created_at: datetime()}]->(q)
        """
        tx.run(query, batch=batch)
    
    with driver.session() as session:
        for i in tqdm(range(0, len(records), batch_size), 
                     desc="Inserting questions", 
                     unit="batch"):
            batch = records[i:i + batch_size]
            execute_with_retry(
                lambda: session.execute_write(insert_batch, batch),
                max_retries=3
            )
    
    print(f"✅ Inserted {len(records)} questions")

# ----------------------------
# Load resources (videos/articles) with deduplication
# ----------------------------
def load_resources(json_path, resource_type="Video", batch_size=300):
    """
    Load resources with deduplication by URL.
    """
    print(f"\n🔗 Loading {resource_type.lower()}s...")
    
    if not os.path.exists(json_path):
        print(f"⚠️ File not found: {json_path}")
        return
    
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ Failed to load {json_path}: {e}")
        return
    
    print(f"   Found {len(data)} resources in file")
    
    # Prepare records with deduplication
    url_seen = set()
    records = []
    
    for item in data:
        url = item.get("url", "").strip()
        if not url or url in url_seen:
            continue
            
        url_seen.add(url)
        record = {
            "topic": str(item.get("query", ""))[:200],
            "title": str(item.get("title", ""))[:300],
            "url": url
        }
        
        if resource_type == "Video":
            record["channel"] = str(item.get("channel", ""))[:100]
            record["publish_time"] = str(item.get("publish_time", ""))[:50]
        else:  # Article
            record["snippet"] = str(item.get("snippet", ""))[:500]
        
        records.append(record)
    
    print(f"   Prepared {len(records)} unique {resource_type.lower()} records")
    
    if not records:
        print(f"⚠️ No valid {resource_type.lower()}s to insert")
        return
    
    # Insert in batches
    def insert_batch(tx, batch):
        if resource_type == "Video":
            query = """
            UNWIND $batch AS row
            MERGE (t:Topic {name: row.topic})
            
            MERGE (v:Video {url: row.url})
                ON CREATE SET v.id = randomUUID(),
                              v.title = row.title,
                              v.channel = row.channel,
                              v.publish_time = row.publish_time,
                              v.created_at = datetime()
            
            MERGE (t)-[:HAS_RESOURCE {created_at: datetime()}]->(v)
            """
        else:  # Article
            query = """
            UNWIND $batch AS row
            MERGE (t:Topic {name: row.topic})
            
            MERGE (a:Article {url: row.url})
                ON CREATE SET a.id = randomUUID(),
                              a.title = row.title,
                              a.snippet = row.snippet,
                              a.created_at = datetime()
            
            MERGE (t)-[:HAS_RESOURCE {created_at: datetime()}]->(a)
            """
        
        tx.run(query, batch=batch)
    
    with driver.session() as session:
        for i in tqdm(range(0, len(records), batch_size), 
                     desc=f"Inserting {resource_type.lower()}s", 
                     unit="batch"):
            batch = records[i:i + batch_size]
            execute_with_retry(
                lambda: session.execute_write(insert_batch, batch),
                max_retries=3
            )
    
    print(f"✅ Inserted {len(records)} {resource_type.lower()}s")

# ----------------------------
# Verify and summarize graph
# ----------------------------
def summarize_graph():
    """Print summary statistics of the graph."""
    print("\n📊 Graph Summary:")
    print("-" * 40)
    
    summary_queries = {
        "Topics": "MATCH (t:Topic) RETURN count(t) as count",
        "Questions": "MATCH (q:Question) RETURN count(q) as count",
        "Videos": "MATCH (v:Video) RETURN count(v) as count",
        "Articles": "MATCH (a:Article) RETURN count(a) as count",
        "Questions with embeddings": "MATCH (q:Question) WHERE q.embedding IS NOT NULL RETURN count(q) as count",
        "HAS_QUESTION relationships": "MATCH ()-[r:HAS_QUESTION]->() RETURN count(r) as count",
        "HAS_RESOURCE relationships": "MATCH ()-[r:HAS_RESOURCE]->() RETURN count(r) as count"
    }
    
    with driver.session() as session:
        for label, query in summary_queries.items():
            try:
                result = session.run(query)
                count = result.single()["count"]
                print(f"{label:30} {count:>10}")
            except Exception as e:
                print(f"{label:30} ERROR: {str(e)[:50]}")
    
    print("-" * 40)

# ----------------------------
# MAIN function
# ----------------------------
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Build Neo4j Knowledge Graph from StudyGuide data")
    parser.add_argument("--erase", action="store_true", help="Erase existing graph before loading")
    parser.add_argument("--skip-questions", action="store_true", help="Skip loading questions")
    parser.add_argument("--skip-videos", action="store_true", help="Skip loading videos")
    parser.add_argument("--skip-articles", action="store_true", help="Skip loading articles")
    parser.add_argument("--batch-size", type=int, default=500, help="Batch size for loading")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚀 NEO4J KNOWLEDGE GRAPH BUILDER")
    print("=" * 60)
    
    try:
        with driver.session() as session:
            session.run("RETURN 1").consume()
        print("✅ Connected to Neo4j")
    except Exception as e:
        print(f"❌ Cannot connect to Neo4j: {e}")
        driver.close()
        return
    
    # Erase if requested (AUTOMATIC - no confirmation)
    if args.erase:
        erase_graph()
    
    # Create indexes
    create_indexes()
    
    # Load data
    start_time = time.time()
    
    if not args.skip_questions and COMBINED_CSV.exists():
        load_questions(COMBINED_CSV, batch_size=args.batch_size)
    elif not COMBINED_CSV.exists():
        print("⚠️ Combined CSV not found, skipping questions")
    
    if not args.skip_videos and VIDEOS_JSON.exists():
        load_resources(VIDEOS_JSON, "Video", batch_size=args.batch_size)
    elif not VIDEOS_JSON.exists():
        print("⚠️ Videos JSON not found, skipping videos")
    
    if not args.skip_articles and ARTICLES_JSON.exists():
        load_resources(ARTICLES_JSON, "Article", batch_size=args.batch_size)
    elif not ARTICLES_JSON.exists():
        print("⚠️ Articles JSON not found, skipping articles")
    
    # Summary
    summarize_graph()
    
    elapsed_time = time.time() - start_time
    print(f"\n⏱️  Total time: {elapsed_time:.1f} seconds")
    print("=" * 60)
    print("✅ KNOWLEDGE GRAPH BUILD COMPLETE")
    print("=" * 60)
    
    driver.close()

if __name__ == "__main__":
    main()