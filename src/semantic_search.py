# src/semantic_search.py

import os
import json
import time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase
from dotenv import load_dotenv
from tqdm import tqdm

# ----------------------------
# Paths and constants
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# Embedding model name
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# ----------------------------
# Load environment + Neo4j driver
# ----------------------------
load_dotenv(PROJECT_ROOT / ".env")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

if not (NEO4J_URI and NEO4J_USER and NEO4J_PASSWORD):
    raise ValueError("Neo4j credentials missing in .env")

driver = GraphDatabase.driver(
    NEO4J_URI, 
    auth=(NEO4J_USER, NEO4J_PASSWORD),
    max_connection_lifetime=60 * 60 * 2
)

# ----------------------------
# Helper utilities
# ----------------------------
def l2_normalize(a: np.ndarray, axis: int = 1, eps: float = 1e-10):
    norms = np.linalg.norm(a, axis=axis, keepdims=True)
    return a / (norms + eps)

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
    return np.dot(a_norm, b_norm.T)

# ----------------------------
# Class: SemanticSearcher (OPTIMIZED)
# ----------------------------
class SemanticSearcher:
    def __init__(self, model_name: str = EMBED_MODEL_NAME, device: str = None, verbose: bool = True, use_cache: bool = True):
        """
        Initialize semantic searcher.
        
        Args:
            model_name: SentenceTransformer model name
            device: Device to run model on (None = auto)
            verbose: Print progress messages
            use_cache: Use cached embeddings from Neo4j if available
        """
        self.model_name = model_name
        self.device = device
        self.verbose = verbose
        self.use_cache = use_cache
        
        if verbose:
            print("🚀 Initializing SemanticSearcher...")
        
        # Load embedding model
        if verbose:
            print(f"📥 Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        
        # Load data from Neo4j
        self._load_from_neo4j()
        
        if verbose:
            print(f"✅ Ready! Loaded {len(self.questions)} questions")

    # ----------------------------
    # Load data from Neo4j
    # ----------------------------
    def _load_from_neo4j(self):
        """Load questions and embeddings from Neo4j."""
        if self.verbose:
            print("📊 Loading data from Neo4j...")
        
        # Query to get questions WITH embeddings if available
        query = """
        MATCH (t:Topic)-[:HAS_QUESTION]->(q:Question)
        RETURN q.id AS qid, 
               q.text AS text, 
               q.clean_text AS clean_text, 
               q.score AS score, 
               t.name AS topic,
               q.embedding AS embedding
        """
        
        questions = []
        embeddings_list = []
        
        with driver.session() as session:
            result = session.run(query)
            
            for record in tqdm(result, desc="Loading from Neo4j", disable=not self.verbose):
                qid = record["qid"]
                text = record["text"] or ""
                clean_text = record["clean_text"] or ""
                score = float(record["score"]) if record["score"] is not None else None
                topic = record["topic"] or ""
                embedding = record["embedding"]
                
                questions.append({
                    "qid": qid,
                    "text": text,
                    "clean_text": clean_text,
                    "score": score,
                    "topic": topic
                })
                
                # Store embedding if available in Neo4j
                if embedding and self.use_cache:
                    embeddings_list.append(np.array(embedding, dtype=np.float32))
                else:
                    embeddings_list.append(None)
        
        self.questions = questions
        
        # Check how many embeddings we got from Neo4j
        valid_embeddings = [e for e in embeddings_list if e is not None]
        
        if valid_embeddings and len(valid_embeddings) == len(questions):
            # All embeddings available from Neo4j
            self.embeddings = np.vstack(valid_embeddings)
            self.embeddings = l2_normalize(self.embeddings, axis=1)
            if self.verbose:
                print(f"📁 Loaded {len(self.embeddings)} embeddings from Neo4j")
        else:
            # Need to compute embeddings
            if self.verbose:
                print(f"🔧 Computing embeddings for {len(questions)} questions...")
            
            texts = [q["clean_text"] if q["clean_text"] else q["text"] for q in questions]
            self.embeddings = self.model.encode(
                texts, 
                show_progress_bar=self.verbose,
                normalize_embeddings=True,
                convert_to_numpy=True
            )
            
            if self.verbose:
                print(f"✅ Computed {len(self.embeddings)} embeddings")
    
    # ----------------------------
    # Get resources for a topic
    # ----------------------------
    def get_resources_for_topic(self, topic_name: str, limit: int = 10):
        """
        Returns list of resources for a topic.
        
        Args:
            topic_name: Name of the topic
            limit: Maximum number of resources to return
        
        Returns:
            List of resource dictionaries
        """
        query = """
        MATCH (t:Topic {name: $topic})-[:HAS_RESOURCE]->(r)
        RETURN 
            labels(r)[0] AS type,
            r.title AS title,
            r.url AS url,
            CASE 
                WHEN labels(r) = ['Video'] THEN r.channel
                WHEN labels(r) = ['Article'] THEN r.snippet
                ELSE ''
            END AS details
        LIMIT $limit
        """
        
        resources = []
        try:
            with driver.session() as session:
                result = session.run(query, {"topic": topic_name, "limit": limit})
                for record in result:
                    resources.append({
                        "type": record["type"] or "",
                        "title": record["title"] or "",
                        "url": record["url"] or "",
                        "details": record["details"] or ""
                    })
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Failed to fetch resources for '{topic_name}': {e}")
        
        return resources
    
    # ----------------------------
    # Semantic search
    # ----------------------------
    def search(self, query: str, top_k: int = 5, include_resources: bool = True):
        """
        Perform semantic search.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            include_resources: Whether to include topic resources
        
        Returns:
            List of search results
        """
        if not query or not query.strip():
            return []
        
        start_time = time.time()
        
        if self.verbose:
            print(f"🔍 Searching for: '{query}'")
        
        # Encode query
        query_embedding = self.model.encode(
            [query], 
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        
        # Compute similarities
        similarities = np.dot(self.embeddings, query_embedding.T).flatten()
        
        # Get top-k indices
        top_k = min(top_k, len(similarities))
        top_indices = np.argsort(-similarities)[:top_k]
        
        # Build results
        results = []
        for idx in top_indices:
            question = self.questions[idx]
            similarity = float(similarities[idx])
            
            result = {
                "qid": question["qid"],
                "text": question["text"],
                "clean_text": question["clean_text"],
                "score": question["score"],
                "topic": question["topic"],
                "score_cosine": similarity,
                "resources": []
            }
            
            # Get resources if requested
            if include_resources and question["topic"]:
                result["resources"] = self.get_resources_for_topic(question["topic"], limit=5)
            
            results.append(result)
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"✅ Found {len(results)} results in {elapsed:.2f}s")
        
        return results
    
    # ----------------------------
    # Search by topic
    # ----------------------------
    def search_by_topic(self, topic_query: str, top_k: int = 5):
        """
        Search for topics matching the query.
        
        Args:
            topic_query: Topic search query
            top_k: Number of topics to return
        
        Returns:
            List of matching topics with their questions
        """
        # Get unique topics
        topics = {}
        for q in self.questions:
            topic = q["topic"]
            if topic not in topics:
                topics[topic] = {
                    "topic": topic,
                    "questions": [],
                    "question_count": 0
                }
            topics[topic]["questions"].append(q)
            topics[topic]["question_count"] += 1
        
        # Simple keyword matching for now
        # Could be enhanced with topic embeddings
        topic_list = list(topics.values())
        matching_topics = []
        
        for topic_data in topic_list:
            topic_name = topic_data["topic"].lower()
            query_lower = topic_query.lower()
            
            if query_lower in topic_name or topic_name in query_lower:
                matching_topics.append(topic_data)
        
        # Sort by number of questions
        matching_topics.sort(key=lambda x: x["question_count"], reverse=True)
        
        return matching_topics[:top_k]
    
    # ----------------------------
    # Refresh embeddings
    # ----------------------------
    def refresh_embeddings(self):
        """Force recomputation of all embeddings."""
        if self.verbose:
            print("🔄 Refreshing embeddings...")
        
        texts = [q["clean_text"] if q["clean_text"] else q["text"] for q in self.questions]
        self.embeddings = self.model.encode(
            texts, 
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        
        if self.verbose:
            print(f"✅ Refreshed {len(self.embeddings)} embeddings")

# ----------------------------
# Fast search function (for quick use)
# ----------------------------
def quick_search(query: str, top_k: int = 3, verbose: bool = False):
    """
    Quick one-off search function.
    
    Args:
        query: Search query
        top_k: Number of results
        verbose: Print debug info
    
    Returns:
        Search results
    """
    searcher = SemanticSearcher(verbose=verbose)
    return searcher.search(query, top_k=top_k)

# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    # Initialize searcher
    print("=" * 60)
    print("🧪 Testing Semantic Search")
    print("=" * 60)
    
    searcher = SemanticSearcher(verbose=True)
    
    # Test searches
    test_queries = [
        "binary search tree",
        "stack data structure",
        "algorithm complexity"
    ]
    
    for query in test_queries:
        print(f"\n🔍 Testing query: '{query}'")
        results = searcher.search(query, top_k=3)
        
        for i, result in enumerate(results, 1):
            print(f"\n  Result {i}:")
            print(f"    Question: {result['text'][:80]}...")
            print(f"    Topic: {result['topic']}")
            print(f"    Similarity: {result['score_cosine']:.3f}")
            if result['resources']:
                print(f"    Resources: {len(result['resources'])} found")
    
    print("\n" + "=" * 60)
    print("✅ Semantic Search Test Complete")
    print("=" * 60)