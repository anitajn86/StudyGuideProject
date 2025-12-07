# src/00_setup.py
"""
Project setup helpers.

Responsibilities:
- Load .env variables (NEO4J connection info)
- Initialize a Neo4j driver (Aura-compatible)
- Create project data/artifacts directories if missing
- Provide helper functions to get/close the driver
- Download minimal nltk resources (punkt, stopwords)

Usage:
    from src import 00_setup  # or import get_driver, close_driver, constants
    driver = get_driver()
    close_driver()
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase, basic_auth
import nltk

# ---------------------------
# Logging
# ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s"
)
logger = logging.getLogger("studyguide.setup")

# ---------------------------
# Load environment variables
# ---------------------------
# Looks for a .env file in project root (one level above src/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
    logger.info(f"Loaded .env from {ENV_PATH}")
else:
    # still attempt to load from system env vars
    load_dotenv()
    logger.warning(f".env file not found at {ENV_PATH}. Using environment variables if present.")

# Neo4j connection info (expected keys in .env)
NEO4J_URI = os.getenv("NEO4J_URI")      # e.g., bolt://localhost:7687 or neo4j+s://<aurahost>
NEO4J_USER = os.getenv("NEO4J_USER")    # e.g., neo4j
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

if not NEO4J_URI or not NEO4J_USER or not NEO4J_PASSWORD:
    logger.warning("One or more Neo4j credentials are missing in environment variables. "
                   "Set NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD in your .env file.")

# ---------------------------
# File system layout constants
# ---------------------------
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
PLOTS_DIR = DATA_DIR / "plots"
SRC_DIR = PROJECT_ROOT / "src"

# Create folders if they don't exist
for p in (DATA_DIR, ARTIFACTS_DIR, PLOTS_DIR):
    if not p.exists():
        p.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {p}")

# Useful file paths
DATA_PATHS = {
    "data_structure": DATA_DIR / "Data_Structure.csv",
    "intro_computers": DATA_DIR / "Introduction_to_Computers_and_Research.csv",
    "irrelevant": DATA_DIR / "Irrelevant_Questions.csv",
    "videos_raw": DATA_DIR / "videos_raw.json",
    "articles_raw": DATA_DIR / "articles_raw.json",
    "combined_content": DATA_DIR / "combined_content.csv",
    "emb_q": ARTIFACTS_DIR / "embeddings_questions.pt",
    "emb_r": ARTIFACTS_DIR / "embeddings_resources.pt",
    "resource_meta": ARTIFACTS_DIR / "resource_meta.json"
}

# ---------------------------
# Neo4j driver lifecycle helpers
# ---------------------------
_driver = None

def get_driver():
    """
    Initialize and return a global Neo4j driver.
    If credentials are missing, returns None (the rest of the pipeline should handle this).
    """
    global _driver
    if _driver is not None:
        return _driver

    if not (NEO4J_URI and NEO4J_USER and NEO4J_PASSWORD):
        logger.warning("Neo4j credentials are incomplete. get_driver() will return None.")
        return None

    try:
        _driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=basic_auth(NEO4J_USER, NEO4J_PASSWORD),
            max_connection_lifetime=60 * 60 * 4  # 4 hours
        )
        # Quick validation (optional): run a trivial statement to check connectivity
        with _driver.session() as session:
            res = session.run("RETURN 1 AS ok")
            _ = res.single()["ok"]
        logger.info("Connected to Neo4j successfully.")
        return _driver
    except Exception as e:
        logger.exception(f"Failed to connect to Neo4j: {e}")
        _driver = None
        return None

def close_driver():
    """Close the global Neo4j driver if it exists."""
    global _driver
    try:
        if _driver:
            _driver.close()
            logger.info("Closed Neo4j driver.")
    except Exception as e:
        logger.warning(f"Error closing Neo4j driver: {e}")
    finally:
        _driver = None

# ---------------------------
# NLTK resources
# ---------------------------
# Download minimal resources required for tokenization & stopwords.
# Safe to run even if already present.
def ensure_nltk_resources():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        logger.info("Downloading nltk punkt...")
        nltk.download('punkt')

    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        logger.info("Downloading nltk stopwords...")
        nltk.download('stopwords')

# Call once on import to ensure tokens are available
ensure_nltk_resources()

# ---------------------------
# Small helper to quickly test connection when running directly
# ---------------------------
if __name__ == "__main__":
    logger.info("Running quick setup check...")
    d = get_driver()
    if d:
        logger.info("Neo4j driver ready.")
        close_driver()
    else:
        logger.warning("Neo4j driver not ready. Check .env and network connectivity.")
    logger.info(f"Data directory: {DATA_DIR}")
    logger.info(f"Artifacts directory: {ARTIFACTS_DIR}")
