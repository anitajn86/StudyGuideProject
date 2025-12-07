# src/search_resources.py

import os
import json
import time
import pandas as pd
from typing import List, Dict
from googleapiclient.discovery import build
from dotenv import load_dotenv

# Try to import serpapi with proper structure
try:
    from serpapi import GoogleSearch
    SERPAPI_AVAILABLE = True
except ImportError:
    try:
        from serpapi.google_search import GoogleSearch
        SERPAPI_AVAILABLE = True
    except ImportError:
        print("⚠️ serpapi not available. Install with: pip install google-search-results")
        SERPAPI_AVAILABLE = False

# ----------------------------
# Project paths
# ----------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
COMBINED_CSV = os.path.join(PROJECT_ROOT, "data", "combined_content.csv")
VIDEOS_PATH = os.path.join(RAW_DIR, "videos_raw.json")
ARTICLES_PATH = os.path.join(RAW_DIR, "articles_raw.json")

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")


# ----------------------------
# Ensure directories exist
# ----------------------------
def ensure_raw_dir():
    if not os.path.exists(RAW_DIR):
        os.makedirs(RAW_DIR)
        print(f"📁 Created directory: {RAW_DIR}")


# ----------------------------
# YouTube search function
# ----------------------------
def search_youtube_videos(query: str, max_results: int = 10) -> List[Dict]:
    if not YOUTUBE_API_KEY:
        print("❌ YOUTUBE_API_KEY not found in environment variables.")
        return []

    youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

    try:
        request = youtube.search().list(
            q=query,
            part="snippet",
            maxResults=max_results,
            type="video"
        )
        response = request.execute()

        videos = []
        for item in response.get("items", []):
            videos.append({
                "query": query,
                "title": item["snippet"]["title"],
                "url": f"https://www.youtube.com/watch?v={item['id']['videoId']}",
                "channel": item["snippet"]["channelTitle"],
                "publish_time": item["snippet"]["publishedAt"]
            })
        return videos
    except Exception as e:
        print(f"❌ Error fetching YouTube for '{query}': {e}")
        return []


# ----------------------------
# SerpAPI search function
# ----------------------------
def search_articles(query: str, max_results: int = 20, delay: float = 1.0) -> List[Dict]:
    if not SERPAPI_KEY:
        print("❌ SERPAPI_KEY not found in environment variables.")
        return []
    
    if not SERPAPI_AVAILABLE:
        print("❌ serpapi package not installed. Install with: pip install google-search-results")
        return []

    try:
        search = GoogleSearch({
            "q": query,
            "engine": "google",
            "num": max_results,
            "api_key": SERPAPI_KEY
        })
        results = search.get_dict()
        organic_results = results.get("organic_results", [])

        articles = []
        for item in organic_results:
            articles.append({
                "query": query,
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", "")
            })

        time.sleep(delay)
        return articles
    except Exception as e:
        print(f"❌ Error fetching articles for '{query}': {e}")
        return []


# ----------------------------
# Main search function
# ----------------------------
def search_resources(topics: List[str], yt_results: int = 10, article_results: int = 20):
    ensure_raw_dir()

    all_videos = []
    all_articles = []

    for topic in topics:
        print(f"\n🔍 Searching online for topic: {topic}")

        videos = search_youtube_videos(topic, max_results=yt_results)
        all_videos.extend(videos)

        articles = search_articles(topic, max_results=article_results)
        all_articles.extend(articles)

    # Save JSON
    with open(VIDEOS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_videos, f, indent=2, ensure_ascii=False)
        print(f"📄 Saved YouTube results → {VIDEOS_PATH}")

    with open(ARTICLES_PATH, "w", encoding="utf-8") as f:
        json.dump(all_articles, f, indent=2, ensure_ascii=False)
        print(f"📄 Saved articles results → {ARTICLES_PATH}")

    return all_videos, all_articles


# ----------------------------
# Run full search on all topics
# ----------------------------
if __name__ == "__main__":
    if not os.path.exists(COMBINED_CSV):
        print(f"❌ File not found: {COMBINED_CSV}")
        exit(1)

    df = pd.read_csv(COMBINED_CSV)
    topics = df["Topic"].dropna().unique().tolist()
    print(f"🔹 Found {len(topics)} unique topics in CSV")

    videos, articles = search_resources(topics, yt_results=5, article_results=10)

    print(f"\nTotal videos found: {len(videos)}")
    print(f"Total articles found: {len(articles)}")