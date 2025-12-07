# src/check_resources.py (FIXED VERSION)

import os
from pathlib import Path
from neo4j import GraphDatabase
from dotenv import load_dotenv
import json

# ----------------------------
# Setup
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

def safe_query(session, query, params=None):
    """Run query safely and handle errors."""
    try:
        result = session.run(query, params or {})
        records = list(result)
        return records
    except Exception as e:
        print(f"   ❌ Query error: {e}")
        return []

def check_neo4j_resources():
    """Check what resources are actually in Neo4j."""
    print("=" * 60)
    print("🔍 CHECKING NEO4J RESOURCES")
    print("=" * 60)
    
    with driver.session() as session:
        # Simple counts
        print("\n📊 BASIC COUNTS:")
        print("-" * 40)
        
        counts = {
            "Topics": "MATCH (t:Topic) RETURN count(t)",
            "Questions": "MATCH (q:Question) RETURN count(q)",
            "Videos": "MATCH (v:Video) RETURN count(v)",
            "Articles": "MATCH (a:Article) RETURN count(a)",
            "Topics with Resources": """
                MATCH (t:Topic)-[:HAS_RESOURCE]->()
                RETURN count(DISTINCT t) as count
            """,
            "Total Resource Links": """
                MATCH ()-[:HAS_RESOURCE]->()
                RETURN count(*) as count
            """
        }
        
        for name, query in counts.items():
            records = safe_query(session, query)
            if records:
                count = records[0][0]  # Get first value
                print(f"   {name}: {count}")
        
        # Sample resources
        print("\n📊 SAMPLE RESOURCES (first 10):")
        print("-" * 40)
        
        sample_query = """
        MATCH (t:Topic)-[:HAS_RESOURCE]->(r)
        RETURN t.name AS topic, 
               labels(r)[0] AS type,
               r.title AS title,
               r.url AS url
        LIMIT 10
        """
        
        records = safe_query(session, sample_query)
        for rec in records:
            print(f"   📍 {rec['topic']}")
            print(f"     {rec['type']}: {rec['title'][:60]}...")
            print(f"     🔗 {rec['url'][:60]}...")
            print()
        
        # Check specific topics
        print("\n📊 RESOURCES FOR COMMON TOPICS:")
        print("-" * 40)
        
        common_topics = ["Linked List", "Stack", "Queue", "Tree", "Algorithm"]
        
        for topic in common_topics:
            query = """
            MATCH (t:Topic {name: $topic})-[:HAS_RESOURCE]->(r)
            RETURN count(r) as resource_count
            """
            records = safe_query(session, query, {"topic": topic})
            if records:
                count = records[0][0]
                if count > 0:
                    print(f"   ✅ {topic}: {count} resources")
                else:
                    # Check if topic exists
                    exists_query = "MATCH (t:Topic {name: $topic}) RETURN count(t) > 0 as exists"
                    exists_rec = safe_query(session, exists_query, {"topic": topic})
                    if exists_rec and exists_rec[0][0]:
                        print(f"   ⚠️  {topic}: Exists but has 0 resources")
                    else:
                        print(f"   ❌ {topic}: Not found in graph")

def check_json_files():
    """Check what resources are in the JSON files."""
    print("\n" + "=" * 60)
    print("📄 CHECKING JSON FILES")
    print("=" * 60)
    
    data_dir = PROJECT_ROOT / "data"
    raw_dir = data_dir / "raw"
    
    videos_json = raw_dir / "videos_raw.json"
    articles_json = raw_dir / "articles_raw.json"
    
    if videos_json.exists():
        with open(videos_json, 'r', encoding='utf-8') as f:
            videos = json.load(f)
        print(f"\n📹 Videos JSON:")
        print(f"   File: {videos_json}")
        print(f"   Total videos: {len(videos)}")
        
        # Count by topic
        topic_counts = {}
        for v in videos:
            topic = v.get('query', 'Unknown')
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
        
        print(f"   Unique topics: {len(topic_counts)}")
        print("   Top 5 topics with videos:")
        for topic, count in sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"     - {topic}: {count} videos")
    
    if articles_json.exists():
        with open(articles_json, 'r', encoding='utf-8') as f:
            articles = json.load(f)
        print(f"\n📄 Articles JSON:")
        print(f"   File: {articles_json}")
        print(f"   Total articles: {len(articles)}")
        
        # Count by topic
        topic_counts = {}
        for a in articles:
            topic = a.get('query', 'Unknown')
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
        
        print(f"   Unique topics: {len(topic_counts)}")
        print("   Top 5 topics with articles:")
        for topic, count in sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"     - {topic}: {count} articles")

def compare_topic_names():
    """Compare topic names between questions and resources."""
    print("\n" + "=" * 60)
    print("🔗 COMPARING TOPIC NAMES")
    print("=" * 60)
    
    with driver.session() as session:
        # Get all topic names from questions
        query = """
        MATCH (t:Topic)-[:HAS_QUESTION]->()
        RETURN DISTINCT t.name as topic
        ORDER BY topic
        """
        
        question_topics = [rec[0] for rec in safe_query(session, query)]
        print(f"📚 Topics with questions: {len(question_topics)}")
        print("   Sample:", ", ".join(question_topics[:10]))
        
        # Get topics with resources
        query = """
        MATCH (t:Topic)-[:HAS_RESOURCE]->()
        RETURN DISTINCT t.name as topic
        ORDER BY topic
        """
        
        resource_topics = [rec[0] for rec in safe_query(session, query)]
        print(f"\n🔗 Topics with resources: {len(resource_topics)}")
        print("   Sample:", ", ".join(resource_topics[:10]))
        
        # Find mismatches
        print(f"\n🔍 ANALYSIS:")
        topics_with_both = set(question_topics) & set(resource_topics)
        print(f"   Topics with BOTH questions and resources: {len(topics_with_both)}")
        
        topics_questions_only = set(question_topics) - set(resource_topics)
        print(f"   Topics with ONLY questions (no resources): {len(topics_questions_only)}")
        if topics_questions_only:
            print("   Sample:", ", ".join(list(topics_questions_only)[:5]))
        
        topics_resources_only = set(resource_topics) - set(question_topics)
        print(f"   Topics with ONLY resources (no questions): {len(topics_resources_only)}")
        if topics_resources_only:
            print("   Sample:", ", ".join(list(topics_resources_only)[:5]))

if __name__ == "__main__":
    print("🧰 RESOURCE DIAGNOSTIC TOOL")
    print("=" * 60)
    
    # Run all checks
    check_neo4j_resources()
    check_json_files()
    compare_topic_names()
    
    driver.close()
    
    print("\n" + "=" * 60)
    print("💡 INSIGHTS:")
    print("1. If topics don't match, resources won't be linked")
    print("2. Check if your search queries match Neo4j topic names")
    print("3. You might need to reload resources with correct topic names")
    print("=" * 60)