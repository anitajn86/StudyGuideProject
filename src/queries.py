"""
Predefined Cypher queries for analyzing and querying the Knowledge Graph
"""

# ----------------------------
# Node counts
# ----------------------------
COUNT_NODES = {
    "topics": "MATCH (t:Topic) RETURN count(t) AS total_topics",
    "questions": "MATCH (q:Question) RETURN count(q) AS total_questions",
    "questions_with_embeddings": "MATCH (q:Question) WHERE q.embedding IS NOT NULL RETURN count(q) AS questions_with_embeddings",
    "videos": "MATCH (v:Video) RETURN count(v) AS total_videos",
    "articles": "MATCH (a:Article) RETURN count(a) AS total_articles",
    "all_nodes": "MATCH (n) RETURN count(n) AS total_nodes"
}

# ----------------------------
# Relationship counts
# ----------------------------
COUNT_RELATIONS = {
    "has_question": "MATCH (:Topic)-[r:HAS_QUESTION]->(:Question) RETURN count(r) AS total_has_question",
    "has_resource": "MATCH (:Topic)-[r:HAS_RESOURCE]->() RETURN count(r) AS total_has_resource",
    "has_video": "MATCH (:Topic)-[r:HAS_RESOURCE]->(:Video) RETURN count(r) AS total_has_video",
    "has_article": "MATCH (:Topic)-[r:HAS_RESOURCE]->(:Article) RETURN count(r) AS total_has_article",
    "all_relationships": "MATCH ()-[r]->() RETURN count(r) AS total_relationships"
}

# ----------------------------
# Graph Statistics
# ----------------------------
GRAPH_STATS = {
    "topics_by_question_count": """
        MATCH (t:Topic)-[:HAS_QUESTION]->(q:Question)
        RETURN t.name AS topic, count(q) AS question_count
        ORDER BY question_count DESC
        LIMIT 20
    """,
    
    "topics_by_resource_count": """
        MATCH (t:Topic)-[:HAS_RESOURCE]->(r)
        RETURN t.name AS topic, count(r) AS resource_count
        ORDER BY resource_count DESC
        LIMIT 20
    """,
    
    "questions_by_score": """
        MATCH (q:Question)
        WHERE q.score IS NOT NULL
        RETURN q.text AS question, q.score AS score
        ORDER BY score DESC
        LIMIT 20
    """,
    
    "average_score_per_topic": """
        MATCH (t:Topic)-[:HAS_QUESTION]->(q:Question)
        WHERE q.score IS NOT NULL
        RETURN t.name AS topic, avg(q.score) AS avg_score, count(q) AS question_count
        ORDER BY avg_score DESC
    """,
    
    "resource_types_distribution": """
        MATCH (r)
        WHERE labels(r) = ['Video'] OR labels(r) = ['Article']
        RETURN 
            CASE 
                WHEN labels(r) = ['Video'] THEN 'Video'
                WHEN labels(r) = ['Article'] THEN 'Article'
            END AS resource_type,
            count(*) AS count
        ORDER BY count DESC
    """
}

# ----------------------------
# Search Queries
# ----------------------------
SEARCH_QUERIES = {
    # Find questions by keyword in text
    "questions_by_keyword": """
        MATCH (q:Question)
        WHERE toLower(q.text) CONTAINS toLower($keyword) 
           OR toLower(q.clean_text) CONTAINS toLower($keyword)
        RETURN q.text AS question, q.score AS score, q.clean_text AS clean_text
        ORDER BY q.score DESC NULLS LAST
        LIMIT $limit
    """,
    
    # Find topics by keyword
    "topics_by_keyword": """
        MATCH (t:Topic)
        WHERE toLower(t.name) CONTAINS toLower($keyword)
        RETURN t.name AS topic, 
               size([(t)-[:HAS_QUESTION]->(q) | q]) AS question_count,
               size([(t)-[:HAS_RESOURCE]->(r) | r]) AS resource_count
        ORDER BY question_count DESC
        LIMIT $limit
    """,
    
    # Get all questions for a topic
    "questions_for_topic": """
        MATCH (t:Topic {name: $topic_name})-[:HAS_QUESTION]->(q:Question)
        RETURN q.text AS question, q.score AS score, q.clean_text AS clean_text
        ORDER BY q.score DESC NULLS LAST
    """,
    
    # Get all resources for a topic
    "resources_for_topic": """
        MATCH (t:Topic {name: $topic_name})-[:HAS_RESOURCE]->(r)
        RETURN 
            labels(r)[0] AS type,
            r.title AS title,
            r.url AS url,
            CASE 
                WHEN labels(r) = ['Video'] THEN r.channel
                WHEN labels(r) = ['Article'] THEN r.snippet
                ELSE ''
            END AS details,
            CASE 
                WHEN labels(r) = ['Video'] THEN r.publish_time
                ELSE r.created_at
            END AS timestamp
        ORDER BY timestamp DESC
    """,
    
    # Semantic search using stored embeddings (if vector search is enabled)
    "semantic_search_questions": """
        MATCH (q:Question)
        WHERE q.embedding IS NOT NULL
        WITH q, gds.similarity.cosine(q.embedding, $query_embedding) AS similarity
        WHERE similarity > $threshold
        RETURN q.text AS question, q.clean_text AS clean_text, similarity
        ORDER BY similarity DESC
        LIMIT $limit
    """,
    
    # Find topics with most resources
    "topics_with_most_resources": """
        MATCH (t:Topic)-[:HAS_RESOURCE]->(r)
        RETURN t.name AS topic, 
               count(r) AS resource_count,
               sum(CASE WHEN labels(r) = ['Video'] THEN 1 ELSE 0 END) AS video_count,
               sum(CASE WHEN labels(r) = ['Article'] THEN 1 ELSE 0 END) AS article_count
        ORDER BY resource_count DESC
        LIMIT $limit
    """
}

# ----------------------------
# Graph Analysis Queries
# ----------------------------
ANALYSIS_QUERIES = {
    "graph_density": """
        MATCH (n)
        WITH count(n) AS nodeCount
        MATCH ()-[r]->()
        WITH nodeCount, count(r) AS relCount
        RETURN nodeCount, relCount, 
               toFloat(relCount) / (nodeCount * (nodeCount - 1)) AS graphDensity
    """,
    
    "degree_distribution": """
        MATCH (t:Topic)
        OPTIONAL MATCH (t)-[:HAS_QUESTION]->(q:Question)
        OPTIONAL MATCH (t)-[:HAS_RESOURCE]->(r)
        RETURN t.name AS topic,
               count(DISTINCT q) AS question_degree,
               count(DISTINCT r) AS resource_degree,
               count(DISTINCT q) + count(DISTINCT r) AS total_degree
        ORDER BY total_degree DESC
    """,
    
    "orphan_nodes": """
        MATCH (n)
        WHERE NOT (n)--()
        RETURN labels(n)[0] AS node_type, count(n) AS count
        UNION ALL
        MATCH (n)
        WHERE NOT ()-->(n) AND NOT (n)-->()
        RETURN 'Completely isolated' AS node_type, count(n) AS count
    """,
    
    "relationship_types_distribution": """
        MATCH ()-[r]->()
        RETURN type(r) AS relationship_type, count(r) AS count
        ORDER BY count DESC
    """
}

# ----------------------------
# Sample queries for UI/demo
# ----------------------------
SAMPLE_QUERIES = {
    "sample_questions_per_topic": """
        MATCH (t:Topic)-[:HAS_QUESTION]->(q:Question)
        WITH t, collect(q)[0..5] AS sample_questions
        RETURN t.name AS topic, 
               [q IN sample_questions | {text: q.text, score: q.score}] AS questions
        ORDER BY size(sample_questions) DESC
        LIMIT 10
    """,
    
    "sample_resources": """
        MATCH (t:Topic)-[:HAS_RESOURCE]->(r)
        WITH t, collect(r)[0..3] AS sample_resources
        RETURN t.name AS topic,
               [r IN sample_resources | {
                   type: labels(r)[0],
                   title: r.title,
                   url: r.url
               }] AS resources
        WHERE size(sample_resources) > 0
        LIMIT 10
    """,
    
    "top_rated_questions": """
        MATCH (q:Question)
        WHERE q.score IS NOT NULL
        RETURN q.text AS question, q.score AS score
        ORDER BY q.score DESC
        LIMIT 10
    """,
    
    "most_connected_topics": """
        MATCH (t:Topic)
        OPTIONAL MATCH (t)-[:HAS_QUESTION]->(q:Question)
        OPTIONAL MATCH (t)-[:HAS_RESOURCE]->(r)
        WITH t, count(DISTINCT q) + count(DISTINCT r) AS connection_count
        RETURN t.name AS topic, connection_count
        ORDER BY connection_count DESC
        LIMIT 10
    """
}

# ----------------------------
# Utility functions
# ----------------------------
def get_all_queries():
    """Return all queries organized by category."""
    return {
        "counts": COUNT_NODES,
        "relationships": COUNT_RELATIONS,
        "stats": GRAPH_STATS,
        "search": SEARCH_QUERIES,
        "analysis": ANALYSIS_QUERIES,
        "samples": SAMPLE_QUERIES
    }

def get_query(name, category=None):
    """
    Get a specific query by name.
    
    Args:
        name: The query name
        category: Optional category to search in (counts, stats, search, etc.)
    
    Returns:
        The Cypher query string
    """
    if category:
        categories = {
            "counts": COUNT_NODES,
            "relationships": COUNT_RELATIONS,
            "stats": GRAPH_STATS,
            "search": SEARCH_QUERIES,
            "analysis": ANALYSIS_QUERIES,
            "samples": SAMPLE_QUERIES
        }
        if category in categories and name in categories[category]:
            return categories[category][name]
    
    # Search in all categories
    for query_dict in [COUNT_NODES, COUNT_RELATIONS, GRAPH_STATS, 
                      SEARCH_QUERIES, ANALYSIS_QUERIES, SAMPLE_QUERIES]:
        if name in query_dict:
            return query_dict[name]
    
    raise KeyError(f"Query '{name}' not found")

def get_available_queries():
    """Return a list of all available query names."""
    queries = {}
    queries.update(COUNT_NODES)
    queries.update(COUNT_RELATIONS)
    queries.update(GRAPH_STATS)
    queries.update(SEARCH_QUERIES)
    queries.update(ANALYSIS_QUERIES)
    queries.update(SAMPLE_QUERIES)
    return list(queries.keys())

# ----------------------------
# Test/validation queries
# ----------------------------
VALIDATION_QUERIES = {
    "check_duplicate_questions": """
        MATCH (q:Question)
        WITH q.text AS text, collect(q) AS nodes
        WHERE size(nodes) > 1
        RETURN text, size(nodes) AS duplicate_count
        ORDER BY duplicate_count DESC
        LIMIT 10
    """,
    
    "check_duplicate_resources": """
        MATCH (r)
        WHERE labels(r) = ['Video'] OR labels(r) = ['Article']
        WITH r.url AS url, collect(r) AS nodes
        WHERE size(nodes) > 1
        RETURN url, size(nodes) AS duplicate_count
        ORDER BY duplicate_count DESC
        LIMIT 10
    """,
    
    "check_missing_embeddings": """
        MATCH (q:Question)
        RETURN 
            count(q) AS total_questions,
            sum(CASE WHEN q.embedding IS NULL THEN 1 ELSE 0 END) AS missing_embeddings,
            toFloat(sum(CASE WHEN q.embedding IS NULL THEN 1 ELSE 0 END)) / count(q) * 100 AS missing_percentage
    """,
    
    "check_data_quality": """
        RETURN {
            topics_without_questions: size([(t:Topic) WHERE NOT (t)-[:HAS_QUESTION]->() | t]),
            topics_without_resources: size([(t:Topic) WHERE NOT (t)-[:HAS_RESOURCE]->() | t]),
            questions_without_score: size([(q:Question) WHERE q.score IS NULL | q]),
            resources_without_title: size([(r) WHERE (r:Video OR r:Article) AND r.title IS NULL | r])
        } AS quality_metrics
    """
}

if __name__ == "__main__":
    # Print available queries when run directly
    print("📋 Available query categories:")
    for category, queries in get_all_queries().items():
        print(f"\n{category.upper()} ({len(queries)} queries):")
        for query_name in queries.keys():
            print(f"  • {query_name}")
    
    print(f"\n📊 Total queries available: {len(get_available_queries())}")