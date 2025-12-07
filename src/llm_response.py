import json
from gpt4all import GPT4All
from src.semantic_search import SemanticSearcher
import threading
import time
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ----------------------------
# SMALL MODEL 
# ----------------------------
SMALL_MODEL = "orca-mini-3b-gguf2-q4_0.gguf"

# ----------------------------
# LLM Manager
# ----------------------------
class LLMManager:
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        print("📥 Loading language model...")
        try:
            self.llm = GPT4All(SMALL_MODEL, allow_download=True, verbose=False)
            print(f"✅ Model loaded: {SMALL_MODEL}")
        except Exception as e:
            print(f"❌ Model error: {e}")
            raise
    
    def get_llm(self):
        return self.llm

# ----------------------------
# GUARANTEED RESOURCE FINDER
# ----------------------------
class GuaranteedResourceFinder:
    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[1]
        self.data_dir = self.project_root / "data"
        self.raw_dir = self.data_dir / "raw"
        
        # Load ALL resources
        self.all_videos = self._load_videos()
        self.all_articles = self._load_articles()
        
        print(f"📹 Videos: {len(self.all_videos)}")
        print(f"📄 Articles: {len(self.all_articles)}")
    
    def _load_videos(self):
        """Load all videos."""
        videos = []
        videos_path = self.raw_dir / "videos_raw.json"
        if videos_path.exists():
            with open(videos_path, 'r', encoding='utf-8') as f:
                videos = json.load(f)
        return videos
    
    def _load_articles(self):
        """Load all articles."""
        articles = []
        articles_path = self.raw_dir / "articles_raw.json"
        if articles_path.exists():
            with open(articles_path, 'r', encoding='utf-8') as f:
                articles = json.load(f)
        return articles
    
    def find_guaranteed_resources(self, search_topic, min_videos=2, min_articles=2):
        """
        GUARANTEE both videos AND articles for any topic.
        Uses keyword matching to find relevant resources.
        """
        search_topic_lower = search_topic.lower()
        
        # Extract keywords from search topic
        keywords = self._extract_keywords(search_topic)
        print(f"   🔑 Keywords: {keywords}")
        
        # Find matching videos
        matched_videos = []
        for video in self.all_videos:
            video_topic = video.get('query', '').lower()
            video_title = video.get('title', '').lower()
            
            # Check if topic matches
            topic_match = any(keyword in video_topic for keyword in keywords)
            title_match = any(keyword in video_title for keyword in keywords)
            
            if topic_match or title_match:
                matched_videos.append({
                    'type': 'Video',
                    'title': video.get('title', ''),
                    'url': video.get('url', ''),
                    'channel': video.get('channel', ''),
                    'topic': video.get('query', '')
                })
        
        # Find matching articles
        matched_articles = []
        for article in self.all_articles:
            article_topic = article.get('query', '').lower()
            article_title = article.get('title', '').lower()
            article_snippet = article.get('snippet', '').lower()
            
            # Check if topic matches
            topic_match = any(keyword in article_topic for keyword in keywords)
            title_match = any(keyword in article_title for keyword in keywords)
            snippet_match = any(keyword in article_snippet for keyword in keywords)
            
            if topic_match or title_match or snippet_match:
                matched_articles.append({
                    'type': 'Article',
                    'title': article.get('title', ''),
                    'url': article.get('url', ''),
                    'snippet': article.get('snippet', '')[:100],
                    'topic': article.get('query', '')
                })
        
        # Ensure minimum counts
        if len(matched_videos) < min_videos:
            # Add top videos from any topic
            matched_videos.extend(self._get_top_videos(min_videos - len(matched_videos)))
        
        if len(matched_articles) < min_articles:
            # Add top articles from any topic
            matched_articles.extend(self._get_top_articles(min_articles - len(matched_articles)))
        
        # Remove duplicates by URL
        all_resources = matched_videos + matched_articles
        unique_resources = []
        seen_urls = set()
        
        for resource in all_resources:
            if resource['url'] not in seen_urls:
                seen_urls.add(resource['url'])
                unique_resources.append(resource)
        
        print(f"   📹 Videos matched: {len(matched_videos)}")
        print(f"   📄 Articles matched: {len(matched_articles)}")
        print(f"   📦 Total unique: {len(unique_resources)}")
        
        return unique_resources[:10]  # Return up to 10 resources
    
    def _extract_keywords(self, topic):
        """Extract relevant keywords from topic."""
        topic_lower = topic.lower()
        
        # Common data structure keywords
        data_structure_keywords = [
            'linked list', 'linkedlist', 'list',
            'stack', 'stacks',
            'queue', 'queues',
            'tree', 'binary tree', 'bst', 'binary search tree',
            'graph', 'graphs',
            'hash', 'hashing', 'hash table',
            'array', 'arrays',
            'heap', 'heaps',
            'trie', 'tries',
            'matrix', 'matrices'
        ]
        
        # Algorithm keywords
        algorithm_keywords = [
            'sort', 'sorting', 'bubble sort', 'quick sort', 'merge sort',
            'search', 'searching', 'binary search', 'linear search',
            'traversal', 'dfs', 'bfs', 'depth first', 'breadth first',
            'recursion', 'recursive',
            'dynamic programming', 'dp',
            'greedy', 'greedy algorithm',
            'backtracking'
        ]
        
        # Check for data structure keywords
        keywords = []
        for keyword in data_structure_keywords:
            if keyword in topic_lower:
                keywords.append(keyword)
                # Add related terms
                if keyword == 'linked list':
                    keywords.extend(['singly', 'doubly', 'circular'])
                elif keyword == 'tree':
                    keywords.extend(['node', 'leaf', 'root', 'parent', 'child'])
        
        # Check for algorithm keywords
        for keyword in algorithm_keywords:
            if keyword in topic_lower:
                keywords.append(keyword)
        
        # Add individual words if no specific keywords found
        if not keywords:
            words = topic_lower.split()
            keywords.extend([w for w in words if len(w) > 3])  # Only meaningful words
        
        # Ensure we have at least 2 keywords
        if len(keywords) < 2:
            keywords.append('data structure')
            keywords.append('programming')
        
        return list(set(keywords))  # Remove duplicates
    
    def _get_top_videos(self, count):
        """Get top videos by quality (has channel, good title)."""
        sorted_videos = sorted(self.all_videos, 
                              key=lambda x: len(x.get('channel', '')) > 0, 
                              reverse=True)
        
        return [{
            'type': 'Video',
            'title': v.get('title', ''),
            'url': v.get('url', ''),
            'channel': v.get('channel', ''),
            'topic': v.get('query', '')
        } for v in sorted_videos[:count]]
    
    def _get_top_articles(self, count):
        """Get top articles by quality (has snippet, good title)."""
        sorted_articles = sorted(self.all_articles,
                                key=lambda x: len(x.get('snippet', '')) > 50,
                                reverse=True)
        
        return [{
            'type': 'Article',
            'title': a.get('title', ''),
            'url': a.get('url', ''),
            'snippet': a.get('snippet', '')[:100],
            'topic': a.get('query', '')
        } for a in sorted_articles[:count]]

# ----------------------------
# FINAL WORKING RAG SYSTEM
# ----------------------------
class FinalRAGSystem:
    def __init__(self):
        print("=" * 60)
        print("🎯 FINAL RAG SYSTEM - GUARANTEED RESOURCES")
        print("=" * 60)
        
        # Initialize components
        print("\n📥 Initializing components...")
        self.llm_manager = LLMManager()
        self.llm = self.llm_manager.get_llm()
        
        # Try to initialize semantic searcher, but continue if it fails
        try:
            self.searcher = SemanticSearcher(verbose=False, use_cache=True)
            print("✅ Semantic search initialized")
        except Exception as e:
            print(f"⚠️  Semantic search warning: {e}")
            print("⚠️  Continuing with keyword-based resource matching only")
            self.searcher = None
            
        self.resource_finder = GuaranteedResourceFinder()
        
        print("\n" + "=" * 60)
        print("✅ SYSTEM READY - Will include BOTH videos AND articles!")
        print("=" * 60)
    
    def get_complete_answer(self, query, verbose=True):
        """Get answer with guaranteed videos AND articles."""
        if verbose:
            print(f"\n🎯 Processing: '{query}'")
            print("-" * 40)
        
        # 1. Search in knowledge graph (if available)
        topic = query
        content = f"Information about {query} from general knowledge."
        
        if self.searcher:
            search_start = time.time()
            try:
                results = self.searcher.search(query, top_k=3, include_resources=False)
                search_time = time.time() - search_start
                
                if results:
                    # Get best result
                    best_result = results[0]
                    topic = best_result['topic']
                    content = best_result['clean_text']
                    relevance = best_result.get('score_cosine', 0)
                    
                    if verbose:
                        print(f"   📚 Knowledge Graph: {topic} ({relevance:.0%} relevant)")
                        print(f"   ⏱️  Search time: {search_time:.1f}s")
                else:
                    if verbose:
                        print(f"   📚 Knowledge Graph: No specific match found, using query as topic")
            except Exception as e:
                if verbose:
                    print(f"   ⚠️  Search error: {e}, using fallback")
        else:
            if verbose:
                print(f"   📚 Using keyword-based matching only")
        
        # 2. Get GUARANTEED resources (both videos AND articles)
        if verbose:
            print("   🔍 Finding learning resources...")
        resource_start = time.time()
        resources = self.resource_finder.find_guaranteed_resources(
            topic, 
            min_videos=2,
            min_articles=2
        )
        resource_time = time.time() - resource_start
        
        # Count resource types
        video_count = sum(1 for r in resources if r['type'] == 'Video')
        article_count = sum(1 for r in resources if r['type'] == 'Article')
        
        if verbose:
            print(f"   ✅ Resources found: {video_count} videos, {article_count} articles")
            print(f"   ⏱️  Resource search: {resource_time:.1f}s")
        
        # 3. Build prompt
        prompt = self._build_complete_prompt(query, topic, content, resources)
        
        # 4. Generate answer
        if verbose:
            print("   🤖 Generating comprehensive answer...")
        gen_start = time.time()
        
        try:
            answer = self.llm.generate(
                prompt,
                max_tokens=500,
                temp=0.3,
            )
            gen_time = time.time() - gen_start
            
            if verbose:
                print(f"   ✅ Generated in {gen_time:.1f}s")
            
            # Format final answer with categorized resources
            final_answer = answer.strip()
            final_answer += self._format_resources_section(resources)
            
            return final_answer
            
        except Exception as e:
            if verbose:
                print(f"   ❌ Generation error: {e}")
            # Fallback with categorized resources
            return self._create_fallback_answer(topic, content, resources)
    
    def _build_complete_prompt(self, query, topic, content, resources):
        """Build prompt with content and categorized resources."""
        # Truncate content
        if len(content) > 400:
            content = content[:400] + "..."
        
        # Categorize resources in prompt
        video_resources = [r for r in resources if r['type'] == 'Video'][:3]
        article_resources = [r for r in resources if r['type'] == 'Article'][:3]
        
        resources_text = "\n\n🎬 **AVAILABLE VIDEO TUTORIALS:**\n"
        for i, r in enumerate(video_resources[:3], 1):
            resources_text += f"{i}. {r['title']}\n"
        
        resources_text += "\n📚 **AVAILABLE ARTICLES & READING MATERIALS:**\n"
        for i, r in enumerate(article_resources[:3], 1):
            resources_text += f"{i}. {r['title']}\n"
            if r.get('snippet'):
                resources_text += f"   Summary: {r['snippet']}\n"
        
        prompt = f"""You are an expert computer science tutor helping students understand data structures and algorithms.

STUDY MATERIAL CONTEXT:
Topic: {topic}
Key Information: {content}

ADDITIONAL LEARNING RESOURCES:
{resources_text}

STUDENT'S QUESTION: {query}

INSTRUCTIONS FOR YOUR ANSWER:
1. Provide a clear, comprehensive explanation of {query}
2. Structure your answer: Start with a simple definition, then explain key concepts
3. Mention that video tutorials and articles are available for deeper learning
4. Use examples if helpful
5. Keep it educational but conversational
6. Your answer should be 5-7 sentences long

IMPORTANT: Start your answer directly with the explanation, don't say "Answer:" or similar.

YOUR ANSWER:"""
        
        return prompt
    
    def _format_resources_section(self, resources):
        """Format resources section with categorized links."""
        video_resources = [r for r in resources if r['type'] == 'Video']
        article_resources = [r for r in resources if r['type'] == 'Article']
        
        resources_section = "\n\n---\n\n"  # <-- Use a simple separator line
        
        resources_section += "📚 **Learning Resources**\n\n"
        
        if video_resources:
            resources_section += "🎬 **Video Tutorials:**\n"
            for i, r in enumerate(video_resources[:3], 1):
                resources_section += f"\n{i}. **{r['title']}**\n"
                resources_section += f"   🔗 {r['url']}\n"
                if r.get('channel'):
                    resources_section += f"   👤 {r['channel']}\n"
        
        if article_resources:
            if video_resources:
                resources_section += "\n"
            resources_section += "📄 **Articles & Reading Materials:**\n"
            for i, r in enumerate(article_resources[:3], 1):
                resources_section += f"\n{i}. **{r['title']}**\n"
                resources_section += f"   🔗 {r['url']}\n"
                if r.get('snippet'):
                    resources_section += f"   📝 {r['snippet']}...\n"
        
        return resources_section
    
    def _create_fallback_answer(self, topic, content, resources):
        """Create fallback answer with resources."""
        answer = f"""**{topic}**

{content}

I've found some excellent learning resources to help you understand this concept better:"""
        
        answer += self._format_resources_section(resources)
        
        return answer

# ----------------------------
# TEST FUNCTION - COMMENT THIS OUT OR REMOVE
# ----------------------------
"""
def test_guaranteed_resources():
    # COMMENT OUT OR DELETE THIS ENTIRE FUNCTION
    print("🧪 TESTING GUARANTEED ARTICLES")
    print("=" * 60)
    
    rag_system = FinalRAGSystem()
    
    test_queries = [
        "binary search tree",
        "linked list",
        "stack data structure",
        "queue operations",
        "graph traversal"
    ]
    
    for query in test_queries:
        print(f"\n" + "=" * 50)
        print(f"❓ TEST: {query}")
        print("=" * 50)
        
        answer = rag_system.get_complete_answer(query)
        
        print("\n" + "=" * 50)
        print("📋 RESULT:")
        print(f"   Videos found: {'✅' if '📹' in answer else '❌'}")
        print(f"   Articles found: {'✅' if '📄' in answer else '❌'}")
        
        if '📄' in answer:
            lines = answer.split('\n')
            for i, line in enumerate(lines):
                if "📄" in line and "🔗" in lines[i+1]:
                    print(f"   Sample article: {line.strip()}")
                    print(f"   Article URL: {lines[i+1].strip()}")
                    break
        
        print("=" * 50)
    
    print("\n✅ FINAL TEST COMPLETE")
"""

# ----------------------------
# MAIN - SIMPLIFIED TO JUST RUN CHATBOT
# ----------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("🤖 STUDY GUIDE CHATBOT")
    print("=" * 60)
    
    # SKIP THE TEST - COMMENT THIS LINE OUT
    # test_guaranteed_resources()  # <-- COMMENT OR DELETE THIS LINE
    
    print("\n" + "=" * 60)
    print("💬 READY FOR QUESTIONS!")
    print("Type 'quit' to exit")
    print("=" * 60)
    
    # Initialize for chatbot
    rag_system = FinalRAGSystem()
    
    # Chat loop
    while True:
        print()
        user_input = input("📚 Your question: ").strip()
        
        if user_input.lower() in ["quit", "exit", "q"]:
            break
        
        if not user_input:
            continue
        
        answer = rag_system.get_complete_answer(user_input)
        
        print("\n" + "=" * 20)
        print("🤖 COMPLETE ANSWER:")
        print("=" * 20)
        print(answer)
        print("=" * 20)
    
    print("\n👋 Goodbye! Now you should see BOTH videos AND articles!")