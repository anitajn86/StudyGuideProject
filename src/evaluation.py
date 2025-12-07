# evaluation.py
import time
import json
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
from datetime import datetime

# Import your RAG system
from src.llm_response import FinalRAGSystem

class PerformanceEvaluator:
    def __init__(self):
        """Initialize the performance evaluator."""
        self.rag_system = FinalRAGSystem()
        self.results_dir = Path("evaluation_results")
        self.results_dir.mkdir(exist_ok=True)
        
        # Test queries for evaluation
        self.test_queries = [
            "What is a binary search tree?",
            "Explain linked lists and their types",
            "How do stacks work in programming?",
            "What are queues and their operations?",
            "Explain graph traversal algorithms",
            "What is dynamic programming?",
            "How does hash table work?",
            "Explain tree data structures",
            "What are sorting algorithms?",
            "How does recursion work?"
        ]
        
        # Ground truth keywords for each query (for relevance scoring)
        self.ground_truth_keywords = {
            "What is a binary search tree?": ["binary", "search", "tree", "bst", "node", "left", "right", "sorted"],
            "Explain linked lists and their types": ["linked", "list", "singly", "doubly", "circular", "node", "pointer"],
            "How do stacks work in programming?": ["stack", "lifo", "push", "pop", "top", "array", "linked", "list"],
            "What are queues and their operations?": ["queue", "fifo", "enqueue", "dequeue", "front", "rear", "circular"],
            "Explain graph traversal algorithms": ["graph", "traversal", "dfs", "bfs", "depth", "breadth", "adjacency"],
            "What is dynamic programming?": ["dynamic", "programming", "dp", "memoization", "tabulation", "optimization"],
            "How does hash table work?": ["hash", "table", "key", "value", "collision", "chaining", "probing"],
            "Explain tree data structures": ["tree", "binary", "avl", "red-black", "b-tree", "heap", "trie"],
            "What are sorting algorithms?": ["sorting", "bubble", "quick", "merge", "heap", "insertion", "selection"],
            "How does recursion work?": ["recursion", "base", "case", "recursive", "call", "stack", "factorial"]
        }
    
    def calculate_relevance_score(self, answer: str, query: str) -> float:
        """
        Calculate relevance score based on keyword overlap.
        Returns score between 0 and 1.
        """
        answer_lower = answer.lower()
        query_lower = query.lower()
        
        # Extract keywords from ground truth
        ground_keywords = self.ground_truth_keywords.get(query, [])
        
        # Also extract from query itself
        query_keywords = [word for word in query_lower.split() if len(word) > 3]
        
        all_keywords = list(set(ground_keywords + query_keywords))
        
        if not all_keywords:
            return 0.5  # Neutral score if no keywords
        
        # Check which keywords appear in answer
        matches = 0
        for keyword in all_keywords:
            if keyword in answer_lower:
                matches += 1
        
        relevance_score = matches / len(all_keywords)
        return min(relevance_score, 1.0)  # Cap at 1.0
    
    def calculate_resource_match_rate(self, answer: str) -> Tuple[float, Dict]:
        """
        Calculate resource match rate and extract resource statistics.
        Returns match rate (0-1) and resource stats.
        """
        lines = answer.split('\n')
        
        video_count = 0
        article_count = 0
        total_urls = 0
        unique_channels = set()
        unique_topics = set()
        
        # Count resources based on indicators
        for line in lines:
            line_lower = line.lower()
            
            # Count videos
            if any(indicator in line_lower for indicator in ['📹', 'video', 'youtube', 'watch?v=']):
                if 'http' in line:
                    video_count += 1
                    total_urls += 1
            
            # Count articles
            elif any(indicator in line_lower for indicator in ['📄', 'article', 'reading', 'snippet']):
                if 'http' in line:
                    article_count += 1
                    total_urls += 1
            
            # Extract channel names
            if 'channel:' in line_lower or '👤' in line:
                channel = line.split(':')[-1].strip()
                if channel and len(channel) > 1:
                    unique_channels.add(channel)
            
            # Extract topics
            if 'topic:' in line_lower or any(word in line_lower for word in ['bst', 'linked', 'stack', 'queue', 'graph']):
                unique_topics.add(line.strip())
        
        total_resources = video_count + article_count
        
        # Calculate match rate (penalize if no resources)
        if total_resources == 0:
            match_rate = 0.0
        else:
            # More resources = better, but quality matters too
            base_rate = min(total_resources / 5, 1.0)  # Cap at 1.0 for 5+ resources
            
            # Bonus for having both types
            diversity_bonus = 0.1 if video_count > 0 and article_count > 0 else 0
            
            # Bonus for unique channels
            channel_bonus = min(len(unique_channels) * 0.05, 0.1)
            
            match_rate = min(base_rate + diversity_bonus + channel_bonus, 1.0)
        
        stats = {
            'video_count': video_count,
            'article_count': article_count,
            'total_resources': total_resources,
            'unique_channels': len(unique_channels),
            'unique_topics': len(unique_topics),
            'total_urls': total_urls
        }
        
        return match_rate, stats
    
    def evaluate_query(self, query: str) -> Dict:
        """
        Evaluate a single query and return metrics.
        """
        print(f"\n🔍 Evaluating: '{query}'")
        print("-" * 40)
        
        # Measure response time
        start_time = time.time()
        answer = self.rag_system.get_complete_answer(query, verbose=False)
        response_time = time.time() - start_time
        
        # Calculate metrics
        relevance_score = self.calculate_relevance_score(answer, query)
        resource_match_rate, resource_stats = self.calculate_resource_match_rate(answer)
        
        # Print summary
        print(f"   ⏱️  Response Time: {response_time:.2f}s")
        print(f"   📊 Relevance Score: {relevance_score:.2f}/1.0")
        print(f"   📦 Resource Match Rate: {resource_match_rate:.2f}/1.0")
        print(f"   📹 Videos: {resource_stats['video_count']}, 📄 Articles: {resource_stats['article_count']}")
        
        return {
            'query': query,
            'response_time': response_time,
            'relevance_score': relevance_score,
            'resource_match_rate': resource_match_rate,
            'resource_stats': resource_stats,
            'answer_preview': answer[:200] + "..." if len(answer) > 200 else answer
        }
    
    def run_full_evaluation(self) -> Dict:
        """
        Run evaluation on all test queries.
        """
        print("=" * 60)
        print("📊 PERFORMANCE EVALUATION")
        print("=" * 60)
        
        results = []
        total_response_time = 0
        total_relevance = 0
        total_resource_match = 0
        total_resources_found = 0
        
        for query in self.test_queries:
            result = self.evaluate_query(query)
            results.append(result)
            
            # Accumulate totals
            total_response_time += result['response_time']
            total_relevance += result['relevance_score']
            total_resource_match += result['resource_match_rate']
            total_resources_found += result['resource_stats']['total_resources']
        
        # Calculate averages
        num_queries = len(self.test_queries)
        avg_response_time = total_response_time / num_queries
        avg_relevance = total_relevance / num_queries
        avg_resource_match = total_resource_match / num_queries
        avg_resources_per_query = total_resources_found / num_queries
        
        # Compile summary
        summary = {
            'evaluation_date': datetime.now().isoformat(),
            'num_queries_evaluated': num_queries,
            'avg_response_time': avg_response_time,
            'avg_relevance_score': avg_relevance,
            'avg_resource_match_rate': avg_resource_match,
            'avg_resources_per_query': avg_resources_per_query,
            'detailed_results': results
        }
        
        # Print comprehensive summary
        print("\n" + "=" * 60)
        print("📈 EVALUATION SUMMARY")
        print("=" * 60)
        print(f"\n📊 METRICS OVERVIEW:")
        print(f"   Average Response Time: {avg_response_time:.2f} seconds")
        print(f"   Average Relevance Score: {avg_relevance:.2f}/1.0")
        print(f"   Average Resource Match Rate: {avg_resource_match:.2f}/1.0")
        print(f"   Average Resources per Query: {avg_resources_per_query:.1f}")
        
        print(f"\n📋 BREAKDOWN BY QUERY:")
        for i, result in enumerate(results, 1):
            print(f"\n   {i}. {result['query']}")
            print(f"      ⏱️  Time: {result['response_time']:.2f}s")
            print(f"      📊 Relevance: {result['relevance_score']:.2f}")
            print(f"      📦 Resources: {result['resource_match_rate']:.2f}")
            print(f"      📹 Videos: {result['resource_stats']['video_count']}")
            print(f"      📄 Articles: {result['resource_stats']['article_count']}")
        
        # Save results to file
        self.save_results(summary)
        
        return summary
    
    def save_results(self, summary: Dict):
        """Save evaluation results to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.results_dir / f"evaluation_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Results saved to: {filename}")
    
    def analyze_keyword_baseline(self):
        """
        Analyze the keyword baseline performance in your GuaranteedResourceFinder.
        """
        print("\n" + "=" * 60)
        print("🔑 KEYWORD BASELINE ANALYSIS")
        print("=" * 60)
        
        from src.llm_response import GuaranteedResourceFinder
        
        finder = GuaranteedResourceFinder()
        
        keyword_performance = []
        
        for query in self.test_queries[:5]:  # Test with first 5 queries
            print(f"\n📝 Query: '{query}'")
            
            # Extract keywords using your method
            keywords = finder._extract_keywords(query)
            print(f"   Extracted Keywords: {keywords}")
            
            # Find resources
            resources = finder.find_guaranteed_resources(query, min_videos=2, min_articles=2)
            
            # Analyze resource relevance
            video_count = sum(1 for r in resources if r['type'] == 'Video')
            article_count = sum(1 for r in resources if r['type'] == 'Article')
            
            # Check if resource topics contain any keywords
            relevant_resources = 0
            for resource in resources:
                resource_topic = resource.get('topic', '').lower()
                resource_title = resource.get('title', '').lower()
                
                # Check if any keyword appears in resource
                for keyword in keywords:
                    if keyword in resource_topic or keyword in resource_title:
                        relevant_resources += 1
                        break
            
            relevance_rate = relevant_resources / len(resources) if resources else 0
            
            keyword_performance.append({
                'query': query,
                'keywords': keywords,
                'resources_found': len(resources),
                'video_count': video_count,
                'article_count': article_count,
                'relevant_resources': relevant_resources,
                'relevance_rate': relevance_rate
            })
            
            print(f"   📊 Found {len(resources)} resources")
            print(f"   📈 Relevance Rate: {relevance_rate:.2f}")
            print(f"   📹 Videos: {video_count}, 📄 Articles: {article_count}")
        
        # Calculate averages
        avg_relevance = sum(p['relevance_rate'] for p in keyword_performance) / len(keyword_performance)
        avg_resources = sum(p['resources_found'] for p in keyword_performance) / len(keyword_performance)
        
        print("\n" + "=" * 60)
        print("📊 KEYWORD BASELINE SUMMARY")
        print("=" * 60)
        print(f"   Average Relevance Rate: {avg_relevance:.2f}")
        print(f"   Average Resources per Query: {avg_resources:.1f}")
        
        return keyword_performance

# Main execution
if __name__ == "__main__":
    print("🤖 STUDY GUIDE PERFORMANCE EVALUATION")
    print("=" * 60)
    
    evaluator = PerformanceEvaluator()
    
    # Run full evaluation
    print("\n1️⃣ RUNNING FULL PERFORMANCE EVALUATION")
    results = evaluator.run_full_evaluation()
    
    # Analyze keyword baseline
    print("\n\n2️⃣ ANALYZING KEYWORD BASELINE")
    keyword_results = evaluator.analyze_keyword_baseline()
    
    print("\n" + "=" * 60)
    print("✅ EVALUATION COMPLETE")
    print("=" * 60)