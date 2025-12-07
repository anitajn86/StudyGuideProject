# src/analysis.py

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

PLOTS_DIR = "data/plots"


def ensure_plot_dir():
    """Create plots directory if missing."""
    if not os.path.exists(PLOTS_DIR):
        os.makedirs(PLOTS_DIR)
        print(f"📁 Created directory: {PLOTS_DIR}")


def plot_score_distribution(df):
    """Plot score distribution histogram."""
    
    scores = df["Score"].dropna()
    if len(scores) == 0:
        print("⚠️ No scores available for distribution plot.")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Histogram
    ax1.hist(scores, bins=15, edgecolor='black', alpha=0.7)
    ax1.axvline(scores.mean(), color='red', linestyle='dashed', linewidth=2, label=f'Mean: {scores.mean():.2f}')
    ax1.axvline(scores.median(), color='green', linestyle='dashed', linewidth=2, label=f'Median: {scores.median():.2f}')
    ax1.set_xlabel("Score")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Distribution of Scores")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Box plot
    ax2.boxplot(scores, vert=True, patch_artist=True)
    ax2.set_ylabel("Score")
    ax2.set_title("Score Box Plot")
    ax2.grid(True, alpha=0.3)
    
    # Add statistics text
    stats_text = f"""Statistics:
    N = {len(scores)}
    Mean = {scores.mean():.2f}
    Median = {scores.median():.2f}
    Std = {scores.std():.2f}
    Min = {scores.min():.2f}
    Max = {scores.max():.2f}"""
    ax2.text(1.05, 0.95, stats_text, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "score_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"📊 Saved: {path}")
    plt.show()


def plot_questions_per_topic(df):
    """Plot number of questions per topic."""
    
    counts = df["Topic"].value_counts()
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(counts)), counts.values)
    plt.xlabel("Topics")
    plt.ylabel("Number of Questions")
    plt.title(f"Questions per Topic (Total: {len(df)} questions, {len(counts)} topics)")
    plt.xticks(range(len(counts)), counts.index, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{int(height)}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "questions_per_topic.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"📊 Saved: {path}")
    plt.show()


def plot_question_length(df):
    """Plot question length (in tokens) distribution with insights."""
    
    if "tokens" not in df.columns:
        print("⚠️ Column 'tokens' not found. Cannot plot question length.")
        return
    
    # Calculate token counts
    token_counts = df["tokens"].apply(lambda x: len(eval(x)) if isinstance(x, str) else len(x))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Histogram
    ax1.hist(token_counts, bins=20, edgecolor='black', alpha=0.7, color='skyblue')
    ax1.axvline(token_counts.mean(), color='red', linestyle='dashed', linewidth=2, 
                label=f'Mean: {token_counts.mean():.1f} tokens')
    ax1.axvline(token_counts.median(), color='green', linestyle='dashed', linewidth=2, 
                label=f'Median: {token_counts.median():.1f} tokens')
    ax1.set_xlabel("Token Count per Question")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Question Length Distribution (Tokens)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Add statistics box
    stats_text = f"""Token Statistics:
    N = {len(token_counts)}
    Mean = {token_counts.mean():.1f}
    Median = {token_counts.median():.1f}
    Std = {token_counts.std():.1f}
    Min = {token_counts.min():.1f}
    Max = {token_counts.max():.1f}"""
    
    ax1.text(0.98, 0.98, stats_text, transform=ax1.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Simple scatter plot without regression (to avoid polyfit errors)
    if "Score" in df.columns:
        scores = df["Score"]
        valid_mask = ~scores.isna() & ~token_counts.isna()
        
        if valid_mask.sum() > 0:
            ax2.scatter(token_counts[valid_mask], scores[valid_mask], alpha=0.6, s=30)
            ax2.set_xlabel("Token Count")
            ax2.set_ylabel("Score")
            ax2.set_title("Question Length vs Score")
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, "No valid score data", 
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title("No Score Data Available")
    else:
        # If no scores, show density plot
        ax2.hist(token_counts, bins=30, density=True, alpha=0.6, color='green')
        ax2.set_xlabel("Token Count")
        ax2.set_ylabel("Density")
        ax2.set_title("Token Count Density")
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "question_length_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"📊 Saved: {path}")
    plt.show()


def plot_word_frequency(df):
    """Plot most common words in questions."""
    
    if "tokens" not in df.columns:
        print("⚠️ Column 'tokens' not found. Cannot plot word frequency.")
        return
    
    # Flatten tokens
    all_tokens = []
    for tokens_str in df["tokens"]:
        if isinstance(tokens_str, str):
            tokens = eval(tokens_str)
        else:
            tokens = tokens_str
        all_tokens.extend(tokens)
    
    # Count word frequencies
    word_counts = Counter(all_tokens)
    
    # Get top 20 words (excluding very common stopwords)
    stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 
                 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 
                 'did', 'will', 'would', 'should', 'could', 'can', 'may', 'might', 'must', 'shall'}
    
    filtered_counts = {word: count for word, count in word_counts.items() 
                      if word.lower() not in stopwords and len(word) > 2}
    
    top_words = Counter(filtered_counts).most_common(20)
    
    if not top_words:
        print("⚠️ No words found after filtering stopwords.")
        return
    
    words, counts = zip(*top_words)
    
    plt.figure(figsize=(12, 6))
    bars = plt.barh(range(len(words)), counts, color='lightcoral')
    plt.yticks(range(len(words)), words)
    plt.xlabel("Frequency")
    plt.title("Top 20 Most Common Words (excluding stopwords)")
    plt.gca().invert_yaxis()  # Highest frequency at top
    
    # Add count labels
    for i, (bar, count) in enumerate(zip(bars, counts)):
        plt.text(count + 0.5, i, str(count), va='center', fontsize=10)
    
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "word_frequency.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"📊 Saved: {path}")
    plt.show()


def plot_topic_score_analysis(df):
    """Analyze average scores by topic."""
    
    if "Score" not in df.columns or "Topic" not in df.columns:
        print("⚠️ Score or Topic columns missing for topic-score analysis.")
        return
    
    # Calculate average score per topic
    topic_scores = df.groupby("Topic")["Score"].agg(['mean', 'count']).dropna()
    
    if len(topic_scores) == 0:
        print("⚠️ No score data available for topics.")
        return
    
    # Sort by mean score
    topic_scores = topic_scores.sort_values('mean', ascending=False)
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(topic_scores)), topic_scores['mean'], alpha=0.7, color='lightgreen')
    plt.xlabel("Topics")
    plt.ylabel("Average Score")
    plt.title(f"Average Score by Topic")
    plt.xticks(range(len(topic_scores)), topic_scores.index, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add count labels
    for i, (bar, count) in enumerate(zip(bars, topic_scores['count'])):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                f'n={int(count)}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "topic_score_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"📊 Saved: {path}")
    plt.show()


def plot_resource_summary():
    """Plot summary of fetched resources (videos and articles)."""
    
    videos_path = "data/raw/videos_raw.json"
    articles_path = "data/raw/articles_raw.json"
    
    video_count = 0
    article_count = 0
    
    if os.path.exists(videos_path):
        with open(videos_path, 'r') as f:
            videos = json.load(f)
            video_count = len(videos)
    
    if os.path.exists(articles_path):
        with open(articles_path, 'r') as f:
            articles = json.load(f)
            article_count = len(articles)
    
    # Create resource summary plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    
    # Pie chart
    labels = ['Videos', 'Articles']
    sizes = [video_count, article_count]
    colors = ['lightcoral', 'lightskyblue']
    
    ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax1.axis('equal')
    ax1.set_title(f"Resource Distribution\nTotal: {video_count + article_count}")
    
    # Bar chart
    bars = ax2.bar(labels, sizes, color=colors)
    ax2.set_ylabel("Count")
    ax2.set_title("Resources by Type")
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "resource_summary.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"📊 Saved: {path}")
    plt.show()


def run_analysis():
    """Run all analysis plots."""
    
    ensure_plot_dir()
    
    df_path = "data/combined_content.csv"
    
    if not os.path.exists(df_path):
        print(f"❌ File not found: {df_path}")
        return
    
    df = pd.read_csv(df_path)
    
    print("=" * 60)
    print("📊 COMPREHENSIVE DATA ANALYSIS")
    print("=" * 60)
    print(f"📥 Loaded: {df_path}")
    print(f"📈 Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"🔎 Columns: {list(df.columns)}")
    print(f"📋 Topics: {df['Topic'].nunique()} unique topics")
    print(f"📝 Questions with scores: {df['Score'].notna().sum()}")
    print("=" * 60)
    
    # Run all analysis functions
    plot_score_distribution(df)
    plot_questions_per_topic(df)
    plot_question_length(df)
    plot_word_frequency(df)
    plot_topic_score_analysis(df)
    plot_resource_summary()
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("📋 SUMMARY STATISTICS")
    print("=" * 60)
    print(df.describe())
    
    print("\n" + "=" * 60)
    print("✅ ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_analysis()