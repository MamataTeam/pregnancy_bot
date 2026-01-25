"""
Diagnostic Tool - Check Knowledge Base Quality
Run this to see what data the chatbot has access to
"""

import json
from pathlib import Path
from collections import Counter

def analyze_knowledge_base():
    """Analyze the knowledge base quality"""
    
    print("="*70)
    print("📊 KNOWLEDGE BASE ANALYSIS")
    print("="*70)
    
    # Load knowledge base
    kb_path = Path("data/processed/rag_knowledge/knowledge_base.json")
    with open(kb_path, 'r', encoding='utf-8') as f:
        knowledge = json.load(f)
    
    print(f"\n✅ Total entries: {len(knowledge)}")
    
    # Analyze entry structure
    print("\n" + "="*70)
    print("📋 SAMPLE ENTRIES (First 5)")
    print("="*70)
    
    for i, entry in enumerate(knowledge[:5], 1):
        print(f"\n--- Entry {i} ---")
        print(f"Title: {entry.get('title', 'N/A')[:80]}")
        print(f"Content length: {len(entry.get('content', ''))} characters")
        print(f"Content preview: {entry.get('content', '')[:150]}...")
        print(f"Keywords: {entry.get('metadata', {}).get('keywords', [])[:5]}")
        print(f"Context: {entry.get('metadata', {}).get('context', 'N/A')}")
    
    # Analyze keywords
    all_keywords = []
    for entry in knowledge:
        keywords = entry.get('metadata', {}).get('keywords', [])
        all_keywords.extend(keywords)
    
    print("\n" + "="*70)
    print("🔑 TOP 20 KEYWORDS")
    print("="*70)
    keyword_counts = Counter(all_keywords)
    for keyword, count in keyword_counts.most_common(20):
        print(f"  {keyword}: {count} times")
    
    # Analyze content lengths
    content_lengths = [len(entry.get('content', '')) for entry in knowledge]
    avg_length = sum(content_lengths) / len(content_lengths)
    
    print("\n" + "="*70)
    print("📏 CONTENT LENGTH STATISTICS")
    print("="*70)
    print(f"  Average length: {avg_length:.0f} characters")
    print(f"  Shortest: {min(content_lengths)} characters")
    print(f"  Longest: {max(content_lengths)} characters")
    
    # Check for empty or short content
    short_entries = [e for e in knowledge if len(e.get('content', '')) < 50]
    print(f"  Entries with <50 chars: {len(short_entries)}")
    
    # Analyze topics
    print("\n" + "="*70)
    print("📚 SAMPLE TOPICS COVERED")
    print("="*70)
    
    topics = set()
    for entry in knowledge:
        title = entry.get('title', '').lower()
        # Extract main topic words
        words = title.split()
        for word in words:
            if len(word) > 4 and word not in ['during', 'pregnancy', 'should', 'about']:
                topics.add(word)
    
    print(f"  Unique topic words: {len(topics)}")
    print(f"  Sample topics: {list(topics)[:20]}")

def test_retrieval(query: str):
    """Test how knowledge retrieval works for a specific query"""
    
    print("\n" + "="*70)
    print(f"🔍 TESTING RETRIEVAL FOR: '{query}'")
    print("="*70)
    
    kb_path = Path("data/processed/rag_knowledge/knowledge_base.json")
    with open(kb_path, 'r', encoding='utf-8') as f:
        knowledge = json.load(f)
    
    query_lower = query.lower()
    query_words = set(query_lower.split())
    
    # Remove stop words
    stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'do', 'does', 
                  'i', 'you', 'what', 'how', 'why', 'when', 'can', 'should', 'to'}
    query_words = query_words - stop_words
    
    print(f"\nQuery words (after removing stop words): {query_words}")
    
    scored_entries = []
    for entry in knowledge:
        score = 0
        content_lower = entry['content'].lower()
        title_lower = entry['title'].lower()
        
        # Check title match
        title_words = set(title_lower.split()) - stop_words
        title_matches = len(query_words & title_words)
        score += title_matches * 5
        
        # Check keywords
        keywords = entry['metadata'].get('keywords', [])
        for keyword in keywords:
            if keyword.lower() in query_lower:
                score += 3
        
        # Check content match
        content_matches = sum(1 for word in query_words if word in content_lower)
        score += content_matches * 2
        
        if score > 0:
            scored_entries.append((score, entry))
    
    scored_entries.sort(reverse=True, key=lambda x: x[0])
    
    print(f"\n✅ Found {len(scored_entries)} relevant entries")
    print(f"\nTop 5 matches:")
    
    for i, (score, entry) in enumerate(scored_entries[:5], 1):
        print(f"\n--- Match {i} (Score: {score}) ---")
        print(f"Title: {entry['title']}")
        print(f"Content: {entry['content'][:200]}...")
        print(f"Keywords: {entry['metadata'].get('keywords', [])[:5]}")

def main():
    """Run diagnostics"""
    
    # First, analyze the knowledge base
    analyze_knowledge_base()
    
    # Then test retrieval for common queries
    test_queries = [
        "How do I reduce nausea during pregnancy?",
        "Why do I feel tired?",
        "What should I eat during pregnancy?",
        "Can I take medicine for headache?",
        "What are signs of anemia?"
    ]
    
    for query in test_queries:
        test_retrieval(query)
        input("\nPress Enter to test next query...")

if __name__ == "__main__":
    main()