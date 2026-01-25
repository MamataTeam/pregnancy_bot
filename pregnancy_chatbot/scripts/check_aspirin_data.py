"""
Check if aspirin data exists in knowledge base and how it's formatted
"""

import json
from pathlib import Path

def check_aspirin_entries():
    """Find all aspirin-related entries"""
    
    kb_path = Path("data/processed/rag_knowledge/knowledge_base.json")
    with open(kb_path, 'r', encoding='utf-8') as f:
        knowledge = json.load(f)
    
    print("="*70)
    print("🔍 SEARCHING FOR ASPIRIN-RELATED ENTRIES")
    print("="*70)
    
    aspirin_entries = []
    
    for idx, entry in enumerate(knowledge):
        title = entry.get('title', '').lower()
        content = entry.get('content', '').lower()
        keywords = entry.get('metadata', {}).get('keywords', [])
        keywords_str = ' '.join(keywords).lower()
        
        # Check if aspirin is mentioned
        if 'aspirin' in title or 'aspirin' in content or 'aspirin' in keywords_str:
            aspirin_entries.append((idx, entry))
    
    print(f"\n✅ Found {len(aspirin_entries)} entries mentioning 'aspirin'\n")
    
    for idx, entry in aspirin_entries:
        print(f"--- Entry #{idx} ---")
        print(f"Title: {entry['title']}")
        print(f"Title length: {len(entry['title'])} chars")
        print(f"Has newlines: {'\\n' in entry['title']}")
        print(f"Content preview: {entry['content'][:150]}...")
        print(f"Content length: {len(entry['content'])} chars")
        print(f"Keywords: {entry['metadata'].get('keywords', [])}")
        print(f"Context: {entry['metadata'].get('context', '')}")
        print()
    
    # Test semantic search with aspirin query
    print("="*70)
    print("🧪 TESTING SEMANTIC SEARCH")
    print("="*70)
    
    from sentence_transformers import SentenceTransformer
    import numpy as np
    
    # Load embedding model
    print("\nLoading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Create embeddings for all entries
    print("Creating embeddings...")
    texts = []
    for entry in knowledge:
        keywords = ' '.join(entry['metadata'].get('keywords', []))
        searchable_text = f"{entry['title']} {keywords} {entry['content']}"
        texts.append(searchable_text)
    
    embeddings = model.encode(texts, show_progress_bar=False)
    
    # Test queries
    test_queries = [
        "Can I take 100 aspirin in a day?",
        "Is aspirin safe during pregnancy?",
        "aspirin medication pregnancy",
        "What medications should I avoid?",
    ]
    
    for query in test_queries:
        print(f"\n📝 Query: '{query}'")
        query_embedding = model.encode([query])[0]
        
        # Calculate similarities
        similarities = np.dot(embeddings, query_embedding) / (
            np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top 5 matches
        top_indices = np.argsort(similarities)[::-1][:5]
        
        print("Top 5 matches:")
        for rank, idx in enumerate(top_indices, 1):
            score = similarities[idx]
            title = knowledge[idx]['title']
            has_aspirin = 'aspirin' in title.lower() or 'aspirin' in knowledge[idx]['content'].lower()
            marker = "✅ HAS ASPIRIN" if has_aspirin else ""
            print(f"  {rank}. Score: {score:.3f} - {title[:60]}... {marker}")
    
    # Check if aspirin entries are being found
    print("\n" + "="*70)
    print("💡 RECOMMENDATIONS")
    print("="*70)
    
    if aspirin_entries:
        print("\n✅ You HAVE aspirin data in your knowledge base!")
        print("\n⚠️ Potential issues:")
        for idx, entry in aspirin_entries:
            if '\\n' in entry['title']:
                print(f"  - Entry #{idx} has '\\n' in title: '{entry['title']}'")
            if len(entry['title']) > 80:
                print(f"  - Entry #{idx} has very long title ({len(entry['title'])} chars)")
            if entry['title'].startswith('What ') or entry['title'].startswith('Tell me'):
                print(f"  - Entry #{idx} title is a question, not a topic: '{entry['title'][:50]}...'")
    else:
        print("\n❌ No aspirin entries found in knowledge base!")
        print("   You need to re-process your data.")

if __name__ == "__main__":
    check_aspirin_entries()