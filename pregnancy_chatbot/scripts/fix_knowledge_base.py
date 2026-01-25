"""
Fix knowledge base titles to be more searchable
"""

import json
from pathlib import Path
import re

def clean_title(title: str) -> str:
    """Clean and improve title format"""
    
    # Remove newline characters
    cleaned = title.replace('\\n', ' ').replace('\n', ' ')
    
    # Remove multiple spaces
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    # If title is a question, convert to statement
    if cleaned.startswith('What ') or cleaned.startswith('Tell me about '):
        # Extract the core topic
        # "What medications should be avoid in pregnancy: aspirin" 
        # -> "Aspirin in Pregnancy"
        
        if ':' in cleaned:
            # Get part after colon
            parts = cleaned.split(':')
            topic = parts[-1].strip()
            context = parts[0].strip()
            
            # Capitalize properly
            topic = topic.title()
            
            # Create better title
            if 'pregnancy' in context.lower():
                cleaned = f"{topic} During Pregnancy"
            else:
                cleaned = topic
    
    # Remove "Information about" prefixes
    cleaned = cleaned.replace('Information about ', '')
    cleaned = cleaned.replace('Tell me about ', '')
    
    return cleaned

def fix_knowledge_base():
    """Fix all knowledge base entries"""
    
    kb_path = Path("data/processed/rag_knowledge/knowledge_base.json")
    backup_path = Path("data/processed/rag_knowledge/knowledge_base_backup.json")
    
    print("="*70)
    print("🔧 FIXING KNOWLEDGE BASE TITLES")
    print("="*70)
    
    # Load knowledge base
    with open(kb_path, 'r', encoding='utf-8') as f:
        knowledge = json.load(f)
    
    print(f"\n📚 Loaded {len(knowledge)} entries")
    
    # Backup original
    print(f"💾 Creating backup at: {backup_path}")
    with open(backup_path, 'w', encoding='utf-8') as f:
        json.dump(knowledge, f, indent=2, ensure_ascii=False)
    
    # Fix each entry
    fixed_count = 0
    for entry in knowledge:
        original_title = entry['title']
        cleaned_title = clean_title(original_title)
        
        if cleaned_title != original_title:
            print(f"\n✏️ Fixing:")
            print(f"   Before: {original_title[:80]}")
            print(f"   After:  {cleaned_title[:80]}")
            entry['title'] = cleaned_title
            fixed_count += 1
    
    # Save fixed version
    print(f"\n💾 Saving fixed knowledge base...")
    with open(kb_path, 'w', encoding='utf-8') as f:
        json.dump(knowledge, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Fixed {fixed_count} entries!")
    print(f"✅ Original backed up to: {backup_path}")
    print(f"✅ Fixed version saved to: {kb_path}")
    
    print("\n" + "="*70)
    print("🔄 NEXT STEPS")
    print("="*70)
    print("\n1. Your knowledge base titles are now fixed")
    print("2. Re-run your chatbot - it will recreate embeddings")
    print("3. Test aspirin queries again")
    print("\nIf you want to restore original:")
    print(f"   copy {backup_path} {kb_path}")

if __name__ == "__main__":
    fix_knowledge_base()