import json
import re
import os

def create_directories():
    """Create necessary directories if they don't exist"""
    dirs = [
        'data/processed/fine_tuning',
        'data/processed/intents',
        'data/processed/rag_knowledge'
    ]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    print("✅ Directories created/verified")

def convert_to_fine_tuning(data):
    """Convert to fine-tuning format (JSONL)"""
    print("\n🔄 Converting to fine-tuning format...")
    training_count = 0
    
    with open('data/processed/fine_tuning/train_combined.jsonl', 'w', encoding='utf-8') as f:
        for intent_obj in data['intents']:
            tag = intent_obj['tag']
            context = intent_obj.get('context_set', '')
            intent_id = re.sub(r'[^a-z0-9]+', '_', tag.lower()).strip('_')
            
            patterns = intent_obj['patterns']
            responses = intent_obj['responses']
            
            # Create all combinations of patterns and responses
            for pattern in patterns:
                for response in responses:
                    # Detect language (Nepali/Devanagari characters)
                    lang = 'ne' if any(ord(c) >= 0x0900 and ord(c) <= 0x097F for c in pattern) else 'en'
                    
                    entry = {
                        "instruction": pattern,
                        "input": "",
                        "output": response,
                        "language": lang,
                        "intent": intent_id,
                        "context": context
                    }
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                    training_count += 1
    
    print(f"✅ Created train_combined.jsonl with {training_count} training examples")
    return training_count

def create_intent_labels(data):
    """Create intent labels JSON"""
    print("\n🔄 Creating intent labels...")
    intents = []
    seen_intents = set()
    
    for intent_obj in data['intents']:
        tag = intent_obj['tag']
        intent_id = re.sub(r'[^a-z0-9]+', '_', tag.lower()).strip('_')
        
        if intent_id in seen_intents:
            continue
        seen_intents.add(intent_id)
        
        # Determine priority based on tag content
        high_priority_keywords = ['fever', 'bleeding', 'pain', 'emergency', 'severe', 'danger', 'warning']
        priority = "high" if any(word in tag.lower() for word in high_priority_keywords) else "medium"
        requires_doctor = priority == "high"
        
        intents.append({
            "id": intent_id,
            "name": tag,
            "context": intent_obj.get('context_set', ''),
            "priority": priority,
            "requires_doctor": requires_doctor
        })
    
    intent_data = {"intents": intents}
    with open('data/processed/intents/intent_labels.json', 'w', encoding='utf-8') as f:
        json.dump(intent_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Created intent_labels.json with {len(intents)} intents")
    return len(intents)

def create_rag_knowledge_base(data):
    """Create RAG knowledge base JSON"""
    print("\n🔄 Creating RAG knowledge base...")
    knowledge_base = []
    kb_id = 1
    
    for intent_obj in data['intents']:
        tag = intent_obj['tag']
        context = intent_obj.get('context_set', '')
        
        # Combine all responses into one comprehensive document
        combined_content = " ".join(intent_obj['responses'])
        
        # Extract keywords from tag
        keywords = [word.lower() for word in re.findall(r'\b\w+\b', tag) if len(word) > 3]
        
        # Detect primary language
        lang = 'ne' if any(ord(c) >= 0x0900 and ord(c) <= 0x097F for c in combined_content) else 'en'
        
        # Determine urgency
        urgent_keywords = ['emergency', 'bleeding', 'fever', 'severe', 'danger', 'warning', 'immediate']
        urgency = "high" if any(word in tag.lower() for word in urgent_keywords) else "medium"
        
        kb_entry = {
            "id": f"kb_{kb_id:03d}",
            "title": tag,
            "content": combined_content,
            "metadata": {
                "category": "pregnancy_care",
                "language": lang,
                "keywords": keywords,
                "context": context,
                "urgency": urgency,
                "source": "mother_intents_data"
            }
        }
        knowledge_base.append(kb_entry)
        kb_id += 1
    
    with open('data/processed/rag_knowledge/knowledge_base.json', 'w', encoding='utf-8') as f:
        json.dump(knowledge_base, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Created knowledge_base.json with {len(knowledge_base)} documents")
    return len(knowledge_base)

def main():
    print("="*60)
    print("🚀 PREGNANCY CHATBOT DATA CONVERSION SCRIPT")
    print("="*60)
    
    # Create directories
    create_directories()
    
    # Read original data
    print("\n📖 Reading original data file...")
    try:
        with open('data/raw/mother_intents_patterns_responses_data.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✅ Loaded {len(data['intents'])} intents from source file")
    except FileNotFoundError:
        print("❌ Error: Could not find data/raw/mother_intents_patterns_responses_data.json")
        print("   Please make sure your data file is in the correct location.")
        return
    except json.JSONDecodeError:
        print("❌ Error: Invalid JSON format in source file")
        return
    
    # Convert to all formats
    training_count = convert_to_fine_tuning(data)
    intent_count = create_intent_labels(data)
    rag_count = create_rag_knowledge_base(data)
    
    # Summary
    print("\n" + "="*60)
    print("📊 CONVERSION SUMMARY")
    print("="*60)
    print(f"Total intents processed:      {len(data['intents'])}")
    print(f"Training examples generated:  {training_count}")
    print(f"Intent categories:            {intent_count}")
    print(f"RAG documents:                {rag_count}")
    print("\n✅ All files created successfully!")
    print("\n📁 Files created:")
    print("   • data/processed/fine_tuning/train_combined.jsonl")
    print("   • data/processed/intents/intent_labels.json")
    print("   • data/processed/rag_knowledge/knowledge_base.json")
    print("="*60)

if __name__ == "__main__":
    main()