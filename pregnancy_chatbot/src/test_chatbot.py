import json
from pathlib import Path

def load_intents():
    """Load intent labels"""
    intent_path = Path("data/processed/intents/intent_labels.json")
    with open(intent_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['intents']

def load_knowledge_base():
    """Load RAG knowledge base"""
    kb_path = Path("data/processed/rag_knowledge/knowledge_base.json")
    with open(kb_path, 'r', encoding='utf-8') as f:
        knowledge = json.load(f)
    return knowledge

def simple_intent_match(user_input, intents):
    """Simple keyword-based intent matching"""
    user_input_lower = user_input.lower()
    
    for intent in intents:
        # Check if any keyword from intent name is in user input
        keywords = intent['name'].lower().split()
        if any(keyword in user_input_lower for keyword in keywords):
            return intent
    
    return None

def find_relevant_knowledge(user_input, knowledge_base):
    """Find relevant knowledge from RAG"""
    user_input_lower = user_input.lower()
    
    for kb_entry in knowledge_base:
        # Check if query matches keywords or title
        keywords = kb_entry['metadata']['keywords']
        title = kb_entry['title'].lower()
        
        if any(keyword in user_input_lower for keyword in keywords) or \
           any(word in title for word in user_input_lower.split()):
            return kb_entry
    
    return None

def main():
    print("="*60)
    print("🤰 PREGNANCY CARE CHATBOT - TEST MODE")
    print("="*60)
    print("\nLoading data...")
    
    # Load data
    intents = load_intents()
    knowledge_base = load_knowledge_base()
    
    print(f"✅ Loaded {len(intents)} intents")
    print(f"✅ Loaded {len(knowledge_base)} knowledge entries")
    print("\nType 'quit' to exit\n")
    
    while True:
        user_input = input("You: ")
        
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("Goodbye! 👋")
            break
        
        # Find intent
        intent = simple_intent_match(user_input, intents)
        
        # Find knowledge
        knowledge = find_relevant_knowledge(user_input, knowledge_base)
        
        if knowledge:
            print(f"\n🤖 Bot: {knowledge['content'][:300]}...")
            print(f"\n📋 Category: {knowledge['metadata']['category']}")
            print(f"⚠️  Urgency: {knowledge['metadata']['urgency']}")
            if knowledge['metadata'].get('context'):
                print(f"📌 Context: {knowledge['metadata']['context']}")
        elif intent:
            print(f"\n🤖 Bot: I understand you're asking about: {intent['name']}")
            print(f"Priority: {intent['priority']}")
            if intent['requires_doctor']:
                print("⚠️  This may require doctor consultation.")
        else:
            print("\n🤖 Bot: I'm sorry, I don't have information about that. Can you rephrase?")
        
        print()

if __name__ == "__main__":
    main()