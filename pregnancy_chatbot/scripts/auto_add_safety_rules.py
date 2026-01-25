"""
Auto-populate safety rules from knowledge base
Extracts medication/food warnings from existing data
"""

import json
from pathlib import Path

def extract_safety_rules_from_kb():
    """Automatically extract safety rules from knowledge base"""
    
    kb_path = Path("data/processed/rag_knowledge/knowledge_base.json")
    rules_path = Path("data/safety_rules.json")
    
    print("🔍 Reading knowledge base...")
    with open(kb_path, 'r', encoding='utf-8') as f:
        knowledge_base = json.load(f)
    
    # Initialize rules structure
    rules = {
        "dangerous_medications": [],
        "excessive_consumption": [],
        "risky_activities": [],
        "emergency_keywords": []
    }
    
    print(f"📊 Processing {len(knowledge_base)} entries...\n")
    
    # Keywords to detect medication/drug content
    medication_keywords = ['aspirin', 'paracetamol', 'ibuprofen', 'medication', 
                          'drug', 'pill', 'tablet', 'medicine', 'antibiotic']
    
    # Keywords for food/consumption
    food_keywords = ['food', 'eat', 'drink', 'consume', 'caffeine', 'alcohol',
                    'coffee', 'tea', 'panipuri', 'street food']
    
    # Keywords for activities
    activity_keywords = ['exercise', 'activity', 'sport', 'yoga', 'running',
                        'swimming', 'travel', 'work']
    
    # Keywords for emergencies
    emergency_keywords = ['bleeding', 'pain', 'fever', 'emergency', 'urgent',
                         'severe', 'danger', 'critical']
    
    medication_count = 0
    food_count = 0
    activity_count = 0
    emergency_count = 0
    
    for entry in knowledge_base:
        title = entry.get('title', '').lower()
        content = entry.get('content', '').lower()
        keywords = entry.get('metadata', {}).get('keywords', [])
        
        combined_text = f"{title} {content} {' '.join(keywords)}"
        
        # Check for medications
        if any(kw in combined_text for kw in medication_keywords):
            # Extract patterns from title
            patterns = [title.replace('?', '').strip()]
            
            rule = {
                "patterns": patterns,
                "substance": title.split()[0] if title else "medication",
                "safe_dose": "Consult healthcare provider for proper dosage",
                "danger_level": "high" if 'avoid' in combined_text else "moderate",
                "warning": content[:200] + "..."  # First 200 chars
            }
            rules["dangerous_medications"].append(rule)
            medication_count += 1
        
        # Check for food/consumption
        elif any(kw in combined_text for kw in food_keywords):
            patterns = [title.replace('?', '').strip()]
            
            rule = {
                "patterns": patterns,
                "food": title.split()[0] if title else "food item",
                "safe_amount": "Moderate consumption as advised by healthcare provider",
                "danger_level": "moderate",
                "warning": content[:200] + "..."
            }
            rules["excessive_consumption"].append(rule)
            food_count += 1
        
        # Check for activities
        elif any(kw in combined_text for kw in activity_keywords):
            patterns = [title.replace('?', '').strip()]
            
            rule = {
                "patterns": patterns,
                "activity": title.split()[0] if title else "activity",
                "danger_level": "moderate",
                "warning": content[:200] + "..."
            }
            rules["risky_activities"].append(rule)
            activity_count += 1
        
        # Check for emergencies
        elif any(kw in combined_text for kw in emergency_keywords):
            patterns = [title.replace('?', '').strip()]
            
            rule = {
                "patterns": patterns,
                "response": f"⚠️ URGENT: {content[:150]}... Please contact your healthcare provider immediately."
            }
            rules["emergency_keywords"].append(rule)
            emergency_count += 1
    
    # Save rules
    rules_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rules_path, 'w', encoding='utf-8') as f:
        json.dump(rules, f, indent=2, ensure_ascii=False)
    
    print("✅ Safety rules extracted and saved!")
    print(f"\n📊 Summary:")
    print(f"   Medications: {medication_count}")
    print(f"   Food/Consumption: {food_count}")
    print(f"   Activities: {activity_count}")
    print(f"   Emergencies: {emergency_count}")
    print(f"\n📁 Saved to: {rules_path}")
    print("\n💡 Now restart your chatbot to use these rules!")

if __name__ == "__main__":
    extract_safety_rules_from_kb()