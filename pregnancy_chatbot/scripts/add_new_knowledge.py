import json
import re

def load_existing_knowledge():
    """Load existing knowledge base"""
    with open('data/processed/rag_knowledge/knowledge_base.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def get_next_kb_id(knowledge_base):
    """Get the next available KB ID"""
    if not knowledge_base:
        return 1
    
    last_id = knowledge_base[-1]['id']
    number = int(last_id.split('_')[1])
    return number + 1

def convert_nutrition_guide():
    """Convert nutrition guide to knowledge base format"""
    print("\n🔄 Converting nutrition guide...")
    
    with open('data/raw/nutrition_guide.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    kb_entries = []
    guide = data['pregnancyNutritionGuide']
    
    # Add general safety information
    kb_entries.append({
        'title': 'General Food Safety During Pregnancy',
        'content': ' '.join([f"{item['item']}: {item['reason']}" for item in guide['generalSafety']['items']]),
        'category': 'nutrition',
        'keywords': ['food', 'safety', 'pregnancy', 'avoid'],
        'urgency': 'high'
    })
    
    # Add trimester-specific nutrition info
    for trimester in guide['trimesters']:
        trim_num = trimester['trimesterNumber']
        trim_name = trimester['name']
        
        # Foods to eat
        for category in trimester['categories']:
            items = ', '.join([item['food'] for item in category['items']])
            
            kb_entries.append({
                'title': f'{trim_name} - {category["name"]}',
                'content': f'During {trim_name} ({trimester["weeks"]} weeks), focus on {trimester["focus"]}. Recommended {category["name"]}: {items}',
                'category': 'nutrition',
                'keywords': ['nutrition', f'trimester_{trim_num}', category["name"].lower()],
                'urgency': 'medium'
            })
        
        # Foods to avoid
        if trimester.get('foodsToAvoid'):
            avoid_list = ' '.join([f"{item['food']}: {item['reason']}" for item in trimester['foodsToAvoid']])
            
            kb_entries.append({
                'title': f'{trim_name} - Foods to Avoid',
                'content': f'During {trim_name}, avoid these foods: {avoid_list}',
                'category': 'nutrition',
                'keywords': ['nutrition', f'trimester_{trim_num}', 'avoid', 'foods'],
                'urgency': 'high'
            })
    
    print(f"✅ Created {len(kb_entries)} nutrition entries")
    return kb_entries

def convert_exercise_guide():
    """Convert exercise guide to knowledge base format"""
    print("\n🔄 Converting exercise guide...")
    
    with open('data/raw/exercise_guide.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    kb_entries = []
    
    for trimester_key in ['first_trimester', 'second_trimester', 'third_trimester']:
        if trimester_key not in data:
            continue
            
        trim_num = {'first_trimester': 1, 'second_trimester': 2, 'third_trimester': 3}[trimester_key]
        
        for exercise in data[trimester_key]:
            content = f"{exercise['name']} - {exercise['description']} "
            content += f"Duration: {exercise['duration']}. "
            content += f"Benefits: {', '.join(exercise['benefits'])}. "
            content += f"Steps: {' '.join(exercise['steps'])}. "
            content += f"Precautions: {' '.join(exercise['precautions'])}"
            
            kb_entries.append({
                'title': f'Trimester {trim_num} Exercise: {exercise["name"]}',
                'content': content,
                'category': 'exercise',
                'keywords': ['exercise', f'trimester_{trim_num}', exercise['name'].lower()],
                'urgency': 'medium'
            })
    
    print(f"✅ Created {len(kb_entries)} exercise entries")
    return kb_entries

def convert_week_info():
    """Convert week-by-week info to knowledge base format"""
    print("\n🔄 Converting week-by-week info...")
    
    with open('data/raw/week_info.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    kb_entries = []
    
    for week_data in data:
        week = week_data['week']
        
        content = f"Week {week} of pregnancy. "
        content += f"Baby development: {week_data['baby']} "
        content += f"Mother's experience: {week_data['mom']} "
        content += f"Helpful tips: {week_data['helpful_tips']}"
        
        kb_entries.append({
            'title': f'Pregnancy Week {week}',
            'content': content,
            'category': 'pregnancy_timeline',
            'keywords': ['week', f'week_{week}', 'development', 'pregnancy'],
            'urgency': 'medium'
        })
    
    print(f"✅ Created {len(kb_entries)} week info entries")
    return kb_entries

def merge_knowledge_bases(existing_kb, new_entries):
    """Merge new entries with existing knowledge base"""
    print("\n🔄 Merging knowledge bases...")
    
    kb_id = get_next_kb_id(existing_kb)
    
    for entry in new_entries:
        kb_entry = {
            "id": f"kb_{kb_id:03d}",
            "title": entry['title'],
            "content": entry['content'],
            "metadata": {
                "category": entry['category'],
                "language": "en",
                "keywords": entry['keywords'],
                "context": f"Information about {entry['title'].lower()}",
                "urgency": entry['urgency'],
                "source": "additional_pregnancy_data"
            }
        }
        existing_kb.append(kb_entry)
        kb_id += 1
    
    print(f"✅ Merged {len(new_entries)} new entries")
    return existing_kb

def main():
    print("="*60)
    print("🚀 ADDING NEW KNOWLEDGE TO KNOWLEDGE BASE")
    print("="*60)
    
    # Load existing knowledge base
    print("\n📖 Loading existing knowledge base...")
    existing_kb = load_existing_knowledge()
    print(f"✅ Loaded {len(existing_kb)} existing entries")
    
    # Convert all new data sources
    nutrition_entries = convert_nutrition_guide()
    exercise_entries = convert_exercise_guide()
    week_entries = convert_week_info()
    
    # Combine all new entries
    all_new_entries = nutrition_entries + exercise_entries + week_entries
    
    # Merge with existing
    updated_kb = merge_knowledge_bases(existing_kb, all_new_entries)
    
    # Save updated knowledge base
    with open('data/processed/rag_knowledge/knowledge_base.json', 'w', encoding='utf-8') as f:
        json.dump(updated_kb, f, indent=2, ensure_ascii=False)
    
    # Summary
    print("\n" + "="*60)
    print("📊 SUMMARY")
    print("="*60)
    print(f"Previous entries:     {len(existing_kb)}")
    print(f"Nutrition entries:    {len(nutrition_entries)}")
    print(f"Exercise entries:     {len(exercise_entries)}")
    print(f"Week info entries:    {len(week_entries)}")
    print(f"Total new entries:    {len(all_new_entries)}")
    print(f"Final total:          {len(updated_kb)}")
    print("\n✅ Knowledge base updated successfully!")
    print("="*60)

if __name__ == "__main__":
    main()