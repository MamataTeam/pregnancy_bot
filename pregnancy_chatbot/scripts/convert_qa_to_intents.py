import json
import re
import os

def create_directories():
    """Create necessary directories if they don't exist"""
    dirs = ['data/raw']
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    print("✅ Directories created/verified")

def convert_qa_to_intents(input_file, output_file):
    """Convert Q&A pairs to intents format"""
    
    print("\n📖 Reading Q&A data file...")
    
    # Read the Q&A data
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            qa_data = json.load(f)
        print(f"✅ Loaded {len(qa_data)} Q&A pairs from source file")
    except FileNotFoundError:
        print(f"❌ Error: Could not find {input_file}")
        print("   Please make sure your data file is in the correct location.")
        return
    except json.JSONDecodeError:
        print("❌ Error: Invalid JSON format in source file")
        return
    
    print("\n🔄 Converting Q&A pairs to intents format...")
    intents = []
    
    for item in qa_data:
        question = item['question']
        answer = item['answer']
        
        # Create a tag from the question (simplified version)
        # Remove question marks and common question words
        tag = question.replace('?', '').strip()
        tag = re.sub(r'^(What|Why|How|When|Where|Who|Is|Are|Do|Does|Can|Should|Will)\s+', '', tag, flags=re.IGNORECASE)
        # Capitalize first letter of each word
        tag = ' '.join(word.capitalize() for word in tag.split())
        
        # Create context from the tag
        context_set = f"Information about {tag.lower()}"
        
        # Create intent object
        intent = {
            "tag": tag,
            "context_set": context_set,
            "patterns": [question],  # Original question as the main pattern
            "responses": [answer]     # Original answer as the response
        }
        
        intents.append(intent)
    
    # Create final structure
    output_data = {"intents": intents}
    
    # Write to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)
    
    print(f"✅ Converted {len(intents)} Q&A pairs to intents format")
    print(f"✅ Output saved to: {output_file}")

def main():
    print("="*60)
    print("🚀 Q&A TO INTENTS CONVERSION SCRIPT")
    print("="*60)
    
    # Create directories
    create_directories()
    
    # File paths (adjust based on where you run the script)
    input_file = '../data/raw/mother_question_and_answer_pairs_data.json'
    output_file = '../data/raw/mother_qa_intents_format.json'
    
    # Convert
    convert_qa_to_intents(input_file, output_file)
    
    print("\n" + "="*60)
    print("✅ Conversion complete!")
    print("="*60)

if __name__ == "__main__":
    main()