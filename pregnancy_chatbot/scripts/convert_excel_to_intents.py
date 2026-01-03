import json
import re
import os
import pandas as pd

def create_directories():
    """Create necessary directories if they don't exist"""
    dirs = ['../data/raw']
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    print("✅ Directories created/verified")

def convert_excel_to_intents(input_file, output_file):
    """Convert Excel data to intents format"""
    
    print("\n📖 Reading Excel data file...")
    
    try:
        # Read Excel file
        df = pd.read_excel(input_file)
        print(f"✅ Loaded {len(df)} rows from Excel file")
    except FileNotFoundError:
        print(f"❌ Error: Could not find {input_file}")
        print("   Please make sure your Excel file is in the correct location.")
        return
    except Exception as e:
        print(f"❌ Error reading Excel file: {e}")
        return
    
    print("\n🔄 Converting Excel data to intents format...")
    intents = []
    
    for index, row in df.iterrows():
        category = str(row['Category']).strip()
        information = str(row['Information']).strip()
        
        # Skip empty rows
        if pd.isna(row['Category']) or pd.isna(row['Information']):
            continue
        
        # Use category as the tag
        tag = category
        
        # Create context from the category
        context_set = f"Information about {category.lower()}"
        
        # Generate a question pattern from the category
        # Example: "GENERAL INFORMATION" -> "Tell me about general information"
        question_pattern = f"Tell me about {category.lower()}"
        
        # Create intent object
        intent = {
            "tag": tag,
            "context_set": context_set,
            "patterns": [
                question_pattern,
                f"What is {category.lower()}?",
                f"Information about {category.lower()}",
                category
            ],
            "responses": [information]
        }
        
        intents.append(intent)
    
    # Create final structure
    output_data = {"intents": intents}
    
    # Write to output file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)
    
    print(f"✅ Converted {len(intents)} Excel rows to intents format")
    print(f"✅ Output saved to: {output_file}")

def main():
    print("="*60)
    print("🚀 EXCEL TO INTENTS CONVERSION SCRIPT")
    print("="*60)
    
    # Create directories
    create_directories()
    
    # File paths
    input_file = '../data/raw/pregabot.xlsx'
    output_file = '../data/raw/pregabot_intents_format.json'
    
    # Convert
    convert_excel_to_intents(input_file, output_file)
    
    print("\n" + "="*60)
    print("✅ Conversion complete!")
    print("="*60)

if __name__ == "__main__":
    main()