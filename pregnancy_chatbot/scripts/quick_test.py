"""Quick test - Check if everything is ready"""
import sys
from pathlib import Path

print("🔍 Checking setup...\n")

# Check model
model_path = Path("model/llama-2-7b-chat.Q3_K_M.gguf")
if model_path.exists():
    size_gb = model_path.stat().st_size / (1024**3)
    print(f"✅ Model file found! ({size_gb:.2f} GB)")
else:
    print("❌ Model file NOT found!")
    print(f"Expected: {model_path.absolute()}")
    print("\nWait for download to complete, then move file here.")

# Check data files
print("\nData files:")
data_files = {
    "Intents": "data/processed/intents/intent_labels.json",
    "Knowledge Base": "data/processed/rag_knowledge/knowledge_base.json",
    "Training Data": "data/processed/fine_tuning/train_combined.jsonl"
}

all_good = True
for name, file in data_files.items():
    path = Path(file)
    if path.exists():
        print(f"✅ {name}")
    else:
        print(f"❌ {name} - MISSING")
        all_good = False

if all_good and model_path.exists():
    print("\n🎉 Everything ready! Run: python src/chatbot_core.py")
else:
    print("\n⚠️  Some files missing. Check above.")