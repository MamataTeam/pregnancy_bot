#!/bin/bash

echo "🚀 Setting up Pregnancy Chatbot Project"
echo "========================================"

# Create all directories
echo "📁 Creating directories..."
mkdir -p data/raw
mkdir -p data/processed/fine_tuning
mkdir -p data/processed/intents
mkdir -p data/processed/rag_knowledge
mkdir -p model
mkdir -p scripts
mkdir -p src
mkdir -p notebooks

echo "✅ Directories created!"

# Check if data file exists
if [ ! -f "data/raw/mother_intents_patterns_responses_data.json" ]; then
    echo "⚠️  Please place your data file in:"
    echo "   data/raw/mother_intents_patterns_responses_data.json"
    exit 1
fi

# Run conversion
echo ""
echo "🔄 Converting data..."
python scripts/convert_data.py

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Install dependencies: pip install -r requirements.txt"
echo "2. Download Llama model to model/ folder"
echo "3. Start training or building your chatbot!"