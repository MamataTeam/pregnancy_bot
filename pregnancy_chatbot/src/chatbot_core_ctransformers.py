import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from ctransformers import AutoModelForCausalLM
import numpy as np
from sentence_transformers import SentenceTransformer
import re

class PregnancyChatbot:
    def __init__(self, model_path: str):
        print(" Initializing Pregnancy Care Chatbot...")
        
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Use ctransformers instead of llama_cpp
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_path,
            model_type="llama",
            context_length=1536,
            threads=8,
            gpu_layers=35,
            local_files_only=True
        )
        #print(" LLM loaded!")
        
        # Load all data sources
        self.knowledge_base = self._load_knowledge_base()
        #print(f" Loaded {len(self.knowledge_base)} knowledge entries")
        
        self.intents = self._load_intents()
        
        self.intent_responses = self._load_intent_responses()
        
        self.safety_rules = self._load_safety_rules()
        
        self._create_embeddings()
        
        self.conversation_history = []
        
        #print("✅ Chatbot ready!\n")
    
    def _load_knowledge_base(self) -> List[Dict]:
        kb_path = Path(r"pregnancy_chatbot\data\processed\rag_knowledge\knowledge_base.json")
        with open(kb_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _load_intents(self) -> Dict:
        intent_path = Path(r"pregnancy_chatbot\data\processed\intent\intent_labels.json")
        try:
            with open(intent_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return {intent['id']: intent for intent in data['intents']}
        except FileNotFoundError:
            print("⚠️ intent_labels.json not found, using empty intents")
            return {}
    
    def _load_intent_responses(self) -> Dict:
        responses_path = Path(r"pregnancy_chatbot\data\fine_tuning\train_combined.jsonl")
        intent_map = {}
        
        try:
            with open(responses_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        intent_id = item.get('intent')
                        if intent_id:
                            if intent_id not in intent_map:
                                intent_map[intent_id] = []
                            intent_map[intent_id].append({
                                'instruction': item.get('instruction', ''),
                                'output': item.get('output', ''),
                                'context': item.get('context', '')
                            })
        except FileNotFoundError:
            print("⚠️ fine_tuning.jsonl not found, using RAG only")
        
        return intent_map
    
    def _load_safety_rules(self) -> Dict:
        return {
            "dangerous_medications": [],
            "excessive_consumption": [],
            "risky_activities": [],
            "emergency_keywords": []
        }
    
    def _create_embeddings(self):
        texts = []
        for entry in self.knowledge_base:
            keywords = ' '.join(entry['metadata'].get('keywords', []))
            searchable_text = f"{entry['title']} {keywords} {entry['content']}"
            texts.append(searchable_text)
        
        self.embeddings = self.embedding_model.encode(texts, show_progress_bar=False)
    
    def find_relevant_knowledge(self, query: str, top_k: int = 6, 
                                min_similarity: float = 0.20) -> List[Dict]:
        """Find relevant knowledge"""
        query_embedding = self.embedding_model.encode([query])[0]
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        top_indices = np.argsort(similarities)[::-1]
        
        results = []
        for idx in top_indices[:top_k * 2]:
            if similarities[idx] >= min_similarity:
                entry = self.knowledge_base[idx].copy()
                entry['similarity_score'] = float(similarities[idx])
                results.append(entry)
        
        results.sort(key=lambda x: x['similarity_score'], reverse=True)
        return results[:top_k]
    
    def build_prompt(self, query: str, relevant_knowledge: List[Dict]) -> str:
        """Build prompt for LLM"""
        prompt = "[INST] <<SYS>>\n"
        prompt += "You are a professional pregnancy healthcare provider. Provide clear, medically accurate information.\n\n"
        prompt += "RULES:\n"
        prompt += "1. Write 5-10 complete sentences in professional tone\n"
        prompt += "2. NO roleplay actions or casual phrases\n"
        prompt += "3. Start directly with medical explanation\n"
        prompt += "4. Use clear, factual language\n"
        prompt += "5. End with practical advice\n\n"
        prompt += "<</SYS>>\n\n"
        
        if relevant_knowledge:
            prompt += "MEDICAL INFORMATION:\n"
            for kb in relevant_knowledge[:4]:
                excerpt = kb['content'][:400]
                prompt += f"• {kb['title']}: {excerpt}\n\n"
        
        prompt += f"QUESTION: {query}\n\n"
        prompt += "PROFESSIONAL ANSWER: [/INST]\n\n"
        
        return prompt
    
    def clean_response(self, response: str) -> str:
        """Clean response"""
        cleaned = response.strip()
        # Remove roleplay and casual elements
        bad_patterns = [
            r'\*[^*]+\*',
            r'😊|🤰|❤️|💕|👍|✨',
            r"(?:You got this|Don't worry|You'll be fine)[!.]*",
            r"(?:Great question|I'd be happy to help)[!,.\s]*",
        ]
        for pattern in bad_patterns:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)

        # Remove bullet points
        cleaned = re.sub(r'^\s*[•\-\*]\s*', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'^\s*\d+[\.)]\s*', '', cleaned, flags=re.MULTILINE)

        # Clean whitespace
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()

        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]
        return cleaned
    
    def generate_response(self, query: str) -> Dict:
        """Generate response"""
        # Handle greetings
        greetings = ['hi', 'hello', 'hey', 'good morning', 'good evening', 'namaste']
        if query.lower().strip() in greetings:
            return {
                'answer': "Hello! I'm here to help answer your pregnancy-related questions. Feel free to ask anything about nutrition, symptoms, or safety concerns.",
                'confidence': 'high'
            }
        
        # Find relevant knowledge
        relevant_knowledge = self.find_relevant_knowledge(query, top_k=6)
        
        if not relevant_knowledge or relevant_knowledge[0]['similarity_score'] < 0.25:
            return {
                'answer': "I don't have specific information about that topic in my knowledge base. Please consult your healthcare provider for personalized advice.",
                'confidence': 'low',
                'sources': 0
            }
        
        # Build prompt
        prompt = self.build_prompt(query, relevant_knowledge)
        
        #print(f" Found {len(relevant_knowledge)} relevant sources")
        #print(f" Top match: {relevant_knowledge[0]['title']} (score: {relevant_knowledge[0]['similarity_score']:.2f})")
        
        # Generate with LLM
        #print("Generating response...")
        answer = self.llm(
            prompt,
            max_new_tokens=700,
            temperature=0.4,
            top_p=0.85,
            repetition_penalty=1.2,
            stop=["[INST]", "</s>", "\n\nQUESTION:", "*"]
        )
        
        # Clean response
        answer = self.clean_response(answer)
        
        return {
            'answer': answer,
            'confidence': 'high' if relevant_knowledge[0]['similarity_score'] > 0.45 else 'medium',
            'sources': len(relevant_knowledge),
            'source_titles': [kb['title'] for kb in relevant_knowledge[:3]]
        }
    
    def chat(self, query: str) -> str:
        """Main chat interface"""
        result = self.generate_response(query)
        return result['answer']


def main():
    model_path = r"C:\Users\Jyoti\Desktop\Project\pregnancy_bot\pregnancy_chatbot\model\llama-2-7b-chat.Q3_K_M.gguf"
    
    try:
        chatbot = PregnancyChatbot(model_path)
    except Exception as e:
        print(f" Error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print(" Ask your pregnancy questions (type 'quit' to exit)\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\n Take care!")
                break
            
            response = chatbot.chat(user_input)
            print(f"\n {response}\n")
            
        except KeyboardInterrupt:
            print("\n\n Goodbye!")
            break
        except Exception as e:
            print(f" Error: {e}\n")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()