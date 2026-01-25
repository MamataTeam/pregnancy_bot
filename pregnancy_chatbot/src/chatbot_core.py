import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from llama_cpp import Llama
import numpy as np
from sentence_transformers import SentenceTransformer
import re

class PregnancyChatbot:
    def __init__(self, model_path: str):
        print("🤰 Initializing Pregnancy Care Chatbot...")
        
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        self.llm = Llama(
            model_path=model_path,
            n_ctx=1536,
            n_threads=8,
            n_gpu_layers=35,  
            n_batch=256,
            use_mmap=True,
            use_mlock=False,
            verbose=False
        )
        print("✅ LLM loaded!")
        
        # Load all data sources
        self.knowledge_base = self._load_knowledge_base()
        # print(f"✅ Loaded {len(self.knowledge_base)} knowledge entries")
        
        self.intents = self._load_intents()
        # print(f"✅ Loaded {len(self.intents)} intent categories")
        
        self.intent_responses = self._load_intent_responses()
        # print(f"✅ Loaded {len(self.intent_responses)} intent responses")
        
        self.safety_rules = self._load_safety_rules()
        
        self._create_embeddings()
        
        self.conversation_history = []
        
        # Safety keywords for critical detection
        self.safety_keywords = {
            'foods_to_avoid': ['raw papaya', 'papaya', 'raw fish', 'raw egg', 
                               'liver', 'alcohol', 'unpasteurized', 'deli meat',
                               'raw meat', 'sushi', 'soft cheese', 'blue cheese'],
            'danger_words': ['bleeding', 'severe pain', 'emergency', 'fever',
                            'contractions', 'fluid leaking', 'reduced movement'],
        }
        
        print("✅ Chatbot ready!\n")
    
    def _load_knowledge_base(self) -> List[Dict]:
        # """Load RAG knowledge base"""
        kb_path = Path("data/processed/rag_knowledge/knowledge_base.json")
        with open(kb_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _load_intents(self) -> Dict:
        """Load intent labels"""
        intent_path = Path("data/processed/intents/intent_labels.json")
        try:
            with open(intent_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return {intent['id']: intent for intent in data['intents']}
        except FileNotFoundError:
            print("⚠️ intent_labels.json not found, using empty intents")
            return {}
    
    def _load_intent_responses(self) -> Dict:
        """Load pre-written responses from train_combined.jsonl"""
        responses_path = Path("data/processed/fine_tuning/train_combined.jsonl")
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
            print("⚠️ train_combined.jsonl not found, using RAG only")
        
        return intent_map
    
    def _load_safety_rules(self) -> Dict:
        """Load safety rules"""
        rules_path = Path("data/safety_rules.json")
        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            default_rules = {
                "dangerous_medications": [],
                "excessive_consumption": [],
                "risky_activities": [],
                "emergency_keywords": []
            }
            rules_path.parent.mkdir(parents=True, exist_ok=True)
            with open(rules_path, 'w', encoding='utf-8') as f:
                json.dump(default_rules, f, indent=2)
            return default_rules
    
    def _create_embeddings(self):
        """Create embeddings for knowledge base"""
        texts = []
        for entry in self.knowledge_base:
            keywords = ' '.join(entry['metadata'].get('keywords', []))
            searchable_text = f"{entry['title']} {keywords} {entry['content']}"
            texts.append(searchable_text)
        
        self.embeddings = self.embedding_model.encode(texts, show_progress_bar=False)
    
    def classify_intent(self, query: str) -> Optional[Tuple[str, Dict]]:
        """Classify query intent using keyword matching"""
        query_lower = query.lower()
        
        intent_keywords = {
            'fatigue_and_weakness': ['tired', 'weak', 'exhausted', 'fatigue', 'energy', 'sleepy', 'weakness'],
            'pain_or_burning_during_urination': ['pain', 'burning', 'bathroom', 'pee', 'urination', 'uti', 'urinary'],
            'fever_tiredness_and_shakiness': ['fever', 'shaking', 'chills', 'temperature', 'shakiness', 'shaky'],
            'low_or_sad_mood': ['sad', 'depressed', 'mood', 'anxiety', 'anxious', 'worried', 'stress', 'crying'],
            'high_blood_pressure': ['blood pressure', 'hypertension', 'high bp', 'pressure high'],
            'high_glucose_levels': ['glucose', 'sugar', 'blood sugar', 'diabetes', 'glucose levels', 'sugar levels'],
            'preeclampsia': ['preeclampsia', 'pre-eclampsia', 'eclampsia'],
            'nausea_and_vomiting': ['nausea', 'vomiting', 'morning sickness', 'sick', 'throw up', 'nauseous'],
            'swelling': ['swelling', 'swollen', 'edema', 'puffy', 'feet swollen'],
            'headache': ['headache', 'head pain', 'migraine'],
            'bleeding': ['bleeding', 'blood', 'spotting'],
            'constipation': ['constipation', 'constipated', 'bowel movement'],
            'back_pain': ['back pain', 'backache', 'lower back'],
        }
        
        for intent_id, keywords in intent_keywords.items():
            if any(kw in query_lower for kw in keywords):
                intent_info = self.intents.get(intent_id, {
                    'id': intent_id,
                    'name': intent_id.replace('_', ' ').title(),
                    'priority': 'medium',
                    'requires_doctor': False
                })
                return (intent_id, intent_info)
        
        return None
    
    def get_intent_response(self, intent_id: str) -> Optional[str]:
        """Get a pre-written response for an intent"""
        if intent_id in self.intent_responses:
            responses = self.intent_responses[intent_id]
            if responses:
                return responses[0]['output']
        return None
    
    def detect_query_type(self, query: str) -> str:
        """Detect what type of query this is"""
        query_lower = query.lower()
        
        # Check for avoidance questions FIRST (highest priority)
        avoid_keywords = ['avoid', 'not eat', "shouldn't eat", 'should not eat',
                         'dangerous', 'unsafe', 'harmful', 'bad for', 'stay away',
                         'cannot eat', "can't eat", 'forbidden', 'restrict']
        if any(kw in query_lower for kw in avoid_keywords):
            return 'food_safety'
        
        # Check for specific safety questions
        if any(phrase in query_lower for phrase in ['can i eat', 'is it safe', 'safe to eat']):
            return 'food_safety'
        
        # Check for symptom queries
        symptom_keywords = ['why', 'feel', 'feeling', 'tired', 'weak', 'pain', 
                           'burning', 'nausea', 'vomiting', 'fever', 'bleeding', 
                           'headache', 'swelling', 'pressure', 'glucose', 'sugar',
                           'mood', 'sad', 'depressed']
        
        if any(kw in query_lower for kw in symptom_keywords):
            food_keywords = ['eat', 'food', 'diet', 'meal']
            if not any(fk in query_lower for fk in food_keywords):
                return 'symptom'
        
        # Food queries
        food_keywords = ['what to eat', 'what should i eat', 'foods', 'diet', 
                        'nutrition', 'vegetables', 'fruits', 'protein', 'dairy',
                        'meals', 'breakfast', 'lunch', 'dinner', 'snacks',
                        'food recommendations', 'what can i eat']
        
        if any(kw in query_lower for kw in food_keywords):
            if any(t in query_lower for t in ['first trimester', '1st trimester', 'early pregnancy', 'first 3 months']):
                return 'food_trimester_1'
            elif any(t in query_lower for t in ['second trimester', '2nd trimester', 'mid pregnancy', 'months 4-6']):
                return 'food_trimester_2'
            elif any(t in query_lower for t in ['third trimester', '3rd trimester', 'late pregnancy', 'months 7-9', 'last trimester']):
                return 'food_trimester_3'
            else:
                return 'food_general'
        
        return 'general'
    
    def detect_safety_concern(self, query: str) -> Optional[str]:
        """Detect if query involves safety-critical topics"""
        query_lower = query.lower()
        
        for food in self.safety_keywords['foods_to_avoid']:
            if food in query_lower:
                if any(phrase in query_lower for phrase in 
                      ['can i eat', 'can i have', 'is it safe', 'should i avoid', 'can i consume']):
                    return 'food_safety'
        
        for word in self.safety_keywords['danger_words']:
            if word in query_lower:
                return 'emergency'
        
        return None
    
    def find_relevant_knowledge(self, query: str, top_k: int = 8, 
                                min_similarity: float = 0.20) -> List[Dict]:
        """Find relevant knowledge with query type awareness"""
        
        query_lower = query.lower()
        query_type = self.detect_query_type(query)
        safety_concern = self.detect_safety_concern(query)
        
        if query_type == 'symptom':
            enhanced_query = f"{query} causes symptoms health pregnancy complications"
        elif query_type.startswith('food_'):
            enhanced_query = f"{query} nutrition diet dairy protein vegetables fruits nuts seeds grains cereals hydration meals trimester recommended foods"
            
            if 'trimester_1' in query_type:
                enhanced_query += " first trimester 1-12 weeks early pregnancy"
            elif 'trimester_2' in query_type:
                enhanced_query += " second trimester 13-27 weeks mid pregnancy"
            elif 'trimester_3' in query_type:
                enhanced_query += " third trimester 28-40 weeks late pregnancy"
        elif safety_concern == 'food_safety':
            enhanced_query = f"{query} avoid unsafe dangerous risk contractions"
        else:
            enhanced_query = query
        
        query_embedding = self.embedding_model.encode([enhanced_query])[0]
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        top_indices = np.argsort(similarities)[::-1]
        
        results = []
        for idx in top_indices[:top_k * 4]:
            if similarities[idx] >= min_similarity:
                entry = self.knowledge_base[idx].copy()
                entry['similarity_score'] = float(similarities[idx])
                
                if query_type.startswith('food_'):
                    title_lower = entry['title'].lower()
                    
                    food_categories = ['dairy', 'protein', 'vegetables', 'greens', 
                                     'fruits', 'nuts', 'seeds', 'grains', 'cereals',
                                     'hydration', 'fluids', 'meat']
                    
                    if any(cat in title_lower for cat in food_categories):
                        entry['similarity_score'] += 0.25
                        
                        if 'trimester_1' in query_type and ('first trimester' in title_lower):
                            entry['similarity_score'] += 0.15
                        elif 'trimester_2' in query_type and ('second trimester' in title_lower):
                            entry['similarity_score'] += 0.15
                        elif 'trimester_3' in query_type and ('third trimester' in title_lower):
                            entry['similarity_score'] += 0.15
                        elif query_type == 'food_general' and 'trimester' in title_lower:
                            entry['similarity_score'] += 0.10
                
                if query_type == 'symptom':
                    title_lower = entry['title'].lower()
                    symptom_terms = ['glucose', 'diabetes', 'pressure', 'anemia', 
                                   'fatigue', 'uti', 'infection', 'mood', 'pain']
                    if any(term in title_lower for term in symptom_terms):
                        entry['similarity_score'] += 0.20
                
                if safety_concern == 'food_safety':
                    if 'avoid' in entry['title'].lower():
                        entry['similarity_score'] += 0.35
                
                results.append(entry)
        
        results.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        return results[:top_k]
    
    def extract_foods_by_category(self, knowledge: List[Dict]) -> Dict[str, List[str]]:
        """Extract and categorize foods from knowledge base"""
        categories = {
            'Protein': [],
            'Dairy': [],
            'Vegetables': [],
            'Fruits': [],
            'Nuts & Seeds': [],
            'Grains': [],
            'Hydration': []
        }
        
        for kb in knowledge:
            title = kb['title'].lower()
            content = kb['content']
            
            # Extract food lists from content
            if 'protein' in title:
                categories['Protein'].extend(self._extract_food_items(content))
            if 'dairy' in title:
                categories['Dairy'].extend(self._extract_food_items(content))
            if 'vegetable' in title or 'greens' in title:
                categories['Vegetables'].extend(self._extract_food_items(content))
            if 'fruit' in title:
                categories['Fruits'].extend(self._extract_food_items(content))
            if 'nuts' in title or 'seeds' in title:
                categories['Nuts & Seeds'].extend(self._extract_food_items(content))
            if 'grain' in title or 'cereal' in title:
                categories['Grains'].extend(self._extract_food_items(content))
            if 'hydration' in title or 'fluid' in title:
                categories['Hydration'].extend(self._extract_food_items(content))
        
        # Remove duplicates and empty categories
        return {k: list(set(v))[:5] for k, v in categories.items() if v}
    
    def _extract_food_items(self, text: str) -> List[str]:
        """Extract individual food items from text"""
        foods = []
        
        # Split by common delimiters
        lines = text.replace('•', '\n').replace('-', '\n').split('\n')
        for line in lines:
            line = line.strip()
            if line and len(line) < 50:  # Food items are usually short
                # Remove numbers, bullets, etc.
                clean_line = re.sub(r'^\d+[\.)]\s*', '', line)
                clean_line = re.sub(r'^[•\-\*]\s*', '', clean_line)
                clean_line = clean_line.strip('.,;: ')
                
                if clean_line and len(clean_line.split()) <= 4:  # Max 4 words
                    foods.append(clean_line.title())
        
        return foods[:8]  # Limit to 8 items per category
    
    def build_prompt(self, query: str, relevant_knowledge: List[Dict], 
                     query_type: str, intent_response: Optional[str] = None,
                     safety_concern: Optional[str] = None) -> str:
        """Build prompt for high-quality LLM responses"""
        
        prompt = "[INST] <<SYS>>\n"
        prompt += "You are a professional pregnancy healthcare provider. Provide clear, medically accurate information.\n\n"
        
        prompt += "CRITICAL RULES:\n"
        # prompt += "1. Write 7-10 complete sentences in professional medical tone\n"
        prompt += "1. NO roleplay actions (*smiles*, *exhales*, etc.) - STRICTLY FORBIDDEN\n"
        prompt += "2. NO casual phrases ('You got this!', 'Don't worry!', 'You'll be fine!')\n"
        prompt += "3. NO greetings or meta-commentary ('Great question', 'I'd be happy to help')\n"
        prompt += "4. Start directly with medical explanation\n"
        prompt += "5. Use clear, factual medical language\n"
        prompt += "6. Write in flowing paragraphs, NOT lists or bullet points\n"
        prompt += "7. End with practical medical advice or when to see a doctor\n\n"
        
        if query_type == 'symptom':
            prompt += "FORMAT: Medical cause (2-3 sentences) → Why it happens (2-3 sentences) → Management strategies (3-4 sentences) → When to consult doctor (1 sentence)\n\n"
        elif query_type.startswith('food_'):
            prompt += "FORMAT: Why this nutrition matters (2 sentences) → Specific food recommendations integrated naturally in prose (4-5 sentences) → Benefits explanation (2 sentences) → Practical tips (1-2 sentences)\n\n"
        elif query_type == 'food_safety':
            prompt += "FORMAT: Clear yes/no answer (1 sentence) → Medical reason (2-3 sentences) → Risks explained (2-3 sentences) → Safe alternatives (2-3 sentences)\n\n"
        
        prompt += "<</SYS>>\n\n"
        
        # Add context from knowledge base
        if intent_response:
            prompt += f"MEDICAL REFERENCE:\n{intent_response[:400]}\n\n"
        
        if relevant_knowledge:
            prompt += "MEDICAL INFORMATION:\n"
            for kb in relevant_knowledge[:6]:
                excerpt = kb['content'][:450]
                prompt += f"• {kb['title']}: {excerpt}\n\n"
        
        prompt += f"PATIENT QUESTION: {query}\n\n"
        prompt += "PROFESSIONAL MEDICAL RESPONSE (7-10 sentences, no roleplay, natural prose): [/INST]\n\n"
        
        return prompt
    
    def clean_response(self, response: str, query: str, 
                      relevant_knowledge: List[Dict],
                      query_type: str,
                      safety_concern: Optional[str] = None) -> str:
        """Clean and enhance response for professional quality"""
        
        cleaned = response.strip()
        
        # Remove ALL roleplay and casual elements AGGRESSIVELY
        bad_patterns = [
            r'\*[^*]+\*',  # Remove *any action*
            r'😊|🤰|❤️|💕|👍|✨|😄|🙂',  # Remove emojis
            r"(?:You got this|Don't worry|You'll be fine|Stay strong|You're doing great|Hang in there)[!.]*",
            r"(?:I'm here for you|I'm here to help|I can help|I'm here to support)[!.]*",
            r"(?:Great|Good|Excellent)\s+(?:question|I'd be happy to help|let me help)",
            r"(?:Of course|Certainly|Sure|Absolutely)[!,.\s]+",
            r"(?:Let me|Allow me to)\s+(?:explain|help|tell you)",
            r"^(?:Here (?:is|are)|Here's)\s+(?:what|some)[^:]*:\s*",
            r"Pregnancy healthcare assistant,?\s*",
            r"(?:Some|Many)\s*recommended\s*",
        ]
        
        for pattern in bad_patterns:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        # Remove bullet points and lists
        cleaned = re.sub(r'^\s*[•\-\*➤→]\s*', '', cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r'^\s*\d+[\.)]\s*', '', cleaned, flags=re.MULTILINE)
        
        # Remove section headers
        cleaned = re.sub(r'(?:First|Second|Third)\s*Trimester\s*[:\-]\s*', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'(?:Protein|Dairy|Vegetables?|Fruits?|Grains?|Nuts?|Seeds?)\s*[:\-]\s*', '', cleaned, flags=re.IGNORECASE)
        
        # Clean whitespace
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        cleaned = re.sub(r'\s*\.\s*\.', '.', cleaned)
        
        # Safety-critical food responses
        # if safety_concern == 'food_safety':
        #     query_lower = query.lower()
            
        #     if 'sushi' in query_lower or 'raw fish' in query_lower:
        #         return ("Raw fish and sushi should be avoided during pregnancy due to the risk of harmful bacteria and parasites "
        #                 "like listeria, salmonella, and toxoplasmosis. These pathogens can cause serious food poisoning that may lead "
        #                 "to miscarriage, premature delivery, or severe illness in your baby. Raw fish can also contain high levels of "
        #                 "mercury, which affects your baby's developing nervous system. Fully cooked fish is not only safe but highly "
        #                 "beneficial during pregnancy. Fish like salmon, mackerel, and sardines provide essential omega-3 fatty acids "
        #                 "(DHA and EPA) that support your baby's brain and eye development. You can enjoy cooked sushi rolls, grilled "
        #                 "fish, baked salmon, or fish curries. If you're craving the sushi experience, try vegetarian rolls with avocado "
        #                 "and cucumber, or cooked options like tempura shrimp rolls.")
            
        #     elif 'papaya' in query_lower and any(w in query_lower for w in ['raw', 'eat', 'safe']):
        #         return ("Raw or semi-ripe papaya should be avoided during pregnancy, especially in the first trimester. Unripe papaya "
        #                 "contains high concentrations of latex, which can trigger uterine contractions and potentially lead to miscarriage "
        #                 "or premature labor. The latex in raw papaya also contains papain, an enzyme that can weaken the vital membranes "
        #                 "supporting the fetus. However, fully ripe papaya (with yellow or orange skin) is actually quite nutritious and "
        #                 "safe to eat in moderation. Ripe papaya is an excellent source of vitamins A and C, folate, and fiber, which can "
        #                 "help with digestion and constipation during pregnancy. When selecting papaya, choose ones that are completely ripe "
        #                 "with no traces of green, and consider cooking it if you have any doubts. You can enjoy ripe papaya in fruit salads, "
        #                 "smoothies, or even cooked in desserts.")
            
        #     elif 'raw egg' in query_lower or ('egg' in query_lower and any(w in query_lower for w in ['raw', 'undercooked'])):
        #         return ("Raw or undercooked eggs should be strictly avoided during pregnancy because they can contain Salmonella bacteria, "
        #                 "which causes severe food poisoning. Salmonella infection during pregnancy can lead to dehydration, high fever, and "
        #                 "in rare cases, can trigger early labor or cause infection in your baby. The risk isn't worth taking since Salmonella "
        #                 "can be present even in clean, uncracked eggs. Always cook eggs until both the white and yolk are completely firm, "
        #                 "which means no runny yolks, soft-boiled eggs, or sunny-side-up eggs. Be cautious of foods that may contain raw eggs, "
        #                 "such as homemade mayonnaise, Caesar salad dressing, hollandaise sauce, raw cookie dough, or mousse. Restaurant eggs "
        #                 "are generally safer if you request them well-done. If you love soft eggs, wait until after pregnancy, or look for "
        #                 "pasteurized eggs which are heat-treated to kill bacteria.")
        
        # # Truncate to 7-10 sentences
        # sentences = [s.strip() for s in re.split(r'[.!?]+', cleaned) if s.strip() and len(s.split()) >= 5]
        # if len(sentences) > 10:
        #     cleaned = '. '.join(sentences[:10]) + '.'
        # elif len(sentences) >= 3:
        #     cleaned = '. '.join(sentences) + '.'
        
        # Capitalize first letter
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]
        
        return cleaned
    
    def generate_response(self, query: str) -> Dict:
        """Generate response using intent + RAG hybrid approach"""
        
        # Handle greetings
        greetings = ['hi', 'hello', 'hey', 'good morning', 'good evening', 'namaste']
        if query.lower().strip() in greetings:
            return {
                'answer': "Hello! I'm here to help answer your pregnancy-related questions. Whether you're curious about nutrition, symptoms, safety concerns, or general pregnancy health, feel free to ask anything.",
                'language': 'en',
                'confidence': 'high',
                'sources': 0
            }
        
        # Step 1: Intent classification
        intent_match = self.classify_intent(query)
        intent_response = None
        intent_info = None
        
        if intent_match:
            intent_id, intent_info = intent_match
            intent_response = self.get_intent_response(intent_id)
        
        # Step 2: Query type and safety detection
        query_type = self.detect_query_type(query)
        safety_concern = self.detect_safety_concern(query)
        
        # Step 3: RAG context retrieval
        top_k = 8 if query_type.startswith('food_') else 6
        relevant_knowledge = self.find_relevant_knowledge(query, top_k=top_k)
        
        if not relevant_knowledge or relevant_knowledge[0]['similarity_score'] < 0.20:
            if intent_response:
                return {
                    'answer': intent_response,
                    'language': 'en',
                    'confidence': 'high',
                    'intent': intent_info.get('name', ''),
                    'requires_doctor': intent_info.get('requires_doctor', False)
                }
            else:
                return {
                    'answer': "I don't have specific information about that topic in my current knowledge base. For accurate guidance, I recommend consulting your healthcare provider who can give you personalized advice.",
                    'language': 'en',
                    'confidence': 'low',
                    'sources': 0
                }
        
        # Step 4: Build prompt with all context
        prompt = self.build_prompt(query, relevant_knowledge, query_type, 
                                   intent_response, safety_concern)
        
        # Step 5: Generate with LLM
        response = self.llm(
            prompt,
            max_tokens=320,
            temperature=0.35,
            top_p=0.85,
            repeat_penalty=1.25,
            stop=["[INST]", "</s>", "\n\nPATIENT:", "\n\nQUESTION:", "*"],
            echo=False
        )
        
        # Step 6: Clean and validate response
        answer = response['choices'][0]['text'].strip()
        answer = self.clean_response(answer, query, relevant_knowledge, query_type, safety_concern)
        
        # Fallback to intent response if LLM output is poor
        if len(answer) < 100 and intent_response:
            answer = intent_response
        
        # Step 7: Add safety warnings if needed
        if safety_concern == 'emergency':
            if "healthcare provider" not in answer.lower():
                answer += " If you're experiencing severe symptoms, please contact your healthcare provider immediately."
        
        if intent_info and intent_info.get('requires_doctor') and intent_info.get('priority') == 'high':
            if "healthcare provider" not in answer.lower() and "doctor" not in answer.lower():
                answer += " Please consult your healthcare provider for proper evaluation."
        
        return {
            'answer': answer,
            'language': 'en',
            'confidence': 'high' if relevant_knowledge[0]['similarity_score'] > 0.45 else 'medium',
            'sources': len(relevant_knowledge),
            'source_titles': [kb['title'] for kb in relevant_knowledge[:3]],
            'query_type': query_type,
            'intent': intent_info.get('name', '') if intent_info else None,
            'requires_doctor': intent_info.get('requires_doctor', False) if intent_info else False
        }
    
    def chat(self, query: str) -> str:
        """Main chat interface"""
        result = self.generate_response(query)
        return result['answer']


def main():
    """Main function"""
    model_path = "model/llama-2-7b-chat.Q4_K_M.gguf"
    
    try:
        chatbot = PregnancyChatbot(model_path)
    except Exception as e:
        print(f"❌ Error: {e}")
        return
    
    print("💬 Ask your pregnancy questions (type 'quit' to exit)\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\n👋 Take care!")
                break
            
            response = chatbot.chat(user_input)
            print(f"🤖 {response}\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}\n")


if __name__ == "__main__":
    main()