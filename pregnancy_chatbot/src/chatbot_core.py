import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from llama_cpp import Llama
import numpy as np
from sentence_transformers import SentenceTransformer
import re
import threading


class PregnancyChatbot:

    def __init__(self, model_path: str):

        print("🤰 Initializing Pregnancy Care Chatbot...")

        # ✅ FIX 1: absolute base dir
        self.BASE_DIR = Path(__file__).parent.parent

        # thread safety
        self.lock = threading.Lock()

        self.embedding_model = SentenceTransformer(
            'all-MiniLM-L6-v2'
        )

        # ✅ FIX 2: safer GPU setting
        self.llm = Llama(

            model_path=model_path,

            n_ctx=2048,

            n_threads=8,

            n_gpu_layers=0,  # change to 35 only if GPU works

            n_batch=256,

            verbose=False
        )

        print("✅ LLM loaded!")

        # Load data
        self.knowledge_base = self._load_knowledge_base()

        self.intents = self._load_intents()

        self.intent_responses = self._load_intent_responses()

        self.safety_rules = self._load_safety_rules()

        self._create_embeddings()

        self.conversation_history = []

        print("✅ Chatbot ready!\n")

    # ---------------------------------------------------

    def _load_knowledge_base(self):

        path = self.BASE_DIR / \
            "data/processed/rag_knowledge/knowledge_base.json"

        try:

            with open(path, encoding="utf-8") as f:

                return json.load(f)

        except Exception as e:

            print("⚠ KB load error:", e)

            return []

    # ---------------------------------------------------

    def _load_intents(self):

        path = self.BASE_DIR / \
            "data/processed/intents/intent_labels.json"

        try:

            with open(path, encoding="utf-8") as f:

                data = json.load(f)

                return {

                    intent['id']: intent

                    for intent in data['intents']
                }

        except:

            print("⚠ intents missing")

            return {}

    # ---------------------------------------------------

    def _load_intent_responses(self):

        path = self.BASE_DIR / \
            "data/processed/fine_tuning/train_combined.jsonl"

        intent_map = {}

        try:

            with open(path, encoding="utf-8") as f:

                for line in f:

                    item = json.loads(line)

                    intent = item.get("intent")

                    if intent:

                        intent_map.setdefault(

                            intent, []

                        ).append(item["output"])

        except:

            print("⚠ intent responses missing")

        return intent_map

    # ---------------------------------------------------

    def _load_safety_rules(self):

        path = self.BASE_DIR / "data/safety_rules.json"

        try:

            with open(path, encoding="utf-8") as f:

                return json.load(f)

        except:

            return {}

    # ---------------------------------------------------

    def _create_embeddings(self):

        texts = [

            entry["content"]

            for entry in self.knowledge_base
        ]

        if texts:

            self.embeddings = self.embedding_model.encode(

                texts,

                show_progress_bar=False
            )

        else:

            self.embeddings = np.array([])

    # ---------------------------------------------------

    def find_relevant_knowledge(self, query, top_k=5):

        # ✅ FIX numpy crash
        if len(self.embeddings) == 0:

            return []

        query_emb = self.embedding_model.encode([query])[0]

        similarities = np.dot(

            self.embeddings,

            query_emb

        ) / (

            np.linalg.norm(self.embeddings, axis=1)

            * np.linalg.norm(query_emb)

        )

        top_idx = np.argsort(similarities)[::-1][:top_k]

        return [

            self.knowledge_base[i]

            for i in top_idx
        ]

    # ---------------------------------------------------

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

    def generate(self, prompt):

        with self.lock:

            output = self.llm(

                prompt,

                max_tokens=200,

                temperature=0.35,

                top_p=0.9

            )

        return output["choices"][0]["text"]

    # ---------------------------------------------------

    def chat(self, query):
     try:
        relevant = self.find_relevant_knowledge(query)
        context = relevant  # pass full relevant items, not just text

        # Default query_type; could later be 'symptom', 'food', etc.
        query_type = "general"

        prompt = self.build_prompt(
            query=query,
            relevant_knowledge=relevant,
            query_type=query_type
        )

        answer = self.generate(prompt)
        cleaned_answer = self.clean_response(answer, query, relevant, query_type)

        return cleaned_answer

     except Exception as e:
        print("Chatbot error:", e)
        return "Error generating response"