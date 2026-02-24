from ctransformers import AutoModelForCausalLM

model_path = r"C:\Users\Jyoti\Desktop\Project\pregnancy_bot\pregnancy_chatbot\model\llama-2-7b-chat.Q4_K_M.gguf"
print(f"Model path: {model_path}")
print("Loading model... (this may take a minute)")

llm = AutoModelForCausalLM.from_pretrained(
    model_path,
    model_type="llama",
    context_length=2048,
    local_files_only=True
)
print("Model loaded!\n")

# Test question
question = "What are the early signs of pregnancy?"
prompt = f"[INST] {question} [/INST]"

print(f"Question: {question}")
print(f"Answer: {llm(prompt)}")