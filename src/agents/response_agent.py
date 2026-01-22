from src.utils.ollama_client import OllamaClient

class ResponseGenerator:
    def __init__(self):
        self.ollama = OllamaClient()
        self.system_prompt = """You are a helpful AI assistant that answers questions based on provided context.

Rules:
1. Use ONLY the information from the context provided
2. If context is insufficient, say so clearly
3. Be concise and factual
4. Prioritize information in this order:
   - Tool outputs (most reliable)
   - Long-term memory
   - Recent chat history
"""
        print("✅ Created Ollama-powered response generator")
    
    def generate(self, context_prompt: str) -> str:
        """Generate final response from engineered context"""
        full_prompt = f"{self.system_prompt}\n\n{context_prompt}"
        return self.ollama.chat(full_prompt)
