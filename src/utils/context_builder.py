from src.utils.ollama_client import OllamaClient

class ContextEngineer:
    def __init__(self):
        self.ollama = OllamaClient()
    
    def count_tokens(self, text: str) -> int:
        """Rough token estimation"""
        return len(text.split())
    
    def summarize_if_needed(self, text: str, block_name: str, max_tokens: int) -> str:
        """Summarize text if it exceeds budget"""
        text = (str(text) or "").strip()
        
        if not text or self.count_tokens(text) <= max_tokens:
            return text
        
        # Simple truncation for now (or use Ollama for summarization)
        words = text.split()
        if len(words) > max_tokens:
            prompt = f"Summarize this in {max_tokens//2} words:\n\n{text}"
            return self.ollama.chat(prompt)
        return text
    
    def build_context_prompt(
        self,
        user_query: str,
        tool_output: str,
        chat_history: str,
        long_term_hits: str,
        tool_budget: int = 500,
        chat_budget: int = 300,
        memory_budget: int = 300
    ) -> str:
        """Build unified context"""
        
        tool_ctx = self.summarize_if_needed(tool_output, "TOOL OUTPUT", tool_budget)
        chat_ctx = self.summarize_if_needed(chat_history, "CHAT HISTORY", chat_budget)
        mem_ctx = self.summarize_if_needed(long_term_hits, "MEMORY", memory_budget)
        
        return f"""USER QUERY: {user_query}

TOOL OUTPUT (Priority 1 - Most Reliable):
{tool_ctx or "(none)"}

CHAT HISTORY (Priority 2 - Recent Context):
{chat_ctx or "(none)"}

LONG-TERM MEMORY (Priority 3 - Historical Context):
{mem_ctx or "(none)"}
"""
