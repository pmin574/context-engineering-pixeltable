import pixeltable as pxt
from src.utils.ollama_client import OllamaClient


class ToolCallingAgent:
    def __init__(self, tools: list):
        self.agent_name = "context_engineering.agent"
        self.ollama = OllamaClient()
        self.tools = {tool.__name__: tool for tool in (tools or [])}

        # Create a simple memory table
        try:
            pxt.create_dir("context_engineering", if_exists="ignore")
            self.memory_table = pxt.create_table(
                f"{self.agent_name}.memory",
                {
                    "role": pxt.String,
                    "content": pxt.String,
                    "timestamp": pxt.Timestamp
                },
                if_exists="ignore"
            )
        except Exception:
            try:
                self.memory_table = pxt.get_table(f"{self.agent_name}.memory")
            except Exception:
                self.memory_table = None

        print("✅ Created Ollama-powered agent")

    def query(self, user_input: str) -> str:
        """
        Execute query with simple tool calling:
        - If the query looks document-related, run RAG retrieval then answer with context
        - Otherwise, plain chat
        """
        docy = any(w in user_input.lower() for w in ["document", "search", "find", "pdf", "file", "about", "summarize"])

        if docy and "find_documents" in self.tools:
            try:
                results = self.tools["find_documents"](user_input, top_k=5)
                context = "\n\n".join(
                    [r.get("text", "") for r in results if isinstance(r, dict) and r.get("text")]
                ).strip()

                if context:
                    prompt = (
                        "Based on the following document excerpts, answer the question.\n\n"
                        f"Question: {user_input}\n\n"
                        f"Document excerpts:\n{context}\n\n"
                        "Answer:"
                    )
                    response = self.ollama.chat(prompt)
                else:
                    response = (
                        "I tried searching your ingested document(s), but didn’t retrieve any text excerpts. "
                        "This can happen if the PDF is scanned images, encrypted, or has little extractable text. "
                        "Try asking a more specific question (names, headings, keywords), or try a text-based PDF."
                    )

                self._save_to_memory("user", user_input)
                self._save_to_memory("assistant", response)
                return response

            except Exception as e:
                print(f"⚠️ Tool error: {e}")

        # Regular chat without tools
        response = self.ollama.chat(user_input)
        self._save_to_memory("user", user_input)
        self._save_to_memory("assistant", response)
        return response

    def _save_to_memory(self, role: str, content: str):
        if self.memory_table:
            try:
                from datetime import datetime
                self.memory_table.insert([{
                    "role": role,
                    "content": content,
                    "timestamp": datetime.now()
                }])
            except Exception:
                pass

