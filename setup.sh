#!/bin/bash
# Update Context Engineering Pipeline to use Ollama (Local LLM)
# Run this from your ContextEngineeringPipeline directory

echo "🔧 Updating to use Ollama (local LLM)..."

# Update requirements.txt to remove OpenAI and add requests
cat > requirements.txt << 'EOF'
pixeltable
sentence-transformers
lancedb
faiss-cpu
pypdf
python-dotenv
tiktoken
numpy
pandas
requests
EOF

# Update .env (no API key needed!)
cat > .env << 'EOF'
# No API key needed for Ollama!
EMBEDDING_MODEL=intfloat/e5-large-v2
CHUNK_SIZE=300
OLLAMA_MODEL=llama3.2
OLLAMA_URL=http://localhost:11434
EOF

# Create Ollama client utility
cat > src/utils/ollama_client.py << 'EOF'
import requests
import json
import os

class OllamaClient:
    def __init__(self, base_url=None, model=None):
        self.base_url = base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
    
    def chat(self, messages, stream=False):
        """Send chat request to Ollama"""
        # Convert messages to Ollama format
        if isinstance(messages, str):
            prompt = messages
        else:
            # Handle list of message dicts
            prompt = "\n".join([
                f"{msg.get('role', 'user')}: {msg.get('content', msg)}"
                if isinstance(msg, dict) else str(msg)
                for msg in (messages if isinstance(messages, list) else [messages])
            ])
        
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream
        }
        
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            
            if stream:
                return response
            else:
                result = response.json()
                return result.get("response", "")
        except requests.exceptions.RequestException as e:
            print(f"❌ Ollama error: {e}")
            print(f"   Make sure Ollama is running: ollama serve")
            return "Error: Could not connect to Ollama. Make sure it's running."
    
    def test_connection(self):
        """Test if Ollama is running and model is available"""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            models = response.json().get("models", [])
            model_names = [m["name"] for m in models]
            
            if self.model in model_names or f"{self.model}:latest" in model_names:
                print(f"✅ Ollama connected! Using model: {self.model}")
                return True
            else:
                print(f"⚠️  Model '{self.model}' not found.")
                print(f"   Available models: {model_names}")
                print(f"   Run: ollama pull {self.model}")
                return False
        except:
            print("❌ Cannot connect to Ollama.")
            print("   Make sure Ollama is running: ollama serve")
            return False
EOF

# Update tool_agent.py to use Ollama
cat > src/agents/tool_agent.py << 'EOF'
import pixeltable as pxt
from src.utils.ollama_client import OllamaClient

class ToolCallingAgent:
    def __init__(self, tools: list):
        self.agent_name = "context_engineering.agent"
        self.ollama = OllamaClient()
        self.tools = {tool.__name__: tool for tool in tools if tools}
        
        # Create a simple memory table
        try:
            pxt.create_dir("context_engineering", if_not_exists="ignore")
            self.memory_table = pxt.create_table(
                f"{self.agent_name}.memory",
                {
                    "role": pxt.String,
                    "content": pxt.String,
                    "timestamp": pxt.Timestamp
                },
                if_exists="ignore"
            )
        except:
            try:
                self.memory_table = pxt.get_table(f"{self.agent_name}.memory")
            except:
                self.memory_table = None
        
        print(f"✅ Created Ollama-powered agent")
    
    def query(self, user_input: str) -> str:
        """Execute query with tool calling"""
        # Simple tool calling: check if query mentions documents
        if any(word in user_input.lower() for word in ['document', 'search', 'find', 'pdf', 'file']):
            # Use RAG tool
            if 'find_documents' in self.tools:
                try:
                    results = self.tools['find_documents'](user_input)
                    context = "\n".join([r.get('text', '') for r in results if 'text' in r])
                    
                    prompt = f"""Based on the following document excerpts, answer the question.

Question: {user_input}

Document excerpts:
{context}

Answer:"""
                    response = self.ollama.chat(prompt)
                    
                    # Save to memory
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
        """Save interaction to memory"""
        if self.memory_table:
            try:
                from datetime import datetime
                self.memory_table.insert([{
                    "role": role,
                    "content": content,
                    "timestamp": datetime.now()
                }])
            except:
                pass
    
    def get_memory(self) -> str:
        """Retrieve conversation history"""
        try:
            if self.memory_table:
                df = self.memory_table.select(
                    self.memory_table.role,
                    self.memory_table.content
                ).collect()
                return "\n".join([
                    f"{row['role']}: {row['content']}"
                    for _, row in df.iterrows()
                ])
        except:
            pass
        return ""
EOF

# Update response_agent.py to use Ollama
cat > src/agents/response_agent.py << 'EOF'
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
EOF

# Update context_builder.py (no changes needed for summarization, but simplify)
cat > src/utils/context_builder.py << 'EOF'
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
EOF

# Update main.py
cat > main.py << 'EOF'
from dotenv import load_dotenv
from src.ingestion.document_loader import DocumentIngestion
from src.agents.tool_agent import ToolCallingAgent
from src.memory.memory_manager import MemoryManager
from src.utils.context_builder import ContextEngineer
from src.agents.response_agent import ResponseGenerator
from src.tools.tool_definitions import get_all_tools
from src.utils.ollama_client import OllamaClient

load_dotenv()

class ContextEngineeringPipeline:
    def __init__(self):
        print("\n" + "="*60)
        print("🚀 Context Engineering Pipeline (Ollama Edition)")
        print("="*60 + "\n")
        
        # Test Ollama connection first
        ollama = OllamaClient()
        if not ollama.test_connection():
            print("\n⚠️  Please start Ollama and download a model:")
            print("   1. Open a new terminal and run: ollama serve")
            print("   2. Then run: ollama pull llama3.2")
            print("   3. Come back and run this script again\n")
            return
        
        print("🔧 Initializing pipeline components...\n")
        
        # 1. Setup document ingestion
        self.ingestion = DocumentIngestion()
        self.ingestion.add_embedding_index()
        
        # 2. Setup tools
        tools = get_all_tools()
        
        # 3. Create agent
        self.agent = ToolCallingAgent(tools)
        
        # 4. Setup memory
        self.memory = MemoryManager(self.agent.agent_name)
        
        # 5. Initialize context engineer
        self.context_engineer = ContextEngineer()
        
        # 6. Create response generator
        self.response_gen = ResponseGenerator()
        
        print("\n✅ Pipeline ready! No API key needed!\n")
    
    def ingest_documents(self, file_paths: list):
        """Load documents into the system"""
        print(f"\n📄 Ingesting {len(file_paths)} documents...")
        self.ingestion.ingest_documents(file_paths)
    
    def query(self, user_input: str, verbose: bool = False) -> str:
        """Process user query through full pipeline"""
        
        if verbose:
            print(f"\n🔍 Processing: {user_input}\n")
        
        # 1. Tool calling (RAG)
        tool_output = self.agent.query(user_input)
        
        if verbose:
            return tool_output
        
        # For simple queries, just return tool output
        return tool_output

def main():
    """Interactive mode"""
    pipeline = ContextEngineeringPipeline()
    
    if not hasattr(pipeline, 'agent'):
        return
    
    print("\n" + "="*60)
    print("💬 Interactive Mode - Chat with your documents!")
    print("="*60)
    print("\nCommands:")
    print("  • Just ask questions naturally")
    print("  • Type 'quit' or 'exit' to stop")
    print("  • Type 'help' for more info\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!\n")
                break
            
            if user_input.lower() == 'help':
                print("\n📚 Help:")
                print("  • Ask about your documents")
                print("  • The system uses Ollama (runs locally)")
                print("  • No API key or internet needed!")
                print()
                continue
            
            response = pipeline.query(user_input, verbose=True)
            print(f"\n🤖 Assistant: {response}\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")

if __name__ == "__main__":
    main()
EOF

# Create a test script
cat > test_ollama.py << 'EOF'
#!/usr/bin/env python3
"""Test Ollama connection"""

from src.utils.ollama_client import OllamaClient

print("🧪 Testing Ollama connection...\n")

client = OllamaClient()

if client.test_connection():
    print("\n✅ Testing chat...")
    response = client.chat("Say hello in one short sentence.")
    print(f"Response: {response}\n")
    print("✅ Everything works! You can now run: python main.py")
else:
    print("\n❌ Setup needed:")
    print("1. Install: curl -fsSL https://ollama.com/install.sh | sh")
    print("2. Start: ollama serve")
    print("3. Download model: ollama pull llama3.2")
EOF

chmod +x test_ollama.py

echo ""
echo "✅ Updated to use Ollama!"
echo ""
echo "Next steps:"
echo "1. Install dependencies: pip install -r requirements.txt"
echo "2. Test connection: python test_ollama.py"
echo "3. Run pipeline: python main.py"
echo ""
