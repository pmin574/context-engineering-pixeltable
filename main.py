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
