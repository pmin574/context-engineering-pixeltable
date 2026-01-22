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
