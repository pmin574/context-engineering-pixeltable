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
