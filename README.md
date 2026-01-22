# Context Engineering with Pixeltable

A production-ready implementation of context engineering that combines RAG, tool-using agents, memory systems, and vector databases into a single coherent pipeline using Pixeltable as the orchestration layer.

## Technology Stack

### Core Framework
- **[Pixeltable](https://pixeltable.com/)** - Multimodal data and AI workflow engine that provides declarative tables, views, and query functions for building AI pipelines
- **[PixelAgent](https://pixeltable.com/agents)** - Pixeltable's tool-using agent framework with built-in memory and tool governance

### Embeddings & Vector Search
- **[Sentence Transformers](https://www.sbert.net/)** (`intfloat/e5-large-v2`) - Dense vector embeddings for semantic similarity
- **[LanceDB](https://lancedb.com/)** - External columnar vector database for scalable retrieval
- Pixeltable's native similarity search with automatic indexing

### LLM Inference
- **[Ollama](https://ollama.ai/)** - Local LLM inference (primary)
- **[OpenAI API](https://platform.openai.com/)** - Optional cloud LLM provider

### Utilities
- **[tiktoken](https://github.com/openai/tiktoken)** - Token counting and budget management
- Pixeltable's `DocumentSplitter` - Intelligent document chunking with token-aware boundaries

---

## What This Demonstrates

This project shows how to build real agent systems with explicit control over:

- **Document RAG**: PDF ingestion, chunking, embedding, and retrieval
- **Tool Orchestration**: Controlled tool access with governance policies
- **Memory Architecture**: Dual-layer memory (short-term + vectorized long-term)
- **Context Assembly**: Structured merging of tool output, chat history, and semantic memory
- **Token Management**: Budget-aware summarization with compression agents
- **Response Generation**: Deterministic synthesis from structured context only

---

## Architecture

```
┌─────────────────┐
│  PDF Documents  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ DocumentSplitter│ (token-bounded chunks)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Embeddings     │ (e5-large-v2)
│  + Indexing     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   RAG Tool      │ (similarity search)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Tool Agent     │ (PixelAgent)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Memory Store   │
│  - Short-term   │
│  - Long-term    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  LanceDB Export │ (external vector DB)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Context Assembly│
│  - Tool output  │
│  - Chat history │
│  - Memory hits  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Compression    │ (if over token budget)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Response Agent  │ (final synthesis)
└─────────────────┘
```

---

## Setup

### Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### API Keys

The system uses Ollama for local inference by default. If using cloud providers, API keys are prompted at runtime:

```python
if 'OPENAI_API_KEY' not in os.environ:
    os.environ['OPENAI_API_KEY'] = getpass.getpass('OpenAI API Key: ')
```

Additional keys (e.g., Alpha Vantage) are injected only when tools require them.

### Ollama Setup

Install and run Ollama locally:

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull required models
ollama pull llama2  # or your preferred model
ollama serve
```

---

## Key Components

### 1. Document Ingestion with Pixeltable

```python
import pixeltable as pxt

documents_t = pxt.create_table(
    "context_engineering.documents",
    {"pdf": pxt.Document}
)

documents_chunks = pxt.create_view(
    "context_engineering.document_chunks",
    documents_t,
    iterator=DocumentSplitter.create(
        document=documents_t.pdf,
        separators="token_limit",
        limit=300
    )
)
```

Pixeltable's `DocumentSplitter` automatically:
- Splits PDFs into semantically coherent chunks
- Respects token boundaries
- Maintains document lineage

### 2. RAG with Pixeltable Query Functions

```python
@pxt.query
def find_documents(query: str) -> dict:
    sim = documents_chunks.text.similarity(query)
    return (
        documents_chunks
        .order_by(sim, asc=False)
        .select(documents_chunks.text, similarity=sim)
        .limit(5)
    )
```

This creates a callable tool that performs vector similarity search using Pixeltable's built-in embedding and indexing.

### 3. PixelAgent Configuration

```python
from pixeltable.agents import Agent

tools_agent = Agent(
    name="context_engineering.agent",
    system_prompt=(
        "Use `find_documents` for document questions. "
        "Use external tools only when appropriate. "
        "Answer ONLY from retrieved context. "
        "If context is insufficient, state this explicitly."
    ),
    tools=pxt.tools(find_documents, get_exchange_rate),
    reset=False
)
```

PixelAgent provides:
- Automatic tool registration via `pxt.tools()`
- Built-in conversation memory
- Governance over tool usage

### 4. Memory System with Embeddings

```python
# Short-term memory (automatic in PixelAgent)
# Stores all interactions with timestamps

# Long-term memory (vectorized)
memory.add_embedding_index(
    column="user_content",
    idx_name="user_content_idx",
    embedding=embed_model  # e5-large-v2
)
```

Pixeltable automatically maintains conversation history and enables semantic search over historical interactions.

### 5. LanceDB Export

```python
pxt.io.export_lancedb(
    memory.select(
        memory.message_id,
        memory.user_content,
        memory.embedding
    ),
    Path('vector_db'),
    'semantic_memory',
    if_exists='append'
)
```

Export embeddings to LanceDB for:
- External vector search
- Cross-session memory
- Scalable retrieval

### 6. Context Assembly

For each query, assemble structured context:

```
[TOOL OUTPUT]
<retrieved documents, API responses>

[USER CHAT HISTORY]
<recent conversation turns>

[LONG-TERM USER DB HITS]
<semantically similar past interactions>
```

### 7. Token-Aware Compression

```python
def compress_if_needed(text: str, budget: int) -> str:
    if num_tokens(text) > budget:
        return summarization_agent.run(
            f"Compress to {budget} tokens: {text}"
        )
    return text
```

### 8. Response Generation

```python
response_agent = Agent(
    name="response_generation",
    system_prompt=(
        "Generate responses ONLY from provided context. "
        "No external knowledge. No speculation. "
        "Resolve conflicts using: tool output > chat > memory."
    )
)
```

---

## Usage Example

```python
# Ingest document
documents_t.insert([{"pdf": "financial_report.pdf"}])

# Query with RAG
response = tools_agent.run("What was the Q3 revenue?")

# Memory is automatically stored and vectorized

# Export to LanceDB
pxt.io.export_lancedb(memory, Path('vector_db'), 'memory')

# Future queries leverage both RAG and memory
response = tools_agent.run("Compare that to last quarter")
```

---

## Why These Technologies?

**Pixeltable** provides:
- Declarative data pipelines for AI workflows
- Automatic versioning and lineage tracking
- Built-in embedding and indexing
- Native integration with popular AI frameworks

**PixelAgent** enables:
- Tool-using agents with governance
- Automatic memory management
- Pixeltable query functions as tools

**Sentence Transformers** (e5-large-v2):
- State-of-the-art semantic embeddings
- 1024-dimensional vectors
- Strong multilingual support

**LanceDB**:
- Columnar vector storage
- Fast similarity search
- Easy Pixeltable integration

**tiktoken**:
- Accurate token counting
- Budget enforcement
- LLM-specific tokenization

---

## Project Status

✅ Fully functional end-to-end pipeline  
✅ Production-ready components  
✅ Modular and extensible architecture  
✅ Observable at every step  

---

## License

MIT
