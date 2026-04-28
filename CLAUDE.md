# Pharma RAG Agent

## PROJECT GOAL

Build a Retrieval-Augmented Generation system for pharmaceutical documentation (BPF, ICH guidelines, audit reports). The system will ingest PDFs, create embeddings with sentence-transformers, store vectors in FAISS, and use an agentic layer to route queries, retrieve relevant chunks, and generate structured regulatory analysis using Claude models.

## CURRENT PHASE

Phase 4 complete — Full feature set implemented including Audit Analyzer.

## ARCHITECTURE DECISIONS

- **LLM Provider**: Mistral AI (free tier). Switched from Anthropic due to API key availability.
- **Vector Store**: FAISS (local, no server needed, fast for <100k documents)
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2 (free, runs locally, 384 dimensions)
- **Chunking**: RecursiveCharacterTextSplitter with 1000 chars, 200 overlap (preserves context)
- **Model Router**: Task-based routing to optimize cost/quality tradeoff
- **UI**: Streamlit (simple, Python-native, good for prototyping)
- **No database**: All state in FAISS index files and environment variables

## MODEL ROUTING STRATEGY

| Task      | Model                 | Reason                                      |
|-----------|-----------------------|---------------------------------------------|
| architect | mistral-large-latest  | Complex reasoning, system design            |
| code      | mistral-small-latest  | Balanced speed/quality for generation       |
| debug     | mistral-small-latest  | Fast, cheap for error analysis              |
| review    | mistral-small-latest  | Thorough review, cost-efficient             |
| router    | mistral-small-latest  | Sub-second query classification             |

## WHAT IS NOT YET IMPLEMENTED

- Unit and integration tests
- Authentication / multi-user support
- Advanced reranking strategies

## FILE MAP

```
config/models.py      → ModelRouter class for task-based model selection
src/ingestion/pipeline.py → DocumentLoader, ChunkingStrategy, EmbeddingManager classes
src/retrieval/chain.py → PharmaRetriever class with RAG chain (MMR search, Mistral LLM)
src/agents/tools.py   → 4 tools for the agent: search, summarize, compliance check, list docs
src/agents/orchestrator.py → PharmaAgent class with ReAct loop, memory, AgentExecutor
src/agents/audit_analyzer.py → AuditAnalyzer for extracting non-conformities from audit PDFs
src/ui/app.py         → Streamlit UI with Chat, Knowledge Base, and Settings pages
data/raw/             → Place PDF documents here for ingestion
data/vector_store/    → FAISS index files will be saved here
tests/                → Test modules (not implemented)
```

## HOW TO RUN

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and add your MISTRAL_API_KEY

# 4. Verify installation
python -c "from config.models import router; print(router.get_model_name('code'))"

# 5. Run the Streamlit UI
streamlit run src/ui/app.py
```

## CHANGELOG

| Date       | Phase     | Changes                                                    |
|------------|-----------|-----------------------------------------------------------|
| 2026-04-27 | Phase 0   | Project scaffolded, ModelRouter implemented, CLAUDE.md initialized |
| 2026-04-27 | Phase 0.1 | Migrated from Anthropic to Mistral API                     |
| 2026-04-27 | Phase 1.1 | Ingestion pipeline: DocumentLoader, ChunkingStrategy, EmbeddingManager |
| 2026-04-27 | Phase 1.2 | Retrieval chain: PharmaRetriever with MMR search, LCEL chain, citations |
| 2026-04-27 | Phase 2.1 | Agent tools: search_pharma_docs, summarize, compliance_check, list_docs |
| 2026-04-27 | Phase 2.2 | PharmaAgent orchestrator: ReAct loop, memory, AgentExecutor integration |
| 2026-04-27 | Phase 3   | Streamlit UI: Chat, Knowledge Base, Model Settings pages              |
| 2026-04-28 | Phase 4   | Audit Analyzer: structured extraction, ICH mapping, report generation |
| 2026-04-28 | Docs      | README finalized for portfolio                                         |
