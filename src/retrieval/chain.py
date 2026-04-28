"""
Retrieval Chain for pharma-rag-agent.

This module implements the RAG (Retrieval-Augmented Generation) chain that:
1. Takes a user question
2. Retrieves relevant document chunks from the FAISS vector store
3. Sends the context + question to an LLM
4. Returns a grounded answer with source citations

=============================================================================
LANGCHAIN CONCEPTS EXPLAINED
=============================================================================

WHAT IS A "CHAIN" IN LANGCHAIN?
-------------------------------
A chain is a sequence of operations that process data step by step.
LangChain uses LCEL (LangChain Expression Language) to build chains.
LCEL uses the pipe operator "|" to connect components, like Unix pipes.

Example: retriever | prompt | llm | parser
- Data flows left to right
- Each component transforms the data and passes it to the next
- This is functional programming: compose small functions into pipelines

WHAT IS RunnablePassthrough?
----------------------------
RunnablePassthrough is a "do nothing" component that passes input unchanged.
It's useful when you need to include the original input alongside transformed data.

In our chain: {"context": retriever, "question": RunnablePassthrough()}
- "context" gets filled by the retriever (documents)
- "question" gets filled by RunnablePassthrough (the original question string)
- Both are then passed to the prompt template

WHAT IS MMR (Maximum Marginal Relevance)?
-----------------------------------------
MMR is a search algorithm that balances RELEVANCE and DIVERSITY.
- Simple similarity search: returns the K most similar chunks (may be redundant)
- MMR search: returns chunks that are similar to the query BUT different from each other

Example: if you ask about "storage temperature", MMR avoids returning 5 chunks
that all say the same thing. Instead, it picks diverse chunks covering different
aspects of storage temperature.

WHY temperature=0.0 FOR REGULATORY USE CASES?
---------------------------------------------
Temperature controls randomness in LLM outputs:
- temperature=0.0: deterministic, always picks the most likely token
- temperature=1.0: creative, introduces randomness

For pharmaceutical/regulatory documents, we want:
- Consistency: same question = same answer
- No hallucination: don't invent regulatory requirements
- Precision: exact wording matters in compliance contexts

Always use temperature=0.0 for factual, regulatory, or legal applications.
=============================================================================
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from src.ingestion.pipeline import EmbeddingManager
from config.models import router as model_router


# =============================================================================
# SYSTEM PROMPT
# =============================================================================
# This prompt instructs the LLM how to behave as a pharmaceutical expert.
# Key rules:
# - Only use provided context (no general knowledge)
# - Cite sources (document + page)
# - Admit when information is insufficient
# =============================================================================

SYSTEM_PROMPT = """You are a pharmaceutical regulatory expert assistant specialized in ICH guidelines and Good Manufacturing Practices (GMP/BPF).

Answer the question using ONLY the context provided below.
If the context does not contain enough information to answer confidently, respond exactly with: "Information insuffisante dans les documents fournis."
Never fabricate regulatory information. Never answer from general knowledge.
Always mention which document and page your answer comes from.

Context:
{context}

Question: {question}

Answer:"""


# =============================================================================
# HELPER: Safe print for Windows console
# =============================================================================

def safe_print(text: str) -> None:
    """Print text safely, handling Unicode issues on Windows console."""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode(sys.stdout.encoding, errors='replace').decode(sys.stdout.encoding))


# =============================================================================
# DATACLASS: RetrieverConfig
# =============================================================================

@dataclass
class RetrieverConfig:
    """
    Configuration for the PharmaRetriever.

    Dataclasses are Python's way to create classes that mainly hold data.
    They auto-generate __init__, __repr__, and other methods.
    """

    k: int = 5
    # Number of document chunks to retrieve for each query.
    # More chunks = more context, but also more noise and higher cost.
    # 5 is a good balance for most RAG applications.

    search_type: str = "mmr"
    # Search algorithm: "similarity" (simple) or "mmr" (diverse).
    # MMR = Maximum Marginal Relevance, balances relevance and diversity.
    # Use MMR to avoid redundant chunks that say the same thing.

    model_task: str = "code"
    # Task key passed to ModelRouter to select the appropriate model.
    # "code" uses mistral-small-latest (balanced speed/quality).
    # Change to "architect" for complex reasoning tasks.

    temperature: float = 0.0
    # Controls randomness: 0.0 = deterministic, 1.0 = creative.
    # Always use 0.0 for regulatory/factual use cases to avoid hallucination.

    max_tokens: int = 1024
    # Maximum length of the LLM response in tokens.
    # 1024 tokens ~ 750 words, enough for detailed answers.


# =============================================================================
# CLASS: PharmaRetriever
# =============================================================================

class PharmaRetriever:
    """
    RAG chain for pharmaceutical document question-answering.

    This class encapsulates the complete RAG pipeline:
    1. Load vector store (FAISS index of document embeddings)
    2. Configure retriever (how to search for relevant chunks)
    3. Build LLM chain (prompt + model + output parser)
    4. Provide ask() method for Q&A with source citations
    """

    def __init__(
        self,
        vector_store_path: str = "data/vector_store",
        config: RetrieverConfig = None
    ):
        """
        Initialize the PharmaRetriever with a vector store and configuration.

        Args:
            vector_store_path: Path to the FAISS index directory
            config: RetrieverConfig instance (uses defaults if None)
        """
        # Use default config if none provided
        self.config = config or RetrieverConfig()

        # Store the vector store path for reference
        self.vector_store_path = vector_store_path

        # Check if vector store exists before trying to load
        index_file = Path(vector_store_path) / "index.faiss"
        if not index_file.exists():
            raise FileNotFoundError(
                f"Vector store not found at '{vector_store_path}'. "
                f"Run the ingestion pipeline first: python -m src.ingestion.pipeline"
            )

        # Load the FAISS vector store using EmbeddingManager
        # EmbeddingManager handles loading the same embedding model used during ingestion
        safe_print(f"[LOAD] Loading vector store from {vector_store_path}...")
        embedding_manager = EmbeddingManager()
        self.vector_store = embedding_manager.load_vector_store(vector_store_path)

        # Create a retriever from the vector store
        # as_retriever() converts the vector store into a Retriever object
        # that can be used in LCEL chains
        self.retriever = self.vector_store.as_retriever(
            search_type=self.config.search_type,  # "mmr" or "similarity"
            search_kwargs={
                "k": self.config.k,  # Number of chunks to retrieve
            }
        )

        # Initialize the LLM using ModelRouter
        # This gets the appropriate Mistral model based on the task
        self.model_name = model_router.get_model_name(self.config.model_task)
        safe_print(f"[MODEL] Using model: {self.model_name}")

        # Get the ChatMistralAI instance from the router
        # We override temperature and max_tokens from our config
        from langchain_mistralai import ChatMistralAI
        self.llm = ChatMistralAI(
            model=self.model_name,
            temperature=self.config.temperature,  # 0.0 for deterministic output
            max_tokens=self.config.max_tokens,    # Max response length
        )

        # Build the RAG chain using LCEL (LangChain Expression Language)
        # This is the core of the retrieval-augmented generation pipeline

        # ChatPromptTemplate.from_template() creates a prompt template
        # The {context} and {question} placeholders will be filled by the chain
        prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)

        # Build the chain:
        # 1. {"context": retriever, "question": RunnablePassthrough()}
        #    - retriever: takes the question, returns relevant documents
        #    - RunnablePassthrough: passes the question unchanged
        #    - Result: {"context": [docs], "question": "user question"}
        #
        # 2. | prompt
        #    - Fills the template with context and question
        #    - Result: formatted prompt ready for LLM
        #
        # 3. | llm
        #    - Sends prompt to Mistral API
        #    - Result: LLM response (AIMessage object)
        #
        # 4. | StrOutputParser()
        #    - Extracts the text content from the AIMessage
        #    - Result: plain string answer

        self.chain = (
            {"context": self.retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()  # Converts AIMessage to plain string
        )

        safe_print("[OK] PharmaRetriever initialized successfully")

    def ask(self, question: str) -> dict:
        """
        Ask a question and get an answer with source citations.

        Args:
            question: The user's question about pharmaceutical documents

        Returns:
            Dictionary with:
            - answer: LLM response text
            - sources: List of source documents with metadata
            - question: The original question (echoed)
            - model_used: Which Mistral model was used
            - chunks_retrieved: Number of chunks used for context
        """
        # Get the answer by invoking the chain
        # chain.invoke() runs the entire pipeline: retrieve -> prompt -> LLM -> parse
        answer = self.chain.invoke(question)

        # Get source documents separately for citation
        # retriever.invoke() returns the Document objects without going through LLM
        source_docs = self.retriever.invoke(question)

        # Build sources list with metadata for each retrieved chunk
        sources = []
        for doc in source_docs:
            sources.append({
                "filename": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", "?"),
                "chunk_index": doc.metadata.get("chunk_index", "?"),
                "preview": doc.page_content[:150].replace("\n", " ") + "..."
            })

        return {
            "answer": answer,
            "sources": sources,
            "question": question,
            "model_used": self.model_name,
            "chunks_retrieved": len(source_docs),
        }

    def ask_with_history(self, question: str, history: list[dict]) -> dict:
        """
        Ask a question with conversation history for context.

        This method prepends the conversation history to the question,
        allowing the LLM to understand context from previous exchanges.

        Args:
            question: The current user question
            history: List of previous exchanges, each with:
                     {"role": "user" or "assistant", "content": "message text"}

        Returns:
            Same structure as ask() method
        """
        # Format the conversation history as a readable string
        history_text = ""
        if history:
            history_lines = []
            for msg in history:
                role = msg.get("role", "unknown").capitalize()
                content = msg.get("content", "")
                history_lines.append(f"{role}: {content}")
            history_text = "\n".join(history_lines)

        # Combine history with current question
        # This creates a single string that includes context from the conversation
        if history_text:
            combined_question = (
                f"Previous conversation:\n{history_text}\n\n"
                f"Current question: {question}"
            )
        else:
            combined_question = question

        # Call the regular ask() method with the combined question
        return self.ask(combined_question)


# =============================================================================
# MAIN BLOCK: Test the retriever
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("PHARMA-RAG-AGENT: Retrieval Chain Test")
    print("=" * 60 + "\n")

    try:
        # Initialize the retriever with default settings
        retriever = PharmaRetriever()

        # Test questions
        test_questions = [
            "What are the main objectives of ICH Q10?",
            "What does ICH Q10 say about management responsibilities?",
            "What is the recommended storage temperature for vaccines?",
        ]

        # Run each test question
        for i, question in enumerate(test_questions, 1):
            print("\n" + "-" * 60)
            safe_print(f"Q{i}: {question}")
            print("-" * 60)

            # Get the answer
            result = retriever.ask(question)

            # Display the answer
            safe_print(f"\nA: {result['answer']}")

            # Display sources
            sources_str = ", ".join([
                f"{s['filename']} p.{s['page']}"
                for s in result['sources']
            ])
            safe_print(f"\nSources: {sources_str}")
            safe_print(f"Model: {result['model_used']}")
            safe_print(f"Chunks retrieved: {result['chunks_retrieved']}")

        print("\n" + "=" * 60)
        safe_print("[OK] Retrieval chain test completed!")
        print("=" * 60)

    except FileNotFoundError as e:
        safe_print(f"\n[ERR] {e}")
        safe_print("\nTo fix this:")
        safe_print("1. Add PDF documents to data/raw/")
        safe_print("2. Run: python -m src.ingestion.pipeline")
        safe_print("3. Then re-run this test")

    except Exception as e:
        safe_print(f"\n[ERR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
