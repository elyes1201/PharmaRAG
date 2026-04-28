"""
Tools Layer for the PharmaAgent.

This module defines the tools (functions) that the AI agent can use to answer
pharmaceutical regulatory questions. Tools are the bridge between the LLM's
reasoning and the actual data in the vector store.

=============================================================================
LANGCHAIN TOOL CONCEPTS EXPLAINED
=============================================================================

WHAT IS A LANGCHAIN TOOL?
-------------------------
A Tool is a function that an LLM agent can decide to call during its reasoning.
Unlike regular functions that you call directly in code, Tools are:
1. Described to the agent via their docstring (the agent reads this!)
2. Called by the agent autonomously when it thinks the tool is needed
3. Return strings that the agent incorporates into its response

WHY DO DOCSTRINGS MATTER SO MUCH?
---------------------------------
The agent reads the docstring to understand:
- WHAT the tool does
- WHEN to use it (what kind of questions trigger this tool)
- WHAT INPUT it expects (format, examples)
- WHAT OUTPUT it returns

A poorly written docstring = agent uses the tool incorrectly or not at all.
Think of the docstring as "instructions for an AI colleague".

CALLING A FUNCTION DIRECTLY vs AGENT CALLING IT
------------------------------------------------
Direct call (you control): search_pharma_docs("What is ICH Q10?")
Agent call (LLM decides):  The agent sees the user question, reads tool docstrings,
                           picks the best tool, and calls it automatically.

The agent might even call multiple tools in sequence, chaining their outputs.
This is "agentic" behavior — the LLM plans and acts.

WHY A SINGLETON RETRIEVER AT MODULE LEVEL?
------------------------------------------
The PharmaRetriever loads the FAISS vector store and embedding model.
Loading takes ~5-10 seconds. If each tool created its own retriever,
we'd reload the vector store 4 times (once per tool).

Instead, we create ONE retriever at module load time and share it.
This is the "singleton pattern" — one instance, reused everywhere.
=============================================================================
"""

import os
import sys
from pathlib import Path

from src.retrieval.chain import PharmaRetriever, RetrieverConfig
from config.models import router as model_router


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
# SINGLETON RETRIEVER
# =============================================================================
# We create the PharmaRetriever once at module load time.
# All tools share this single instance to avoid reloading the vector store.
# If instantiation fails (e.g., no vector store), we set retriever = None
# and tools will return a helpful error message.
# =============================================================================

try:
    safe_print("[INIT] Loading PharmaRetriever singleton...")
    retriever = PharmaRetriever()
    safe_print("[OK] PharmaRetriever ready")
except FileNotFoundError as e:
    safe_print(f"[WARN] Could not load retriever: {e}")
    safe_print("[WARN] Tools will return error messages until vector store is created.")
    retriever = None
except Exception as e:
    safe_print(f"[ERR] Unexpected error loading retriever: {e}")
    retriever = None


# =============================================================================
# TOOL 1: search_pharma_docs
# =============================================================================

def search_pharma_docs(query: str) -> str:
    """Search pharmaceutical documentation (ICH guidelines, BPF/GMP regulations, audit reports) to answer a question.
    Use this tool whenever the user asks a question about regulatory requirements, quality systems, manufacturing practices, or any pharma topic.
    Input: a natural language question or search query.
    Output: answer with cited sources (document name and page number)."""

    # Check if retriever is available (vector store loaded successfully)
    if retriever is None:
        return "Error: vector store not available. Run ingestion pipeline first: python -m src.ingestion.pipeline"

    try:
        # Call the retriever's ask() method to search and get an answer
        # This performs: vector search -> prompt building -> LLM call -> parse response
        result = retriever.ask(query)

        # Format sources as a pipe-separated list: "filename p.1 | filename p.2"
        sources_list = [
            f"{s['filename']} p.{s['page']}"
            for s in result['sources']
        ]
        sources_str = " | ".join(sources_list)

        # Return formatted response that the agent can incorporate into its answer
        return f"ANSWER: {result['answer']}\nSOURCES: {sources_str}"

    except Exception as e:
        # Never raise exceptions from tools — return error strings instead
        # This lets the agent gracefully handle the error and inform the user
        return f"Error searching documents: {str(e)}"


# =============================================================================
# TOOL 2: summarize_document_section
# =============================================================================

def summarize_document_section(filename_and_topic: str) -> str:
    """Summarize a specific section or topic from a specific document in the knowledge base.
    Use this tool when the user asks for a summary of a document or wants to understand what a specific file covers.
    Input: a string in format 'filename | topic' for example 'ICH_Q10.pdf | management responsibilities'
    Output: a structured summary of relevant content found."""

    # Check if retriever is available
    if retriever is None:
        return "Error: vector store not available. Run ingestion pipeline first."

    try:
        # Parse the input: expecting "filename | topic" format
        # split() with " | " separator, maxsplit=1 to handle topics with " | " in them
        if " | " not in filename_and_topic:
            return "Error: input must be in format 'filename | topic'. Example: 'ICH_Q10.pdf | quality management'"

        parts = filename_and_topic.split(" | ", 1)
        if len(parts) != 2:
            return "Error: input must be in format 'filename | topic'. Example: 'ICH_Q10.pdf | quality management'"

        filename = parts[0].strip()
        topic = parts[1].strip()

        # Build a summary-focused query
        summary_query = f"Summary of {topic} in {filename}"

        # Get results from retriever
        result = retriever.ask(summary_query)

        # Filter sources to only include chunks from the requested filename
        # This ensures we're only summarizing content from the specific document
        matching_sources = [
            s for s in result['sources']
            if s['filename'].lower() == filename.lower()
        ]

        # If no matching chunks found, let the user know
        if not matching_sources:
            return f"No content found in '{filename}' matching topic '{topic}'. Available sources: {[s['filename'] for s in result['sources']]}"

        # Format the summary with filtered source info
        sources_str = " | ".join([
            f"p.{s['page']} chunk {s['chunk_index']}"
            for s in matching_sources
        ])

        return f"DOCUMENT: {filename}\nTOPIC: {topic}\nSUMMARY: {result['answer']}\nSECTIONS REFERENCED: {sources_str}"

    except Exception as e:
        return f"Error summarizing document: {str(e)}"


# =============================================================================
# TOOL 3: check_regulatory_compliance
# =============================================================================

def check_regulatory_compliance(statement: str) -> str:
    """Verify whether a regulatory or quality statement is supported by the documents in the knowledge base.
    Use this tool when the user wants to check if a practice, claim, or requirement is compliant with ICH or GMP standards.
    Input: a statement to verify, for example 'Management must review quality metrics quarterly'
    Output: COMPLIANT / NON_COMPLIANT / INSUFFICIENT_DATA with evidence from documents."""

    # Check if retriever is available
    if retriever is None:
        return "Error: vector store not available. Run ingestion pipeline first."

    try:
        # Build a verification-focused query
        # We ask the retriever to find evidence supporting or contradicting the statement
        verification_query = f"Does the documentation support or contradict: {statement}"

        # Get evidence from the retriever
        result = retriever.ask(verification_query)

        # Format sources
        sources_str = " | ".join([
            f"{s['filename']} p.{s['page']}"
            for s in result['sources']
        ])

        # Use a second LLM call to classify the answer into a verdict
        # We use the "debug" task (fast, cheap model) for this classification
        try:
            # Get a lightweight LLM for classification
            classifier_llm = model_router.get_model("debug")

            # Build a classification prompt
            # This is a simple prompt that asks the LLM to categorize the evidence
            classification_prompt = f"""Based on this evidence from pharmaceutical regulatory documents, classify whether the following statement is supported.

STATEMENT TO VERIFY: {statement}

EVIDENCE FROM DOCUMENTS: {result['answer']}

Respond with exactly one of these three words:
- COMPLIANT (if the evidence clearly supports the statement)
- NON_COMPLIANT (if the evidence contradicts the statement)
- INSUFFICIENT_DATA (if there is not enough information to decide)

Your classification:"""

            # Call the classifier LLM
            # invoke() sends the prompt and returns an AIMessage
            classification_response = classifier_llm.invoke(classification_prompt)

            # Extract the verdict from the response
            # The response is an AIMessage object; .content gets the text
            verdict_text = classification_response.content.strip().upper()

            # Normalize the verdict (handle variations like "COMPLIANT." or "It is COMPLIANT")
            if "NON_COMPLIANT" in verdict_text or "NON-COMPLIANT" in verdict_text:
                verdict = "NON_COMPLIANT"
            elif "COMPLIANT" in verdict_text:
                verdict = "COMPLIANT"
            elif "INSUFFICIENT" in verdict_text:
                verdict = "INSUFFICIENT_DATA"
            else:
                verdict = "INSUFFICIENT_DATA"  # Default if classification unclear

        except Exception as e:
            # If LLM classification fails, default to INSUFFICIENT_DATA
            verdict = "INSUFFICIENT_DATA (classification error)"

        return f"VERDICT: {verdict}\nEVIDENCE: {result['answer']}\nSOURCE: {sources_str}"

    except Exception as e:
        return f"Error checking compliance: {str(e)}"


# =============================================================================
# TOOL 4: list_available_documents
# =============================================================================

def list_available_documents(dummy_input: str = "") -> str:
    """List all documents currently available in the knowledge base.
    Use this tool when the user asks what documents are available, what the knowledge base contains, or which guidelines have been indexed.
    Input: ignored (pass empty string).
    Output: formatted list of available documents with file sizes."""

    # The dummy_input parameter exists because LangChain tools must accept at least one argument
    # We ignore it completely
    _ = dummy_input

    try:
        # Path to the raw documents directory
        raw_dir = Path("data/raw")

        # Check if directory exists
        if not raw_dir.exists():
            return "Error: data/raw/ directory not found. Create it and add PDF documents."

        # List all PDF files in the directory
        pdf_files = list(raw_dir.glob("*.pdf"))

        # If no PDFs found
        if not pdf_files:
            return "AVAILABLE DOCUMENTS:\n(none)\n\nNo PDF documents found in data/raw/. Add PDF files and run the ingestion pipeline."

        # Build formatted list with file sizes
        doc_lines = []
        total_size = 0

        for pdf_path in sorted(pdf_files):
            # Get file size in KB
            size_bytes = pdf_path.stat().st_size
            size_kb = size_bytes / 1024
            total_size += size_bytes

            # Format: "- filename.pdf (123 KB)"
            doc_lines.append(f"- {pdf_path.name} ({size_kb:.0f} KB)")

        # Build final output
        docs_list = "\n".join(doc_lines)
        total_kb = total_size / 1024

        return f"AVAILABLE DOCUMENTS:\n{docs_list}\n\nTotal: {len(pdf_files)} documents ({total_kb:.0f} KB)"

    except Exception as e:
        return f"Error listing documents: {str(e)}"


# =============================================================================
# EXPORTS
# =============================================================================
# List all tools for easy import elsewhere
# These will be used by the agent to build its tool list

ALL_TOOLS = [
    search_pharma_docs,
    summarize_document_section,
    check_regulatory_compliance,
    list_available_documents,
]


# =============================================================================
# MAIN BLOCK: Test tools manually
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("PHARMA-RAG-AGENT: Tools Test")
    print("=" * 60)
    print("\nTesting each tool manually before wiring to the agent.\n")

    # Test 1: list_available_documents
    print("-" * 60)
    print("TOOL: list_available_documents")
    print("-" * 60)
    result = list_available_documents("")
    print(result)

    # Test 2: search_pharma_docs
    print("\n" + "-" * 60)
    print("TOOL: search_pharma_docs")
    print("Query: What are the main principles of ICH Q10?")
    print("-" * 60)
    result = search_pharma_docs("What are the main principles of ICH Q10?")
    print(result)

    # Test 3: summarize_document_section
    print("\n" + "-" * 60)
    print("TOOL: summarize_document_section")
    print("Input: 'ICH_Q10.pdf | management responsibilities'")
    print("-" * 60)
    # Note: This might fail if ICH_Q10.pdf doesn't exist - that's expected
    result = summarize_document_section("ICH_Q10.pdf | management responsibilities")
    print(result)

    # Test 4: check_regulatory_compliance
    print("\n" + "-" * 60)
    print("TOOL: check_regulatory_compliance")
    print("Statement: Management must establish quality policies")
    print("-" * 60)
    result = check_regulatory_compliance("Management must establish quality policies")
    print(result)

    print("\n" + "=" * 60)
    safe_print("[OK] Tools test completed!")
    print("=" * 60)
