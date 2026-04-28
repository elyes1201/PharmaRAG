"""
Document Ingestion Pipeline for pharma-rag-agent.

This module handles the complete flow from raw PDF files to a searchable vector store.
The pipeline has 3 stages: Load -> Chunk -> Embed

LangChain concepts covered:
- Document Loaders: read files and convert them to Document objects
- Text Splitters: break large documents into smaller, meaningful chunks
- Embeddings: convert text into numerical vectors for similarity search
- Vector Stores: store and search embeddings efficiently
"""

import os
import sys
from datetime import datetime
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# =============================================================================
# HELPER: Safe print for Windows console (handles Unicode/emoji issues)
# =============================================================================

def safe_print(text: str) -> None:
    """Print text safely, replacing emojis with ASCII if console doesn't support Unicode."""
    try:
        print(text)
    except UnicodeEncodeError:
        # Replace common emojis with ASCII equivalents for Windows console
        replacements = {
            "\U0001f4c4": "[DOC]",    # document emoji
            "\U0001f4e5": "[IN]",     # inbox emoji
            "✂️": "[CUT]",  # scissors emoji
            "✂": "[CUT]",        # scissors (variant)
            "\U0001f9e0": "[BRAIN]",  # brain emoji
            "✅": "[OK]",         # checkmark
            "⚠️": "[WARN]", # warning emoji
            "⚠": "[WARN]",       # warning (variant)
            "❌": "[ERR]",        # cross mark
            "\U0001f680": "[START]",  # rocket emoji
            "\U0001f4ca": "[STATS]",  # chart emoji
            "\U0001f50d": "[SEARCH]", # magnifier emoji
            "\U0001f4cc": "[PIN]",    # pin emoji
            "\U0001f9ea": "[TEST]",   # test tube emoji
            "\U0001f4c2": "[FOLDER]", # folder emoji
            "✨": "[*]",          # sparkles
        }
        safe_text = text
        for emoji, replacement in replacements.items():
            safe_text = safe_text.replace(emoji, replacement)
        # Encode with errors='replace' as final fallback
        print(safe_text.encode(sys.stdout.encoding, errors='replace').decode(sys.stdout.encoding))


# =============================================================================
# CLASS 1: DocumentLoader
# =============================================================================
# LANGCHAIN CONCEPT: Document Loaders
# ------------------------------------
# Document Loaders are the entry point of any RAG pipeline. They read files
# (PDF, Word, HTML, etc.) and convert them into LangChain's Document objects.
# Each Document has two parts: page_content (the text) and metadata (info about the source).
#
# WHY IT EXISTS: You cannot search text directly — you need to first extract it
# from files. Loaders handle the messy work of parsing different file formats.
#
# ANALOGY: Think of a Document Loader as a librarian who takes physical books,
# photocopies each page, and writes a label on each copy saying which book and
# page it came from.
# =============================================================================

class DocumentLoader:
    """Loads PDF documents and converts them to LangChain Document objects."""

    def load_pdf(self, path: str) -> list[Document]:
        """
        Load a single PDF file and return a list of Document objects (one per page).

        Args:
            path: Full path to the PDF file

        Returns:
            List of Document objects, each containing one page's text and metadata
        """
        # PyPDFLoader is LangChain's loader for PDF files
        # It uses the pypdf library under the hood to extract text from each page
        loader = PyPDFLoader(path)

        # load() reads the PDF and returns a list of Documents (one per page)
        # Each Document has .page_content (text) and .metadata (dict)
        documents = loader.load()

        # Get just the filename without the full path for cleaner metadata
        filename = Path(path).name

        # Get current timestamp in ISO format (example: "2026-04-27T14:30:00")
        timestamp = datetime.now().isoformat()

        # Enrich metadata for each document
        # Good metadata makes debugging and filtering much easier later
        for doc in documents:
            doc.metadata["source"] = filename  # Override with filename only
            doc.metadata["page"] = doc.metadata.get("page", 0)  # Page number (0-indexed)
            doc.metadata["load_timestamp"] = timestamp  # When we loaded this file

        return documents

    def load_directory(self, path: str, glob: str = "**/*.pdf") -> list[Document]:
        """
        Load all PDF files from a directory (including subdirectories).

        Args:
            path: Directory path to search for PDFs
            glob: Pattern to match files (default: all PDFs in all subdirs)

        Returns:
            Flat list of all Document objects from all matched files
        """
        # Check if directory exists
        if not os.path.exists(path):
            safe_print(f"[WARN] Directory not found: {path}")
            return []

        # DirectoryLoader wraps another loader and applies it to all matching files
        # loader_cls: which loader to use for each file (PyPDFLoader for PDFs)
        # glob: file pattern to match (** means any subdirectory, *.pdf means PDF files)
        # show_progress: displays a progress bar for large directories
        loader = DirectoryLoader(
            path,
            glob=glob,
            loader_cls=PyPDFLoader,  # Use PyPDFLoader for each PDF found
            show_progress=True,  # Show progress bar during loading
        )

        # Load all matched documents at once
        documents = loader.load()

        safe_print(f"[DOC] Found {len(documents)} documents in {path}")

        # Enrich metadata for all documents
        timestamp = datetime.now().isoformat()
        for doc in documents:
            # Extract just the filename from the full path stored in "source"
            if "source" in doc.metadata:
                doc.metadata["source"] = Path(doc.metadata["source"]).name
            doc.metadata["load_timestamp"] = timestamp

        return documents


# =============================================================================
# CLASS 2: ChunkingStrategy
# =============================================================================
# LANGCHAIN CONCEPT: Text Splitters
# ----------------------------------
# Text Splitters break large documents into smaller pieces called "chunks".
# This is crucial because: (1) LLMs have context limits, (2) smaller chunks
# give more precise search results, (3) embeddings work better on focused text.
#
# WHY IT EXISTS: A 50-page PDF is too large to send to an LLM or to embed as
# one unit. We need to split it into meaningful pieces (paragraphs, sections).
#
# ANALOGY: Think of chunking like cutting a baguette into slices. You want
# slices that are big enough to be satisfying, but small enough to fit in
# your mouth. The overlap is like keeping a bit of crust on each slice so
# you can see how they connect.
# =============================================================================

class ChunkingStrategy:
    """Splits documents into smaller chunks suitable for embedding and retrieval."""

    def chunk_documents(
        self,
        docs: list[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> list[Document]:
        """
        Split documents into smaller chunks while preserving metadata.

        Args:
            docs: List of Document objects to split
            chunk_size: Maximum characters per chunk (default: 1000)
            chunk_overlap: Characters to repeat between chunks (default: 200)

        Returns:
            List of chunked Document objects with enriched metadata
        """
        # RecursiveCharacterTextSplitter is the most versatile splitter in LangChain
        # "Recursive" means it tries multiple separators in order: \n\n, \n, " ", ""
        # This preserves paragraph structure when possible, falling back to sentences
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,  # Max characters per chunk
            chunk_overlap=chunk_overlap,  # Overlap helps maintain context between chunks
            length_function=len,  # How to count length (characters, not tokens)
            is_separator_regex=False,  # Treat separators as literal strings
        )

        # split_documents() preserves the original metadata in each chunk
        # Each chunk inherits source, page, etc. from its parent document
        chunks = splitter.split_documents(docs)

        # Track chunk index per source file for debugging
        # This helps you know "this is chunk 3 of document X"
        source_chunk_counts: dict[str, int] = {}

        for chunk in chunks:
            source = chunk.metadata.get("source", "unknown")
            # Initialize counter for this source if not seen before
            if source not in source_chunk_counts:
                source_chunk_counts[source] = 0
            # Add chunk_index to metadata
            chunk.metadata["chunk_index"] = source_chunk_counts[source]
            # Increment counter for next chunk from same source
            source_chunk_counts[source] += 1

        safe_print(f"[CUT] Split {len(docs)} documents into {len(chunks)} chunks")

        return chunks


# =============================================================================
# CLASS 3: EmbeddingManager
# =============================================================================
# LANGCHAIN CONCEPT: Embeddings and Vector Stores
# ------------------------------------------------
# Embeddings convert text into numerical vectors (lists of numbers). Similar
# texts produce similar vectors. A Vector Store indexes these vectors for
# fast similarity search.
#
# WHY IT EXISTS: Computers cannot understand meaning directly. By converting
# text to vectors, we can use math (cosine similarity) to find related content.
# "Storage conditions for vaccines" and "How to store vaccines" will have
# similar vectors even though they use different words.
#
# ANALOGY: Think of the vector store as a library where books are sorted by
# meaning, not by title. If you ask for "books about courage", it finds books
# about bravery, heroism, and fearlessness — even if "courage" is not in the title.
# =============================================================================

class EmbeddingManager:
    """Creates embeddings and manages the FAISS vector store."""

    def __init__(self):
        """Initialize the embedding model."""
        # HuggingFaceEmbeddings loads a pre-trained model from HuggingFace Hub
        # all-MiniLM-L6-v2 is small (80MB), fast, and good for semantic search
        # It runs 100% locally — no API calls, no cost, works offline
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},  # Use CPU (change to "cuda" if GPU available)
            encode_kwargs={"normalize_embeddings": True},  # Normalize for cosine similarity
        )

    def build_vector_store(self, chunks: list[Document], persist_path: str) -> FAISS:
        """
        Create a FAISS vector store from document chunks and save it to disk.

        Args:
            chunks: List of Document chunks to embed
            persist_path: Directory path where the FAISS index will be saved

        Returns:
            FAISS vector store instance
        """
        safe_print(f"[BRAIN] Embedding {len(chunks)} chunks... (this may take a moment)")

        # FAISS.from_documents() does two things:
        # 1. Embeds all chunks using our embedding model
        # 2. Builds a FAISS index for fast similarity search
        # FAISS (Facebook AI Similarity Search) is optimized for speed
        vector_store = FAISS.from_documents(
            documents=chunks,  # Documents to embed
            embedding=self.embeddings,  # Which embedding model to use
        )

        # Create the output directory if it does not exist
        os.makedirs(persist_path, exist_ok=True)

        # save_local() persists the FAISS index to disk
        # This saves two files: index.faiss (vectors) and index.pkl (metadata)
        vector_store.save_local(persist_path)

        safe_print(f"[OK] Vector store saved to {persist_path}")

        return vector_store

    def load_vector_store(self, persist_path: str) -> FAISS:
        """
        Load an existing FAISS vector store from disk.

        Args:
            persist_path: Directory path where the FAISS index is stored

        Returns:
            FAISS vector store instance

        Raises:
            FileNotFoundError: If the vector store does not exist at the given path
        """
        # Check if the index files exist
        index_file = Path(persist_path) / "index.faiss"
        if not index_file.exists():
            raise FileNotFoundError(
                f"Vector store not found at '{persist_path}'. "
                f"Run the ingestion pipeline first to create it."
            )

        safe_print(f"[FOLDER] Loading vector store from {persist_path}")

        # load_local() reconstructs the FAISS index from disk
        # allow_dangerous_deserialization: required because we're loading pickled data
        # This is safe here because we created the index ourselves
        vector_store = FAISS.load_local(
            persist_path,
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,  # We trust our own index files
        )

        return vector_store


# =============================================================================
# MAIN PIPELINE FUNCTION
# =============================================================================

def run_ingestion(
    input_dir: str = "data/raw",
    output_dir: str = "data/vector_store"
) -> dict:
    """
    Run the complete ingestion pipeline: Load -> Chunk -> Embed.

    This function chains all three stages together and handles errors gracefully.

    Args:
        input_dir: Directory containing PDF files to process
        output_dir: Directory where the FAISS index will be saved

    Returns:
        Summary dict with keys: docs_loaded, chunks_created, vector_store_path, status
    """
    # Initialize result dict with default error state
    result = {
        "docs_loaded": 0,
        "chunks_created": 0,
        "vector_store_path": output_dir,
        "status": "error",
    }

    try:
        print("=" * 60)
        safe_print("[START] Starting document ingestion pipeline")
        print("=" * 60)

        # Stage 1: Load documents
        safe_print("\n[IN] Stage 1: Loading documents...")
        loader = DocumentLoader()
        documents = loader.load_directory(input_dir)

        if not documents:
            safe_print(f"[WARN] No PDFs found in {input_dir}. Add PDF files and re-run.")
            result["status"] = "no_documents"
            return result

        result["docs_loaded"] = len(documents)

        # Stage 2: Chunk documents
        safe_print("\n[CUT] Stage 2: Chunking documents...")
        chunker = ChunkingStrategy()
        chunks = chunker.chunk_documents(documents)
        result["chunks_created"] = len(chunks)

        # Stage 3: Create embeddings and vector store
        safe_print("\n[BRAIN] Stage 3: Creating embeddings and vector store...")
        embedder = EmbeddingManager()
        embedder.build_vector_store(chunks, output_dir)

        result["status"] = "success"

        print("\n" + "=" * 60)
        safe_print("[OK] Ingestion pipeline completed successfully!")
        print("=" * 60)

    except Exception as e:
        safe_print(f"\n[ERR] Pipeline error: {e}")
        result["status"] = "error"
        result["error_message"] = str(e)

    return result


# =============================================================================
# MAIN BLOCK
# =============================================================================

if __name__ == "__main__":
    import json

    print("\n" + "=" * 60)
    print("PHARMA-RAG-AGENT: Document Ingestion Pipeline")
    print("=" * 60 + "\n")

    # Run the ingestion pipeline with default paths
    summary = run_ingestion()

    # Pretty-print the summary
    safe_print("\n[STATS] Pipeline Summary:")
    print(json.dumps(summary, indent=2))

    # Test the vector store if ingestion succeeded
    if summary["status"] == "success":
        print("\n" + "-" * 60)
        safe_print("[TEST] Testing vector store with a sample query...")
        print("-" * 60)

        try:
            # Load the vector store we just created
            embedder = EmbeddingManager()
            vector_store = embedder.load_vector_store(summary["vector_store_path"])

            # Run a similarity search to prove it works
            # similarity_search() finds the chunks most similar to the query
            test_query = "BPF storage conditions"
            results = vector_store.similarity_search(
                query=test_query,
                k=2,  # Return top 2 most similar chunks
            )

            safe_print(f"\n[SEARCH] Query: '{test_query}'")
            safe_print(f"[PIN] Top {len(results)} results:\n")

            for i, doc in enumerate(results, 1):
                source = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "?")
                chunk_idx = doc.metadata.get("chunk_index", "?")
                # Show first 200 characters of content
                preview = doc.page_content[:200].replace("\n", " ")
                print(f"  Result {i}:")
                print(f"    Source: {source}, Page: {page}, Chunk: {chunk_idx}")
                print(f"    Preview: {preview}...")
                print()

            safe_print("[OK] Vector store test passed!")

        except FileNotFoundError as e:
            safe_print(f"[WARN] {e}")

    elif summary["status"] == "no_documents":
        safe_print("\n[WARN] No PDFs found in data/raw/. Add PDF files and re-run.")

    else:
        safe_print("\n[ERR] Ingestion failed. Check the error message above.")
