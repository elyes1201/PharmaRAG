"""
Streamlit UI for PharmaAgent — Pharmaceutical RAG + Agent System.

This module provides a web interface for:
- Chatting with the PharmaAgent
- Managing the knowledge base (upload/index PDFs)
- Configuring model settings
"""

import sys
import os

# Fix module resolution: add project root to Python path
# This ensures 'src' and 'config' are always findable regardless of how the app is launched
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from pathlib import Path

import streamlit as st

# Must be the first Streamlit command
st.set_page_config(
    page_title="PharmaAgent",
    page_icon="💊",
    layout="wide",
)

# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================
# Initialize all session state keys at the top to avoid KeyError issues
# Session state persists across reruns within the same browser session

if "agent" not in st.session_state:
    st.session_state.agent = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "model_settings" not in st.session_state:
    st.session_state.model_settings = {
        "architect": "mistral-large-latest",
        "code": "mistral-small-latest",
        "debug": "mistral-small-latest",
    }

if "audit_report" not in st.session_state:
    st.session_state.audit_report = None

if "audit_analyzer" not in st.session_state:
    st.session_state.audit_analyzer = None


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_vector_store_status() -> tuple[bool, str]:
    """Check if vector store exists and return status."""
    vector_store_path = Path("data/vector_store")
    index_file = vector_store_path / "index.faiss"

    if index_file.exists():
        return True, "Vector store loaded"
    return False, "Not loaded"


def get_document_count() -> int:
    """Count PDF documents in data/raw/."""
    raw_path = Path("data/raw")
    if not raw_path.exists():
        return 0
    return len(list(raw_path.glob("*.pdf")))


def get_documents_list() -> list[dict]:
    """Get list of documents with metadata."""
    raw_path = Path("data/raw")
    if not raw_path.exists():
        return []

    docs = []
    for pdf_path in sorted(raw_path.glob("*.pdf")):
        size_kb = pdf_path.stat().st_size / 1024
        docs.append({
            "name": pdf_path.name,
            "size_kb": f"{size_kb:.1f} KB",
            "path": str(pdf_path),
        })
    return docs


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.title("💊 PharmaAgent")
    st.caption("Pharmaceutical RAG + Agent System")

    st.divider()

    # Navigation
    page = st.radio(
        "Navigation",
        ["💬 Chat Agent", "📄 Audit Analyzer", "📚 Knowledge Base", "⚙️ Model Settings"],
        label_visibility="collapsed",
    )

    st.divider()

    # Status section
    st.subheader("System Status")

    # Vector store status
    vs_loaded, vs_status = get_vector_store_status()
    if vs_loaded:
        st.success(f"✅ {vs_status}")
    else:
        st.error(f"❌ {vs_status}")

    # Document count
    doc_count = get_document_count()
    st.info(f"📄 {doc_count} documents in knowledge base")

    st.divider()

    # Reset button
    if st.button("🔄 Reset Session", use_container_width=True):
        st.session_state.agent = None
        st.session_state.chat_history = []
        st.session_state.audit_report = None
        st.session_state.audit_analyzer = None
        st.success("Session reset!")
        st.rerun()


# =============================================================================
# PAGE 1: CHAT AGENT
# =============================================================================

if page == "💬 Chat Agent":
    st.title("💬 Chat with PharmaAgent")
    st.caption("Ask questions about pharmaceutical regulations, ICH guidelines, and GMP practices.")

    st.divider()

    # Check if agent is initialized
    if st.session_state.agent is None:
        st.info(
            "**Agent not initialized.**\n\n"
            "Click the button below to load the PharmaAgent. "
            "This will load the vector store and initialize the LLM connection.\n\n"
            "⚠️ Make sure you have:\n"
            "1. Added PDF documents to `data/raw/`\n"
            "2. Run the ingestion pipeline (or use the Knowledge Base page)\n"
            "3. Set your `MISTRAL_API_KEY` in the `.env` file"
        )

        if st.button("🚀 Initialize Agent", type="primary", use_container_width=True):
            try:
                with st.spinner("Loading agent and vector store... This may take a moment."):
                    from src.agents.orchestrator import PharmaAgent
                    st.session_state.agent = PharmaAgent(session_id="streamlit")
                st.success("✅ Agent initialized successfully!")
                st.rerun()
            except FileNotFoundError as e:
                st.error(
                    f"❌ Vector store not found.\n\n"
                    f"Please go to the **Knowledge Base** page to index your documents first."
                )
            except Exception as e:
                st.error(f"❌ Failed to initialize agent: {str(e)}")

    else:
        # Agent is initialized — show chat interface

        # Display chat history
        for i, msg in enumerate(st.session_state.chat_history):
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.write(msg["content"])
            else:
                with st.chat_message("assistant"):
                    st.write(msg["content"])

                    # Show tools and reasoning in expander
                    if msg.get("tools") or msg.get("steps"):
                        with st.expander("🔧 Tools used & reasoning"):
                            if msg.get("tools"):
                                st.write("**Tools called:**")
                                for tool in msg["tools"]:
                                    st.write(f"- `{tool}`")

                            if msg.get("steps"):
                                st.write("**Reasoning steps:**")
                                for step in msg["steps"]:
                                    st.write(f"- {step}")

        # Chat input
        user_input = st.chat_input("Ask a question about pharmaceutical regulations...")

        if user_input:
            # Add user message to history
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input,
                "tools": [],
                "steps": [],
            })

            # Display user message immediately
            with st.chat_message("user"):
                st.write(user_input)

            # Get agent response
            with st.chat_message("assistant"):
                try:
                    with st.spinner("🤔 Agent thinking..."):
                        response = st.session_state.agent.chat(user_input)

                    st.write(response.answer)

                    # Show tools and reasoning
                    if response.tools_used or response.reasoning_steps:
                        with st.expander("🔧 Tools used & reasoning"):
                            if response.tools_used:
                                st.write("**Tools called:**")
                                for tool in response.tools_used:
                                    st.write(f"- `{tool}`")

                            if response.reasoning_steps:
                                st.write("**Reasoning steps:**")
                                for step in response.reasoning_steps:
                                    st.write(f"- {step}")

                    # Add assistant message to history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response.answer,
                        "tools": response.tools_used,
                        "steps": response.reasoning_steps,
                    })

                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_msg,
                        "tools": [],
                        "steps": [],
                    })

            st.rerun()


# =============================================================================
# PAGE 2: AUDIT ANALYZER
# =============================================================================

elif page == "📄 Audit Analyzer":
    st.title("📄 Audit Report Analyzer")
    st.caption("Automatically extract non-conformities and map them to ICH/GMP references.")

    st.info(
        "Upload a pharmaceutical audit report PDF to automatically extract non-conformities "
        "and map them to ICH/GMP references. The analyzer will classify findings by severity "
        "and provide recommended corrective actions."
    )

    st.divider()

    # File uploader
    uploaded_audit = st.file_uploader(
        "Upload Audit Report (PDF)",
        type=["pdf"],
        key="audit_upload",
        help="Upload a pharmaceutical audit report, inspection report, or quality assessment.",
    )

    if uploaded_audit is not None:
        # Save to temp path
        raw_path = Path("data/raw")
        raw_path.mkdir(parents=True, exist_ok=True)
        temp_path = raw_path / f"temp_audit_{uploaded_audit.name}"

        with open(temp_path, "wb") as f:
            f.write(uploaded_audit.getbuffer())

        st.success(f"✅ File uploaded: {uploaded_audit.name}")

        # Analyze button
        if st.button("🔍 Analyze Audit Report", type="primary", use_container_width=True):
            try:
                with st.spinner("🔍 Analyzing audit report... This may take a minute."):
                    from src.agents.audit_analyzer import AuditAnalyzer

                    if st.session_state.audit_analyzer is None:
                        st.session_state.audit_analyzer = AuditAnalyzer()

                    report = st.session_state.audit_analyzer.generate_report(str(temp_path))
                    st.session_state.audit_report = report

                st.success("✅ Analysis complete!")
                st.rerun()

            except Exception as e:
                st.error(f"❌ Analysis failed: {str(e)}")

    st.divider()

    # Display report if available
    if st.session_state.audit_report is not None:
        report = st.session_state.audit_report

        # Risk overview metrics
        st.subheader("📊 Risk Overview")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            risk_color = {"critical": "🔴", "major": "🟠", "minor": "🟡"}.get(report.overall_risk_level, "⚪")
            st.metric("Overall Risk", f"{risk_color} {report.overall_risk_level.upper()}")

        with col2:
            st.metric("🔴 Critical", report.critical_count)

        with col3:
            st.metric("🟠 Major", report.major_count)

        with col4:
            st.metric("🟡 Minor", report.minor_count)

        st.divider()

        # Executive Summary
        st.subheader("📋 Executive Summary")
        st.info(report.executive_summary)

        st.divider()

        # Non-conformities
        st.subheader(f"🔍 Non-Conformities ({report.total_non_conformities})")

        for nc in report.non_conformities:
            # Determine emoji based on severity
            if nc.severity == "critical":
                emoji = "🔴"
            elif nc.severity == "major":
                emoji = "🟠"
            else:
                emoji = "🟡"

            with st.expander(f"{emoji} {nc.id} — {nc.description}"):
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(f"**Category:** `{nc.category}`")

                with col2:
                    st.markdown(f"**Severity:** `{nc.severity}`")

                st.markdown("**Evidence:**")
                st.markdown(f"> {nc.evidence}")

                st.markdown(f"**Regulatory Gap:** {nc.regulatory_gap}")

                if nc.ich_references:
                    st.markdown("**ICH/GMP References:**")
                    for ref in nc.ich_references:
                        st.markdown(f"- {ref}")

                st.success(f"**Recommended Action:** {nc.recommended_action}")

        st.divider()

        # Top Recommendations
        st.subheader("🎯 Top Recommendations")
        for i, rec in enumerate(report.top_recommendations, 1):
            st.markdown(f"{i}. {rec}")

        st.divider()

        # Download buttons
        st.subheader("📥 Download Report")

        col1, col2 = st.columns(2)

        with col1:
            if st.session_state.audit_analyzer:
                json_data = st.session_state.audit_analyzer.to_json(report)
                st.download_button(
                    "📥 Download JSON Report",
                    data=json_data,
                    file_name="audit_report.json",
                    mime="application/json",
                    use_container_width=True,
                )

        with col2:
            if st.session_state.audit_analyzer:
                md_data = st.session_state.audit_analyzer.to_markdown(report)
                st.download_button(
                    "📥 Download Markdown Report",
                    data=md_data,
                    file_name="audit_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

    else:
        st.info("Upload an audit report PDF and click 'Analyze' to see results here.")


# =============================================================================
# PAGE 3: KNOWLEDGE BASE
# =============================================================================

elif page == "📚 Knowledge Base":
    st.title("📚 Knowledge Base")
    st.caption("Manage the documents that PharmaAgent can search and reference.")

    st.divider()

    col1, col2 = st.columns(2)

    # LEFT COLUMN — Current documents
    with col1:
        st.subheader("📄 Indexed Documents")

        documents = get_documents_list()

        if not documents:
            st.warning("No documents indexed yet. Upload PDFs using the panel on the right.")
        else:
            for doc in documents:
                st.write(f"• **{doc['name']}** ({doc['size_kb']})")

            st.divider()
            st.metric("Total Documents", len(documents))

    # RIGHT COLUMN — Add documents
    with col2:
        st.subheader("➕ Add Document")

        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            help="Upload pharmaceutical documents like ICH guidelines, BPF regulations, or audit reports.",
        )

        if uploaded_file is not None:
            # Ensure data/raw exists
            raw_path = Path("data/raw")
            raw_path.mkdir(parents=True, exist_ok=True)

            # Save the file
            save_path = raw_path / uploaded_file.name

            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.success(f"✅ File saved: {uploaded_file.name}")

        st.divider()

        st.subheader("🔄 Re-index Knowledge Base")
        st.caption("Run this after adding new documents to update the vector store.")

        if st.button("🔄 Re-index Knowledge Base", type="primary", use_container_width=True):
            try:
                with st.spinner("Indexing... This may take a minute depending on document size."):
                    from src.ingestion.pipeline import run_ingestion
                    result = run_ingestion()

                if result["status"] == "success":
                    st.success("✅ Indexing completed successfully!")
                    st.json(result)

                    # Reset agent to force reload with new index
                    st.session_state.agent = None
                    st.info("Agent reset. Re-initialize on the Chat page to use new documents.")

                elif result["status"] == "no_documents":
                    st.warning("⚠️ No PDF documents found in data/raw/. Upload documents first.")
                else:
                    st.error(f"❌ Indexing failed: {result.get('error_message', 'Unknown error')}")
                    st.json(result)

            except Exception as e:
                st.error(f"❌ Indexing error: {str(e)}")

    st.divider()

    st.info(
        "**How indexing works:**\n\n"
        "1. **Load** — PDFs are read and text is extracted from each page\n"
        "2. **Chunk** — Text is split into smaller pieces (~1000 characters) for better search\n"
        "3. **Embed** — Each chunk is converted to a numerical vector using AI\n"
        "4. **Index** — Vectors are stored in FAISS for fast similarity search\n\n"
        "When you ask a question, the agent searches these vectors to find relevant information."
    )


# =============================================================================
# PAGE 4: MODEL SETTINGS
# =============================================================================

elif page == "⚙️ Model Settings":
    st.title("⚙️ Model Settings")
    st.caption("Configure which Mistral models to use for different tasks.")

    st.divider()

    st.info(
        "**Model Routing Strategy:**\n\n"
        "PharmaAgent uses different models for different tasks to balance quality and cost:\n"
        "- **Architect**: Complex reasoning, agent orchestration (needs best model)\n"
        "- **Code**: Code generation, document search (balanced)\n"
        "- **Debug**: Quick classification, error handling (fast & cheap)"
    )

    st.divider()

    model_options = [
        "mistral-large-latest",
        "mistral-small-latest",
        "mistral-medium-latest",
        "open-mistral-7b",
    ]

    # Model selection for each task
    col1, col2, col3 = st.columns(3)

    with col1:
        architect_model = st.selectbox(
            "🏗️ Architect Task",
            options=model_options,
            index=model_options.index(st.session_state.model_settings["architect"]),
            help="Used for agent orchestration and complex reasoning",
        )

    with col2:
        code_model = st.selectbox(
            "💻 Code Task",
            options=model_options,
            index=model_options.index(st.session_state.model_settings["code"]),
            help="Used for document search and retrieval",
        )

    with col3:
        debug_model = st.selectbox(
            "🐛 Debug Task",
            options=model_options,
            index=model_options.index(st.session_state.model_settings["debug"]),
            help="Used for quick classification and compliance checks",
        )

    st.divider()

    if st.button("💾 Apply Settings", type="primary", use_container_width=True):
        st.session_state.model_settings = {
            "architect": architect_model,
            "code": code_model,
            "debug": debug_model,
        }
        st.session_state.agent = None  # Force re-initialization
        st.success("✅ Settings applied. Re-initialize the agent on the Chat page to use new models.")

    st.divider()

    # Current routing table
    st.subheader("📋 Current Model Routing")

    routing_data = [
        {"Task": "🏗️ Architect", "Model": st.session_state.model_settings["architect"], "Used For": "Agent orchestration, complex reasoning"},
        {"Task": "💻 Code", "Model": st.session_state.model_settings["code"], "Used For": "Document search, retrieval chains"},
        {"Task": "🐛 Debug", "Model": st.session_state.model_settings["debug"], "Used For": "Compliance classification, error handling"},
    ]

    st.table(routing_data)

    st.divider()

    st.warning(
        "**Note:** Changing model settings here only affects the UI session. "
        "The underlying `config/models.py` file is not modified. "
        "To permanently change models, edit that file directly."
    )


# =============================================================================
# FOOTER
# =============================================================================

st.divider()
st.caption("PharmaAgent v1.0 — Built with LangChain, Mistral AI, and Streamlit")
