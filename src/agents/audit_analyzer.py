"""
Audit Analyzer for pharma-rag-agent.

This module provides automated analysis of pharmaceutical audit reports:
- Extracts non-conformities, deviations, and observations
- Classifies severity (critical, major, minor)
- Maps findings to ICH/GMP regulatory references
- Generates structured reports with recommendations

LangChain concepts covered:
- Structured Output: forcing LLM to return valid Pydantic objects
- Multi-model workflows: using different models for different subtasks
- RAG integration: enriching extracted data with vector store lookups
"""

import sys
import os

# Fix module resolution: add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field
from langchain_community.document_loaders import PyPDFLoader

from config.models import router as model_router
from src.retrieval.chain import PharmaRetriever


# =============================================================================
# PYDANTIC MODELS
# =============================================================================
# Pydantic models define the structure of data we expect from the LLM.
# When used with .with_structured_output(), the LLM is forced to return
# data that matches this exact schema — no free-form text, just structured JSON.
# This is crucial for downstream processing and UI display.
# =============================================================================

class NonConformity(BaseModel):
    """
    A single non-conformity, deviation, or observation from an audit report.

    Pydantic BaseModel automatically validates data types and provides
    serialization to JSON via .model_dump() and .model_dump_json().
    """

    id: str = Field(description="Unique identifier, e.g. 'NC-001'")
    # Unique ID for tracking and referencing this finding

    description: str = Field(description="What the non-conformity is")
    # Clear, concise description of the issue found

    category: str = Field(description="One of: documentation, storage, personnel, process, equipment, other")
    # Classification helps group similar issues for remediation planning

    severity: str = Field(description="One of: critical, major, minor")
    # critical = patient safety risk, major = significant GMP deviation, minor = low risk

    evidence: str = Field(description="Direct quote or reference from the audit document")
    # Verbatim text or specific reference supporting this finding

    regulatory_gap: str = Field(description="What ICH/BPF requirement is missing or violated")
    # Links the finding to specific regulatory requirements

    ich_references: list[str] = Field(default_factory=list, description="ICH/GMP references, e.g. ['ICH Q10 p.7']")
    # Will be enriched via vector store lookup

    recommended_action: str = Field(description="Suggested corrective action")
    # Actionable recommendation for remediation


class NonConformityList(BaseModel):
    """
    Wrapper for a list of non-conformities.

    Why a wrapper? LangChain's with_structured_output() works best with a
    single Pydantic model. Wrapping a list in a model gives us a clean
    interface: llm.invoke() returns NonConformityList, we access .items
    """
    items: list[NonConformity] = Field(default_factory=list)


class AuditReport(BaseModel):
    """
    Complete audit analysis report with all findings and summary.

    This is the final output of the AuditAnalyzer, containing:
    - Metadata (document name, date, counts)
    - All extracted non-conformities
    - Executive summary and recommendations
    """

    document_name: str
    # Name of the analyzed PDF file

    analysis_date: str
    # ISO format date when analysis was performed

    total_non_conformities: int
    # Total count of all findings

    critical_count: int
    # Number of critical severity findings

    major_count: int
    # Number of major severity findings

    minor_count: int
    # Number of minor severity findings

    overall_risk_level: str
    # Highest severity found: "critical" > "major" > "minor"

    non_conformities: list[NonConformity]
    # All extracted findings

    executive_summary: str
    # 3-4 sentence overall summary for management

    top_recommendations: list[str]
    # Top 3 priority actions to take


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
# CLASS: AuditAnalyzer
# =============================================================================

class AuditAnalyzer:
    """
    Analyzes pharmaceutical audit reports to extract structured findings.

    This class combines:
    - LLM extraction: uses architect model for complex analysis
    - RAG enrichment: looks up ICH references for each finding
    - Report generation: creates structured output with summaries

    Why two models?
    - Architect (mistral-large): complex extraction requiring deep reasoning
    - Code (mistral-small): simple summarization, faster and cheaper
    Using the right model for each subtask optimizes cost and latency.
    """

    def __init__(self, vector_store_path: str = "data/vector_store"):
        """
        Initialize the AuditAnalyzer.

        Args:
            vector_store_path: Path to FAISS vector store for ICH reference lookup
        """
        # Initialize PharmaRetriever for ICH reference lookup
        # This lets us enrich findings with specific regulatory references
        try:
            self.retriever = PharmaRetriever(vector_store_path=vector_store_path)
            self.retriever_available = True
            safe_print("[OK] PharmaRetriever loaded for ICH reference lookup")
        except FileNotFoundError:
            self.retriever = None
            self.retriever_available = False
            safe_print("[WARN] Vector store not found — ICH references will not be enriched")

        # Get LLM for extraction (architect = most capable model)
        # Complex extraction requires strong reasoning capabilities
        self.llm_architect = model_router.get_model("architect")
        safe_print(f"[MODEL] Extraction model: {model_router.get_model_name('architect')}")

        # Get LLM for summary generation (code = balanced model)
        # Summarization is simpler, so we use a faster/cheaper model
        self.llm_code = model_router.get_model("code")
        safe_print(f"[MODEL] Summary model: {model_router.get_model_name('code')}")

    def extract_non_conformities(self, audit_text: str) -> list[NonConformity]:
        """
        Extract all non-conformities from audit text using structured LLM output.

        Args:
            audit_text: Full text content of the audit report

        Returns:
            List of NonConformity objects with classified findings

        LangChain concept: with_structured_output()
        -----------------------------------------
        Normally, LLMs return free-form text. with_structured_output() forces
        the LLM to return a valid JSON object matching our Pydantic schema.
        Under the hood, LangChain:
        1. Adds the schema to the prompt as instructions
        2. Parses the LLM's JSON response
        3. Validates it against the Pydantic model
        4. Returns a typed Python object, not a string
        """
        # Build the extraction prompt
        # Clear instructions help the LLM understand exactly what we need
        extraction_prompt = f"""You are a pharmaceutical audit expert. Extract ALL non-conformities, deviations, and observations from this audit report.

For each finding, provide:
- id: Sequential ID like "NC-001", "NC-002", etc.
- description: Clear description of the issue
- category: One of: documentation, storage, personnel, process, equipment, other
- severity: Classify as:
  * "critical" = patient safety risk or serious regulatory violation
  * "major" = significant GMP deviation requiring action
  * "minor" = low risk observation or recommendation
- evidence: Direct quote or specific reference from the document
- regulatory_gap: What ICH/BPF requirement is missing or violated
- ich_references: Leave empty (will be enriched later)
- recommended_action: Specific corrective action to take

If no clear non-conformities are found, extract the main quality observations as minor findings.
Always extract at least one finding to provide value.

Audit text:
{audit_text[:15000]}"""  # Limit text length to avoid token limits

        try:
            # with_structured_output() binds the Pydantic model to the LLM
            # The LLM will return a NonConformityList object, not a string
            structured_llm = self.llm_architect.with_structured_output(NonConformityList)

            # invoke() calls the LLM and returns the parsed Pydantic object
            result = structured_llm.invoke(extraction_prompt)

            safe_print(f"[OK] Extracted {len(result.items)} findings")
            return result.items

        except Exception as e:
            safe_print(f"[ERR] Extraction failed: {e}")
            # Return a default finding if extraction fails
            return [NonConformity(
                id="NC-001",
                description="Unable to extract findings from document",
                category="other",
                severity="minor",
                evidence="Extraction error occurred",
                regulatory_gap="N/A",
                ich_references=[],
                recommended_action="Review document manually",
            )]

    def enrich_with_ich_references(self, nc: NonConformity) -> NonConformity:
        """
        Enrich a non-conformity with ICH/GMP references from the vector store.

        Args:
            nc: NonConformity to enrich

        Returns:
            NonConformity with ich_references populated

        This method queries the RAG system to find relevant regulatory
        references for each finding, making the report more actionable.
        """
        if not self.retriever_available:
            return nc  # Skip if no vector store

        try:
            # Build a query based on the finding's category and regulatory gap
            query = f"{nc.category} {nc.regulatory_gap} requirements"

            # Call the retriever to find relevant ICH/GMP content
            result = self.retriever.ask(query)

            # Extract source references from the retriever response
            references = []
            for source in result.get("sources", []):
                ref = f"{source['filename']} p.{source['page']}"
                if ref not in references:
                    references.append(ref)

            # Update the non-conformity with found references
            nc.ich_references = references[:5]  # Limit to top 5 references

        except Exception as e:
            safe_print(f"[WARN] Could not enrich {nc.id}: {e}")

        return nc

    def generate_report(self, pdf_path: str) -> AuditReport:
        """
        Generate a complete audit analysis report from a PDF file.

        Args:
            pdf_path: Path to the audit report PDF

        Returns:
            Complete AuditReport with all findings and summary

        This is the main entry point that orchestrates:
        1. PDF loading
        2. Non-conformity extraction
        3. ICH reference enrichment
        4. Summary generation
        """
        safe_print(f"[START] Analyzing: {pdf_path}")

        # Load PDF using LangChain's PyPDFLoader
        # This extracts text from each page as Document objects
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        # Concatenate all page content into a single string
        audit_text = "\n\n".join([doc.page_content for doc in documents])
        safe_print(f"[OK] Loaded {len(documents)} pages, {len(audit_text)} characters")

        # Extract non-conformities using structured LLM output
        safe_print("[STEP] Extracting non-conformities...")
        non_conformities = self.extract_non_conformities(audit_text)

        # Enrich each finding with ICH references from vector store
        if self.retriever_available:
            safe_print("[STEP] Enriching with ICH references...")
            enriched_ncs = []
            for nc in non_conformities:
                enriched_nc = self.enrich_with_ich_references(nc)
                enriched_ncs.append(enriched_nc)
            non_conformities = enriched_ncs

        # Count findings by severity
        critical_count = sum(1 for nc in non_conformities if nc.severity == "critical")
        major_count = sum(1 for nc in non_conformities if nc.severity == "major")
        minor_count = sum(1 for nc in non_conformities if nc.severity == "minor")

        # Determine overall risk level (highest severity found)
        if critical_count > 0:
            overall_risk = "critical"
        elif major_count > 0:
            overall_risk = "major"
        else:
            overall_risk = "minor"

        # Generate executive summary using the simpler/faster model
        safe_print("[STEP] Generating executive summary...")
        summary_prompt = f"""Write a 3-4 sentence executive summary for this pharmaceutical audit analysis.

Total findings: {len(non_conformities)}
Critical: {critical_count}, Major: {major_count}, Minor: {minor_count}

Key findings:
{chr(10).join([f'- {nc.description} ({nc.severity})' for nc in non_conformities[:5]])}

Write a professional summary for pharmaceutical quality management."""

        try:
            summary_response = self.llm_code.invoke(summary_prompt)
            executive_summary = summary_response.content
        except Exception as e:
            executive_summary = f"Analysis identified {len(non_conformities)} findings: {critical_count} critical, {major_count} major, {minor_count} minor."

        # Extract top recommendations from the findings
        top_recommendations = [nc.recommended_action for nc in non_conformities[:3]]

        # Build the final report
        report = AuditReport(
            document_name=Path(pdf_path).name,
            analysis_date=datetime.now().isoformat(),
            total_non_conformities=len(non_conformities),
            critical_count=critical_count,
            major_count=major_count,
            minor_count=minor_count,
            overall_risk_level=overall_risk,
            non_conformities=non_conformities,
            executive_summary=executive_summary,
            top_recommendations=top_recommendations,
        )

        safe_print(f"[OK] Report generated: {len(non_conformities)} findings, risk level: {overall_risk}")
        return report

    def to_markdown(self, report: AuditReport) -> str:
        """
        Convert an AuditReport to a well-formatted Markdown string.

        Args:
            report: The AuditReport to convert

        Returns:
            Markdown-formatted string
        """
        # Build severity emoji mapping
        severity_emoji = {"critical": "🔴", "major": "🟠", "minor": "🟡"}

        lines = [
            "# Pharmaceutical Audit Report",
            "",
            f"**Document:** {report.document_name}",
            f"**Analysis Date:** {report.analysis_date}",
            "",
            "## Executive Summary",
            "",
            report.executive_summary,
            "",
            "## Risk Overview",
            "",
            "| Severity | Count |",
            "|----------|-------|",
            f"| 🔴 Critical | {report.critical_count} |",
            f"| 🟠 Major | {report.major_count} |",
            f"| 🟡 Minor | {report.minor_count} |",
            f"| **Total** | **{report.total_non_conformities}** |",
            "",
            f"**Overall Risk Level:** {severity_emoji.get(report.overall_risk_level, '')} {report.overall_risk_level.upper()}",
            "",
            "## Non-Conformities",
            "",
        ]

        # Add each non-conformity
        for nc in report.non_conformities:
            emoji = severity_emoji.get(nc.severity, "⚪")
            lines.extend([
                f"### {emoji} {nc.id} — {nc.description}",
                "",
                f"**Category:** {nc.category}",
                f"**Severity:** {nc.severity}",
                "",
                f"**Evidence:**",
                f"> {nc.evidence}",
                "",
                f"**Regulatory Gap:** {nc.regulatory_gap}",
                "",
            ])

            if nc.ich_references:
                lines.append("**ICH/GMP References:**")
                for ref in nc.ich_references:
                    lines.append(f"- {ref}")
                lines.append("")

            lines.extend([
                f"**Recommended Action:** {nc.recommended_action}",
                "",
                "---",
                "",
            ])

        # Add recommendations section
        lines.extend([
            "## Top Recommendations",
            "",
        ])
        for i, rec in enumerate(report.top_recommendations, 1):
            lines.append(f"{i}. {rec}")

        lines.extend([
            "",
            "---",
            "*Generated by PharmaAgent Audit Analyzer*",
        ])

        return "\n".join(lines)

    def to_json(self, report: AuditReport) -> str:
        """
        Convert an AuditReport to a JSON string.

        Args:
            report: The AuditReport to convert

        Returns:
            JSON-formatted string with indentation

        Pydantic's model_dump_json() serializes the entire object tree
        to valid JSON, handling nested models automatically.
        """
        return report.model_dump_json(indent=2)


# =============================================================================
# MAIN BLOCK: Test the analyzer
# =============================================================================

if __name__ == "__main__":
    import sys

    print("\n" + "=" * 60)
    print("PHARMA-RAG-AGENT: Audit Analyzer Test")
    print("=" * 60)

    # Check for test file argument
    if len(sys.argv) < 2:
        print("\nUsage: python -m src.agents.audit_analyzer <path_to_pdf>")
        print("Example: python -m src.agents.audit_analyzer data/raw/audit_report.pdf")
        sys.exit(1)

    pdf_path = sys.argv[1]

    if not Path(pdf_path).exists():
        print(f"\n[ERR] File not found: {pdf_path}")
        sys.exit(1)

    try:
        # Initialize analyzer
        analyzer = AuditAnalyzer()

        # Generate report
        report = analyzer.generate_report(pdf_path)

        # Print markdown report
        print("\n" + "=" * 60)
        print("GENERATED REPORT:")
        print("=" * 60 + "\n")
        print(analyzer.to_markdown(report))

        print("\n" + "=" * 60)
        safe_print("[OK] Audit analysis completed!")
        print("=" * 60)

    except Exception as e:
        print(f"\n[ERR] Analysis failed: {e}")
        import traceback
        traceback.print_exc()
