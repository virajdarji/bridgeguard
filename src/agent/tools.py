"""
Agent Tool Definitions

Defines the four tools available to the compliance agent:
1. search_coding_guide — Vector search over FHWA Coding Guide chunks
2. query_bridge_data — SQL queries against NBI bridge table
3. flag_noncompliant — Record a compliance violation
4. generate_report — Aggregate findings into a compliance report

Each tool is a callable that the LangGraph agent can invoke
during its ReAct reasoning loop.
"""

import json
from typing import List, Optional, Dict, Any, Union

from langchain_core.tools import tool
from loguru import logger

from src.utils.database import DatabaseManager
from src.ingestion.embedding_pipeline import EmbeddingPipeline


# Global instances (initialized when the agent starts)
_db: Optional[DatabaseManager] = None
_embedder: Optional[EmbeddingPipeline] = None
_experiment_id: Optional[str] = None
_chunking_strategy: Optional[str] = None
_model_name: Optional[str] = None


def initialize_tools(
    db: DatabaseManager,
    embedder: EmbeddingPipeline,
    experiment_id: str = "default",
    chunking_strategy: str = "section_aware",
    model_name: str = "llama3:8b",
):
    """Initialize tool dependencies (called once at agent startup)."""
    global _db, _embedder, _experiment_id, _chunking_strategy, _model_name
    _db = db
    _embedder = embedder
    _experiment_id = experiment_id
    _chunking_strategy = chunking_strategy
    _model_name = model_name
    logger.info(
        f"Tools initialized: experiment={experiment_id}, "
        f"chunking={chunking_strategy}, model={model_name}"
    )


@tool
def search_coding_guide(query: str, top_k: int = 5) -> str:
    """
    Search the FHWA Recording and Coding Guide for relevant sections.

    Use this tool to find regulatory definitions, condition rating scales,
    coding instructions, and compliance rules from the official FHWA
    Coding Guide. Returns the most relevant text passages with metadata.

    Args:
        query: Natural language search query about bridge inspection standards.
               Examples: "structurally deficient definition",
                         "Item 58 Deck condition rating scale",
                         "what makes a bridge scour critical"
        top_k: Number of results to return (default 5).

    Returns:
        Formatted string with the top matching passages and their metadata.
    """
    if _db is None or _embedder is None:
        return "ERROR: Tools not initialized. Call initialize_tools() first."

    # Generate query embedding
    query_embedding = _embedder.embed_text(query)

    # Search pgvector
    results = _db.vector_search(
        query_embedding=query_embedding,
        top_k=top_k,
        chunking_strategy=_chunking_strategy,
    )

    if not results:
        return "No relevant sections found in the Coding Guide."

    # Format results for the LLM
    formatted = []
    for i, r in enumerate(results, 1):
        entry = f"--- Result {i} (Similarity: {r['similarity']:.3f}) ---\n"
        if r.get("item_number"):
            entry += f"Item: {r['item_number']}"
            if r.get("item_name"):
                entry += f" — {r['item_name']}"
            entry += "\n"
        if r.get("section_type"):
            entry += f"Section Type: {r['section_type']}\n"
        if r.get("cross_references"):
            entry += f"Cross-references: {', '.join(r['cross_references'])}\n"
        entry += f"Content:\n{r['chunk_text']}\n"

        # For hierarchical chunking, also fetch parent if available
        if r.get("parent_chunk_id") is not None:
            parent = _db.get_parent_chunk(r["parent_chunk_id"])
            if parent:
                entry += f"\n[Parent Context — Item {parent.get('item_number', 'N/A')}]:\n"
                entry += f"{parent['chunk_text'][:500]}...\n"

        formatted.append(entry)

    return "\n".join(formatted)


def get_compliance_hint(column_name: str, value: Any) -> str:
    if value is None or str(value).strip() == "" or str(value).strip().upper() == "NONE":
        return ""
    
    val_str = str(value).strip().upper()
    
    if column_name in ["deck_cond", "superstructure_cond", "substructure_cond", "culvert_cond"]:
        if val_str == "N":
            return " (Compliant - Not Applicable)"
        try:
            val_int = int(val_str)
            if val_int <= 4:
                return f" (NON-COMPLIANT: rating {val_int} <= 4 violates Structurally Deficient threshold)"
            else:
                return " (Compliant)"
        except ValueError:
            pass
            
    elif column_name == "scour_critical":
        try:
            val_int = int(val_str)
            if val_int <= 3:
                return f" (NON-COMPLIANT: rating {val_int} <= 3 violates Scour Critical threshold)"
            else:
                return " (Compliant)"
        except ValueError:
            pass
            
    elif column_name == "bridge_posting":
        if val_str == "N":
            return " (Compliant - Not Applicable)"
        try:
            val_int = int(val_str)
            if val_int <= 4:
                return f" (NON-COMPLIANT: rating {val_int} <= 4 violates Load Posting threshold)"
            else:
                return " (Compliant)"
        except ValueError:
            pass
            
    elif column_name == "open_posted_closed":
        if val_str == "K":
            return " (NON-COMPLIANT: 'K' indicates Bridge is Closed)"
        else:
            return " (Compliant)"
            
    return ""


@tool
def query_bridge_data(sql_query: str) -> str:
    """
    Query the National Bridge Inventory database for bridge records.

    Use this tool to retrieve specific bridge data such as condition ratings,
    structural details, location, and inspection information. The database
    contains NBI records with columns matching the NBI Item numbering system.

    IMPORTANT: Only SELECT queries are allowed. The table name is 'nbi_bridges'.

    Available columns include:
    - state_code, structure_number (identification)
    - deck_cond (Item 58), superstructure_cond (Item 59),
      substructure_cond (Item 60), culvert_cond (Item 62) — condition ratings (0-9, N)
    - structural_eval (Item 67), waterway_adequacy (Item 71) — appraisal ratings
    - scour_critical (Item 113), fracture_critical (Item 92A)
    - open_posted_closed (Item 41), bridge_posting (Item 70)
    - year_built, adt (traffic), facility_carried, latitude, longitude

    Args:
        sql_query: A SELECT SQL query to run against the nbi_bridges table.
                   Example: "SELECT structure_number, deck_cond, superstructure_cond
                            FROM nbi_bridges WHERE structure_number = '000123'"

    Returns:
        Query results formatted as a readable table.
    """
    if _db is None:
        return "ERROR: Tools not initialized."

    try:
        results = _db.query_bridges(sql_query)
    except ValueError as e:
        return f"ERROR: {e}"
    except Exception as e:
        return f"SQL ERROR: {e}"

    if not results:
        return "No results found."

    # Format as a readable table
    if len(results) == 1:
        # Single record — format as key-value pairs
        record = results[0]
        lines = []
        has_noncompliant = False
        for k, v in record.items():
            if v is not None:
                hint = get_compliance_hint(k, v)
                if "NON-COMPLIANT" in hint:
                    has_noncompliant = True
                lines.append(f"  {k}: {v}{hint}")
        
        status_line = "  OVERALL_COMPLIANCE_STATUS: " + ("NON-COMPLIANT" if has_noncompliant else "COMPLIANT")
        return f"Bridge Record:\n{status_line}\n" + "\n".join(lines)
    else:
        # Multiple records — format as table
        headers = list(results[0].keys())
        rows = [[str(r.get(h, "")) for h in headers] for r in results[:50]]  # Limit to 50
        header_str = " | ".join(headers)
        separator = "-+-".join(["-" * len(h) for h in headers])
        row_strs = [" | ".join(row) for row in rows]
        table = f"{header_str}\n{separator}\n" + "\n".join(row_strs)

        if len(results) > 50:
            table += f"\n... ({len(results)} total records, showing first 50)"

        return table


@tool
def flag_noncompliant(
    structure_number: str,
    rule_name: str,
    violated_items: Any,
    reason: str,
    severity: str = "warning",
    state_code: str = "",
) -> str:
    """
    Flag a bridge as non-compliant with federal safety standards.

    Use this tool when you have determined that a bridge violates a specific
    FHWA compliance rule based on your analysis of the bridge data and the
    Coding Guide definitions.

    Args:
        structure_number: The unique bridge identifier (NBI Item 8).
        rule_name: Name of the violated rule (e.g., "Structurally Deficient",
                   "Scour Critical", "Load Posting Required").
        violated_items: JSON string or dictionary of NBI items and their values that trigger
                       the violation. Example: '{"59": "3"}' or {"59": "3"}.
        reason: Detailed explanation of why this bridge is non-compliant,
                citing the specific Coding Guide definitions.
        severity: "critical", "warning", or "info" (default: "warning").
        state_code: State FIPS code (optional).

    Returns:
        Confirmation message with the flag ID.
    """
    if _db is None:
        return "ERROR: Tools not initialized."

    if isinstance(violated_items, dict):
        items_dict = violated_items
    elif isinstance(violated_items, str):
        try:
            items_dict = json.loads(violated_items)
        except json.JSONDecodeError:
            items_dict = {"raw": violated_items}
    else:
        items_dict = {"raw": str(violated_items)}

    flag = {
        "structure_number": structure_number,
        "state_code": state_code,
        "rule_name": rule_name,
        "violated_items": items_dict,
        "severity": severity,
        "agent_reasoning": reason,
        "cited_sections": [],  # Populated from reasoning trace
        "experiment_id": _experiment_id,
        "chunking_strategy": _chunking_strategy,
        "model_name": _model_name,
    }

    flag_id = _db.insert_flag(flag)
    logger.info(f"Flagged bridge {structure_number}: {rule_name} (flag_id={flag_id})")

    return (
        f"✓ Bridge {structure_number} flagged as '{rule_name}' "
        f"(severity: {severity}, flag_id: {flag_id}). "
        f"Violated items: {violated_items}. Reason: {reason[:200]}..."
    )


@tool
def generate_report(structure_numbers: str) -> str:
    """
    Generate a compliance report for one or more bridges.

    Aggregates all compliance flags for the specified bridges and
    produces a structured summary report.

    Args:
        structure_numbers: Comma-separated list of bridge structure numbers.
                          Example: "000123,000456,000789"

    Returns:
        Formatted compliance report.
    """
    if _db is None:
        return "ERROR: Tools not initialized."

    numbers = [n.strip() for n in structure_numbers.split(",")]

    report_lines = ["=" * 60]
    report_lines.append("FHWA COMPLIANCE REPORT")
    report_lines.append(f"Bridges analyzed: {len(numbers)}")
    report_lines.append("=" * 60)

    total_flags = 0
    critical_count = 0

    for sn in numbers:
        flags = _db.get_flags(
            experiment_id=_experiment_id,
            structure_number=sn,
        )

        report_lines.append(f"\n--- Bridge: {sn} ---")

        if not flags:
            report_lines.append("  Status: COMPLIANT ✓")
            report_lines.append("  No violations found.")
        else:
            report_lines.append(f"  Status: NON-COMPLIANT ✗ ({len(flags)} violation(s))")
            for f in flags:
                severity_icon = "🔴" if f["severity"] == "critical" else "🟡"
                report_lines.append(f"  {severity_icon} {f['rule_name']}")
                report_lines.append(f"    Violated Items: {json.dumps(f['violated_items'])}")
                if f.get("agent_reasoning"):
                    reason_preview = f["agent_reasoning"][:300]
                    report_lines.append(f"    Reasoning: {reason_preview}")
                total_flags += 1
                if f["severity"] == "critical":
                    critical_count += 1

    report_lines.append("\n" + "=" * 60)
    report_lines.append("SUMMARY")
    report_lines.append(f"  Total bridges: {len(numbers)}")
    report_lines.append(f"  Total violations: {total_flags}")
    report_lines.append(f"  Critical violations: {critical_count}")
    report_lines.append("=" * 60)

    return "\n".join(report_lines)


# Collect all tools for the agent
ALL_TOOLS = [search_coding_guide, query_bridge_data, flag_noncompliant, generate_report]
