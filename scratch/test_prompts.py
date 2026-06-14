import os
import sys
from pathlib import Path
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_ollama import ChatOllama

# Add project root to path
project_root = Path("/Users/virajdarji/Documents/IUSEAI/git/Paper-5")
sys.path.insert(0, str(project_root))

from src.utils.config import config
from src.agent.tools import ALL_TOOLS

def main():
    llm = ChatOllama(
        model=config.ollama.llm_model,
        base_url=config.ollama.base_url,
        temperature=0,
    )
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    sys_prompt = """You are an FHWA Bridge Compliance Inspector Agent — an expert system 
for checking National Bridge Inventory (NBI) data against the federal Recording and 
Coding Guide standards.

YOUR MISSION:
Analyze bridge inspection data, identify violations, and record flags.

COMPLIANCE RULES & COLUMN MAPPING:
* Item 58 (Deck Condition rating) -> use column `deck_cond`
* Item 59 (Superstructure Condition rating) -> use column `superstructure_cond`
* Item 60 (Substructure Condition rating) -> use column `substructure_cond`
* Item 62 (Culvert Condition rating) -> use column `culvert_cond`
* Item 113 (Scour Critical Bridges rating) -> use column `scour_critical`
* Item 70 (Bridge Posting rating) -> use column `bridge_posting`
* Item 41 (Structure Open/Posted/Closed code) -> use column `open_posted_closed`

Compliance Logic:
- Structurally Deficient: `deck_cond` <= 4, `superstructure_cond` <= 4, `substructure_cond` <= 4, or `culvert_cond` <= 4 (Note: rating value of 'N' means Not Applicable and does not violate this rule).
- Scour Critical: `scour_critical` <= 3 (Note: values of 'N', 'U', 'T', or null do not violate this rule).
- Load Posting Required: `bridge_posting` <= 4 (Note: rating values of '5' or 'N' do not violate this rule).
- Bridge Closed: `open_posted_closed` = 'K'

MANDATORY ACTION RULES:
1. Identify all columns that violate the compliance logic. For EACH violating column (e.g., if substructure_cond is 2 and bridge_posting is 2, then both are violations), you MUST call the `search_coding_guide` tool. You can call the tool multiple times in parallel for different violations. Pass your search query as a single string argument named `query` using the format: "Item [number] rating [value] definition" (e.g., query="Item 60 rating 2 definition").
2. After retrieving the definitions, you MUST call the `flag_noncompliant` tool for EACH violation you found. Do not stop after flagging just one violation. You can call the tool multiple times in parallel to record all flags. Pass these exact arguments: `structure_number`, `rule_name`, `violated_items` (e.g. '{"60": "2"}'), and `reason`.
3. CRITICAL: When calling tools, you MUST NOT output any conversational text, introductions, explanations, or lists of violations. Your entire output in this turn must consist ONLY of the tool calls. Any conversational text will cause the execution to terminate prematurely and fail.
"""

    user_prompt = "Analyze bridge 1001 279 for FHWA compliance. Check all compliance rules. Record any violations found, and generate a final summary."

    messages = [
        SystemMessage(content=sys_prompt),
        HumanMessage(content=user_prompt),
        # Step 1: query bridge
        AIMessage(content="", tool_calls=[{
            'name': 'query_bridge_data',
            'args': {'sql_query': "SELECT structure_number, deck_cond, superstructure_cond, substructure_cond, culvert_cond, scour_critical, bridge_posting, open_posted_closed FROM nbi_bridges WHERE structure_number = '1001 279'"},
            'id': 'call_1',
            'type': 'tool_call'
        }]),
        # Observation 1
        ToolMessage(content="""Bridge Record:
  structure_number: 1001 279
  deck_cond: 8
  superstructure_cond: 5
  substructure_cond: 2
  culvert_cond: 2
  bridge_posting: 2
  open_posted_closed: 0""", tool_call_id='call_1'),
    ]

    print("--- Executing Step 2 (Expected: parallel tool calls to search_coding_guide for Item 60 rating 2, Item 62 rating 2, and Item 70 rating 2) ---")
    res = llm_with_tools.invoke(messages)
    print("Content:", res.content)
    print("Tool Calls:")
    for tc in res.tool_calls:
        print("  -", tc)

if __name__ == "__main__":
    main()
