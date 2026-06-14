import os
import sys
from pathlib import Path
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_ollama import ChatOllama

# Add project root to path
project_root = Path("/Users/virajdarji/Documents/IUSEAI/git/Paper-5")
sys.path.insert(0, str(project_root))

from src.utils.config import config
from src.agent.prompts import SYSTEM_PROMPT, SINGLE_BRIDGE_PROMPT_NO_STATE
from src.agent.tools import ALL_TOOLS

def main():
    llm = ChatOllama(
        model=config.ollama.llm_model,
        base_url=config.ollama.base_url,
        temperature=0,
    )
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    # Turn 1: Initial user query
    prompt = SINGLE_BRIDGE_PROMPT_NO_STATE.format(structure_number="1001 279")
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    print("--- STEP 1: Sending initial prompt ---")
    res1 = llm_with_tools.invoke(messages)
    print("Response Type:", type(res1))
    print("Content:", res1.content)
    print("Tool Calls:", res1.tool_calls)

    if not res1.tool_calls:
        print("No tool calls generated in step 1. Stopping.")
        return

    # Simulate tool response for query_bridge_data
    tool_obs = """Bridge Record:
  structure_number: 1001 279
  deck_cond: 8
  superstructure_cond: 5
  substructure_cond: 2
  culvert_cond: 2
  bridge_posting: 2
  open_posted_closed: 0"""

    tool_call_id = res1.tool_calls[0]['id']
    messages.append(res1)
    messages.append(ToolMessage(content=tool_obs, tool_call_id=tool_call_id))

    print("\n--- STEP 2: Sending database results back ---")
    res2 = llm_with_tools.invoke(messages)
    print("Response Type:", type(res2))
    print("Content:", res2.content)
    print("Tool Calls:", res2.tool_calls)

if __name__ == "__main__":
    main()
