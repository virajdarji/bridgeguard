"""
LangGraph Agent Graph — Compliance Engine

Implements the agentic RAG compliance loop using LangGraph.
The agent uses a ReAct-style reasoning pattern:
  Think → Act (use tool) → Observe → Think → ...

This is the core orchestration layer that ties together:
- Vector search over the FHWA Coding Guide (via pgvector)
- SQL queries against NBI bridge data (via PostgreSQL)
- Compliance flagging and report generation
"""

from typing import TypedDict, Annotated, Sequence, Optional, List, Dict, Any
import operator
import json

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_community.llms import Ollama
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from loguru import logger

from src.utils.config import config
from src.utils.database import DatabaseManager
from src.ingestion.embedding_pipeline import EmbeddingPipeline
from src.agent.tools import ALL_TOOLS, initialize_tools
from src.agent.prompts import SYSTEM_PROMPT, SINGLE_BRIDGE_PROMPT, SINGLE_BRIDGE_PROMPT_NO_STATE, BATCH_PROMPT



# ----- Agent State -----

class AgentState(TypedDict):
    """State passed through the LangGraph nodes."""
    messages: Annotated[Sequence[BaseMessage], operator.add]
    step_count: int


# ----- Graph Construction -----

class ComplianceAgent:
    """
    The FHWA Compliance Agent built on LangGraph.

    Uses a ReAct-style loop:
    1. LLM reasons about what to do next
    2. If it calls a tool, execute the tool and feed results back
    3. If it gives a final answer, stop

    The agent has access to four tools:
    - search_coding_guide: Vector search over FHWA regulations
    - query_bridge_data: SQL queries on NBI table
    - flag_noncompliant: Record compliance violations
    - generate_report: Summarize findings
    """

    def __init__(
        self,
        db: Optional[DatabaseManager] = None,
        embedder: Optional[EmbeddingPipeline] = None,
        model_name: Optional[str] = None,
        chunking_strategy: str = "section_aware",
        experiment_id: str = "default",
        max_steps: int = 10,
        tools: Optional[List[Any]] = None,
    ):
        self.db = db or DatabaseManager()
        self.embedder = embedder or EmbeddingPipeline(db=self.db)
        self.model_name = model_name or config.ollama.llm_model
        self.chunking_strategy = chunking_strategy
        self.experiment_id = experiment_id
        self.max_steps = max_steps

        # Initialize tools with dependencies
        initialize_tools(
            db=self.db,
            embedder=self.embedder,
            experiment_id=experiment_id,
            chunking_strategy=chunking_strategy,
            model_name=self.model_name,
        )

        # Create the LLM with tool binding
        self.llm = ChatOllama(
            model=self.model_name,
            base_url=config.ollama.base_url,
            temperature=0,  # Deterministic for reproducibility
        )
        self.tools = tools if tools is not None else ALL_TOOLS
        self.llm_with_tools = self.llm.bind_tools(self.tools)

        # Build the graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph agent graph.

        Graph structure:
            agent_node ←→ tool_node
                ↓
               END
        """
        graph = StateGraph(AgentState)

        # Add nodes
        graph.add_node("agent", self._agent_node)
        graph.add_node("tools", ToolNode(self.tools))

        # Set entry point
        graph.set_entry_point("agent")

        # Add conditional edges
        graph.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "tools",
                "end": END,
            },
        )

        # Tools always return to agent
        graph.add_edge("tools", "agent")

        return graph.compile()

    def _agent_node(self, state: AgentState) -> dict:
        """
        Agent reasoning node.
        Invokes the LLM with the current messages to decide
        the next action (tool call or final answer).
        """
        messages = state["messages"]
        response = self.llm_with_tools.invoke(messages)
        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
        }

    def _should_continue(self, state: AgentState) -> str:
        """
        Decide whether to continue the agent loop or stop.

        Stops if:
        - The LLM doesn't call any tools (final answer)
        - Maximum steps reached
        """
        messages = state["messages"]
        last_message = messages[-1]
        step_count = state.get("step_count", 0)

        # Check step limit
        if step_count >= self.max_steps:
            logger.warning(f"Agent reached max steps ({self.max_steps})")
            return "end"

        # Check if the LLM wants to call tools
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "continue"

        return "end"

    # ----- Public API -----

    def check_bridge(self, structure_number: str, state_code: str = "") -> Dict[str, Any]:
        """
        Run a compliance check on a single bridge.

        Args:
            structure_number: NBI Structure Number (Item 8).
            state_code: State FIPS code (optional).

        Returns:
            Dict with agent's reasoning trace and compliance results.
        """
        logger.info(f"Checking bridge: {structure_number} (state={state_code})")

        if state_code:
            prompt = SINGLE_BRIDGE_PROMPT.format(
                structure_number=structure_number,
                state_code=state_code,
            )
        else:
            prompt = SINGLE_BRIDGE_PROMPT_NO_STATE.format(
                structure_number=structure_number,
            )



        initial_state = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ],
            "step_count": 0,
        }

        # Run the agent
        final_state = self.graph.invoke(initial_state)

        # Extract results
        messages = final_state["messages"]
        reasoning_trace = self._extract_reasoning_trace(messages)
        flags = self.db.get_flags(
            experiment_id=self.experiment_id,
            structure_number=structure_number,
        )

        return {
            "structure_number": structure_number,
            "state_code": state_code,
            "steps": final_state.get("step_count", 0),
            "reasoning_trace": reasoning_trace,
            "flags": flags,
            "is_compliant": len(flags) == 0,
        }

    def check_batch(
        self,
        structure_numbers: List[str],
        state_code: str = "",
        batch_size: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Run compliance checks on a batch of bridges.

        For the paper's experiments, processes bridges individually
        to capture per-bridge reasoning traces and timing.

        Args:
            structure_numbers: List of bridge structure numbers.
            state_code: State FIPS code (applied to all bridges).
            batch_size: Processing batch size for logging.

        Returns:
            List of result dicts, one per bridge.
        """
        results = []
        total = len(structure_numbers)

        for i, sn in enumerate(structure_numbers):
            logger.info(f"Processing bridge {i+1}/{total}: {sn}")
            try:
                result = self.check_bridge(sn, state_code)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing bridge {sn}: {e}")
                results.append({
                    "structure_number": sn,
                    "error": str(e),
                    "is_compliant": None,
                })

            if (i + 1) % batch_size == 0:
                logger.info(f"Progress: {i+1}/{total} bridges processed")

        logger.info(f"Batch complete: {total} bridges processed")
        return results

    def _extract_reasoning_trace(self, messages: List[BaseMessage]) -> str:
        """Extract a readable reasoning trace from the message history."""
        trace_lines = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                continue  # Skip system prompt in trace
            elif isinstance(msg, HumanMessage):
                trace_lines.append(f"USER: {msg.content[:200]}...")
            elif isinstance(msg, AIMessage):
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        trace_lines.append(
                            f"THOUGHT → ACTION: {tc['name']}({json.dumps(tc['args'], indent=2)[:300]})"
                        )
                else:
                    trace_lines.append(f"AGENT RESPONSE: {msg.content[:500]}")
            elif isinstance(msg, ToolMessage):
                trace_lines.append(f"OBSERVATION: {msg.content[:300]}...")

        return "\n".join(trace_lines)
