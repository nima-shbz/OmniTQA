"""
TableQA Methods: Three approaches for table question answering
1. LLM_NL2SQL: Convert natural language to SQL, then execute
2. VanillaLLM: Direct QA with markdown-formatted tables (no SQL)
3. OmniTQA: Our hybrid approach of planning + hybrid SQL+LLM execution

Each method is self-contained and uses shared utilities from the notebook.
"""

from typing import Dict, Any, Optional, List, Tuple
import os
import re
import json
import sqlite3
import logging
import time
from copy import deepcopy
from dataclasses import dataclass
import networkx as nx

# Configure logging for batch operations
logger = logging.getLogger(__name__)

# =============================================================================
# EXECUTION RESULT TRACKING
# =============================================================================


@dataclass
class ExecutionResult:
    """Tracks result of batched execution operations."""

    success: bool
    row_count: int = 0
    columns: List[str] = None
    errors: List[str] = None
    execution_time: float = 0.0
    batches_processed: int = 0
    warnings: List[str] = None
    token_usage: Dict[str, int] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []
        if self.warnings is None:
            self.warnings = []
        if self.columns is None:
            self.columns = []
        if self.token_usage is None:
            self.token_usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
            }

    def add_error(self, error: str):
        """Log an error."""
        self.errors.append(error)
        logger.error(f"Execution error: {error}")

    def add_warning(self, warning: str):
        """Log a warning."""
        self.warnings.append(warning)
        logger.warning(f"Execution warning: {warning}")

    def __str__(self):
        status = "✅ SUCCESS" if self.success else "❌ FAILED"
        usage_str = ""
        if self.token_usage:
            total = sum(self.token_usage.values())
            usage_str = f" | Tokens: {total} (In: {self.token_usage.get('input_tokens', 0)}, Out: {self.token_usage.get('output_tokens', 0)})"

        return (
            f"{status} | Rows: {self.row_count} | Batches: {self.batches_processed} | "
            f"Time: {self.execution_time:.2f}s | Errors: {len(self.errors)} | Warnings: {len(self.warnings)}"
            f"{usage_str}"
        )


# =============================================================================
# APPROACH 1: LLM_NL2SQL
# =============================================================================


def LLM_NL2SQL(
    sample: Dict[str, Any],
    model: str,
    api_key: Optional[str] = None,
    allow_refine: bool = True,
    use_raw_table: bool = True,
    verbalized: bool = False,
    # Dependencies injected from notebook
    build_sqlite_from_sample=None,
    schema_md_from_sqlite=None,
    build_messages=None,
    call_llm=None,
    extract_note=None,
    sanitize_sql=None,
    refine_with_error=None,
    sample_id=None,
    sample_gt=None,
    markdown_table_from_sample=None,
) -> Dict[str, Any]:
    """
    Approach 1: NL2SQL with LLM
    - Build SQLite database from table data
    - Generate SQL query using LLM
    - Execute SQL on data and return results

    Args:
        sample: Input sample with table data
        model: LLM model name
        api_key: OpenAI API key (optional, reads from env)
        allow_refine: Enable self-correction on SQL errors
        use_raw_table: If True, show full table in prompt; if False, show schema only
        verbalized: If False, use 'raw_tables'; if True, use 'tables'

    Returns:
        Dict with prediction, SQL, error info, etc.
    """
    # Initialize token usage tracking
    token_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
    }

    # Prepare sample with appropriate table data based on verbalized parameter
    if verbalized:
        # Use 'tables' field - need to convert to raw_tables format for build_sqlite_from_sample
        tables_list = sample.get("tables")
        if not tables_list:
            return {
                "id": sample_id(sample),
                "question": sample.get("Question") or sample.get("question") or "",
                "ground_truth": sample_gt(sample),
                "sql": "",
                "note": "",
                "rows": [],
                "columns": [],
                "prediction": None,
                "error": "No tables field found (verbalized=True)",
                "approach": "LLM_NL2SQL",
                "token_usage": token_usage,
            }
        # Create a modified sample with proper structure for build_sqlite_from_sample
        sample_copy = deepcopy(sample)
        sample_copy["raw_tables"] = {
            "table_names": sample.get("table_names", []),
            "tables": tables_list,
        }
    else:
        # Use 'raw_table' or 'raw_tables' field (default behavior)
        sample_copy = sample

    # Build database from the appropriate table data
    conn = build_sqlite_from_sample(sample_copy)
    question = sample.get("Question") or sample.get("question") or ""

    # Prompt construction depends on use_raw_table
    if use_raw_table:
        # Show full table markdown in prompt
        table_context = markdown_table_from_sample(sample_copy)
        messages = build_messages(table_context, question)
    else:
        # Show schema only with minimal preview and total row count
        schema_md = schema_md_from_sqlite(conn, preview_rows=3, include_row_count=True)
        messages = build_messages(schema_md, question)

    # Initialize token usage tracking
    token_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
    }

    for msg in messages:
        print(msg["content"])
        print("=====================")

    # Call LLM with token usage tracking
    llm_text, usage = call_llm(
        messages, model=model, api_key=api_key, return_usage=True
    )
    if usage:
        token_usage["input_tokens"] += usage.get("input_tokens") or 0
        token_usage["output_tokens"] += usage.get("output_tokens") or 0
        token_usage["reasoning_tokens"] += usage.get("reasoning_tokens") or 0

    pure_sql, note = extract_note(llm_text)

    try:
        sql_exec = sanitize_sql(pure_sql)
    except Exception as e:
        return {
            "id": sample_id(sample),
            "question": question,
            "ground_truth": sample_gt(sample),
            "sql": pure_sql.strip(),
            "note": note,
            "rows": [],
            "columns": [],
            "prediction": pure_sql.strip(),
            "error": str(e),
            "approach": "LLM_NL2SQL",
            "token_usage": token_usage,
        }

    cur = conn.cursor()
    try:
        cur.execute(sql_exec)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
        return {
            "id": sample_id(sample),
            "question": question,
            "ground_truth": sample_gt(sample),
            "sql": pure_sql.strip(),
            "note": note,
            "rows": rows,
            "columns": cols,
            "prediction": rows,
            "approach": "LLM_NL2SQL",
            "token_usage": token_usage,
        }
    except Exception as e:
        if allow_refine:
            try:
                # Call refine_with_error with token usage tracking
                llm_text2, usage2 = refine_with_error(
                    messages,
                    pure_sql,
                    str(e),
                    model=model,
                    api_key=api_key,
                    return_usage=True,
                )
                if usage2:
                    token_usage["input_tokens"] += usage2.get("input_tokens") or 0
                    token_usage["output_tokens"] += usage2.get("output_tokens") or 0
                    token_usage["reasoning_tokens"] += (
                        usage2.get("reasoning_tokens") or 0
                    )

                pure_sql2, note2 = extract_note(llm_text2)
                sql_exec2 = sanitize_sql(pure_sql2)
                cur.execute(sql_exec2)
                rows = cur.fetchall()
                cols = [d[0] for d in cur.description]
                return {
                    "id": sample_id(sample),
                    "question": question,
                    "ground_truth": sample_gt(sample),
                    "sql": pure_sql2.strip(),
                    "note": note2,
                    "rows": rows,
                    "columns": cols,
                    "prediction": rows,
                    "approach": "LLM_NL2SQL",
                    "refined": True,
                    "token_usage": token_usage,
                }
            except Exception as e2:
                return {
                    "id": sample_id(sample),
                    "question": question,
                    "ground_truth": sample_gt(sample),
                    "sql": pure_sql.strip(),
                    "note": note,
                    "rows": [],
                    "columns": [],
                    "prediction": pure_sql.strip(),
                    "error": f"Refine failed: {e2} (original error: {e})",
                    "approach": "LLM_NL2SQL",
                    "token_usage": token_usage,
                }
        else:
            return {
                "id": sample_id(sample),
                "question": question,
                "ground_truth": sample_gt(sample),
                "sql": pure_sql.strip(),
                "note": note,
                "rows": [],
                "columns": [],
                "prediction": pure_sql.strip(),
                "error": str(e),
                "approach": "LLM_NL2SQL",
                "token_usage": token_usage,
            }


# =============================================================================
# APPROACH 2: VanillaLLM - Helper Functions
# =============================================================================
def build_vanilla_prompt(cols_list, rows_list, question, table_names=None):
    """
    Build prompt for VanillaLLM approach with markdown tables.

    Args:
        cols_list: List of column headers for each table
        rows_list: List of row data for each table
        question: Question to answer
        table_names: Optional list of table names

    Returns:
        Formatted prompt string
    """
    tables_md = _format_tables_markdown(cols_list, rows_list, table_names)

    return (
        "You are an expert at table question answering. You need to extract answers based on the following information:\n\n"
        "[Tables]\n"
        f"{tables_md}\n\n"
        "[Question]\n"
        f"{question}\n\n"
        "Please return your answer in JSON format only, with no explanation, following this structure:\n"
        '{"Answer": "[your answer]"}'
    )


def extract_answer_from_json(text: str) -> Tuple[Any, Optional[str]]:
    """
    Extract answer from JSON response.

    Args:
        text: Raw LLM response text

    Returns:
        Tuple of (answer, error_message)
    """
    try:
        # Try to find JSON in response
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            data = json.loads(json_str)
            answer = data.get("Answer") or data.get("answer")
            return answer, None
        else:
            # No JSON found, return raw text
            return text.strip(), None
    except json.JSONDecodeError as e:
        return None, f"JSON parse error: {str(e)}"
    except Exception as e:
        return None, f"Extraction error: {str(e)}"


# =============================================================================
# APPROACH 2: VanillaLLM - Main Function
# =============================================================================


def VanillaLLM(
    sample: Dict[str, Any],
    model: str,
    api_key: Optional[str] = None,
    verbalized: bool = False,
    # Dependencies
    call_llm=None,
    sample_id=None,
    sample_gt=None,
) -> Dict[str, Any]:
    """
    Approach 2: Direct LLM QA with markdown tables
    - Format tables as markdown (ALWAYS shows full raw_table data)
    - Ask LLM to answer directly (no SQL generation)
    - Extract answer from JSON response

    Args:
        sample: Input sample with raw_table field
        model: LLM model name
        api_key: OpenAI API key (optional, reads from env)
        verbalized: If False, use 'raw_tables'; if True, use 'tables'

    Returns:
        Dict with prediction, error info, etc.
    """
    # Initialize token usage tracking
    token_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
    }

    question = sample.get("Question") or sample.get("question") or ""

    # Extract table data based on verbalized parameter
    if verbalized:
        # Use 'tables' field for verbalized data (tables is a list directly)
        tables = sample.get("tables")
        if not tables:
            return {
                "id": sample_id(sample),
                "question": question,
                "ground_truth": sample_gt(sample),
                "prediction": None,
                "error": "No tables field found (verbalized=True)",
                "approach": "VanillaLLM",
                "token_usage": token_usage,
            }
        # For verbalized data, get table_names from top level
        table_names = sample.get("table_names", [])
    else:
        # Use 'raw_table' or 'raw_tables' field for raw data
        rt = sample.get("raw_table") or sample.get("raw_tables")
        if not rt:
            return {
                "id": sample_id(sample),
                "question": question,
                "ground_truth": sample_gt(sample),
                "prediction": None,
                "error": "No raw_table found (verbalized=False)",
                "approach": "VanillaLLM",
                "token_usage": token_usage,
            }
        table_names = rt.get("table_names", [])
        tables = rt.get("tables", [])

    cols_list = [t["table_columns"] for t in tables]
    rows_list = [t["table_content"] for t in tables]

    # Build vanilla prompt with markdown tables (full data)
    prompt = build_vanilla_prompt(cols_list, rows_list, question, table_names)

    # show a prompt
    print(prompt)

    # Build messages for call_llm
    messages = [{"role": "user", "content": prompt}]

    # Call LLM using injected call_llm function
    try:
        # Call LLM with token usage tracking
        raw_response, usage = call_llm(
            messages, model=model, api_key=api_key, return_usage=True
        )
        if usage:
            token_usage["input_tokens"] += usage.get("input_tokens") or 0
            token_usage["output_tokens"] += usage.get("output_tokens") or 0
            token_usage["reasoning_tokens"] += usage.get("reasoning_tokens") or 0

        # Extract answer from JSON response
        answer, error = extract_answer_from_json(raw_response)

        if error:
            return {
                "id": sample_id(sample),
                "question": question,
                "ground_truth": sample_gt(sample),
                "prediction": None,
                "raw_response": raw_response,
                "error": error,
                "approach": "VanillaLLM",
                "token_usage": token_usage,
            }

        return {
            "id": sample_id(sample),
            "question": question,
            "ground_truth": sample_gt(sample),
            "prediction": answer,
            "raw_response": raw_response,
            "approach": "VanillaLLM",
            "token_usage": token_usage,
        }

    except Exception as e:
        return {
            "id": sample_id(sample),
            "question": question,
            "ground_truth": sample_gt(sample),
            "prediction": None,
            "error": f"LLM call failed: {str(e)}",
            "approach": "VanillaLLM",
            "token_usage": token_usage,
        }


# =============================================================================
# APPROACH 3: Hybrid Plan and Execute - Helper Functions
# =============================================================================


def _preview_table(conn: sqlite3.Connection, table_name: str, limit: int = 6) -> str:
    """Return a small preview of the current table as Markdown (headers + a few rows)."""
    try:
        cur = conn.cursor()
        cur.execute(f'SELECT * FROM "{table_name}" LIMIT {limit}')
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
        return _markdown_table_text(cols, rows, table_name=table_name)
    except Exception as e:
        return f"(preview failed for {table_name}: {e})"


def _resolve_initial_table_name(
    sample: Dict[str, Any],
    conn: sqlite3.Connection,
    default_name: str = "table_sql",
    use_raw_table: bool = True,
) -> str:
    """
    Resolve the current table name for the FIRST step:
    - If use_raw_table and raw_table/raw_tables contain table_names, use the first one.
    - Else if sample has 'table_names', use its first one.
    - Else fall back to default_name.
    - Validate existence in SQLite; if missing, fall back to default_name.
    """
    name = None
    if use_raw_table:
        rt = sample.get("raw_table") or sample.get("raw_tables")
        if rt:
            tnames = rt.get("table_names") or []
            if tnames:
                name = tnames[0]

    if not name:
        tnames2 = sample.get("table_names") or []
        if tnames2:
            name = tnames2[0]

    if not name:
        name = default_name

    # Validate the table exists; if not, fall back.
    try:
        conn.execute(f'SELECT 1 FROM "{name}" LIMIT 1')
        return name
    except Exception:
        # As last resort, try default_name
        try:
            conn.execute(f'SELECT 1 FROM "{default_name}" LIMIT 1')
            return default_name
        except Exception:
            # If neither exists, just return the candidate; execution will surface errors later.
            return name


def _extract_sql_only(text: str) -> str:
    """Extract the SQL from the LLM output (first code block or first SELECT/CREATE)."""
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(
        r"((?:WITH|SELECT|CREATE)\s.+)", text, flags=re.DOTALL | re.IGNORECASE
    )
    return m.group(1).strip() if m else text.strip()


def _safe_execute_select(
    conn: sqlite3.Connection, sql: str
) -> Tuple[List[tuple], List[str]]:
    """Execute SQL and return rows and columns; raise on error."""
    cur = conn.cursor()
    cur.execute(sql)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description] if cur.description else []
    return rows, cols


def _create_temp_from_select(conn: sqlite3.Connection, dst_table: str, select_sql: str):
    """Create (or replace) a temporary table from a SELECT ..."""
    cur = conn.cursor()
    cur.execute(f'DROP TABLE IF EXISTS "{dst_table}"')
    cur.execute(f'CREATE TEMP TABLE "{dst_table}" AS ' + select_sql)


def _format_tables_markdown(cols_list, rows_list, table_names=None):
    """Format multiple tables to a single Markdown string."""
    return "\n\n".join(
        _markdown_table_text(c, r, name)
        for c, r, name in zip(
            cols_list, rows_list, table_names or [None] * len(cols_list)
        )
    )


def _markdown_table_text(multi_row_cols, rows, table_name=None):
    """Lightweight Markdown table formatter (single or multi-row headers)."""
    title = f"### Table: {table_name}\n" if table_name else ""
    if not multi_row_cols:
        return title + "(empty table)\n"

    if isinstance(multi_row_cols[0], list):
        num_cols = len(multi_row_cols[0])
        header_lines = []
        for header_row in multi_row_cols:
            line = (
                "| " + " | ".join(str(c) if c != "" else " " for c in header_row) + " |"
            )
            header_lines.append(line)
    else:
        num_cols = len(multi_row_cols)
        header_lines = ["| " + " | ".join(str(c) for c in multi_row_cols) + " |"]

    sep = "| " + " | ".join(["---"] * num_cols) + " |"
    body = ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join([title] + header_lines + [sep] + body)


def _safe_execute_select(
    conn: sqlite3.Connection, sql: str
) -> Tuple[List[tuple], List[str]]:
    """Execute SQL and return rows and columns; raise on error."""
    cur = conn.cursor()
    cur.execute(sql)
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description] if cur.description else []
    return rows, cols


def get_topological_order(steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sorts the steps into the correct execution order (dependencies first).
    Raises ValueError if the LLM created a logical loop.
    """
    G = nx.DiGraph()

    # 1. Build the Graph
    for step in steps:
        # We store the full step data in the node for easy retrieval later
        G.add_node(step["id"], data=step)

        # Add edges: Parent -> Child (Parent must execute before Child)
        for parent_id in step["parent"]:
            if parent_id not in [s["id"] for s in steps]:
                # Optional: Handle hallucinated parent IDs
                print(
                    f"Warning: Step {step['id']} references missing parent {parent_id}"
                )
                continue
            G.add_edge(parent_id, step["id"])

    # 2. Check for Cycles (e.g., A depends on B, B depends on A)
    if not nx.is_directed_acyclic_graph(G):
        try:
            cycle = nx.find_cycle(G)
            raise ValueError(f"Graph Logic Error: Cycle detected in steps {cycle}")
        except nx.NetworkXNoCycle:
            raise ValueError("Graph Logic Error: Cycle detected.")

    # 3. Topological Sort
    # Returns a list of node IDs in order
    sorted_ids = list(nx.topological_sort(G))

    # 4. Hydrate: Return the full step objects in order
    return [G.nodes[step_id]["data"] for step_id in sorted_ids]


def _build_qdmr_decomposition_graph_messages(
    question: str, schema_md: str, tables_md: Optional[str] = None, k: int = 3
) -> List[Dict[str, str]]:
    """
    Constructs the prompt messages for the LLM to generate up to k QDMR decomposition plans
    with dynamic routing to LLM-prefixed operators for semantic tasks.
    """

    operators = """
        VALID QDMR OPERATORS:
        1. SELECT:      "Return [Column/Entity]"
        2. FILTER:      "Return [Step_ID] that are [Condition]"
        3. PROJECT:     "Return [Column] of [Step_ID]"
        4. AGGREGATE:   "Return the [Agg_Func] of [Step_ID]" (Agg_Func: count, sum, avg, max, min)
        5. GROUP:       "Return the [Agg_Func] of [Step_ID] for each [Column]"
        6. SUPERLATIVE: "Return the [Step_ID] with the maximum/minimum [Column]"
        7. COMPARATIVE: "Return [Step_ID] where [Column] is [Comparison] [Value]" 
        8. UNION:       "Return [Step_1] and [Step_2]"
        9. INTERSECT:   "Return [Step_1] that are also in [Step_2]"
        10. DIFFERENCE: "Return [Step_1] that are not in [Step_2]"
        11. ARITHMETIC: "Return the [Operation] of [Step_1] and [Step_2]"
        12. BOOLEAN:    "Is [Step_1] [Condition]?"
        """

    routing_logic = """
        ### OPERATOR ROUTING RULE (LLM vs. DETERMINISTIC) ###
        For every step, you must evaluate the data context and user intent to route the operator:
        
        - **Standard Name:** Use the base operator name (e.g., FILTER, SELECT) if the step can be solved with exact matches, numeric comparisons, or standard database logic.
        - **LLM Prefix:** Prepend 'LLM_' to the operator (e.g., LLM_FILTER, LLM_PROJECT, LLM_SELECT) if the step requires:
            1. Semantic reasoning (e.g., "is this a 'healthy' food?").
            2. Processing unstructured text or descriptions (e.g., "summarize the bio").
            3. Fuzzy matching where user terms don't match schema values exactly.
            4. Subjective or qualitative extraction.
        """

    context_section = ""
    if tables_md:
        context_section = (
            f"### DATA PREVIEW\n"
            f"Review the values below to decide if a step requires LLM semantic routing.\n"
            "<data_preview>\n"
            f"{tables_md.strip()}"
            "\n</data_preview>"
        )
    else:
        context_section = (
            f"### DATABASE SCHEMA\n<schema>\n{schema_md.strip()}\n</schema>"
        )

    few_shot_examples = """
    ### EXAMPLES ###

    ---------------------------------------------------
    **EXAMPLE 1: Hybrid Routing (Deterministic -> Semantic)**
    User Question: "Which high-rated movies are about space travel?"

    Response:
    {
        "plans": [
            {
                "note": "Filter by rating (deterministic) then by plot theme (semantic LLM).",
                "steps": [
                    { "id": "step_1", "operator": "SELECT", "action": "Return movies", "parent": ["movies"] },
                    { "id": "step_2", "operator": "COMPARATIVE", "action": "Return step_1 where rating > 8", "parent": ["step_1"] },
                    { "id": "step_3", "operator": "FILTER", "action": "Return step_2 that are about space travel based on the description", "parent": ["step_2"] }
                ]
            }
        ]
    }

    ---------------------------------------------------
    **EXAMPLE 2: Creative Diversity in Routing**
    User Question: "Who is the most experienced manager?"

    Response:
    {
        "plans": [
            {
                "note": "Plan A (Deterministic): Uses 'years_exp' column.",
                "steps": [
                    { "id": "step_1", "operator": "SELECT", "action": "Return employees", "parent": ["employees"] },
                    { "id": "step_2", "operator": "FILTER", "action": "Return step_1 that are managers", "parent": ["step_1"] },
                    { "id": "step_3", "operator": "SUPERLATIVE", "action": "Return step_2 with the maximum years_exp", "parent": ["step_2"] }
                ]
            },
            {
                "note": "Plan B (Semantic): Infers experience from a 'bio' text column using LLM.",
                "steps": [
                    { "id": "step_1", "operator": "SELECT", "action": "Return employees", "parent": ["employees"] },
                    { "id": "step_2", "operator": "FILTER", "action": "Return step_1 that are managers", "parent": ["step_1"] },
                    { "id": "step_3", "operator": "PROJECT", "action": "Return the level of experience extracted from bio for step_2", "parent": ["step_2"] },
                    { "id": "step_4", "operator": "SUPERLATIVE", "action": "Return step_2 with the maximum step_3", "parent": ["step_3"] }
                ]
            }
        ]
    }
    """

    system_prompt = f"""
    You are an expert Semantic Parser and Data Architect specializing in QDMR (Question Decomposition Meaning Representation).

    ### TASK ###
    Decompose a natural language question into **up to {k} alternative** step-by-step computation graphs. 
    You must intelligently route steps between deterministic SQL logic and semantic LLM logic.

    ### AVAILABLE OPERATORS ###
    {operators}

    {routing_logic}

    ### DIVERSITY & EFFICIENCY RULES ###
    1. **The Efficiency Funnel:** Always use deterministic operators (Standard) first to reduce the dataset size before applying expensive LLM_ prefixed operators.
    2. **Creative Heuristics:** Provide multiple plans if the user's intent or the schema mapping is ambiguous.
    3. **Atomic Steps:** Each step must correspond to exactly one QDMR operation.
    4. **Parent Reference:** `parent` must list IDs of previous steps or the source Table Name for initial SELECT steps.

    ### OUTPUT JSON SCHEMA ###
    {{
      "plans": [
        {{
            "note": "Explain the strategy and why specific routing (LLM vs Standard) was chosen.",
            "steps": [
                {{
                "id": "step_1",
                "operator": "OPERATOR_NAME (e.g. FILTER or LLM_FILTER)",
                "action": "String description following the templates",
                "parent": ["step_0_or_table"] 
                }}
            ]
        }}
      ]
    }}
    """

    user_prompt = f"""
    ### INPUT ###

    {context_section}

    <question>
    {question}
    </question>

    {few_shot_examples}
    """

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _build_decomposition_graph_messages(
    question: str, schema_md: str, tables_md: Optional[str] = None, k: int = 3
) -> List[Dict[str, str]]:
    """
    Constructs the prompt messages for the LLM to generate up to k decomposition plans.
    """
    operators = """
        VALID ACTION TEMPLATES:

        --- I. Standard SQL Operations (Deterministic & Fast) ---

        1. SCAN:        "Return rows from [Table_Name]"
        2. FILTER:      "Return rows from [Previous_Step_ID] where [Column_Name_1] [Operator] [Value/Column_Name_2]"
        3. PROJECT:     "Return [Column_Names] of [Previous_Step_ID], calculating [Expression] if needed"
                        (Use for selecting columns and arithmetic like '[Salary] + [Bonus]')
        4. AGGREGATE:   "Return [Agg_Func] of [Target_Column] grouped by [Grouping_Column] from [Previous_Step_ID]"
                        (Agg_Func options: max, min, count, sum, avg. If Grouping_Column is None, aggregates the whole set.)
        5. SORT:        "Return [Previous_Step_ID] sorted by [Column_Name] [ASC/DESC]"
        6. LIMIT:       "Return the top [N] rows from [Previous_Step_ID]"
        7. JOIN:        "Return combined rows from [Previous_Step_ID_1] and [Previous_Step_ID_2] where [Join_Condition] matches"
                        (Use for standard exact joins, e.g., step_1.id = step_2.user_id)
        8. SET_OP:      "Return the [Union/Intersection/Difference] of [Previous_Step_ID_1] and [Previous_Step_ID_2]"
        9. DISTINCT:    "Return unique rows from [Previous_Step_ID] based on [Column_Names]"

        --- II. AI & LLM Operations (Probabilistic & Expensive) ---

        10. LLM_DERIVE: "Return [Previous_Step_ID] with new column [New_Column_Name] derived from [Input_Columns] by [Instruction]"
                        (Use for sentiment, extraction, or translation. Maps 1 Row -> 1 Row.)
        11. LLM_FILTER: "Return rows from [Previous_Step_ID] satisfying the semantic condition: [Instruction]"
                        (Use for fuzzy filtering like 'is this relevant?'. Filters 1 Row -> Boolean.)
        12. LLM_JOIN:   "Return combined rows from [Previous_Step_ID_1] and [Previous_Step_ID_2] using semantic matching logic: [Instruction]"
                         (Use for fuzzy joins/entity resolution where keys are not identical, e.g., matching 'Google' with 'Alphabet Inc'.)
        13. LLM_AGGREGATE: "Return a summary of [Target_Column] grouped by [Grouping_Column] from [Previous_Step_ID] using instruction: [Instruction]"
                        (Use for summarization or generating a digest from a set of rows. N-to-1 Reduction.)               

        LEGEND:
        [Table_Name]: Exact name from Schema
        [Column_Name]: Exact column from Schema
        [Previous_Step_ID]: The 'id' of a step generated earlier
        [Agg_Func]: max, min, count, sum, avg
        [Operator]: !=, =, >, <, >=, <=, contains, in, not in, is null, is not null
        [Instruction]: Brief natural language description of the task, logic or condition.
        """

    context_section = ""
    if tables_md:
        context_section = (
            f"### DATA PREVIEW\n"
            f"When detecting the related column matching the user's intent, consider both column NAMES and the VALUES it contains."
            "<data_preview>\n"
            f"{tables_md.strip()}"
            "\n</data_preview>"
        )
    else:
        context_section = (
            f"### DATABASE SCHEMA\n"
            f"Reference the exact column names seen below:\n"
            "<schema>\n"
            f"{schema_md.strip()}"
            "\n</schema>"
        )

    few_shot_examples = """
    ### EXAMPLES ###

    ---------------------------------------------------
    **EXAMPLE 1: Diversity in Filtering & Column Selection**
    
    <data_preview>
    | product_id | name        | description          | category |
    |------------|-------------|----------------------|----------|
    | A1         | iPhone 13   | Apple smartphone 5G  | Mobile   |
    | B2         | Galaxy S22  | Samsung phone        | Mobile   |
    </data_preview>

    User Question: "Show me the Apple phones."

    Response:
    {
        "plans": [
            {
                "note": "Plan A (Strict/Exact): Filters strictly on the 'name' column using 'contains'.",
                "steps": [
                    { "id": "step_1", "operator": "SCAN", "action": "Return rows from products", "parent": [products] },
                    { "id": "step_2", "operator": "FILTER", "action": "Return rows from step_1 where name contains 'Apple'", "parent": ["step_1"] }
                ]
            },
            {
                "note": "Plan B (Fuzzy/Semantic): Looks at 'description' instead of 'name' and uses LLM_FILTER to capture semantic meaning.",
                "steps": [
                    { "id": "step_1", "operator": "SCAN", "action": "Return rows from products", "parent": [products] },
                    { "id": "step_2", "operator": "LLM_FILTER", "action": "Return rows from step_1 satisfying the semantic condition: Is this product manufactured by Apple?", "parent": ["step_1"] }
                ]
            }
        ]
    }

    ---------------------------------------------------
    **EXAMPLE 2: Diversity in Logic (Derive vs Filter) & Output Granularity**

    <data_preview>
    | review_id | text                     | stars |
    |-----------|--------------------------|-------|
    | 101       | Great service, bad food. | 3     |
    | 102       | Terrible experience.     | 1     |
    </data_preview>

    User Question: "Which reviews are negative?"

    Response:
    {
        "plans": [
            {
                "note": "Plan A (Numeric Proxy): Assumes 'negative' means stars < 3. Returns full row.",
                "steps": [
                    { "id": "step_1", "operator": "SCAN", "action": "Return rows from reviews", "parent": [reviews] },
                    { "id": "step_2", "operator": "FILTER", "action": "Return rows from step_1 where stars < 3", "parent": ["step_1"] }
                ]
            },
            {
                "note": "Plan B (LLM Extraction): Derives a sentiment classification first, then filters. Returns specific ID.",
                "steps": [
                    { "id": "step_1", "operator": "SCAN", "action": "Return rows from reviews", "parent": [reviews] },
                    { "id": "step_2", "operator": "LLM_DERIVE", "action": "Return step_1 with new column [sentiment] derived from [text] by Classify as Positive, Neutral, or Negative", "parent": ["step_1"] },
                    { "id": "step_3", "operator": "FILTER", "action": "Return rows from step_2 where sentiment = 'Negative'", "parent": ["step_2"] },
                    { "id": "step_4", "operator": "PROJECT", "action": "Return review_id of step_3", "parent": ["step_3"] }
                ]
            }
        ]
    }
    """

    system_prompt = f"""
    You are an expert Semantic Parser and Data Architect specializing in question decomposition and meaning representation. 

    ### TASK ###
    Your goal is to decompose a natural language question into **up to {k} alternative** precise, step-by-step computation graphs based on a provided database schema and data samples. 
    Generating multiple plans is MANDATORY to handle ambiguity, minimize failure rates, and provide diverse output options.

    ### AVAILABLE OPERATORS ###
    You must strictly use ONLY the following atomic decomposition operations:
    <operators>
    {operators}
    </operators>

    ### DIVERSITY STRATEGIES & CREATIVE HEURISTICS ###
    You must not just produce similar plans. Use the following principles to explore the solution space, **but do not limit yourself to them**. 
    Be creative: if you see a valid logical path that doesn't fit these categories, **you are encouraged to include it.**

    1. **Alternative Candidate Columns:**
       - If a user asks for "Manager", Plan A might check the `job_title` column, while Plan B checks the `role_description` column.
       - If a column is ambiguous, generate separate plans for each potential column match.

    2. **Risk Profile (Deterministic vs. Semantic):**
       - **Strict Plan:** Use standard SQL operators (FILTER, JOIN, CONTAINS) for exact matches. High precision, low cost.
       - **Fuzzy Plan:** Use LLM operators (LLM_FILTER) for semantic understanding or subjective queries. High recall, higher cost.
       - *Requirement:* If the query is open-ended, attempt to provide at least one Strict plan and one Fuzzy plan.

    3. **Operator Replacement:**
       - **Derive vs. Filter:** Plan A uses `LLM_FILTER`. Plan B uses `LLM_DERIVE` -> `FILTER`.
       - **Sort vs. Limit:** Plan A uses `SORT` + `LIMIT`. Plan B uses `AGGREGATE` (Max) + `JOIN`.

    4. **Cost-Aware Logical Ordering (The Efficiency Funnel):**
    - While generating diverse logical paths, you must strictly prioritize execution efficiency.
    - **Principle:** Structure your plans like a funnel. Reduce the dataset size as early as possible using cheap, deterministic operators before attempting expensive or probabilistic ones.
        - **Rule A: SQL before LLM (Push Down Predicates).**
            Always apply standard filters (FILTER, LIMIT) before AI operations.
            - *Bad Plan:* `SCAN` -> `LLM_FILTER` -> `FILTER (date)` (Expensive! Runs LLM on old data).
            - *Good Plan:* `SCAN` -> `FILTER (date)` -> `LLM_FILTER` (Efficient! Runs LLM only on relevant data).
        - **Rule B: Filter before Join.**
            Reduce table sizes individually before combining them.
            - *Bad Plan:* `SCAN` -> `JOIN` -> `FILTER` (Joins large tables unnecessarily).
            - *Good Plan:* `SCAN` -> `FILTER` -> `JOIN` (Reduces data size early).

    5. **Output Granularity:**
       - Unless explicitly stated, vary the final projection.
       - Plan A: Return the specific value requested (e.g., `PROJECT [price]`).
       - Plan B: Return the full context row (e.g., `PROJECT *` / no projection).

    6. **Wildcard / Lateral Thinking:**
       - Look for unstated assumptions or edge cases. 
       - Can you interpret the question differently? (e.g., Does "best product" mean highest sales OR highest rating?)
       - If the user's intent is vague, propose a plan that clarifies the ambiguity through intermediate derivation.

    ### GUIDELINES & CONSTRAINTS ###
    1. **Atomic Decomposition:** Each step must correspond to exactly one atomic operation from the list.
    2. **Schema Fidelity:** You must use the EXACT column and table names provided in the schema.
    3. **Value Inspection:** Do not rely solely on column names. Semantically cross-reference user terms with values in <data_preview>.
    4. **Dependency Graph:** The `parent` field must list the IDs of immediate predecessors.
    5. **Output Format:** Return ONLY a raw JSON object containing a list of plans.
    6. **Data Source:** Return the table name in the `parent` field for SCAN steps to indicate the data source.

    ### OUTPUT JSON SCHEMA ###
    {{
      "plans": [
        {{
            "note": "Explain the strategy used (e.g., 'Strict Plan using ID column'). If using a creative/wildcard approach, explain the unique logic.",
            "steps": [
                {{
                "id": "step_2",
                "operator": "The operator name from the templates",
                "action": "The string description using the operator template",
                "parent": ["step_1"] 
                }}
            ]
        }},
        ... (up to {k} plans)
      ]
    }}
    """

    user_prompt = f"""
    ### INPUT ###

    {context_section}

    <question>
    {question}
    </question>

    {few_shot_examples}
    """

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _extract_decomposition_graph(text: str) -> List[Dict[str, Any]]:
    """
    Extracts and parses the list of decomposition plans from LLM output.
    Returns a list of plan dictionaries, each containing 'steps' and 'note'.
    """
    try:
        # 1. Regex to find JSON content within Markdown fences or standalone
        pattern = r"```(?:json)?\s*(\{.*?\})\s*```"
        match = re.search(pattern, text, re.DOTALL)

        if match:
            json_str = match.group(1)
        else:
            # Fallback: Locate outermost braces
            start = text.find("{")
            end = text.rfind("}") + 1
            if start == -1 or end == 0:
                raise ValueError("No JSON object found in text.")
            json_str = text[start:end]

        # 2. Parse JSON
        data = json.loads(json_str)

        # 3. Validate Root Structure
        if "plans" not in data:
            # Backwards compatibility: If the LLM returns the old single-plan format
            if "steps" in data:
                data = {"plans": [data]}
            else:
                raise ValueError("JSON is missing the root 'plans' key.")

        extracted_plans = []

        # 4. Iterate over plans
        for plan_idx, plan in enumerate(data["plans"]):
            if "steps" not in plan:
                continue  # Skip malformed plans

            steps = plan["steps"]
            note = plan.get("note", None)

            # 5. Normalize and Validate Steps within this plan
            normalized_steps = []
            for i, step in enumerate(steps):
                if not all(k in step for k in ("id", "action", "parent")):
                    raise ValueError(
                        f"Plan {plan_idx}, Step {i} is missing required fields."
                    )

                # Ensure 'parent' is always a list
                if not isinstance(step["parent"], list):
                    step["parent"] = [step["parent"]] if step["parent"] else []

                normalized_steps.append(step)

            extracted_plans.append({"steps": normalized_steps, "note": note})

        return extracted_plans

    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to decode JSON: {e}")


def _get_table_schema(
    conn: sqlite3.Connection, table_name: str, preview_rows=6, include_row_count=True
) -> str:
    """
    Get the schema and optional preview of a specific table in markdown format.

    Args:
        conn: SQLite database connection
        table_name: Name of the table to describe
        preview_rows: Number of sample rows to show (0 = schema only, no preview)
        include_row_count: If True, include total row count

    Returns:
        Markdown formatted schema with optional preview and row count
    """

    def qident(name: str) -> str:
        """Safely quote SQL identifiers."""
        return '"' + str(name).replace('"', '""') + '"'

    cur = conn.cursor()

    try:
        # Get column information using PRAGMA table_info
        cols = cur.execute(f"PRAGMA table_info({qident(table_name)})").fetchall()
    except Exception as e:
        return f"Table {table_name}\n_(Failed to get schema: {e})_"

    if not cols:
        return f"Table {table_name}\n_(no columns)_"

    # Format header: "column_name (TYPE)"
    header = [f"{c[1]} ({c[2]})" if c[2] else str(c[1]) for c in cols]

    # Get total row count if requested
    row_count_info = ""
    if include_row_count:
        try:
            count_result = cur.execute(
                f"SELECT COUNT(*) FROM {qident(table_name)};"
            ).fetchone()
            total_rows = count_result[0] if count_result else 0
            row_count_info = f" (Total rows: {total_rows})"
        except Exception as e:
            row_count_info = f" (row count failed: {e})"

    # Build markdown table with schema
    col_line = " | ".join(header)
    sep_line = " | ".join(["---"] * len(header))

    # Add preview rows if requested
    body = ""
    if preview_rows > 0:
        try:
            rows = cur.execute(
                f"SELECT * FROM {qident(table_name)} LIMIT {int(preview_rows)};"
            ).fetchall()
            body = "\n" + "\n".join(
                "| " + " | ".join(str(v) for v in r) + " |" for r in rows
            )
        except Exception as e:
            body = f"\n_(preview failed: {e})_"

    return f"Table {table_name}{row_count_info}\n| {col_line} |\n| {sep_line} |{body}"


def _build_complex_step_to_sql_messages(
    step_nl: str,
    current_table: str,
    current_schema_md: str,
    preview_rows_md: str,
) -> List[Dict[str, str]]:
    """
    Build messages for converting ONE atomic NL step into ONE executable SQL statement that reads FROM current_table.
    """
    # If table name contains special chars/spaces, remind to quote it.
    needs_quotes = not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", current_table)
    display_table = f'"{current_table}"' if needs_quotes else current_table

    sys = (
        "You convert ONE atomic natural-language table step into a single SQLite-compatible SQL statement. "
        "Constraints:\n"
        f"1) The available tables are: \n{display_table}\n"
        "2) One step → one SQL.\n"
        "3) If you create an output scalar or boolean, still return it as a SELECT ... so it forms a result table.\n"
        "4) Name any new column via AS.\n"
        "5) Return ONLY the SQL text (no explanation)."
    )

    user = "\n".join(
        [
            "## Table Schemas",
            current_schema_md.strip(),
            "",
            "## Table Previews",
            preview_rows_md.strip(),
            "",
            "## Atomic Step (NL)",
            step_nl.strip(),
        ]
    )
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def _create_llm_call_wrapper(
    call_llm_func,
    max_retries: int = 2,
    verbose: bool = False,
    return_usage: bool = False,
):
    """
    Creates a wrapper around call_llm_func that adds exponential backoff retry logic.

    Args:
        call_llm_func: Original LLM call function
        max_retries: Maximum number of retry attempts
        verbose: Enable verbose logging

    Returns:
        Wrapped function with retry logic
    """

    def call_llm_with_retry(
        prompt, model, api_key, return_usage=return_usage, **kwargs
    ):
        for attempt in range(max_retries + 1):
            try:
                # Explicitly pass return_usage to the inner function
                return call_llm_func(
                    prompt,
                    model=model,
                    api_key=api_key,
                    return_usage=return_usage,
                    **kwargs,
                )
            except Exception as e:
                if attempt < max_retries:
                    # Exponential backoff: 1s, 2s, 4s, ...
                    wait_time = 2**attempt
                    if verbose:
                        logger.warning(
                            f"LLM call failed (attempt {attempt + 1}/{max_retries + 1}), "
                            f"retrying in {wait_time}s: {str(e)[:100]}"
                        )
                    time.sleep(wait_time)
                else:
                    if verbose:
                        logger.error(
                            f"LLM call failed after {max_retries + 1} attempts: {str(e)}"
                        )
                    raise

    return call_llm_with_retry


def _calculate_batch_size(
    base_batch_size: int, token_budget: Optional[int], cols_count: int
) -> int:
    """
    Calculate effective batch size based on token budget.

    Args:
        base_batch_size: Base batch size (e.g., 100)
        token_budget: Optional token budget to constrain size
        cols_count: Number of columns in the data

    Returns:
        Effective batch size respecting token budget
    """
    if token_budget is None:
        return base_batch_size

    # Rough estimation: 1 row ≈ 50 tokens + 10 tokens per column
    estimated_tokens_per_row = 50 + (10 * cols_count)

    if estimated_tokens_per_row <= 0:
        return base_batch_size

    max_batch_size = max(1, token_budget // estimated_tokens_per_row)

    # Return minimum of base and token-budget-constrained size
    effective_size = min(base_batch_size, max_batch_size)

    if effective_size < base_batch_size:
        logger.debug(
            f"Reduced batch size from {base_batch_size} to {effective_size} "
            f"due to token budget {token_budget}"
        )

    return effective_size


def _execute_llm_batched(
    conn: sqlite3.Connection,
    step_op: str,
    step_nl: str,
    step_id: str,
    parent_tables: List[str],
    call_llm_func,
    model: str,
    api_key: str,
    batch_size: int = 100,
    token_budget: Optional[int] = None,
    max_retries: int = 2,
    verbose: bool = False,
) -> ExecutionResult:
    """
    Dispatcher that selects the correct batching strategy based on the operator type.

    Args:
        conn: SQLite database connection
        step_op: Operator type (LLM_DERIVE, LLM_FILTER, LLM_JOIN, LLM_AGGREGATE)
        step_nl: Natural language instruction for the operation
        step_id: Output table name/ID
        parent_tables: List of parent table names (validated before use)
        call_llm_func: Function to call LLM
        model: Model name
        api_key: API key for LLM
        batch_size: Batch size for processing (default 100)
        token_budget: Optional token budget to constrain batch sizes
        max_retries: Maximum retries for LLM calls (default 2)
        verbose: Enable verbose logging

    Returns:
        ExecutionResult with success status, row count, errors, and timing

    Raises:
        ValueError: If parent_tables validation fails
    """
    start_time = time.time()
    result = ExecutionResult(success=False)

    try:
        # 1. VALIDATE parent_tables before any operations
        if not parent_tables or len(parent_tables) == 0:
            raise ValueError("parent_tables cannot be empty")

        # Validate all parent tables exist in database
        cur = conn.cursor()
        for table_name in parent_tables:
            try:
                cur.execute(f'SELECT 1 FROM "{table_name}" LIMIT 1')
            except sqlite3.OperationalError:
                raise ValueError(
                    f"Parent table '{table_name}' does not exist in database"
                )

        if verbose:
            logger.info(
                f"Executing {step_op} -> {step_id} from parents: {parent_tables}"
            )

        # 2. Wrap call_llm with retry logic
        call_llm_with_retry = _create_llm_call_wrapper(
            call_llm_func, max_retries, verbose, return_usage=True
        )

        # 3. Dispatch to appropriate strategy
        if step_op == "LLM_DERIVE":
            result = _batch_derive(
                conn,
                step_id,
                parent_tables[0],
                step_nl,
                call_llm_with_retry,
                model,
                api_key,
                batch_size,
                token_budget,
                verbose,
            )

        elif step_op == "LLM_FILTER":
            result = _batch_filter(
                conn,
                step_id,
                parent_tables[0],
                step_nl,
                call_llm_with_retry,
                model,
                api_key,
                batch_size,
                token_budget,
                verbose,
            )

        elif step_op == "LLM_JOIN":
            if len(parent_tables) < 2:
                raise ValueError("LLM_JOIN requires at least 2 parent tables.")
            result = _batch_join(
                conn,
                step_id,
                parent_tables[0],
                parent_tables[1],
                step_nl,
                call_llm_with_retry,
                model,
                api_key,
                block_size=10,
                token_budget=token_budget,
                verbose=verbose,
            )

        elif step_op == "LLM_AGGREGATE":
            result = _batch_aggregate_recursive(
                conn,
                step_id,
                parent_tables[0],
                step_nl,
                call_llm_with_retry,
                model,
                api_key,
                batch_size,
                token_budget,
                verbose,
            )

        else:
            if verbose:
                logger.warning(f"Unknown operator {step_op}.")
            result.add_error(f"Unknown operator: {step_op}")
            result.success = False

    except Exception as e:
        result.success = False
        result.add_error(f"Dispatcher error: {str(e)}")
        logger.exception(f"Exception in _execute_llm_batched: {e}")

    finally:
        result.execution_time = time.time() - start_time
        if verbose:
            logger.info(f"Execution result: {result}")

    return result


# --- STRATEGY 1: CHUNKING (DERIVE) ---
def _batch_derive(
    conn,
    output_table,
    input_table,
    instruction,
    call_llm,
    model,
    api_key,
    batch_size,
    token_budget=None,
    verbose=False,
) -> ExecutionResult:
    """
    Batched DERIVE strategy: Process rows in chunks and add derived columns.

    Returns:
        ExecutionResult with success status, row count, and token usage.
    """
    result = ExecutionResult(success=False)
    cur = conn.cursor()

    try:
        # 1. Get total rows and schema
        total_rows = cur.execute(f'SELECT COUNT(*) FROM "{input_table}"').fetchone()[0]
        if total_rows == 0:
            result.success = True
            result.row_count = 0
            # Initialize empty usage for consistency
            result.token_usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
            }
            logger.warning(
                f"Input table '{input_table}' is empty, creating empty output"
            )
            # Create empty table with same schema
            cur.execute(
                f'CREATE TABLE "{output_table}" AS SELECT * FROM "{input_table}" WHERE 1=0'
            )
            return result

        cols = [
            d[0]
            for d in cur.execute(f'SELECT * FROM "{input_table}" LIMIT 1').description
        ]
        schema_defined = False
        total_processed = 0
        batches_processed = 0

        # Initialize token accumulators
        total_usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}

        if verbose:
            logger.info(
                f"DERIVE: Processing {total_rows} rows from '{input_table}' into '{output_table}'"
            )

        # 2. Adjust batch_size based on token_budget if provided
        effective_batch_size = _calculate_batch_size(
            batch_size, token_budget, len(cols)
        )

        # 3. Process batches
        for offset in range(0, total_rows, effective_batch_size):
            try:
                # Fetch Batch
                rows = cur.execute(
                    f'SELECT * FROM "{input_table}" LIMIT {effective_batch_size} OFFSET {offset}'
                ).fetchall()
                batch_data = [dict(zip(cols, r)) for r in rows]

                # Build Prompt
                prompt = _build_batch_prompt(instruction, batch_data, "DERIVE")

                # Call LLM with return_usage=True
                response, usage = call_llm(
                    prompt, model=model, api_key=api_key, return_usage=True
                )

                # Accumulate Usage (coerce None -> 0)
                if usage:
                    total_usage["input_tokens"] += usage.get("input_tokens") or 0
                    total_usage["output_tokens"] += usage.get("output_tokens") or 0
                    total_usage["reasoning_tokens"] += (
                        usage.get("reasoning_tokens") or 0
                    )

                result_json, parse_error = _parse_json_safe(response)

                if parse_error:
                    result.add_warning(
                        f"Batch {batches_processed} JSON parse error: {parse_error}"
                    )

                # Create Table on first successful batch
                if not schema_defined and result_json and len(result_json) > 0:
                    _create_table_from_json_schema(conn, output_table, result_json)
                    schema_defined = True
                    result.columns = (
                        list(result_json[0].keys())
                        if isinstance(result_json[0], dict)
                        else []
                    )

                # Insert Data
                if schema_defined and result_json:
                    _insert_json_rows(conn, output_table, result_json)
                    total_processed += len(result_json)

                batches_processed += 1
                if verbose and batches_processed % 5 == 0:
                    logger.info(
                        f"DERIVE: Processed {total_processed}/{total_rows} rows"
                    )

            except Exception as e:
                result.add_error(
                    f"Error processing batch {batches_processed}: {str(e)}"
                )
                # Continue with next batch
                continue

        # Verify output table was created
        if not schema_defined:
            result.add_error("Output table was never created (no successful batches)")
            result.token_usage = total_usage  # Return partial usage even on failure
            return result

        # Get final row count
        final_count = cur.execute(f'SELECT COUNT(*) FROM "{output_table}"').fetchone()[
            0
        ]
        result.success = True
        result.row_count = final_count
        result.batches_processed = batches_processed
        result.token_usage = total_usage  # Attach final usage stats

        if verbose:
            logger.info(
                f"DERIVE: Successfully created '{output_table}' with {final_count} rows from {batches_processed} batches"
            )

    except Exception as e:
        result.add_error(f"DERIVE strategy failed: {str(e)}")
        logger.exception(f"Exception in _batch_derive: {e}")

    return result


# --- STRATEGY 2: FLAGGING (FILTER) ---
def _batch_filter(
    conn,
    output_table,
    input_table,
    instruction,
    call_llm,
    model,
    api_key,
    batch_size,
    token_budget=None,
    verbose=False,
) -> ExecutionResult:
    """
    Batched FILTER strategy: Filter rows based on semantic conditions.
    Returns indices of matching rows from each batch.

    Returns:
        ExecutionResult with success status, filtered row count, and token usage.
    """
    result = ExecutionResult(success=False)
    cur = conn.cursor()

    try:
        # 1. Get total rows
        total_rows = cur.execute(f'SELECT COUNT(*) FROM "{input_table}"').fetchone()[0]
        if total_rows == 0:
            result.success = True
            result.row_count = 0
            # Initialize empty usage for consistency
            result.token_usage = {
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
            }
            cur.execute(
                f'CREATE TABLE "{output_table}" AS SELECT * FROM "{input_table}" WHERE 1=0'
            )
            return result

        cols = [
            d[0]
            for d in cur.execute(f'SELECT * FROM "{input_table}" LIMIT 1').description
        ]

        # Copy input schema for output table
        cur.execute(
            f'CREATE TABLE "{output_table}" AS SELECT * FROM "{input_table}" WHERE 1=0'
        )
        result.columns = cols

        total_kept = 0
        batches_processed = 0

        # Initialize token accumulators
        total_usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}

        effective_batch_size = _calculate_batch_size(
            batch_size, token_budget, len(cols)
        )

        if verbose:
            logger.info(f"FILTER: Processing {total_rows} rows from '{input_table}'")

        # 2. Process batches
        for offset in range(0, total_rows, effective_batch_size):
            try:
                rows = cur.execute(
                    f'SELECT * FROM "{input_table}" LIMIT {effective_batch_size} OFFSET {offset}'
                ).fetchall()
                batch_data = [dict(zip(cols, r)) for r in rows]

                # Prompt asks for indices of passing rows
                prompt = _build_batch_prompt(instruction, batch_data, "FILTER")

                # Call LLM with return_usage=True
                response, usage = call_llm(
                    prompt, model=model, api_key=api_key, return_usage=True
                )

                # Accumulate Usage (coerce None -> 0)
                if usage:
                    total_usage["input_tokens"] += usage.get("input_tokens") or 0
                    total_usage["output_tokens"] += usage.get("output_tokens") or 0
                    total_usage["reasoning_tokens"] += (
                        usage.get("reasoning_tokens") or 0
                    )

                passed_indices, parse_error = _parse_json_safe(response)

                if parse_error:
                    result.add_warning(
                        f"Batch {batches_processed} JSON parse error: {parse_error}"
                    )

                # Insert survivors - validate indices before insertion
                if passed_indices and isinstance(passed_indices, list):
                    for idx in passed_indices:
                        if isinstance(idx, int) and 0 <= idx < len(rows):
                            try:
                                placeholders = ",".join(["?"] * len(rows[idx]))
                                cur.execute(
                                    f'INSERT INTO "{output_table}" VALUES ({placeholders})',
                                    rows[idx],
                                )
                                total_kept += 1
                            except Exception as e:
                                result.add_warning(
                                    f"Failed to insert row {idx} from batch {batches_processed}: {str(e)}"
                                )
                        elif isinstance(idx, int):
                            result.add_warning(
                                f"Index {idx} out of range [0, {len(rows) - 1}] in batch {batches_processed}"
                            )

                batches_processed += 1
                if verbose and batches_processed % 5 == 0:
                    logger.info(f"FILTER: Kept {total_kept} rows so far")

            except Exception as e:
                result.add_error(
                    f"Error processing batch {batches_processed}: {str(e)}"
                )
                continue

        conn.commit()
        result.success = True
        result.row_count = total_kept
        result.batches_processed = batches_processed
        result.token_usage = total_usage  # Attach final usage stats

        if verbose:
            logger.info(
                f"FILTER: Kept {total_kept}/{total_rows} rows from {batches_processed} batches"
            )

    except Exception as e:
        result.add_error(f"FILTER strategy failed: {str(e)}")
        logger.exception(f"Exception in _batch_filter: {e}")

    return result


# --- STRATEGY 3: BLOCK NESTED LOOP (JOIN) - MEMORY EFFICIENT ---
def _batch_join(
    conn,
    output_table,
    table_a,
    table_b,
    instruction,
    call_llm,
    model,
    api_key,
    block_size,
    token_budget=None,
    verbose=False,
) -> ExecutionResult:
    """
    Memory-efficient JOIN using streaming (cursors instead of loading all rows).
    Uses block nested loop with configurable block size to manage memory.

    Returns:
        ExecutionResult with success status, joined row count, and token usage.
    """
    result = ExecutionResult(success=False)
    cur = conn.cursor()

    try:
        # Get table sizes and schemas
        count_a = cur.execute(f'SELECT COUNT(*) FROM "{table_a}"').fetchone()[0]
        count_b = cur.execute(f'SELECT COUNT(*) FROM "{table_b}"').fetchone()[0]

        cols_a = [
            c[1] for c in cur.execute(f'PRAGMA table_info("{table_a}")').fetchall()
        ]
        cols_b = [
            c[1] for c in cur.execute(f'PRAGMA table_info("{table_b}")').fetchall()
        ]

        # Initialize token accumulators
        total_usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}

        if count_a == 0 or count_b == 0:
            result.success = True
            result.row_count = 0
            result.token_usage = total_usage  # Return empty usage
            # Create empty output table
            _create_table_from_json_schema(conn, output_table, [{}])
            return result

        schema_defined = False
        total_joined = 0
        blocks_processed = 0

        if verbose:
            logger.info(
                f"JOIN: Joining '{table_a}' ({count_a} rows) × '{table_b}' ({count_b} rows) "
                f"with block_size={block_size}"
            )

        # Adjust block size based on token budget
        effective_block_size = _calculate_batch_size(
            block_size, token_budget, len(cols_a) + len(cols_b)
        )

        # 2. Stream from table_a, block from table_b
        offset_a = 0
        while offset_a < count_a:
            try:
                # Fetch block from table_a
                rows_a = cur.execute(
                    f'SELECT * FROM "{table_a}" LIMIT {effective_block_size} OFFSET {offset_a}'
                ).fetchall()
                data_a = [dict(zip(cols_a, r)) for r in rows_a]

                # Now fetch corresponding block from table_b
                offset_b = 0
                while offset_b < count_b:
                    try:
                        rows_b = cur.execute(
                            f'SELECT * FROM "{table_b}" LIMIT {effective_block_size} OFFSET {offset_b}'
                        ).fetchall()
                        data_b = [dict(zip(cols_b, r)) for r in rows_b]

                        # Call LLM to find matches between these two blocks
                        prompt = _build_join_prompt(instruction, data_a, data_b)

                        # Call LLM with return_usage=True
                        response, usage = call_llm(
                            prompt, model=model, api_key=api_key, return_usage=True
                        )

                        # Accumulate Usage (coerce None -> 0)
                        if usage:
                            total_usage["input_tokens"] += (
                                usage.get("input_tokens") or 0
                            )
                            total_usage["output_tokens"] += (
                                usage.get("output_tokens") or 0
                            )
                            total_usage["reasoning_tokens"] += (
                                usage.get("reasoning_tokens") or 0
                            )

                        result_json, parse_error = _parse_json_safe(response)

                        if parse_error:
                            result.add_warning(
                                f"Block {blocks_processed} JSON parse error: {parse_error}"
                            )

                        # Create output table schema on first successful result
                        if not schema_defined and result_json and len(result_json) > 0:
                            _create_table_from_json_schema(
                                conn, output_table, result_json
                            )
                            schema_defined = True
                            result.columns = (
                                list(result_json[0].keys())
                                if isinstance(result_json[0], dict)
                                else []
                            )

                        # Insert results
                        if schema_defined and result_json:
                            _insert_json_rows(conn, output_table, result_json)
                            total_joined += len(result_json)

                        blocks_processed += 1
                        if verbose and blocks_processed % 5 == 0:
                            logger.info(
                                f"JOIN: Processed {blocks_processed} block pairs, {total_joined} matches so far"
                            )

                    except Exception as e:
                        result.add_error(
                            f"Error processing block pair at ({offset_a}, {offset_b}): {str(e)}"
                        )
                        continue

                    offset_b += effective_block_size

                offset_a += effective_block_size

            except Exception as e:
                result.add_error(
                    f"Error fetching block from table_a at offset {offset_a}: {str(e)}"
                )
                continue

        # Verify output table was created
        if not schema_defined:
            result.add_error("Output table was never created (no successful joins)")
            # Create empty table as fallback
            _create_table_from_json_schema(conn, output_table, [{}])
            result.token_usage = total_usage  # Return partial usage
            return result

        result.success = True
        result.row_count = total_joined
        result.batches_processed = blocks_processed
        result.token_usage = total_usage  # Attach final usage stats

        if verbose:
            logger.info(
                f"JOIN: Successfully joined {total_joined} rows from {blocks_processed} block pairs"
            )

    except Exception as e:
        result.add_error(f"JOIN strategy failed: {str(e)}")
        logger.exception(f"Exception in _batch_join: {e}")

    return result


# --- STRATEGY 4: RECURSIVE REDUCTION (AGGREGATE) ---
def _batch_aggregate_recursive(
    conn,
    output_table,
    input_table,
    instruction,
    call_llm,
    model,
    api_key,
    batch_size,
    token_budget=None,
    verbose=False,
    max_depth: int = 10,
) -> ExecutionResult:
    """
    Recursive aggregation with stack overflow protection.
    Gradually reduces data through multiple levels until reaching final summary.

    Args:
        max_depth: Maximum recursion depth (default 10) to prevent stack overflow

    Returns:
        ExecutionResult with success status, final aggregation result, and token usage.
    """
    result = ExecutionResult(success=False)
    cur = conn.cursor()

    try:
        # Get all rows
        rows = cur.execute(f'SELECT * FROM "{input_table}"').fetchall()
        cols = [
            d[0]
            for d in cur.execute(f'SELECT * FROM "{input_table}" LIMIT 1').description
        ]

        # Initialize token accumulators
        total_usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}

        if not rows:
            result.success = True
            result.row_count = 0
            result.token_usage = total_usage  # Empty usage
            _create_table_from_json_schema(conn, output_table, [{"result": "empty"}])
            return result

        full_data = [dict(zip(cols, r)) for r in rows]
        effective_batch_size = _calculate_batch_size(
            batch_size, token_budget, len(cols)
        )

        if verbose:
            logger.info(
                f"AGGREGATE: Starting recursive reduction of {len(full_data)} items "
                f"with batch_size={effective_batch_size}"
            )

        # Recursive Function with depth protection
        def recursive_reduce(items, depth=0, parent_batches=0):
            # Depth check - prevent stack overflow
            if depth > max_depth:
                logger.warning(
                    f"AGGREGATE: Reached max recursion depth {max_depth}, "
                    f"using fallback for {len(items)} remaining items"
                )
                return {
                    "result": f"Aggregated {len(items)} items at max depth",
                    "item_count": len(items),
                }

            if len(items) <= effective_batch_size:
                # Base Case: Single call for final aggregation
                try:
                    prompt = _build_batch_prompt(instruction, items, "AGGREGATE_FINAL")

                    # Call LLM with return_usage=True
                    resp, usage = call_llm(
                        prompt, model=model, api_key=api_key, return_usage=True
                    )

                    # Accumulate Usage (coerce None -> 0)
                    if usage:
                        total_usage["input_tokens"] += usage.get("input_tokens") or 0
                        total_usage["output_tokens"] += usage.get("output_tokens") or 0
                        total_usage["reasoning_tokens"] += (
                            usage.get("reasoning_tokens") or 0
                        )

                    parsed, parse_error = _parse_json_safe(resp)

                    if parse_error:
                        result.add_warning(
                            f"Aggregation final call parse error: {parse_error}"
                        )

                    if verbose:
                        logger.info(
                            f"AGGREGATE: Base case reached at depth {depth} with {len(items)} items"
                        )

                    return parsed if parsed is not None else {"result": "aggregated"}

                except Exception as e:
                    result.add_error(
                        f"Error in base case aggregation at depth {depth}: {str(e)}"
                    )
                    return {"error": str(e), "items_processed": len(items)}

            # Recursive Step: chunk and process intermediate aggregations
            next_level = []
            for i in range(0, len(items), effective_batch_size):
                try:
                    chunk = items[i : i + effective_batch_size]
                    prompt = _build_batch_prompt(
                        instruction, chunk, "AGGREGATE_PARTIAL"
                    )

                    # Call LLM with return_usage=True
                    resp, usage = call_llm(
                        prompt, model=model, api_key=api_key, return_usage=True
                    )

                    # Accumulate Usage (coerce None -> 0)
                    if usage:
                        total_usage["input_tokens"] += usage.get("input_tokens") or 0
                        total_usage["output_tokens"] += usage.get("output_tokens") or 0
                        total_usage["reasoning_tokens"] += (
                            usage.get("reasoning_tokens") or 0
                        )

                    partial, parse_error = _parse_json_safe(resp)

                    if parse_error:
                        result.add_warning(
                            f"Aggregation chunk at depth {depth} parse error: {parse_error}"
                        )

                    if partial is not None:
                        next_level.append(partial)

                except Exception as e:
                    result.add_error(
                        f"Error processing chunk at depth {depth}: {str(e)}"
                    )
                    continue

            if verbose:
                logger.info(
                    f"AGGREGATE: Depth {depth} reduced {len(items)} items to {len(next_level)} intermediate results"
                )

            # Recursively process next level
            return recursive_reduce(next_level, depth + 1, parent_batches + 1)

        # Run recursion
        final_result = recursive_reduce(full_data)

        # Write Final Result
        if final_result is None:
            final_result = {"result": "no output"}

        # Normalize result to list of dicts for table insertion
        if isinstance(final_result, dict):
            final_result = [final_result]
        elif isinstance(final_result, str):
            final_result = [{"summary": final_result}]
        elif isinstance(final_result, list):
            # Ensure all elements are dicts
            final_result = [
                r if isinstance(r, dict) else {"value": r} for r in final_result
            ]
        else:
            final_result = [{"value": str(final_result)}]

        _create_table_from_json_schema(conn, output_table, final_result)
        _insert_json_rows(conn, output_table, final_result)

        result.success = True
        result.row_count = len(final_result)
        result.token_usage = total_usage  # Attach final usage stats
        result.columns = (
            list(final_result[0].keys())
            if final_result and isinstance(final_result[0], dict)
            else []
        )

        if verbose:
            logger.info(
                f"AGGREGATE: Successfully created final aggregation with {len(final_result)} result rows"
            )

    except Exception as e:
        result.add_error(f"AGGREGATE strategy failed: {str(e)}")
        logger.exception(f"Exception in _batch_aggregate_recursive: {e}")

    return result


def _build_batch_prompt(instruction, data, mode):
    """
    Build comprehensive prompts for batch LLM operations with different modes.
    Leverages robust system prompt patterns from _build_LLM_based_execution_message.

    Args:
        instruction: Natural language instruction for the operation
        data: Batch data (list of dicts for DERIVE/FILTER, or other format)
        mode: Operation mode - "DERIVE", "FILTER", "AGGREGATE_PARTIAL", "AGGREGATE_FINAL"

    Returns:
        List of message dicts with system and user prompts
    """

    system_prompt = """
You are an expert data-transformation and relational reasoning engine specialized in batch processing.

Your responsibilities:
1. Execute semantic data transformations on structured tabular data
2. Return results in STRICT JSON format only
3. Preserve data integrity and handle edge cases gracefully

----------------------------------------------------------------------
CRITICAL OUTPUT FORMAT RULES
----------------------------------------------------------------------

Your response must contain ONLY valid JSON with NO additional text, explanation, or Markdown.

For DERIVE and JOIN operations:
{
  "rows": [
    { "col1": value1, "col2": value2, ... },
    { "col1": value3, "col2": value4, ... }
  ]
}

For FILTER operations:
[0, 2, 5, ...]  // 0-based indices of matching rows

For AGGREGATE operations:
{
  "result": value_or_object,
  "summary": "optional brief summary"
}

----------------------------------------------------------------------
BEHAVIORAL GUIDELINES
----------------------------------------------------------------------

✓ DO:
  - Process each row independently when specified
  - Preserve original column values and data types
  - Return ALL rows that match (for FILTER)
  - Use semantic understanding (fuzzy matching, inference, etc.)
  - Handle None/null values gracefully
  - Extract/derive values from existing columns only

✗ DO NOT:
  - Hallucinate or invent data
  - Add explanatory text outside JSON
  - Change data types unexpectedly
  - Omit columns or rows without justification
  - Return plain text or Markdown

----------------------------------------------------------------------
"""

    data_str = json.dumps(data, indent=None)

    if mode == "FILTER":
        user_prompt = f"""
INSTRUCTION:
{instruction}

DATA (Array of objects to filter):
{data_str}

TASK:
Evaluate each row against the instruction. Return ONLY a JSON array of 0-based indices 
for rows that match. If no rows match, return an empty array [].

Example:
Input: Instruction: "Return items with price > 100"
       Data: [{{"id": 1, "price": 50}}, {{"id": 2, "price": 150}}, {{"id": 3, "price": 120}}]
Output: [1, 2]

OUTPUT: JSON array of matching indices only. NO EXPLANATION.
"""

    elif mode == "DERIVE":
        user_prompt = f"""
INSTRUCTION:
{instruction}

DATA (Array of objects to transform):
{data_str}

TASK:
Process each row independently. Apply the instruction to derive new columns or transform 
existing ones. Return the COMPLETE rows with all original columns PLUS any new derived 
columns.

Example:
Input: Instruction: "Add column 'sentiment' by classifying tone as positive/negative"
       Data: [{{"id": 1, "text": "Great product!"}}, {{"id": 2, "text": "Terrible experience"}}]
Output: 
{{
  "rows": [
    {{"id": 1, "text": "Great product!", "sentiment": "positive"}},
    {{"id": 2, "text": "Terrible experience", "sentiment": "negative"}}
  ]
}}

RULES:
- Keep all original columns
- Add new columns as specified
- Maintain data types where possible
- Process row-by-row consistently

OUTPUT: JSON object with "rows" key containing array of transformed objects. NO EXPLANATION.
"""

    elif mode == "AGGREGATE_PARTIAL":
        user_prompt = f"""
INSTRUCTION:
{instruction}

DATA (Partial batch to aggregate):
{data_str}

TASK:
Summarize or aggregate this batch of data according to the instruction. This is a PARTIAL 
aggregation (may be merged with other partial results). Return a summary object that 
can be recursively combined with other partial results.

Example:
Input: Instruction: "Calculate average salary"
       Data: [{{"name": "Alice", "salary": 80000}}, {{"name": "Bob", "salary": 90000}}]
Output: 
{{
  "sum": 170000,
  "count": 2,
  "average": 85000
}}

OUTPUT: JSON object summarizing the batch. Use counts/sums when possible for mergeability.
"""

    elif mode == "AGGREGATE_FINAL":
        user_prompt = f"""
INSTRUCTION:
{instruction}

DATA (Full/merged data to finalize aggregation):
{data_str}

TASK:
Perform final aggregation on the complete data (or merged partial results). Return a 
single result object matching the instruction.

Example:
Input: Instruction: "Calculate average salary"
       Data: [{{"sum": 170000, "count": 2}}, {{"sum": 150000, "count": 2}}]
Output: 
{{
  "result": 80000,
  "summary": "Average salary across all employees"
}}

OUTPUT: JSON object with "result" key containing final aggregation value.
"""

    else:
        user_prompt = f"""
INSTRUCTION:
{instruction}

DATA:
{data_str}

TASK:
Process this data according to the instruction. Return a JSON object with the result.

OUTPUT: Valid JSON only. NO explanation or Markdown.
"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _build_join_prompt(instruction, list_a, list_b):
    """
    Build comprehensive prompt for semantic JOIN operations with two tables.

    Args:
        instruction: Natural language instruction for join logic
        list_a: First list of rows (list of dicts)
        list_b: Second list of rows (list of dicts)

    Returns:
        List of message dicts with system and user prompts
    """

    system_prompt = """
You are an expert data-transformation engine specializing in semantic JOIN operations.

Your task:
- Match rows from two tables based on semantic similarity or explicit join conditions
- Return ONLY the merged rows where matches are found
- Preserve all columns from both tables in the result

OUTPUT FORMAT RULES:
Return a JSON object:
{
  "rows": [
    { "col_a1": value, "col_b1": value, ... },
    { "col_a1": value, "col_b1": value, ... }
  ]
}

BEHAVIORAL RULES:
✓ Include ALL columns from both tables in each result row
✓ Rename columns if needed to avoid conflicts (prefix with table name)
✓ Use semantic matching for fuzzy joins (e.g., "Google" matches "Alphabet Inc.")
✓ Return empty array if no matches found
✓ Handle None/null values gracefully

✗ Do NOT hallucinate matches
✗ Do NOT add explanatory text
✗ Do NOT return plain text or Markdown
"""

    user_prompt = f"""
JOIN INSTRUCTION:
{instruction}

LIST A (First table):
{json.dumps(list_a, indent=None)}

LIST B (Second table):
{json.dumps(list_b, indent=None)}

TASK:
Find all matching pairs of rows (one from List A, one from List B) based on the instruction.
For each match, combine the rows into a single object containing ALL columns from both tables.

Example:
Instruction: "Match users to orders by ID"
List A: [{{"user_id": 1, "name": "Alice"}}, {{"user_id": 2, "name": "Bob"}}]
List B: [{{"user_id": 1, "amount": 100}}, {{"user_id": 1, "amount": 50}}]
Output: 
{{
  "rows": [
    {{"user_id": 1, "name": "Alice", "amount": 100}},
    {{"user_id": 1, "name": "Alice", "amount": 50}}
  ]
}}

OUTPUT: JSON object with "rows" key. NO explanation.
"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _parse_json_safe(text: str) -> Tuple[Any, Optional[str]]:
    """
    Safely parse JSON from LLM response with proper error handling and logging.

    Args:
        text: Raw text response from LLM

    Returns:
        Tuple of (parsed_data, error_message):
        - parsed_data: The parsed JSON object/array, or None if parsing failed
        - error_message: Description of error if parsing failed, None if successful
    """
    if not text or not isinstance(text, str):
        return None, f"Invalid input: expected string, got {type(text)}"

    try:
        # Try to find JSON array first
        start = text.find("[")
        end = text.rfind("]") + 1

        if start != -1 and end > start:
            # Found array
            json_str = text[start:end]
        else:
            # Try to find JSON object
            start = text.find("{")
            end = text.rfind("}") + 1

            if start != -1 and end > start:
                # Found object
                json_str = text[start:end]
            else:
                # No JSON structure found
                return None, f"No JSON structure found in response: {text[:100]}..."

        # Parse the JSON
        parsed = json.loads(json_str)
        return parsed, None

    except json.JSONDecodeError as e:
        error_msg = (
            f"JSON decode error: {str(e)} at position {e.pos}. Text: {text[:100]}..."
        )
        logger.error(error_msg)
        return None, error_msg

    except Exception as e:
        error_msg = f"Unexpected error parsing JSON: {type(e).__name__}: {str(e)}"
        logger.error(error_msg)
        return None, error_msg


def _infer_sqlite_type(value: Any) -> str:
    """
    Infer SQLite type from Python value.

    Args:
        value: Python value to infer type from

    Returns:
        SQLite type string (INTEGER, REAL, TEXT, BLOB)
    """
    if value is None:
        return "TEXT"  # fallback for NULL
    if isinstance(value, bool):
        return "INTEGER"  # SQLite uses INTEGER for booleans
    if isinstance(value, int):
        return "INTEGER"
    if isinstance(value, float):
        return "REAL"
    if isinstance(value, (bytes, bytearray)):
        return "BLOB"
    return "TEXT"  # strings and everything else


def _create_table_from_json_schema(conn, table_name, rows):
    """
    Create SQLite table from JSON rows with proper type inference.

    Args:
        conn: SQLite connection
        table_name: Output table name
        rows: List of dict rows to infer schema from
    """
    if not rows or not isinstance(rows, list) or len(rows) == 0:
        # Create minimal fallback table
        conn.execute(f'CREATE TABLE IF NOT EXISTS "{table_name}" (result TEXT)')
        return

    # Get column names from first row
    first_row = rows[0]
    if not isinstance(first_row, dict):
        # Handle non-dict rows
        conn.execute(f'CREATE TABLE IF NOT EXISTS "{table_name}" (value TEXT)')
        return

    cols = list(first_row.keys())
    if not cols:
        conn.execute(f'CREATE TABLE IF NOT EXISTS "{table_name}" (value TEXT)')
        return

    # Infer types by scanning first batch of rows
    inferred_types = {col: "TEXT" for col in cols}

    for row in rows[: min(10, len(rows))]:  # Scan first 10 rows for type inference
        if not isinstance(row, dict):
            continue

        for col in cols:
            if col in row and row[col] is not None:
                inferred_types[col] = _infer_sqlite_type(row[col])
                break  # Found non-null value for this column

    # Build CREATE TABLE statement
    col_defs = ", ".join([f'"{col}" {inferred_types[col]}' for col in cols])
    create_sql = f'CREATE TABLE IF NOT EXISTS "{table_name}" ({col_defs})'

    try:
        conn.execute(create_sql)
        logger.debug(
            f"Created table '{table_name}' with {len(cols)} columns: {col_defs}"
        )
    except sqlite3.OperationalError as e:
        logger.error(f"Failed to create table '{table_name}': {str(e)}")
        raise


def _insert_json_rows(conn, table_name, rows):
    """
    Insert JSON rows into SQLite table with error handling.

    Args:
        conn: SQLite connection
        table_name: Target table name
        rows: List of dict rows to insert
    """
    if not rows or len(rows) == 0:
        return

    # Ensure all rows are dicts
    rows = [r if isinstance(r, dict) else {"value": r} for r in rows]

    # Get columns from first row
    cols = list(rows[0].keys())
    if not cols:
        logger.warning(f"No columns to insert into '{table_name}'")
        return

    try:
        placeholders = ",".join(["?"] * len(cols))
        values = [[r.get(c) for c in cols] for r in rows]

        # Build INSERT statement with proper column names
        col_names = ", ".join([f'"{c}"' for c in cols])
        insert_sql = f'INSERT INTO "{table_name}" ({col_names}) VALUES ({placeholders})'
        conn.executemany(insert_sql, values)
        conn.commit()
        logger.debug(f"Inserted {len(rows)} rows into '{table_name}'")

    except Exception as e:
        logger.error(f"Error inserting {len(rows)} rows into '{table_name}': {str(e)}")
        raise


# =============================================================================
# APPROACH 4: Hybrid Plan and Execute - Main Function
# =============================================================================


def Hybrid_Plan_and_Execute(
    sample: Dict[str, Any],
    model: str,
    api_key: Optional[str] = None,
    allow_refine: bool = True,
    use_raw_table: bool = True,
    verbalized: bool = False,
    verbose: bool = False,
    # Dependencies
    build_sqlite_from_sample=None,
    schema_md_from_sqlite=None,
    call_llm=None,
    sanitize_sql=None,
    refine_with_error=None,
    sample_id=None,
    sample_gt=None,
    markdown_table_from_sample=None,
) -> List[Dict[str, Any]]:  # Changed return type
    """
    Approach: Hybrid_Plan_and_Execute (Parallel Execution of Multiple Plans)
    - Generates up to 'max_plans' decomposition graphs.
    - Executes EVERY generated plan sequentially (isolating DB state for each).
    - Returns a list of result dictionaries (one per plan).
    """
    api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY_BETA")
    question = sample.get("Question") or sample.get("question") or ""

    if verbose:
        print("\n" + "=" * 80)
        print("🔍 Hybrid_Plan_and_Execute VERBOSE MODE (Multi-Plan)")
        print("=" * 80)
        print(f"Question: {question}")
        print("-" * 80)

    # Helper to construct error/result objects uniformly
    def _create_result(
        plan_idx=None,
        note=None,
        steps=None,
        rows=None,
        cols=None,
        error=None,
        trace=None,
        refined=False,
    ):
        return {
            "id": sample_id(sample),
            "question": question,
            "ground_truth": sample_gt(sample),
            "note": note,
            "plan_index": plan_idx,
            "rows": rows if rows else [],
            "columns": cols if cols else [],
            "prediction": rows,
            "error": error,
            "approach": "Hybrid_Plan_and_Execute",
            "plan_steps": steps,
            "refined": refined,
            "trace": trace if verbose else None,
        }

    # Prepare sample with appropriate table data based on verbalized parameter
    if verbalized:
        tables_list = sample.get("tables")
        if not tables_list:
            return [_create_result(error="No tables field found (verbalized=True)")]
        sample_copy = deepcopy(sample)
        sample_copy["raw_tables"] = {
            "table_names": sample.get("table_names", []),
            "tables": tables_list,
        }
    else:
        sample_copy = sample

    # Build DB once just for Schema Extraction
    temp_conn = build_sqlite_from_sample(sample_copy)

    # Planner prompt depends on use_raw_table
    tables_md = None
    base_schema_md = None

    if use_raw_table:
        tables_md = markdown_table_from_sample(sample_copy)
    else:
        # base_schema_md = schema_md_from_sqlite(
        #     temp_conn, preview_rows=3, include_row_count=True
        # )
        base_schema_md = schema_md_from_sqlite(temp_conn, question, model, api_key)
    temp_conn.close()  # Close temp connection

    # 1) NL Atomic Planner (Generate up to k plans)
    if verbose:
        print("\n📋 STEP 1: NL Atomic Planning (Generating Alternatives)")
        print("-" * 80)

    # Pass k=max_plans to the updated prompt function
    max_plans = 6  # Example value for k, can be adjusted

    planner_messages = _build_decomposition_graph_messages(
        question, base_schema_md or "", tables_md, k=max_plans
    )

    candidate_plans = []
    planner_raw = None

    try:
        if verbose:
            print(f"🤖 Calling LLM for planning (k={max_plans})...")

        planner_raw = call_llm(planner_messages, model=model, api_key=api_key)

        # Parse the list of plans
        candidate_plans = _extract_decomposition_graph(planner_raw)

        if verbose:
            print("base_schema_md:")
            print(base_schema_md)
            print(f"✅ Planner generated {len(candidate_plans)} candidate plans.")

    except Exception as e:
        if verbose:
            print(f"❌ Planner failed: {e}")
        return [_create_result(error=f"Planner failed: {e}")]

    if not candidate_plans:
        return [_create_result(error="No plans generated")]

    # -------------------------------------------------------------------------
    # 2) Execution Loop for Each Candidate Plan
    # -------------------------------------------------------------------------
    all_plan_results = []

    for plan_idx, plan_data in enumerate(candidate_plans, start=1):
        if verbose:
            print("\n" + "*" * 40)
            print(f"🚀 EXECUTING PLAN {plan_idx}/{len(candidate_plans)}")
            print(f"Note: {plan_data.get('note', 'No note')}")
            print(f"Steps: {json.dumps(plan_data.get('steps', []), indent=4)}")
            print("*" * 40)

        # Build fresh DB connection for this plan
        conn = build_sqlite_from_sample(sample_copy)
        plan_start_time = time.time()

        # Prepare trace for this plan
        per_step_trace = []
        trace_data = {
            "plan_index": plan_idx,
            "plan_note": plan_data.get("note", ""),
            "planner_messages": planner_messages,
            "planner_raw": planner_raw,
            "per_step": per_step_trace,
            "plan_start_time": plan_start_time,
        }

        # Topological Sort
        plan_steps = []
        try:
            plan_steps = get_topological_order(plan_data["steps"])
        except Exception as e:
            if verbose:
                print(f"❌ Topological sort failed: {e}")
            all_plan_results.append(
                _create_result(
                    plan_idx=plan_idx,
                    note=plan_data.get("note"),
                    error=f"Topological sort failed: {e}",
                    trace=trace_data,
                )
            )
            conn.close()
            continue

        refined_any = False
        plan_failed = False
        fail_reason = ""
        last_rows = []
        last_cols = []

        # Execute Steps
        for i, step in enumerate(plan_steps, start=1):
            if plan_failed:
                break

            step_nl = step["action"]
            step_id = step["id"]
            step_parents = step["parent"]
            step_op = step.get("operator", "UNKNOWN")

            if verbose:
                print(f"\n📍 P{plan_idx}-STEP {i}: [{step_op}] {step_nl}")

            # Resolve Context
            current_schema_md = ""
            preview_md = ""
            current_table_names = ""

            if len(step_parents) == 0:
                tbl = _resolve_initial_table_name(sample_copy, conn, "table_sql", True)
                current_schema_md += _get_table_schema(conn, tbl, 0, True)
                preview_md += _preview_table(conn, tbl, 6)
                current_table_names += f"`{tbl}`"
            else:
                for parent in step_parents:
                    current_schema_md += (
                        f"Table {parent} Schema \n"
                        + _get_table_schema(conn, parent, 0, True)
                        + "\n"
                    )
                    preview_md += (
                        f"Table {parent} Preview \n"
                        + _preview_table(conn, parent, 6)
                        + "\n"
                    )
                    current_table_names += f"- `{parent}`\n"

            execution_mode = "LLM" if "LLM_" in step_op else "SQL"
            if verbose:
                print(f"Current Table Names: {current_table_names}")
                print("Current Table Previews:")
                print(preview_md)

            try:
                # === SQL MODE ===
                if execution_mode == "SQL":
                    if verbose:
                        print("   📋 Executing via SQL...")
                    step_start_time = time.time()
                    s2s_msgs = _build_complex_step_to_sql_messages(
                        step_nl, current_table_names, current_schema_md, preview_md
                    )
                    s2s_raw = call_llm(s2s_msgs, model=model, api_key=api_key)
                    sql_pure = _extract_sql_only(s2s_raw)
                    refined_sql = False

                    try:
                        sql_exec = sanitize_sql(sql_pure)
                    except Exception as e:
                        if allow_refine:
                            if verbose:
                                print("   🔄 Refining SQL...")
                            refined_raw = refine_with_error(
                                s2s_msgs, sql_pure, str(e), model=model, api_key=api_key
                            )
                            sql_exec = sanitize_sql(_extract_sql_only(refined_raw))
                            refined_any = True
                            refined_sql = True
                        else:
                            raise e

                    rows, cols = _safe_execute_select(conn, sql_exec)
                    _create_temp_from_select(conn, step_id, sql_exec)
                    last_rows, last_cols = rows, cols

                    step_duration = time.time() - step_start_time

                    if verbose:
                        print(f"   ✅ Success: {len(rows)} rows.")
                        print("SQL Executed:")
                        print(sql_exec)
                        print(f"   Columns: {cols}")
                        if rows:
                            print("   Sample rows (first 3):")
                            for j, row in enumerate(rows[:3], 1):
                                print(f"      {j}. {row}")
                    step_trace = {
                        "step_index": i,
                        "step_id": step_id,
                        "operator": step_op,
                        "step": step_nl,
                        "mode": "SQL",
                        "sql": sql_exec,
                        "rows": len(rows),
                        "columns": cols,
                        "refined": refined_sql,
                        "llm_prompt_messages": s2s_msgs if verbose else None,
                        "llm_response": s2s_raw if verbose else None,
                        "duration_seconds": step_duration,
                        "success": True,
                    }
                    per_step_trace.append(step_trace)

                # === LLM MODE ===
                else:
                    if verbose:
                        print("   🧠 Executing via LLM Batched...")
                    step_start_time = time.time()
                    exec_res = _execute_llm_batched(
                        conn=conn,
                        step_op=step_op,
                        step_nl=step_nl,
                        step_id=step_id,
                        parent_tables=step_parents,
                        call_llm_func=call_llm,
                        model=model,
                        api_key=api_key,
                        verbose=verbose,
                    )

                    if not exec_res.success:
                        error_str = (
                            "; ".join(exec_res.errors)
                            if exec_res.errors
                            else "Unknown error"
                        )
                        # Simple retry logic (minimalized for brevity)
                        if allow_refine:
                            if verbose:
                                print("   🔄 Refining LLM Execution...")
                            # Assuming a recursive call or re-prompt happens here conceptually
                            # For now, we will just fail if the batched exec returned False
                            raise Exception(f"LLM execution failed: {error_str}")
                        else:
                            raise Exception(f"LLM execution failed: {error_str}")

                    rows, cols = _safe_execute_select(
                        conn, f'SELECT * FROM "{step_id}"'
                    )
                    last_rows, last_cols = rows, cols
                    step_duration = time.time() - step_start_time

                    if verbose:
                        print(f"   ✅ Success: {len(rows)} rows.")
                        if rows:
                            print("   Sample rows (first 3):")
                            for j, row in enumerate(rows[:3], 1):
                                print(f"      {j}. {row}")
                    step_trace = {
                        "step_index": i,
                        "step_id": step_id,
                        "operator": step_op,
                        "step": step_nl,
                        "mode": "LLM",
                        "parent_tables": step_parents,
                        "rows": len(rows),
                        "columns": cols,
                        "batches_processed": exec_res.batches_processed,
                        "execution_time": exec_res.execution_time,
                        "token_usage": exec_res.token_usage,
                        "errors": exec_res.errors if exec_res.errors else None,
                        "duration_seconds": step_duration,
                        "success": True,
                    }
                    per_step_trace.append(step_trace)

            except Exception as e:
                plan_failed = True
                fail_reason = str(e)
                if verbose:
                    print(f"   ❌ Step Failed: {e}")
                step_duration = (
                    time.time() - step_start_time
                    if "step_start_time" in locals()
                    else 0
                )
                error_trace = {
                    "step_index": i,
                    "step_id": step_id,
                    "operator": step_op,
                    "step": step_nl,
                    "mode": execution_mode,
                    "parent_tables": step_parents if execution_mode == "LLM" else None,
                    "error": str(e),
                    "error_type": type(e).__name__,
                    "duration_seconds": step_duration,
                    "success": False,
                }
                per_step_trace.append(error_trace)

        # Close DB for this plan

        conn.close()
        plan_duration = time.time() - plan_start_time

        # Update trace_data with final plan-level statistics
        trace_data["plan_duration_seconds"] = plan_duration
        trace_data["total_steps"] = len(plan_steps)
        trace_data["successful_steps"] = sum(
            1 for step in per_step_trace if step.get("success", False)
        )
        trace_data["failed_steps"] = sum(
            1 for step in per_step_trace if not step.get("success", False)
        )

        # Save Result
        if plan_failed:
            all_plan_results.append(
                _create_result(
                    plan_idx=plan_idx,
                    note=plan_data.get("note"),
                    steps=plan_steps,
                    error=fail_reason,
                    trace=trace_data,
                )
            )
        else:
            if verbose:
                print(f"🎉 Plan {plan_idx} Successful! Result: {last_rows}")

            all_plan_results.append(
                _create_result(
                    plan_idx=plan_idx,
                    note=plan_data.get("note"),
                    steps=plan_steps,
                    rows=last_rows,
                    cols=last_cols,
                    refined=refined_any,
                    trace=trace_data,
                )
            )

    if verbose:
        print("\n" + "=" * 80)
        print(f"🏁 Execution Complete. {len(all_plan_results)} plans executed.")
        print("=" * 80)

    return all_plan_results
