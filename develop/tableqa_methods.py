"""
TableQA Methods: Three approaches for table question answering
1. LLM_NL2SQL: Convert natural language to SQL, then execute
2. VanillaLLM: Direct QA with markdown-formatted tables (no SQL)
3. Plan_of_SQLs: Decompose into atomic steps, execute sequentially

Each method is self-contained and uses shared utilities from the notebook.
"""

from typing import Dict, Any, Optional, List, Tuple
import os
import re
import json
import sqlite3
from copy import deepcopy


# =============================================================================
# APPROACH 1: LLM_NL2SQL
# =============================================================================

def LLM_NL2SQL(sample: Dict[str, Any], model: str, api_key: Optional[str] = None, 
               allow_refine: bool = True, use_raw_table: bool = True,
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
               markdown_table_from_sample=None) -> Dict[str, Any]:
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
                "approach": "LLM_NL2SQL"
            }
        # Create a modified sample with proper structure for build_sqlite_from_sample
        sample_copy = deepcopy(sample)
        sample_copy["raw_tables"] = {
            "table_names": sample.get("table_names", []),
            "tables": tables_list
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

    for msg in messages:
        print(msg["content"])
        print("=====================")
    
    llm_text = call_llm(messages, model=model, api_key=api_key)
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
            "approach": "LLM_NL2SQL"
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
            "approach": "LLM_NL2SQL"
        }
    except Exception as e:
        if allow_refine:
            try:
                llm_text2 = refine_with_error(messages, pure_sql, str(e), model=model, api_key=api_key)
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
                    "refined": True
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
                    "approach": "LLM_NL2SQL"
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
                "approach": "LLM_NL2SQL"
            }


# =============================================================================
# APPROACH 2: VanillaLLM - Helper Functions
# =============================================================================

def markdown_table_text(multi_row_cols, rows, table_name=None):
    """
    Convert table data to markdown format.
    Supports both single-row and multi-row column headers.
    
    Args:
        multi_row_cols: Column headers (list or list of lists for multi-row headers)
        rows: Table data rows
        table_name: Optional table name
        
    Returns:
        Markdown formatted table string
    """
    title = f"### Table: {table_name}\n" if table_name else ""

    # Check if multi-row header (list of lists)
    if isinstance(multi_row_cols[0], list):
        num_cols = len(multi_row_cols[0])
        header_lines = []
        for header_row in multi_row_cols:
            line = "| " + " | ".join(str(c) if c != "" else " " for c in header_row) + " |"
            header_lines.append(line)
    else:
        num_cols = len(multi_row_cols)
        header_lines = ["| " + " | ".join(str(c) for c in multi_row_cols) + " |"]

    # Separator line
    sep = "| " + " | ".join(["---"] * num_cols) + " |"

    # Table body
    body = ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]

    return "\n".join([title] + header_lines + [sep] + body)


def format_tables_markdown(cols_list, rows_list, table_names=None):
    """
    Format multiple tables as markdown text.
    
    Args:
        cols_list: List of column headers for each table
        rows_list: List of row data for each table
        table_names: Optional list of table names
        
    Returns:
        Combined markdown string for all tables
    """
    return "\n\n".join(
        markdown_table_text(c, r, name)
        for c, r, name in zip(cols_list, rows_list, table_names or [None] * len(cols_list))
    )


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
    tables_md = format_tables_markdown(cols_list, rows_list, table_names)
    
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
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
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

def VanillaLLM(sample: Dict[str, Any], model: str, api_key: Optional[str] = None,
               verbalized: bool = False,
               # Dependencies
               call_llm=None,
               sample_id=None,
               sample_gt=None) -> Dict[str, Any]:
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
                "approach": "VanillaLLM"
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
                "approach": "VanillaLLM"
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
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    # Call LLM using injected call_llm function
    try:
        raw_response = call_llm(messages, model=model, api_key=api_key)
        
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
                "approach": "VanillaLLM"
            }
        
        return {
            "id": sample_id(sample),
            "question": question,
            "ground_truth": sample_gt(sample),
            "prediction": answer,
            "raw_response": raw_response,
            "approach": "VanillaLLM"
        }
        
    except Exception as e:
        return {
            "id": sample_id(sample),
            "question": question,
            "ground_truth": sample_gt(sample),
            "prediction": None,
            "error": f"LLM call failed: {str(e)}",
            "approach": "VanillaLLM"
        }


# =============================================================================
# APPROACH 3: Plan_of_SQLs - Helper Functions
# =============================================================================

def _markdown_table_text(multi_row_cols, rows, table_name=None):
    """Lightweight Markdown table formatter (single or multi-row headers)."""
    title = f"### Table: {table_name}\n" if table_name else ""
    if not multi_row_cols:
        return title + "(empty table)\n"

    if isinstance(multi_row_cols[0], list):
        num_cols = len(multi_row_cols[0])
        header_lines = []
        for header_row in multi_row_cols:
            line = "| " + " | ".join(str(c) if c != "" else " " for c in header_row) + " |"
            header_lines.append(line)
    else:
        num_cols = len(multi_row_cols)
        header_lines = ["| " + " | ".join(str(c) for c in multi_row_cols) + " |"]

    sep = "| " + " | ".join(["---"] * num_cols) + " |"
    body = ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join([title] + header_lines + [sep] + body)


def _format_tables_markdown(cols_list, rows_list, table_names=None):
    """Format multiple tables to a single Markdown string."""
    return "\n\n".join(
        _markdown_table_text(c, r, name)
        for c, r, name in zip(cols_list, rows_list, table_names or [None] * len(cols_list))
    )


def _build_planner_messages(question: str,
                            schema_md: str,
                            tables_md: Optional[str] = None) -> List[Dict[str, str]]:
    """
    Build messages for the NL Atomic Planner. The planner outputs a JSON with atomic steps.
    Atomic constraint:
      - at most one condition (e.g., '=' or '>')
      - at most one column/variable appears in that condition

    IMPORTANT: If we show the entire tables (tables_md provided), DO NOT include the schema.
    """
    sys = (
        "You are an expert Table QA planner. "
        "Decompose the question into a sequence of atomic, minimal steps. "
        "Each step MUST be simple enough to translate to ONE SQL query over the CURRENT table: "
        "- at most ONE condition, and "
        "- at most ONE column/variable in that condition. "
        "Prefer standard primitives: SELECT columns, FILTER rows, ORDER BY one column, LIMIT k, COUNT, MAX/MIN/AVG, etc. "
        "The steps operate sequentially: the next step uses the previous step's output table."
    )

    # If full tables are shown, omit schema; otherwise include schema preview.
    user_intro: List[str] = []
    if tables_md:
        user_intro += [
            "## Tables (Markdown preview from raw_table)",
            tables_md.strip()
        ]
    else:
        user_intro += [
            "## Database Schema (preview)",
            schema_md.strip()
        ]

    user_intro += [
        "",
        "## Question",
        question.strip(),
        "",
        "## Output Format (JSON only)",
        json.dumps({
            "steps": [
                "Order the table by 'col' ascending",
                "Select rows where 'col' = value",
                "Select only the column 'col'",
                "Use a CASE to return TRUE if COUNT(*) = k else FALSE"
            ],
            "notes": "Optional brief note here"
        }, ensure_ascii=False)
    ]
    content = "\n".join(user_intro)

    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": content}
    ]


def _extract_plan(text: str) -> Tuple[List[str], Optional[str]]:
    """Extract a JSON object with 'steps' and optional 'notes' from LLM text."""
    try:
        m = re.search(r'\{.*\}', text, flags=re.DOTALL)
        if not m:
            # Try to parse lists in plain text as fallback
            steps = []
            for line in text.splitlines():
                line = line.strip()
                if re.match(r'^\d+[\).\s-]+', line):
                    steps.append(re.sub(r'^\d+[\).\s-]+\s*', '', line))
            return steps, "No JSON found; parsed numbered lines." if steps else text.strip()

        data = json.loads(m.group(0))
        steps = data.get("steps") or []
        notes = data.get("notes")
        steps = [str(s).strip() for s in steps if str(s).strip()]
        return steps, notes
    except Exception as e:
        return [], f"Plan parse error: {e}"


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


def _build_step_to_sql_messages(step_nl: str,
                                conn: sqlite3.Connection,
                                current_table: str,
                                current_schema_md: str,
                                preview_rows_md: str) -> List[Dict[str, str]]:
    """
    Build messages for converting ONE atomic NL step into ONE executable SQL statement that reads FROM current_table.
    """
    # If table name contains special chars/spaces, remind to quote it.
    needs_quotes = not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", current_table)
    display_table = f'"{current_table}"' if needs_quotes else current_table

    sys = (
        "You convert ONE atomic natural-language table step into a single SQLite-compatible SQL statement. "
        "Constraints:\n"
        f"1) Use exactly the provided current table name in FROM: {display_table}.\n"
        "2) One step → one SQL.\n"
        "3) If you create an output scalar or boolean, still return it as a SELECT ... so it forms a result table.\n"
        "4) Name any new column via AS.\n"
        "5) Return ONLY the SQL text (no explanation)."
    )

    user = "\n".join([
        "## Current Table Schema (preview)",
        current_schema_md.strip(),
        "",
        "## Current Table Preview",
        preview_rows_md.strip(),
        "",
        "## Atomic Step (NL)",
        step_nl.strip()
    ])
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user}
    ]


def _extract_sql_only(text: str) -> str:
    """Extract the SQL from the LLM output (first code block or first SELECT/CREATE)."""
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r'((?:WITH|SELECT|CREATE)\s.+)', text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


def _safe_execute_select(conn: sqlite3.Connection, sql: str) -> Tuple[List[tuple], List[str]]:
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


def _resolve_initial_table_name(sample: Dict[str, Any],
                                conn: sqlite3.Connection,
                                default_name: str = "table_sql",
                                use_raw_table: bool = True) -> str:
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


# =============================================================================
# APPROACH 3: Plan_of_SQLs - Main Function
# =============================================================================

def Plan_of_SQLs(sample: Dict[str, Any],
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
                 markdown_table_from_sample=None) -> Dict[str, Any]:
    """
    Approach: Plan_of_SQLs (POS)
    - Build SQLite database from table data
    - NL Atomic Planner: Decompose the question into atomic steps (<=1 condition; <=1 column in condition)
    - Step-to-SQL: Convert each step into one SQL over the CURRENT table
    - Execute SQLs sequentially on data; final table = final answer (rows/columns or scalar row)
    - use_raw_table controls planner prompt: True=show full table markdown, False=show schema only
    - verbalized: If False, use 'raw_tables'; if True, use 'tables'

    Returns a dict similar to LLM_NL2SQL, with extra fields for the plan and per-step trace when verbose=True.
    """
    api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY_BETA")
    question = sample.get("Question") or sample.get("question") or ""

    if verbose:
        print("\n" + "="*80)
        print("🔍 Plan-of-SQLs VERBOSE MODE")
        print("="*80)
        print(f"Question: {question}")
        print("-"*80)

    # Prepare sample with appropriate table data based on verbalized parameter
    if verbalized:
        # Use 'tables' field - need to convert to raw_tables format for build_sqlite_from_sample
        tables_list = sample.get("tables")
        if not tables_list:
            return {
                "id": sample_id(sample),
                "question": question,
                "ground_truth": sample_gt(sample),
                "sql": "",
                "note": "No tables field found (verbalized=True)",
                "rows": [],
                "columns": [],
                "prediction": None,
                "error": "No tables field found (verbalized=True)",
                "approach": "Plan_of_SQLs"
            }
        # Create a modified sample with proper structure for build_sqlite_from_sample
        sample_copy = deepcopy(sample)
        sample_copy["raw_tables"] = {
            "table_names": sample.get("table_names", []),
            "tables": tables_list
        }
    else:
        # Use 'raw_table' or 'raw_tables' field (default behavior)
        sample_copy = sample
    
    # Build DB from the appropriate table data
    conn = build_sqlite_from_sample(sample_copy)

    # Planner prompt depends on use_raw_table
    tables_md = None
    base_schema_md = None
    
    if use_raw_table:
        # Show full table markdown to planner
        tables_md = markdown_table_from_sample(sample_copy)
    else:
        # Show schema only with minimal preview and total row count
        base_schema_md = schema_md_from_sqlite(conn, preview_rows=3, include_row_count=True)

    # 1) NL Atomic Planner  (omit schema if we provided full tables_md)
    if verbose:
        print("\n📋 STEP 1: NL Atomic Planning")
        print("-"*80)

    planner_messages = _build_planner_messages(question, base_schema_md or "", tables_md)
    planner_raw = None
    plan_steps: List[str] = []
    plan_note = None
    trace: Dict[str, Any] = {"planner_messages": planner_messages} if verbose else {}

    try:
        if verbose:
            print("🤖 Calling LLM for planning...")
            print("\nPlanner prompt:")
            for msg in planner_messages:
                role = msg["role"]
                content = msg["content"]
                print(f"[{role.upper()}]:\n{content}\n{'-'*40}")
        planner_raw = call_llm(planner_messages, model=model, api_key=api_key)
        steps, note = _extract_plan(planner_raw)
        plan_steps = steps or []
        plan_note = note

        if verbose:
            print(f"✅ Planner returned {len(plan_steps)} steps")
            print(f"\nRaw planner output:")
            print(planner_raw[:500] + "..." if len(planner_raw) > 500 else planner_raw)
            print(f"\nExtracted plan steps:")
            for i, step in enumerate(plan_steps, 1):
                print(f"  {i}. {step}")
            if note:
                print(f"\nPlanner note: {note}")
            print("-"*80)
    except Exception as e:
        if verbose:
            print(f"❌ Planner failed: {e}")
        return {
            "id": sample_id(sample),
            "question": question,
            "ground_truth": sample_gt(sample),
            "sql": "",
            "note": f"Planner failed: {e}",
            "rows": [],
            "columns": [],
            "prediction": None,
            "error": f"Planner failed: {e}",
            "approach": "Plan_of_SQLs"
        }

    if verbose:
        trace["planner_raw"] = planner_raw
        trace["plan_steps"] = plan_steps
        trace["plan_note"] = plan_note

    # If planner produced no steps, bail out
    if not plan_steps:
        return {
            "id": sample_id(sample),
            "question": question,
            "ground_truth": sample_gt(sample),
            "sql": "",
            "note": "No plan generated",
            "rows": [],
            "columns": [],
            "prediction": None,
            "approach": "Plan_of_SQLs",
            "trace": trace if verbose else None
        }

    # 2) Step-to-SQL + sequential execution
    # For the FIRST step ONLY, use the provided first table name if available.
    current_table = _resolve_initial_table_name(sample_copy, conn, default_name="table_sql", use_raw_table=True)
    all_sqls: List[str] = []
    per_step: List[Dict[str, Any]] = []  # for verbose trace

    refined_any = False
    last_rows: List[tuple] = []
    last_cols: List[str] = []

    for i, step_nl in enumerate(plan_steps, start=1):
        if verbose:
            print(f"\n📍 STEP {i}/{len(plan_steps)}: {step_nl}")
            print(f"   Current table: {current_table}")
            print("-"*80)

        # Schema & preview of current table (with row count)
        current_schema_md = schema_md_from_sqlite(conn, preview_rows=10, include_row_count=True)
        preview_md = _preview_table(conn, current_table, limit=6)

        # Build step-to-sql prompt
        s2s_messages = _build_step_to_sql_messages(step_nl, conn, current_table, current_schema_md, preview_md)

        # Call LLM to get SQL
        if verbose:
            print(f"🤖 Calling LLM to convert to SQL...")
        s2s_raw = call_llm(s2s_messages, model=model, api_key=api_key)
        sql_pure = _extract_sql_only(s2s_raw)

        if verbose:
            print(f"✅ LLM returned SQL:")
            print(f"   {sql_pure[:200]}..." if len(sql_pure) > 200 else f"   {sql_pure}")

        # Sanitize & execute
        try:
            sql_exec = sanitize_sql(sql_pure)
            if verbose:
                print(f"✅ SQL sanitized successfully")
        except Exception as e:
            if verbose:
                print(f"⚠️  SQL sanitization failed: {e}")
            if allow_refine:
                if verbose:
                    print(f"🔄 Attempting refinement...")
                try:
                    refined = refine_with_error(s2s_messages, sql_pure, str(e), model=model, api_key=api_key)
                    refined_sql = _extract_sql_only(refined)
                    sql_exec = sanitize_sql(refined_sql)
                    refined_any = True
                    if verbose:
                        print(f"✅ Refinement successful!")
                        print(f"   Refined SQL: {refined_sql[:200]}..." if len(refined_sql) > 200 else f"   Refined SQL: {refined_sql}")
                except Exception as e2:
                    if verbose:
                        print(f"❌ Refinement failed: {e2}")
                        per_step.append({
                            "step": step_nl,
                            "raw": s2s_raw,
                            "sql": sql_pure,
                            "error": f"Sanitize failed and refine failed: {e2} (original sanitize error: {e})"
                        })
                    return {
                        "id": sample_id(sample),
                        "question": question,
                        "ground_truth": sample_gt(sample),
                        "sql": "\n;\n".join(all_sqls),
                        "note": plan_note,
                        "rows": [],
                        "columns": [],
                        "prediction": None,
                        "error": f"Sanitize/refine failed at step {i}: {e2}",
                        "approach": "Plan_of_SQLs",
                        "plan_steps": plan_steps,
                        "sqls": all_sqls,
                        "trace": {"per_step": per_step, **trace} if verbose else None
                    }
            else:
                if verbose:
                    per_step.append({
                        "step": step_nl,
                        "raw": s2s_raw,
                        "sql": sql_pure,
                        "error": f"Sanitize failed: {e}"
                    })
                return {
                    "id": sample_id(sample),
                    "question": question,
                    "ground_truth": sample_gt(sample),
                    "sql": "\n;\n".join(all_sqls),
                    "note": plan_note,
                    "rows": [],
                    "columns": [],
                    "prediction": None,
                    "error": f"Sanitize failed at step {i}: {e}",
                    "approach": "Plan_of_SQLs",
                    "plan_steps": plan_steps,
                    "sqls": all_sqls,
                    "trace": {"per_step": per_step, **trace} if verbose else None
                }

        # Execute and materialize next table
        try:
            if verbose:
                print(f"⚙️  Executing SQL...")
            rows, cols = _safe_execute_select(conn, sql_exec)

            # Make the next table become the current table
            next_table = f"_pos_tmp_{i}"
            _create_temp_from_select(conn, next_table, sql_exec)
            current_table = next_table  # After the FIRST step, subsequent steps use temp tables

            # Record
            last_rows, last_cols = rows, cols
            all_sqls.append(sql_pure.strip())

            if verbose:
                print(f"✅ Execution successful!")
                print(f"   Result: {len(rows)} rows, {len(cols)} columns")
                print(f"   Columns: {cols}")
                if rows:
                    print(f"   Sample rows (first 3):")
                    for j, row in enumerate(rows[:3], 1):
                        print(f"      {j}. {row}")
                print(f"   Materialized as: {current_table}")
                per_step.append({
                    "step_index": i,
                    "step": step_nl,
                    "messages": s2s_messages,
                    "raw": s2s_raw,
                    "sql": sql_pure.strip(),
                    "executed_sql": sql_exec,
                    "row_count": len(rows),
                    "columns": cols,
                    "rows_sample": rows[:6],
                    "current_table": current_table
                })

        except Exception as e:
            if verbose:
                print(f"❌ Execution failed: {e}")
            if allow_refine:
                if verbose:
                    print(f"🔄 Attempting refinement for execution error...")
                try:
                    refined = refine_with_error(s2s_messages, sql_pure, str(e), model=model, api_key=api_key)
                    refined_sql = _extract_sql_only(refined)
                    sql_exec2 = sanitize_sql(refined_sql)

                    if verbose:
                        print(f"✅ Refinement successful, re-executing...")
                    rows, cols = _safe_execute_select(conn, sql_exec2)
                    next_table = f"_pos_tmp_{i}"
                    _create_temp_from_select(conn, next_table, sql_exec2)
                    current_table = next_table

                    last_rows, last_cols = rows, cols
                    all_sqls.append(refined_sql.strip())
                    refined_any = True

                    if verbose:
                        print(f"✅ Refined execution successful!")
                        print(f"   Refined SQL: {refined_sql[:200]}..." if len(refined_sql) > 200 else f"   Refined SQL: {refined_sql}")
                        print(f"   Result: {len(rows)} rows, {len(cols)} columns")
                        per_step.append({
                            "step_index": i,
                            "step": step_nl,
                            "messages": s2s_messages,
                            "raw": s2s_raw,
                            "sql": sql_pure.strip(),
                            "refined_sql": refined_sql.strip(),
                            "executed_sql": sql_exec2,
                            "row_count": len(rows),
                            "columns": cols,
                            "rows_sample": rows[:6],
                            "current_table": current_table,
                            "refine_error": None
                        })
                except Exception as e2:
                    if verbose:
                        print(f"❌ Refined execution also failed: {e2}")
                        per_step.append({
                            "step_index": i,
                            "step": step_nl,
                            "raw": s2s_raw,
                            "sql": sql_pure.strip(),
                            "error": f"Execution refine failed: {e2} (original execution error: {e})"
                        })
                    return {
                        "id": sample_id(sample),
                        "question": question,
                        "ground_truth": sample_gt(sample),
                        "sql": "\n;\n".join(all_sqls),
                        "note": plan_note,
                        "rows": [],
                        "columns": [],
                        "prediction": None,
                        "error": f"Execution failed at step {i}: {e} ; refine failed: {e2}",
                        "approach": "Plan_of_SQLs",
                        "plan_steps": plan_steps,
                        "sqls": all_sqls,
                        "trace": {"per_step": per_step, **trace} if verbose else None
                    }
            else:
                if verbose:
                    per_step.append({
                        "step_index": i,
                        "step": step_nl,
                        "raw": s2s_raw,
                        "sql": sql_pure.strip(),
                        "error": f"Execution failed: {e}"
                    })
                return {
                    "id": sample_id(sample),
                    "question": question,
                    "ground_truth": sample_gt(sample),
                    "sql": "\n;\n".join(all_sqls),
                    "note": plan_note,
                    "rows": [],
                    "columns": [],
                    "prediction": None,
                    "error": f"Execution failed at step {i}: {e}",
                    "approach": "Plan_of_SQLs",
                    "plan_steps": plan_steps,
                    "sqls": all_sqls,
                    "trace": {"per_step": per_step, **trace} if verbose else None
                }

    # Final output
    if verbose:
        print(f"\n🎯 FINAL RESULT")
        print("="*80)
        print(f"Total steps executed: {len(all_sqls)}")
        print(f"Final table: {current_table}")
        print(f"Result: {len(last_rows)} rows, {len(last_cols)} columns")
        print(f"Columns: {last_cols}")
        if last_rows:
            print(f"Sample rows (first 5):")
            for j, row in enumerate(last_rows[:5], 1):
                print(f"   {j}. {row}")
            if len(last_rows) > 5:
                print(f"   ... and {len(last_rows) - 5} more rows")
        print(f"Prediction: {last_rows}")
        if refined_any:
            print(f"⚠️  Note: Some steps were refined due to errors")
        print("="*80)
        print()

    out: Dict[str, Any] = {
        "id": sample_id(sample),
        "question": question,
        "ground_truth": sample_gt(sample),
        "sql": ("\n;\n".join(all_sqls)).strip(),
        "note": plan_note,
        "rows": last_rows,
        "columns": last_cols,
        "prediction": last_rows,
        "approach": "Plan_of_SQLs",
        "plan_steps": plan_steps,
        "sqls": all_sqls
    }
    if refined_any:
        out["refined"] = True
    if verbose:
        trace["per_step"] = per_step
        trace["final_preview"] = _preview_table(conn, current_table, limit=10)
        out["trace"] = trace

    return out
