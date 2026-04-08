"""
Shared utilities for OmniTQA.

Contains database helpers, LLM wrappers, table formatting,
and evaluation functions used across all approaches.
"""

import os
import re
import json
import sqlite3
import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Union

import litellm


# ---------------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------------

_VERTEX_CREDENTIALS_JSON: Optional[str] = None
_CACHED_EMBEDDER = None


def set_vertex_credentials(credentials_json: str):
    global _VERTEX_CREDENTIALS_JSON
    _VERTEX_CREDENTIALS_JSON = credentials_json


# ---------------------------------------------------------------------------
# Type inference
# ---------------------------------------------------------------------------

def detect_type(value):
    if value is None:
        return "TEXT"
    if isinstance(value, bool):
        return "INTEGER"
    if isinstance(value, int):
        return "INTEGER"
    if isinstance(value, float):
        return "REAL"
    if isinstance(value, str):
        try:
            int(value)
            return "INTEGER"
        except Exception:
            try:
                float(value)
                return "REAL"
            except Exception:
                return "TEXT"
    return "TEXT"


def choose_sql_type(values: List[Any]) -> str:
    samples = [v for v in values if v is not None][:10]
    if not samples:
        return "TEXT"
    has_real = any(isinstance(v, float) for v in samples)
    has_int = any(isinstance(v, int) for v in samples)
    if has_real:
        return "REAL"
    if has_int:
        return "INTEGER"
    types = {detect_type(v) for v in samples}
    if "REAL" in types:
        return "REAL"
    if "INTEGER" in types:
        return "INTEGER"
    return "TEXT"


# ---------------------------------------------------------------------------
# SQL helpers
# ---------------------------------------------------------------------------

def sanitize_sql(sql: str) -> str:
    fence = re.findall(r"```sql(.*?)```", sql, flags=re.S | re.I)
    if fence:
        sql = fence[0].strip()
    sql = sql.strip().strip(";")
    head = sql.lower().lstrip("(").strip()
    if not head.startswith("select"):
        raise ValueError("Only SELECT is allowed.")
    return sql + ";"


def extract_note(sql: str) -> Tuple[str, Optional[str]]:
    m = re.search(r"<!--note-->(.*)$", sql, flags=re.S | re.I)
    if m:
        note = m.group(1).strip()
        pure = re.sub(r"<!--note-->.*$", "", sql, flags=re.S | re.I).strip()
        return pure, note
    return sql, None


# ---------------------------------------------------------------------------
# Sample accessors
# ---------------------------------------------------------------------------

def sample_id(sample: Dict[str, Any]) -> Any:
    return sample.get("id") or sample.get("ID") or sample.get("question_id") or "unknown"


def sample_gt(sample: Dict[str, Any]) -> Any:
    return sample.get("Answer") or sample.get("answer") or sample.get("SQL") or None


# ---------------------------------------------------------------------------
# Database construction
# ---------------------------------------------------------------------------

def _qident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def build_sqlite_from_sample(sample: Dict[str, Any]) -> sqlite3.Connection:
    if "db_path" in sample and sample["db_path"]:
        db_path = sample["db_path"]
        if os.path.exists(db_path):
            return sqlite3.connect(db_path)
        else:
            print(f"[WARN] BIRD database not found: {db_path}, falling back to memory")

    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()

    table_map: Dict[str, Tuple[List[str], List[List[Any]]]] = {}

    rt = sample.get("raw_table") or sample.get("raw_tables")
    if not rt:
        raise RuntimeError("Neither 'raw_table' nor 'raw_tables' exists in sample.")

    names = rt["table_names"]
    for tname, tinfo in zip(names, rt["tables"]):
        cols = list(tinfo["table_columns"])
        rows = list(tinfo["table_content"])
        table_map[tname] = (cols, rows)

    for tname, (cols, rows) in table_map.items():
        col_types = []
        for j, cname in enumerate(cols):
            col_values = [r[j] if j < len(r) else None for r in rows]
            col_types.append(choose_sql_type(col_values))
        col_defs = ", ".join(f'"{c}" {t}' for c, t in zip(cols, col_types))

        try:
            cur.execute(f'CREATE TABLE "{tname}" ({col_defs});')
        except sqlite3.OperationalError as e:
            if any(x in str(e).lower() for x in ["duplicate column name", "no such column", "syntax error"]):
                print(f"[WARN] Skipping table {tname}: {e}")
                continue
            else:
                raise

        if rows:
            ph = ", ".join(["?"] * len(cols))
            cur.executemany(f'INSERT INTO "{tname}" VALUES ({ph});', rows)

    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Schema formatting
# ---------------------------------------------------------------------------

def schema_md_from_sqlite(
    conn: sqlite3.Connection, preview_rows: int = 3, include_row_count: bool = False
) -> str:
    cur = conn.cursor()
    try:
        tables = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
    except Exception as e:
        return f"_(Failed to list tables: {e})_"

    parts = []
    for (tname,) in tables:
        try:
            cols = cur.execute(f"PRAGMA table_info({_qident(tname)})").fetchall()
        except Exception as e:
            parts.append(f"Table {tname}\n_(skipped: {e})_")
            continue

        if not cols:
            parts.append(f"Table {tname}\n_(no columns)_")
            continue

        header = [f"{c[1]} ({c[2]})" if c[2] else str(c[1]) for c in cols]

        row_count_info = ""
        if include_row_count:
            try:
                count_result = cur.execute(f"SELECT COUNT(*) FROM {_qident(tname)};").fetchone()
                total_rows = count_result[0] if count_result else 0
                row_count_info = f" (Total rows: {total_rows})"
            except Exception as e:
                row_count_info = f" (row count failed: {e})"

        try:
            lim = int(preview_rows)
            rows = cur.execute(f"SELECT * FROM {_qident(tname)} LIMIT {lim};").fetchall()
        except Exception as e:
            parts.append(
                f"Table {tname}{row_count_info}\n| "
                + " | ".join(header) + " |\n| "
                + " | ".join(["---"] * len(header)) + " |\n"
                f"_(preview failed: {e})_"
            )
            continue

        col_line = " | ".join(header)
        sep_line = " | ".join(["---"] * len(header))
        body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in rows)
        parts.append(f"Table {tname}{row_count_info}\n| {col_line} |\n| {sep_line} |\n{body}")

    return "\n".join(parts) if parts else "_(No tables)_"


def semantic_schema_md_from_sqlite(
    conn: sqlite3.Connection,
    question: str,
    model: str,
    api_key: str,
    n_random: int = 2,
    n_semantic: int = 3,
) -> str:
    global _CACHED_EMBEDDER

    def get_embedder():
        global _CACHED_EMBEDDER
        if _CACHED_EMBEDDER is not None:
            return _CACHED_EMBEDDER
        print("Loading local embedding model...")
        try:
            from sentence_transformers import SentenceTransformer
            import torch
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            st_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
            _CACHED_EMBEDDER = lambda texts: st_model.encode(texts, device=device, batch_size=32, show_progress_bar=False)
            return _CACHED_EMBEDDER
        except ImportError:
            raise ImportError("Please run: pip install sentence-transformers torch")

    def cosine_similarity(v1, v2):
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        return np.dot(v1, v2) / (n1 * n2) if n1 and n2 else 0.0

    def get_statistically_valid_columns(cursor, table, all_cols):
        valid_cols = []
        try:
            total_rows = cursor.execute(f"SELECT COUNT(*) FROM {_qident(table)}").fetchone()[0]
            if total_rows == 0:
                return all_cols
            for col in all_cols:
                q = f"SELECT COUNT({_qident(col)}), COUNT(DISTINCT {_qident(col)}) FROM {_qident(table)}"
                non_null, distinct = cursor.execute(q).fetchone()
                if (non_null / total_rows) < 0.05:
                    continue
                if distinct <= 1 and total_rows > 1:
                    continue
                valid_cols.append(col)
        except Exception:
            return all_cols
        return valid_cols

    def is_junk_column(col_name, sample_val):
        col_lower = col_name.lower()
        if any(x in col_lower for x in ["password", "secret", "token", "signature", "hash", "md5", "salt"]):
            return True
        if isinstance(sample_val, str):
            if len(sample_val) > 200 and " " not in sample_val:
                return True
        return False

    def llm_prune_columns(table, columns, col_types, sample_rows, user_question):
        if not columns:
            return []
        col_descriptions = []
        transposed_data = list(zip(*sample_rows)) if sample_rows else [[] for _ in columns]
        for idx, col in enumerate(columns):
            ctype = col_types.get(col, "UNKNOWN")
            vals = transposed_data[idx] if idx < len(transposed_data) else []
            val_str = ", ".join([str(v)[:50] for v in vals[:3] if v is not None])
            col_descriptions.append(f"- {col} ({ctype}): [{val_str}]")
        context_str = "\n".join(col_descriptions)

        system_msg = """You are an expert in Text-to-SQL pipelines.
Your specific task is "Schema Pruning": filtering a database schema to a subset of columns relevant to a natural language question.

**Your Goal:** Maximize Recall. It is critical that you include ALL columns that might possibly be needed to answer the question, including columns for filtering, joining, grouping, or sorting.

**The "High-Recall" Protocol:**
1. If a column is a Primary Key or Foreign Key, KEEP IT.
2. If a column name or its sample values semantically match terms in the question, KEEP IT.
3. If the question implies a time frame (e.g., "recent", "trend", "when"), KEEP date/timestamp columns.
4. If you are 50/50 split on whether a column is relevant, KEEP IT.
5. Only exclude a column if you are certain it is noise.
"""
        user_msg = f"""
Table: "{table}"
User Question: "{user_question}"

Available Columns (Name (Type): [Samples]):
{context_str}

Task: Return a JSON list of strings containing the columns relevant to the question according to the High-Recall Protocol.
Output strictly valid JSON.
"""
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            response = call_llm(messages, model, api_key)
            clean_json = re.sub(r"```json|```", "", response).strip()
            kept_cols = json.loads(clean_json)
            valid_set = set(columns)
            return [c for c in kept_cols if c in valid_set]
        except Exception as e:
            print(f"LLM Pruning failed for {table}: {e}")
            return columns

    embed_fn = get_embedder()
    cur = conn.cursor()

    try:
        q_vector = embed_fn([question])[0]
    except Exception as e:
        return f"_(Embedding failed: {e})_"

    try:
        tables = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
    except Exception:
        return "_(Failed to list tables)_"

    parts = []
    for (tname,) in tables:
        try:
            col_info = cur.execute(f"PRAGMA table_info({_qident(tname)})").fetchall()
            all_cols = [c[1] for c in col_info]
            col_types = {c[1]: c[2] for c in col_info}
        except Exception:
            continue
        if not all_cols:
            continue

        stat_valid_cols = get_statistically_valid_columns(cur, tname, all_cols)

        sample_row = cur.execute(f"SELECT * FROM {_qident(tname)} LIMIT 1").fetchone()
        row_dict = dict(zip(all_cols, sample_row)) if sample_row else {}

        junk_free_cols = [col for col in stat_valid_cols if not is_junk_column(col, row_dict.get(col))]

        preview_rows = []
        if junk_free_cols:
            col_selector = ", ".join([_qident(c) for c in junk_free_cols])
            preview_rows = cur.execute(f"SELECT {col_selector} FROM {_qident(tname)} LIMIT 3").fetchall()

        final_cols = llm_prune_columns(tname, junk_free_cols, col_types, preview_rows, question)
        if not final_cols:
            final_cols = junk_free_cols

        col_selector = ", ".join([_qident(c) for c in final_cols])
        final_rows: list = []
        seen_rows: set = set()

        if n_semantic > 0:
            try:
                pool = cur.execute(f"SELECT {col_selector} FROM {_qident(tname)}").fetchall()
                if pool:
                    texts = [" ".join([f"{k}:{v}" for k, v in zip(final_cols, r) if v]) for r in pool]
                    vectors = embed_fn(texts)
                    scored = [(cosine_similarity(q_vector, vec), row) for vec, row in zip(vectors, pool)]
                    scored.sort(key=lambda x: x[0], reverse=True)
                    for _, row in scored[:n_semantic]:
                        final_rows.append(row)
                        seen_rows.add(row)
            except Exception:
                pass

        if n_random > 0:
            try:
                rnd = cur.execute(f"SELECT {col_selector} FROM {_qident(tname)} ORDER BY RANDOM() LIMIT {n_random}").fetchall()
                for row in rnd:
                    if row not in seen_rows:
                        final_rows.append(row)
                        seen_rows.add(row)
            except Exception:
                pass

        col_line = " | ".join(final_cols)
        sep_line = " | ".join(["---"] * len(final_cols))
        if final_rows:
            body = "\n".join("| " + " | ".join(str(v).replace("\n", " ")[:100] for v in r) + " |" for r in final_rows)
        else:
            body = "_(No data samples)_"
        parts.append(f"### Table `{tname}`\n| {col_line} |\n| {sep_line} |\n{body}")

    return "\n\n".join(parts) if parts else "_(No tables)_"


# ---------------------------------------------------------------------------
# Table formatting
# ---------------------------------------------------------------------------

def markdown_table_from_sample(sample: Dict[str, Any]) -> str:
    rt = sample.get("raw_table") or sample.get("raw_tables")
    if not rt:
        return "_(No raw_table data)_"

    table_names = rt.get("table_names", [])
    tables = rt.get("tables", [])

    parts = []
    for tname, tinfo in zip(table_names, tables):
        cols = tinfo.get("table_columns", [])
        rows = tinfo.get("table_content", [])

        if cols and isinstance(cols[0], list):
            header_lines = []
            for header_row in cols:
                line = "| " + " | ".join(str(c) if c != "" else " " for c in header_row) + " |"
                header_lines.append(line)
            num_cols = len(cols[0])
        else:
            header_lines = ["| " + " | ".join(str(c) for c in cols) + " |"]
            num_cols = len(cols)

        sep_line = "| " + " | ".join(["---"] * num_cols) + " |"
        body_lines = ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]

        table_md = "\n".join([f"Table {tname}"] + header_lines + [sep_line] + body_lines)
        parts.append(table_md)

    return "\n\n".join(parts) if parts else "_(No tables)_"


def _format_tables_markdown(cols_list, rows_list, table_names=None):
    parts = []
    for idx, (cols, rows) in enumerate(zip(cols_list, rows_list)):
        tname = table_names[idx] if table_names and idx < len(table_names) else f"Table_{idx}"
        parts.append(_markdown_table_text(cols, rows, table_name=tname))
    return "\n\n".join(parts)


def _markdown_table_text(cols, rows, table_name=None):
    if isinstance(cols[0], list) if cols else False:
        header = cols[-1]
    else:
        header = cols

    header_line = "| " + " | ".join(str(c) for c in header) + " |"
    sep_line = "| " + " | ".join(["---"] * len(header)) + " |"
    body_lines = ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]

    title = f"### Table `{table_name}`\n" if table_name else ""
    return title + "\n".join([header_line, sep_line] + body_lines)


# ---------------------------------------------------------------------------
# LLM API
# ---------------------------------------------------------------------------

def call_llm(
    messages: List[Dict[str, str]],
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
    functions: Optional[List[Dict[str, Any]]] = None,
    function_call: Optional[Dict[str, str]] = None,
    return_usage: bool = False,
) -> Union[str, Dict[str, Any], Tuple[Any, Dict[str, int]]]:
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }

    if api_key:
        kwargs["api_key"] = api_key
    if functions:
        kwargs["functions"] = functions
    if function_call:
        kwargs["function_call"] = function_call
    if _VERTEX_CREDENTIALS_JSON:
        kwargs["vertex_credentials"] = _VERTEX_CREDENTIALS_JSON
    if model.startswith("vertex_ai/gemini-3"):
        kwargs["vertex_location"] = "global"
    if model.startswith("gpt-5.4"):
        kwargs["reasoning_effort"] = "low"
        kwargs["verbosity"] = "high"
    if model.startswith("vertex_ai/gemini-3.1-pro-preview"):
        kwargs["reasoning_effort"] = "low"
        kwargs["verbosity"] = "high"

    response = litellm.completion(**kwargs)
    msg = response.choices[0].message

    if getattr(msg, "function_call", None):
        result = {"function_call": msg.function_call}
    else:
        result = msg["content"] if isinstance(msg, dict) else msg.content

    if return_usage:
        usage = response.usage
        reasoning_tokens = 0
        if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
            reasoning_tokens = getattr(usage.completion_tokens_details, "reasoning_tokens", 0)

        usage_stats = {
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "reasoning_tokens": reasoning_tokens,
        }
        return result, usage_stats

    return result


def refine_with_error(
    original_messages: List[Dict[str, str]],
    failed_sql: str,
    error_msg: str,
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
    return_usage: bool = False,
) -> str:
    refine_msg = (
        f"The SQL you provided caused an error:\n\n"
        f"SQL: {failed_sql}\n\n"
        f"Error: {error_msg}\n\n"
        "Please provide a corrected SQL query."
    )
    new_messages = original_messages + [
        {"role": "assistant", "content": failed_sql},
        {"role": "user", "content": refine_msg},
    ]
    return call_llm(new_messages, model=model, api_key=api_key, return_usage=return_usage)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def normalize_text(x):
    if isinstance(x, list):
        return ", ".join([normalize_text(i) for i in x])
    return str(x).strip()


def gpt_check_correctness(prediction_raw, ground_truth_raw, model, api_key=None):
    prediction = normalize_text(prediction_raw)
    ground_truth = normalize_text(ground_truth_raw)

    if str(prediction).strip() == str(ground_truth).strip():
        return "CORRECT"

    prompt = f"""You are an expert evaluator for database query results. 
Your task is to determine if a "Model Prediction" matches the "Ground Truth".

[Rules for Comparison]
1. Order Sensitivity: Treat the results as SETS. Row order does not matter unless the question explicitly asks for a ranking (e.g., "top 10").
2. Formatting: Ignore differences in formatting (e.g., "1,000" vs "1000", "$50" vs "50", "2023-01-01" vs "Jan 1, 2023").
3. Data Types: JSON objects, lists of tuples, and CSV strings should be compared based on content, not syntax.
4. Conversational Filler: If the prediction contains extra text (e.g., "The answer is 50"), extract the value "50" and compare it.
5. Column Names: Ignore column name differences (aliases) unless the user specifically asked for a specific column name.

[Ground-truth Answer]
{ground_truth}

[Model Prediction]
{prediction}

----------------
Think step-by-step:
1. Analyze the content of both the Ground Truth and Prediction.
2. Identify if there are differences in ordering, formatting, or wrapper text.
3. Determine if they convey the exact same data/information.

Output your final decision as a JSON object with two keys: 
- "reasoning": A brief string explaining why they match or differ.
- "verdict": "CORRECT" or "INCORRECT".
"""

    messages = [{"role": "user", "content": prompt}]
    try:
        response_text = call_llm(messages, model, api_key)
        clean_text = response_text.replace("```json", "").replace("```", "").strip()
        try:
            data = json.loads(clean_text)
            return data["verdict"]
        except json.JSONDecodeError:
            if "INCORRECT" in clean_text.upper():
                return "INCORRECT"
            elif "CORRECT" in clean_text.upper():
                return "CORRECT"
            else:
                return "ERROR: Unparseable LLM output"
    except Exception as e:
        return f"ERROR: {e}"


def get_llm_consensus(sample, predictions, model_name, api_key=None):
    formatted_preds = "\n".join([f"{i+1}. {p}" for i, p in enumerate(predictions)])
    prompt = f"""
    You are an expert aggregator. I will provide you with a list of model-generated answers to a specific problem. 
    Some answers might be phrased differently but mean the exact same thing.
    
    Problem: {sample.get('Question') or sample.get('question')}
    
    List of Predictions:
    {formatted_preds}
    
    Task:
    1. Group the predictions that represent the same semantic answer/conclusion.
    2. Identify which group has the most members (the plurality).
    3. If a group has empty or unclear answers, ignore those.
    4. If there is a tie for the largest group, choose any one of them.
    5. Return ONLY the final answer from that majority group. No explanation.
    
    Final Answer:"""

    messages = [{"role": "user", "content": prompt}]
    consensus_answer = call_llm(messages, model=model_name, api_key=api_key)
    return consensus_answer.strip()


def get_llm_best_choice(sample, results_list, model_name, api_key=None):
    from copy import deepcopy

    question = str(sample.get("Question") or sample.get("question"))
    tables_list = sample.get("tables")

    sample_copy = deepcopy(sample)
    sample_copy["raw_tables"] = {
        "table_names": sample.get("table_names", []),
        "tables": tables_list,
    }
    tables_md = markdown_table_from_sample(sample_copy)

    plans_text = ""
    for i, res in enumerate(results_list):
        pred = res.get("prediction", "No prediction")
        steps = res.get("plan_steps", [])
        steps_str = "\n".join([f"- {s}" for s in steps]) if steps else "No plan steps provided."
        plans_text += f"--- PLAN {i} ---\nPLAN:\n{steps_str}\nFINAL PREDICTION: {pred}\n\n"

    prompt = f"""
    You are an expert judge evaluating different reasoning paths for the following question about a database.
    Your task is to select the plan that demonstrates the most logical, accurate, and complete reasoning:
    {question}

    The data tables involved are as follows:
    {tables_md}

    Below are several candidate plans and their resulting predictions. 
    Select the plan that follows the most logical, accurate, and complete reasoning path.

    ### Candidate Plans:
    {plans_text}

    Task: Which Plan (index number) is the most likely to be correct? 
    Respond ONLY with the integer index.
    """

    try:
        messages = [{"role": "user", "content": prompt}]
        response = call_llm(messages, model=model_name, api_key=api_key)
        best_idx = int("".join(filter(str.isdigit, response)))
        return results_list[best_idx].get("prediction")
    except Exception as e:
        print(f"  Judge failed, defaulting to first candidate. Error: {e}")
        return results_list[0].get("prediction") if results_list else None
