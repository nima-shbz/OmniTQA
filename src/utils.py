"""
Shared utilities for OmniTQA.

Contains database helpers, LLM wrappers, table formatting,
and evaluation functions used across all approaches.
"""

import os
import re
import json
import sqlite3
import logging
import time
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import litellm
import networkx as nx

from .prompts import (
    build_schema_pruning_messages,
    build_correctness_check_prompt,
    build_consensus_prompt,
    build_judge_prompt,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Execution result tracking
# ---------------------------------------------------------------------------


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
    return (
        sample.get("id") or sample.get("ID") or sample.get("question_id") or "unknown"
    )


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
            logger.warning(
                "BIRD database not found: %s, falling back to memory", db_path
            )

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
            if any(
                x in str(e).lower()
                for x in ["duplicate column name", "no such column", "syntax error"]
            ):
                logger.warning("Skipping table %s: %s", tname, e)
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
                count_result = cur.execute(
                    f"SELECT COUNT(*) FROM {_qident(tname)};"
                ).fetchone()
                total_rows = count_result[0] if count_result else 0
                row_count_info = f" (Total rows: {total_rows})"
            except Exception as e:
                row_count_info = f" (row count failed: {e})"

        try:
            lim = int(preview_rows)
            rows = cur.execute(
                f"SELECT * FROM {_qident(tname)} LIMIT {lim};"
            ).fetchall()
        except Exception as e:
            parts.append(
                f"Table {tname}{row_count_info}\n| "
                + " | ".join(header)
                + " |\n| "
                + " | ".join(["---"] * len(header))
                + " |\n"
                f"_(preview failed: {e})_"
            )
            continue

        col_line = " | ".join(header)
        sep_line = " | ".join(["---"] * len(header))
        body = "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in rows)
        parts.append(
            f"Table {tname}{row_count_info}\n| {col_line} |\n| {sep_line} |\n{body}"
        )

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
        logger.info("Loading local embedding model...")
        try:
            from sentence_transformers import SentenceTransformer
            import torch

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            st_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
            _CACHED_EMBEDDER = lambda texts: st_model.encode(
                texts, device=device, batch_size=32, show_progress_bar=False
            )
            return _CACHED_EMBEDDER
        except ImportError:
            raise ImportError("Please run: pip install sentence-transformers torch")

    def cosine_similarity(v1, v2):
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        return np.dot(v1, v2) / (n1 * n2) if n1 and n2 else 0.0

    def get_statistically_valid_columns(cursor, table, all_cols):
        valid_cols = []
        try:
            total_rows = cursor.execute(
                f"SELECT COUNT(*) FROM {_qident(table)}"
            ).fetchone()[0]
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
        if any(
            x in col_lower
            for x in ["password", "secret", "token", "signature", "hash", "md5", "salt"]
        ):
            return True
        if isinstance(sample_val, str):
            if len(sample_val) > 200 and " " not in sample_val:
                return True
        return False

    def llm_prune_columns(table, columns, col_types, sample_rows, user_question):
        if not columns:
            return []
        messages = build_schema_pruning_messages(
            table, columns, col_types, sample_rows, user_question
        )
        try:
            response = call_llm(messages, model, api_key)
            clean_json = re.sub(r"```json|```", "", response).strip()
            kept_cols = json.loads(clean_json)
            valid_set = set(columns)
            return [c for c in kept_cols if c in valid_set]
        except Exception as e:
            logger.warning("LLM Pruning failed for %s: %s", table, e)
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

        junk_free_cols = [
            col for col in stat_valid_cols if not is_junk_column(col, row_dict.get(col))
        ]

        preview_rows = []
        if junk_free_cols:
            col_selector = ", ".join([_qident(c) for c in junk_free_cols])
            preview_rows = cur.execute(
                f"SELECT {col_selector} FROM {_qident(tname)} LIMIT 3"
            ).fetchall()

        final_cols = llm_prune_columns(
            tname, junk_free_cols, col_types, preview_rows, question
        )
        if not final_cols:
            final_cols = junk_free_cols

        col_selector = ", ".join([_qident(c) for c in final_cols])
        final_rows: list = []
        seen_rows: set = set()

        if n_semantic > 0:
            try:
                pool = cur.execute(
                    f"SELECT {col_selector} FROM {_qident(tname)}"
                ).fetchall()
                if pool:
                    texts = [
                        " ".join([f"{k}:{v}" for k, v in zip(final_cols, r) if v])
                        for r in pool
                    ]
                    vectors = embed_fn(texts)
                    scored = [
                        (cosine_similarity(q_vector, vec), row)
                        for vec, row in zip(vectors, pool)
                    ]
                    scored.sort(key=lambda x: x[0], reverse=True)
                    for _, row in scored[:n_semantic]:
                        final_rows.append(row)
                        seen_rows.add(row)
            except Exception:
                pass

        if n_random > 0:
            try:
                rnd = cur.execute(
                    f"SELECT {col_selector} FROM {_qident(tname)} ORDER BY RANDOM() LIMIT {n_random}"
                ).fetchall()
                for row in rnd:
                    if row not in seen_rows:
                        final_rows.append(row)
                        seen_rows.add(row)
            except Exception:
                pass

        col_line = " | ".join(final_cols)
        sep_line = " | ".join(["---"] * len(final_cols))
        if final_rows:
            body = "\n".join(
                "| " + " | ".join(str(v).replace("\n", " ")[:100] for v in r) + " |"
                for r in final_rows
            )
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
                line = (
                    "| "
                    + " | ".join(str(c) if c != "" else " " for c in header_row)
                    + " |"
                )
                header_lines.append(line)
            num_cols = len(cols[0])
        else:
            header_lines = ["| " + " | ".join(str(c) for c in cols) + " |"]
            num_cols = len(cols)

        sep_line = "| " + " | ".join(["---"] * num_cols) + " |"
        body_lines = ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]

        table_md = "\n".join(
            [f"Table {tname}"] + header_lines + [sep_line] + body_lines
        )
        parts.append(table_md)

    return "\n\n".join(parts) if parts else "_(No tables)_"


def _format_tables_markdown(cols_list, rows_list, table_names=None):
    parts = []
    for idx, (cols, rows) in enumerate(zip(cols_list, rows_list)):
        tname = (
            table_names[idx]
            if table_names and idx < len(table_names)
            else f"Table_{idx}"
        )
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


# Model-specific overrides passed to litellm.  Users can modify this dict
# to add settings for new models without touching the source code.
MODEL_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "vertex_ai/gemini-3": {"vertex_location": "global"},
    "gpt-5.4": {"reasoning_effort": "low", "verbosity": "high"},
    "vertex_ai/gemini-3.1-pro-preview": {
        "vertex_location": "global",
        "reasoning_effort": "low",
        "verbosity": "high",
    },
}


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

    # Apply model-specific overrides (prefix match)
    for prefix, overrides in MODEL_OVERRIDES.items():
        if model.startswith(prefix):
            kwargs.update(overrides)

    response = litellm.completion(**kwargs)
    msg = response.choices[0].message

    if getattr(msg, "function_call", None):
        result = {"function_call": msg.function_call}
    else:
        result = msg["content"] if isinstance(msg, dict) else msg.content

    if return_usage:
        usage = response.usage
        reasoning_tokens = 0
        if (
            hasattr(usage, "completion_tokens_details")
            and usage.completion_tokens_details
        ):
            reasoning_tokens = getattr(
                usage.completion_tokens_details, "reasoning_tokens", 0
            )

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
    return call_llm(
        new_messages, model=model, api_key=api_key, return_usage=return_usage
    )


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

    messages = build_correctness_check_prompt(prediction, ground_truth)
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


def count_tokens(result_dict):
    """Sum input + output tokens from a single plan result's trace."""
    total = 0
    for step in (result_dict.get("trace") or {}).get("per_step", []):
        usage = step.get("token_usage")
        if isinstance(usage, dict):
            total += usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
        elif isinstance(usage, (int, float)):
            total += usage
    return total


def get_llm_consensus(sample, predictions, model_name, api_key=None):
    question = sample.get("Question") or sample.get("question")
    messages = build_consensus_prompt(question, predictions)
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
        steps_str = (
            "\n".join([f"- {s}" for s in steps]) if steps else "No plan steps provided."
        )
        plans_text += (
            f"--- PLAN {i} ---\nPLAN:\n{steps_str}\nFINAL PREDICTION: {pred}\n\n"
        )

    try:
        messages = build_judge_prompt(question, tables_md, plans_text)
        response = call_llm(messages, model=model_name, api_key=api_key)
        best_idx = int("".join(filter(str.isdigit, response)))
        return results_list[best_idx].get("prediction")
    except Exception as e:
        logger.warning("Judge failed, defaulting to first candidate. Error: %s", e)
        return results_list[0].get("prediction") if results_list else None


# ---------------------------------------------------------------------------
# Helpers moved from methods.py
# ---------------------------------------------------------------------------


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
                logger.warning(
                    "Step %s references missing parent %s", step["id"], parent_id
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
