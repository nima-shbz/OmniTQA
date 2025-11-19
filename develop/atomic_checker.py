# -*- coding: utf-8 -*-
"""
Atomic SQL checker for Plan-of-SQLs style steps.

This module provides a single function:
    is_atomic_sql(query: str) -> bool

It returns True iff the SQL string is an "atomic" step as defined by the paper's
POS (Plan-of-SQLs) notion: a single-clause transformation with at most one
condition and at most one column variable inside that condition.

If `sqlglot` is available, we parse to an AST and check precisely.
If not, we fall back to a conservative regex-based heuristic.

Author: (you)
"""

from typing import Optional
from sqlglot import parse_one


def is_atomic_sql(query: str) -> bool:
    """
    Return True iff `query` is an atomic SQL step.

    Atomicity policy implemented here:
      - Single SELECT statement over exactly one base table.
      - No JOINs, no subqueries, no set-ops (UNION/INTERSECT/EXCEPT), no CTE (WITH).
      - At most ONE among the following structural clauses:
            WHERE, ORDER BY, GROUP BY, HAVING, LIMIT, DISTINCT
        (We count each of the above as a separate "operation". OFFSET is treated like LIMIT.)
      - The WHERE-predicate, if present, must:
            * contain exactly one simple condition (no AND/OR),
            * reference exactly one column name (the "one variable" rule).
            * allow operators: =, !=, <>, <, >, <=, >=, LIKE/ILIKE, IN (list), BETWEEN, IS [NOT] NULL
            * must not contain a subquery.
      - ORDER BY, if present:
            * must have exactly one expression and that expression must be a single column, optionally ASC/DESC.
      - LIMIT (and optional OFFSET) alone is acceptable as a single operation.
      - Pure projection with a single column (e.g., SELECT col FROM t) and no other clause is acceptable.
      - Aggregate step without GROUP BY is acceptable if it is:
            * SELECT COUNT(*) [AS alias] FROM t
            * or SELECT CASE WHEN COUNT(*) <op> <number> THEN ... ELSE ... END [AS alias] FROM t
        (These match the paper's typical “final decision” step.)

    Notes:
      - Dialect assumed close to SQLite/ANSI; unusual dialect features may fail the check.
    """
    try:
        import sqlglot
        from sqlglot import exp

        # Parse to a single AST; reject multi-statements.
        try:
            tree = sqlglot.parse_one(query, read="sqlite")
        except Exception:
            return False

        # Must be a single SELECT query without CTE/SetOps/Subqueries/Joins.
        if any(isinstance(n, (exp.Union, exp.Except, exp.Intersect, exp.With)) for n in tree.walk()):
            return False

        # There must be exactly one SELECT in the whole tree (no subqueries).
        selects = list(tree.find_all(exp.Select))
        if len(selects) != 1:
            return False
        select = selects[0]

        # No JOINs.
        if any(isinstance(n, exp.Join) for n in tree.walk()):
            return False

        # Exactly one base table.
        tables = {t.name for t in tree.find_all(exp.Table)}
        if len(tables) != 1:
            return False

        # Count "major" clauses used.
        has_where = select.args.get("where") is not None
        has_order = select.args.get("order") is not None
        has_group = select.args.get("group") is not None
        has_having = select.args.get("having") is not None
        has_limit = select.args.get("limit") is not None
        has_offset = select.args.get("offset") is not None
        has_distinct = bool(select.args.get("distinct"))

        # OFFSET counts with LIMIT as a single clause; otherwise it's additional.
        clause_count = (
            (1 if has_where else 0)
            + (1 if has_order else 0)
            + (1 if has_group else 0)
            + (1 if has_having else 0)
            + (1 if has_distinct else 0)
            + (1 if has_limit else 0)  # LIMIT(+OFFSET) counts once
        )

        # If both LIMIT and OFFSET are present, do not double count; forbid OFFSET without LIMIT.
        if has_offset and not has_limit:
            return False
        if clause_count > 1:
            return False

        # Helper: is a simple single-column expression?
        def _is_single_column(expr) -> bool:
            # Allow Ordered(Column, asc/desc) wrapper.
            if isinstance(expr, exp.Ordered):
                expr = expr.this
            return isinstance(expr, exp.Column)

        # 1) WHERE case
        if has_where:
            predicate = select.args["where"].this

            # No AND/OR trees
            if any(isinstance(n, (exp.And, exp.Or)) for n in predicate.walk()):
                return False

            # No subqueries inside the predicate
            if any(isinstance(n, exp.Select) for n in predicate.walk()):
                return False

            # Exactly one column referenced in the predicate
            cols = {c.alias_or_name for c in predicate.find_all(exp.Column)}
            if len(cols) != 1:
                return False

            # Accept typical comparison, LIKE/IN/BETWEEN/IS [NOT] NULL; sqlglot already parsed them.
            # If the predicate parsed, we accept; exotic functions are allowed only if they reference one column (already checked).
            return True

        # 2) ORDER BY case
        if has_order:
            order = select.args["order"]
            exprs = order.expressions or []
            if len(exprs) != 1:
                return False
            if not _is_single_column(exprs[0]):
                return False
            return True

        # 3) LIMIT-only case (possibly with OFFSET)
        if has_limit and not any([has_where, has_order, has_group, has_having, has_distinct]):
            # accept plain LIMIT [OFFSET] as an atomic step
            return True

        # 4) GROUP BY / HAVING are not allowed for atomicity in this checker
        if has_group or has_having:
            return False

        # 5) DISTINCT alone counts as a clause -> already filtered by clause_count>1.
        if has_distinct:
            # DISTINCT alone is considered one clause; permit only if selecting a single column.
            exprs = select.expressions or []
            if len(exprs) != 1 or not _is_single_column(exprs[0]):
                return False
            return True

        # 6) No extra clauses: pure SELECT. Permit:
        #    a) projection of a single column;
        #    b) COUNT(*) [AS alias];
        #    c) CASE WHEN COUNT(*) <op> N THEN ... END [AS alias]
        exprs = select.expressions or []

        # SELECT * with no clause is a no-op; treat as non-atomic to stay meaningful.
        if len(exprs) == 1 and isinstance(exprs[0], exp.Star):
            return False

        # Unwrap alias if present
        def _unwrap_alias(e):
            return e.this if isinstance(e, exp.Alias) else e

        if len(exprs) == 1:
            e = _unwrap_alias(exprs[0])

            # Single-column projection
            if isinstance(e, exp.Column):
                return True

            # COUNT(*)
            if isinstance(e, exp.Count):
                # Accept only COUNT(*) (not COUNT(col)) to avoid extra "variables" here.
                # sqlglot sets e.this is Star() for COUNT(*).
                return isinstance(e.this, exp.Star)

            # CASE WHEN COUNT(*) ... END
            if isinstance(e, exp.Case):
                # Must NOT reference table columns; only allow aggregates like COUNT(*) and literals.
                has_table_cols = any(isinstance(n, exp.Column) for n in e.walk())
                has_count_star = any(isinstance(n, exp.Count) and isinstance(n.this, exp.Star) for n in e.walk())
                return (not has_table_cols) and has_count_star

        # Otherwise not atomic by our policy
        return False

    except Exception:
        # -----------------------------------------------
        # Fallback: conservative regex-based heuristic
        # -----------------------------------------------
        import re

        def _norm(s: str) -> str:
            # Remove comments and normalize whitespace; lowercase for easier parsing
            s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
            s = re.sub(r"--.*?$", " ", s, flags=re.M)
            s = " ".join(s.split())
            return s.lower()

        q = _norm(query)

        # reject multi-statements and disallowed constructs
        if any(tok in q for tok in [" union ", " intersect ", " except ", " join ", " with "]):
            return False

        # Count major clauses (very roughly)
        has_where = " where " in q
        has_order = " order by " in q
        has_group = " group by " in q
        has_having = " having " in q
        has_limit = " limit " in q
        has_distinct = " distinct " in q

        clause_count = sum([has_where, has_order, has_group, has_having, has_limit, has_distinct])
        if clause_count > 1:
            return False

        # WHERE: one simple condition on one column, no AND/OR
        if has_where:
            cond = q.split(" where ", 1)[1]
            cond = re.split(r"\b(order by|group by|having|limit)\b", cond)[0]
            if re.search(r"\b(and|or)\b", cond):
                return False
            # Single comparison-ish operator occurrence
            if len(re.findall(r"(=|<>|!=|<=|>=|<|>| like | is null| is not null| between | in\s*\()", cond)) != 1:
                return False
            return True

        # ORDER BY: exactly one column, optionally ASC/DESC
        if has_order:
            ob = q.split(" order by ", 1)[1]
            ob = re.split(r"\b(limit)\b", ob)[0].strip()
            if "," in ob:
                return False
            return bool(re.match(r"^[a-z_][\w\.]*\s*(asc|desc)?$", ob))

        # LIMIT-only
        if has_limit and not any([has_where, has_order, has_group, has_having, has_distinct]):
            return bool(re.search(r"\blimit\s+\d+(\s+offset\s+\d+)?\s*$", q))

        # DISTINCT-only with single column
        if has_distinct and not any([has_where, has_order, has_group, has_having, has_limit]):
            m = re.match(r"^\s*select\s+distinct\s+([a-z_][\w\.]*)\s+from\s+[a-z_][\w\.]*\s*$", q)
            return bool(m)

        # Pure SELECT of one column
        m_proj = re.match(r"^\s*select\s+([a-z_][\w\.]*)\s+from\s+[a-z_][\w\.]*\s*$", q)
        if m_proj:
            return True

        # SELECT COUNT(*) FROM t
        m_cnt = re.match(r"^\s*select\s+count\s*\(\s*\*\s*\)\s+(as\s+[a-z_]\w*\s+)?from\s+[a-z_][\w\.]*\s*$", q)
        if m_cnt:
            return True

        # SELECT CASE WHEN COUNT(*) ... FROM t
        m_case = re.match(
            r"^\s*select\s+case\s+when\s+count\s*\(\s*\*\s*\)\s*[<>=!]+\s*\d+\s+then\s+.+?\s+else\s+.+?\s+end(\s+as\s+[a-z_]\w*)?\s+from\s+[a-z_][\w\.]*\s*$",
            q,
        )
        if m_case:
            return True

        return False


# --- (Optional) quick self-tests when run as a script ---
if __name__ == "__main__":
    tests = {
        # True cases from the paper-like steps
        "SELECT * FROM table_sql WHERE opponents = 0;": True,
        "SELECT * FROM table_sql ORDER BY opponents ASC;": True,
        "SELECT CASE WHEN COUNT(*) = 4 THEN 'TRUE' ELSE 'FALSE' END AS result FROM table_sql;": True,
        "SELECT name FROM table_sql;": True,
        "SELECT COUNT(*) AS c FROM table_sql;": True,

        # Non-atomic (should be False)
        "SELECT * FROM t WHERE a=1 AND b=2;": False,                # two conditions
        "SELECT * FROM t ORDER BY a, b;": False,                    # two order keys
        "SELECT * FROM t1 JOIN t2 ON t1.id=t2.id;": False,          # join
        "SELECT name, age FROM t;": False,                          # multi-column projection
        "SELECT * FROM t WHERE a=1 ORDER BY a;": False,             # two clauses
        "SELECT DISTINCT a, b FROM t;": False,                      # distinct + multiple cols
        "SELECT * FROM t;": False,                                  # no-op
        "SELECT SUM(sales) FROM t GROUP BY region;": False          # group by treated as non-atomic here
    }
    for q, want in tests.items():
        got = is_atomic_sql(q)
        print(f"[{'OK' if got==want else 'NG'}] {want} <- {q}")

