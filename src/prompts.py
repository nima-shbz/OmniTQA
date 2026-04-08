"""
Prompt templates for OmniTQA.

Contains all LLM prompt construction functions used by the three approaches
(NL2SQL, VanillaLLM, OmniTQA) and by the batched execution engine.
"""

import json
import re
from typing import Any, Dict, List, Optional


def build_nl2sql_messages(schema: str, question: str) -> List[Dict[str, str]]:
    system = (
        "You are an expert in analyzing tables with SQLite. "
        "Convert the user's question into a single SELECT statement. "
        "Return only the SQL without explanation."
    )
    user = (
        f"{schema}\n\n"
        f"Question: {question}\n\n"
        "Output only the SQL:"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_vanilla_prompt(cols_list, rows_list, question, table_names=None):
    from .utils import _format_tables_markdown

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


def build_decomposition_graph_messages(
    question: str, schema_md: str, tables_md: Optional[str] = None, k: int = 3
) -> List[Dict[str, str]]:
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


def build_complex_step_to_sql_messages(
    step_nl: str,
    current_table: str,
    current_schema_md: str,
    preview_rows_md: str,
) -> List[Dict[str, str]]:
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


def build_batch_prompt(instruction, data, mode):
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


def build_join_prompt(instruction, list_a, list_b):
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


# ---------------------------------------------------------------------------
# Schema-pruning prompt (used by semantic_schema_md_from_sqlite)
# ---------------------------------------------------------------------------

def build_schema_pruning_messages(table, columns, col_types, sample_rows, user_question):
    """Build messages for LLM-based schema pruning (column selection)."""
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
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


# ---------------------------------------------------------------------------
# Evaluation prompts
# ---------------------------------------------------------------------------

def build_correctness_check_prompt(prediction, ground_truth):
    """Build prompt for checking if a prediction matches the ground truth."""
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
    return [{"role": "user", "content": prompt}]


def build_consensus_prompt(question, predictions):
    """Build prompt for LLM-based majority-vote consensus."""
    formatted_preds = "\n".join([f"{i+1}. {p}" for i, p in enumerate(predictions)])
    prompt = f"""
    You are an expert aggregator. I will provide you with a list of model-generated answers to a specific problem. 
    Some answers might be phrased differently but mean the exact same thing.
    
    Problem: {question}
    
    List of Predictions:
    {formatted_preds}
    
    Task:
    1. Group the predictions that represent the same semantic answer/conclusion.
    2. Identify which group has the most members (the plurality).
    3. If a group has empty or unclear answers, ignore those.
    4. If there is a tie for the largest group, choose any one of them.
    5. Return ONLY the final answer from that majority group. No explanation.
    
    Final Answer:"""
    return [{"role": "user", "content": prompt}]


def build_judge_prompt(question, tables_md, plans_text):
    """Build prompt for LLM-as-a-judge plan selection."""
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
    return [{"role": "user", "content": prompt}]
