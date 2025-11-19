# o2_semi_structured_table_reasoning

This directory contains the development code for semi-structured table reasoning, focusing on TableQA tasks using various LLM-based approaches.

## File Descriptions

The `develop/` directory contains the core implementation and testing files:

### `develop/atomic_checker.py`
This module implements the **Atomic SQL Checker**. It provides the `is_atomic_sql(query)` function, which verifies if a generated SQL query adheres to the "atomic" constraints defined in the Plan-of-SQLs methodology.
- **Key constraints**: Single clause, at most one condition, and at most one column variable in that condition.
- **Usage**: Used by the `Plan_of_SQLs` method to ensure generated steps are simple and valid.

### `develop/tableqa_methods.py`
This file contains the implementation of the three main TableQA approaches:
1.  **LLM_NL2SQL**: Converts natural language questions into SQL queries, executes them on a SQLite database constructed from the table, and returns the result.
2.  **VanillaLLM**: A direct QA approach where the table is provided as a Markdown string to the LLM, which then answers the question directly without generating SQL.
3.  **Plan_of_SQLs**: A multi-step reasoning approach that decomposes complex questions into a sequence of "atomic" SQL steps, executing them sequentially to derive the final answer.

### `develop/utils.py`
Provides utility functions for evaluating model predictions against ground truth answers:
- `exact_match`: Checks for strict equality.
- `partial_match`: Checks for partial overlaps (useful for lists or string containment).
- `llm_judge`: Uses an LLM to semantically evaluate if the prediction is equivalent to the ground truth.

### `develop/test.ipynb`
A Jupyter Notebook used for:
- Developing and testing the TableQA methods.
- Running experiments on dataset samples.
- Visualizing results and debugging.
- It integrates the components from `tableqa_methods.py`, `atomic_checker.py`, and `utils.py`.

## How to use `test.ipynb`

`test.ipynb` is the main entry point for running experiments and testing the code interactively.

### Prerequisites
1.  Ensure you have the `o2_semi` conda environment activated (Python 3.11 recommended).
    ```bash
    conda create -n o2_semi python=3.11
    conda activate o2_semi
    pip install -r requirements.txt
    ```
2.  Make sure you have the necessary API keys configured (e.g., `OPENAI_API_KEY`) in your environment variables.

### Running the Notebook
1.  **Open the Notebook**: Open `develop/test.ipynb` in VS Code.
2.  **Select Kernel**: Ensure the kernel is set to your python environment (`o2_semi`).
3.  **Run Cells**:
    - **Imports & Setup**: Run the initial cells to import libraries and setup the environment.
    - **Method Definitions**: The notebook may define or import the QA methods (`LLM_NL2SQL`, `VanillaLLM`, `Plan_of_SQLs`). Run these cells to load the logic.
    - **Data Loading**: Run the cells responsible for loading the dataset (e.g., from `data/`).
    - **Execution**: Execute the cells that call the QA methods on the data samples.
    - **Evaluation**: Run the final cells to evaluate the results using the metrics from `utils.py`.

### Note
- The notebook is designed for development. You may need to adjust paths or parameters within the cells depending on the specific test case or dataset you are working with.
- Check the cell outputs for execution logs, generated SQL queries, and evaluation scores.