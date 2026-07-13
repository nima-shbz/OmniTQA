# OmniTQA

## Overview

Most table question answering (TQA) and Text-to-SQL systems assume that all query-relevant information lives in well-defined structured columns. In practice, enterprise databases often contain **hybrid schemas** where structured attributes coexist with free-form textual fields. Answering questions over such data requires jointly reasoning over both types of information.

**OmniTQA** is a hybrid query processing framework that treats semantic (LLM-based) reasoning as a first-class query operator alongside classical relational operators. It translates natural language questions into executable **directed acyclic graphs (DAGs)** of atomic operators, optimizes them with cost-aware planning, and executes them through a dual-engine architecture.

### Key Features

- **Atomic Query Decomposition** — Decomposes natural language questions into fine-grained operator DAGs that mix relational operators (filter, join, aggregate, …) with semantic operators (LLM-based map, fuzzy filter, semantic join, text aggregation).
- **Cost-Aware Optimization** — Extends classical query optimization (selection pushdown, projection pruning, join reordering) with adaptive semantic deferral to minimize expensive LLM calls.
- **Dual-Engine Execution** — Routes each operator to either a relational database engine (SQLite) or an LLM reasoning module, with operator-aware batching for scalable execution.
- **Plan Diversification & Consolidation** — Generates multiple candidate plans to hedge against NL ambiguity, then consolidates results via majority voting, LLM-as-a-Judge, or user delegation.

## Architecture

![OmniTQA Architecture](architecture.png)

## Getting Started

### Prerequisites

- Python 3.11+
- An API key for one of the supported LLMs (Gemini, GPT, or a locally-served model via Ollama)

### Installation

```bash
git clone https://github.com/megagon-internal/OmniTQA.git
cd OmniTQA
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Usage

The main entry point is the Jupyter notebook [`omnitqa.ipynb`](omnitqa.ipynb), which demonstrates all three approaches implemented in [`src/methods.py`](src/methods.py):

| Method | Description |
|---|---|
| **NL2SQL** (Baseline) | Converts the question to SQL via an LLM, then executes it on a SQLite database. |
| **Direct-LLM** (Baseline) | Sends the full table as Markdown directly to the LLM for end-to-end QA. |
| **OmniTQA** | Plans a DAG of relational + semantic operators, optimizes it, and executes through the dual engine. |

## Evaluation Benchmarks

OmniTQA is evaluated on a diverse suite of structured and semi-structured TQA benchmarks:

| ID | OSS Component Name | Modified | Copyright Holder | Upstream Link | License |
|---|---|---|---|---|---|
| 1 | WikiSQL | No | Salesforce | [link](https://github.com/salesforce/WikiSQL) | BSD-3-Clause |
| 2 | WikiTableQuestions | No | Panupong Pasupat, Stanford NLP | [link](https://github.com/ppasupat/WikiTableQuestions) | CC BY-SA 4.0 |
| 3 | FeTaQA | Yes | Yale LILY Lab | [link](https://github.com/Yale-LILY/FeTaQA) | CC BY-SA 4.0 |
| 4 | HybridQA | Yes | Wenhu Chen | [link](https://github.com/wenhuchen/HybridQA) | MIT |
| 5 | TAT-QA | Yes | NExT++, NUS | [link](https://github.com/NExTplusplus/TAT-QA) | CC BY 4.0 |
| 6 | RepairTQA (S1–S5, M1–M2) | No | Megagon Labs | [link](https://github.com/megagonlabs/RePairTQA) | BSD-3-Clause |
