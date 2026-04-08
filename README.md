# OmniTQA

**A Cost-Aware System for Hybrid Query Processing over Semi-Structured Data**

> Nima Shahbazi, Seiji Maekawa, Nikita Bhutani, Estevam Hruschka  
> Megagon Labs

## Overview

Most table question answering (TQA) and Text-to-SQL systems assume that all query-relevant information lives in well-defined structured columns. In practice, enterprise databases often contain **hybrid schemas** where structured attributes coexist with free-form textual fields. Answering questions over such data requires jointly reasoning over both types of information.

**OmniTQA** is a hybrid query processing framework that treats semantic (LLM-based) reasoning as a first-class query operator alongside classical relational operators. It translates natural language questions into executable **directed acyclic graphs (DAGs)** of atomic operators, optimizes them with cost-aware planning, and executes them through a dual-engine architecture.

### Key Features

- **Atomic Query Decomposition** — Decomposes natural language questions into fine-grained operator DAGs that mix relational operators (filter, join, aggregate, …) with semantic operators (LLM-based map, fuzzy filter, semantic join, text aggregation).
- **Cost-Aware Optimization** — Extends classical query optimization (selection pushdown, projection pruning, join reordering) with adaptive semantic deferral to minimize expensive LLM calls.
- **Dual-Engine Execution** — Routes each operator to either a relational database engine (SQLite) or an LLM reasoning module, with operator-aware batching for scalable execution.
- **Plan Diversification & Consolidation** — Generates multiple candidate plans to hedge against NL ambiguity, then consolidates results via majority voting, LLM-as-a-Judge, or user delegation.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      OmniTQA Pipeline                   │
│                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │ Pre-process   │→│   Planner    │→│   Executor     │  │
│  │              │  │              │  │               │  │
│  │ • Clean      │  │ • Decompose  │  │ • Text-to-SQL │  │
│  │ • Profile    │  │ • Optimize   │  │ • LLM Reasoner│  │
│  │ • Data Preview│  │ • Diversify  │  │ • Consolidate │  │
│  └──────────────┘  └──────────────┘  └───────────────┘  │
└─────────────────────────────────────────────────────────┘
```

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

The main entry point is the Jupyter notebook [`develop/omnitqa.ipynb`](develop/omnitqa.ipynb), which demonstrates all three approaches implemented in [`develop/tableqa_methods.py`](develop/tableqa_methods.py):

| Method | Description |
|---|---|
| **NL2SQL** | Converts the question to SQL via an LLM, then executes it on a SQLite database. |
| **Direct-LLM** | Sends the full table as Markdown directly to the LLM for end-to-end QA. |
| **OmniTQA** (`Hybrid_Plan_and_Execute`) | Plans a DAG of relational + semantic operators, optimizes it, and executes through the dual engine. |

Set your API key before running:

```bash
export OPENAI_API_KEY="your-key-here"
```

## Evaluation Benchmarks

OmniTQA is evaluated on a diverse suite of structured and semi-structured TQA benchmarks:

| Benchmark | Type |
|---|---|
| [WikiSQL](https://github.com/salesforce/WikiSQL) | Single-table, simple lookup |
| [WikiTableQuestions](https://github.com/ppasupat/WikiTableQuestions) | Single-table, compositional |
| [FeTaQA](https://github.com/Yale-LILY/FeTaQA) | Free-form answer generation |
| [HybridQA](https://github.com/wenhuchen/HybridQA) | Table + text hybrid QA |
| [TAT-QA](https://github.com/NExTplusplus/TAT-QA) | Financial numerical reasoning |
| RepairTQA (S1–S5, M1–M2) | Semi-structured multi-table reasoning |

## Technical Report

For full details on the system design, formal problem definition, operator algebra, optimization algorithms, and experimental results, see [`techrep.pdf`](techrep.pdf).

## Citation

```bibtex
@article{shahbazi2025omnitqa,
  title={OmniTQA: A Cost-Aware System for Hybrid Query Processing over Semi-Structured Data},
  author={Shahbazi, Nima and Maekawa, Seiji and Bhutani, Nikita and Hruschka, Estevam},
  journal={Proceedings of the VLDB Endowment},
  year={2025}
}
```

## License

This work is licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
