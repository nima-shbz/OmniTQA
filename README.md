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
| [RepairTQA](https://openreview.net/forum?id=QTgx2ThiAb) (S1–S5, M1–M2) | Semi-structured multi-table reasoning |

## Technical Report

For full details on the system design, formal problem definition, operator algebra, optimization algorithms, and experimental results, see [`techrep.pdf`](techrep.pdf).

## Citation

```bibtex
@article{shahbazi2026omnitqa,
  title={OmniTQA: A Cost-Aware System for Hybrid Query Processing over Semi-Structured Data},
  author={Shahbazi, Nima and Maekawa, Seiji and Bhutani, Nikita and Hruschka, Estevam},
  journal={arXiv preprint arXiv:2604.02444},
  year={2026}
}
```

## License

This work is licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

## Disclosure

Embedded in, or bundled with, this product are open source software (OSS) components, datasets and other third party components identified below. The license terms respectively governing the datasets and third-party components continue to govern those portions, and you agree to those license terms, which, when applicable, specifically limit any distribution. You may receive a copy of, distribute and/or modify any open source code for the OSS component under the terms of their respective licenses, which may be BSD 3 clause license and Apache 2.0 license. In the event of conflicts between Megagon Labs, Inc., license conditions and the Open Source Software license conditions, the Open Source Software conditions shall prevail with respect to the Open Source Software portions of the software. You agree not to, and are not permitted to, distribute actual datasets used with the OSS components listed below. You agree and are limited to distribute only links to datasets from known sources by listing them in the datasets overview table below. You are permitted to distribute derived datasets of data sets from known sources by including links to original dataset source in the datasets overview table below. You agree that any right to modify datasets originating from parties other than Megagon Labs, Inc. are governed by the respective third party's license conditions. All OSS components and datasets are distributed WITHOUT ANY WARRANTY, without even implied warranty such as for MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE, and without any liability to or claim against any Megagon Labs, Inc. entity other than as explicitly documented in this README document. You agree to cease using any part of the provided materials if you do not agree with the terms or the lack of any warranty herein. While Megagon Labs, Inc., makes commercially reasonable efforts to ensure that citations in this document are complete and accurate, errors may occur. If you see any error or omission, please help us improve this document by sending information to contact_oss@megagon.ai.
