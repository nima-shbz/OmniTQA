# OmniTQA

**OmniTQA: A Cost-Aware System for Hybrid Query Processing over Semi-Structured Data**

## Overview

OmniTQA is a hybrid query processing framework that operates over both structured and semi-structured tabular data. It treats semantic reasoning as a first-class query operator, integrating LLM-based semantic operations with classical relational operators into an executable directed acyclic graph (DAG).

Key features:
- **Atomic query decomposition**: Translates natural language queries into fine-grained operator DAGs combining relational and semantic operators.
- **Cost-aware optimization**: Extends classical query optimization with data-aware planning, using operator reordering to minimize semantic (LLM) workload.
- **Dual-engine execution**: Dynamically routes tasks between a relational database and an LLM module with operator-aware batching for efficient scaling.

## Technical Report

See [techrep.pdf](techrep.pdf) for full details.

## Authors

Nima Shahbazi, Seiji Maekawa, Nikita Bhutani, Estevam Hruschka — Megagon Labs
