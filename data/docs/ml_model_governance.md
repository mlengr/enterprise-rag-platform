---
title: Machine Learning Model Governance
department: engineering
access: internal
---
# Machine Learning Model Governance

## Model registry
Every production model must be registered in the MLflow model registry with its training dataset version, evaluation metrics, and an owner. Models move through the Staging stage before they can be promoted to Production.

## Promotion criteria
A candidate model can be promoted only if it beats the current production model on the primary offline metric and passes the fairness checks. Promotion requires approval from a second ML engineer.

## Monitoring
Production models are monitored for data drift using the population stability index. A PSI above 0.2 on any top-10 feature triggers an alert to the owning team. Models must be retrained at least every 6 months.

## LLM applications
Applications built on large language models must log prompts, responses, token usage, and latency. Retrieval-augmented applications must be evaluated on a golden question set before every release.
