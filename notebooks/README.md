# Project Notebook Index


Original project lessons across three learning days. Each notebook builds a runnable application through staged implementation, integration, adversarial/operational testing, and a concrete handoff artifact. Hosted calls remain opt-in; no source-repository files or datasets are included.


## Day 1 — Model interfaces and reliable outputs

- [Project 01 — Prompt Design for a Service Desk Triage Assistant](01_prompt_design_project.ipynb) — Turn fictional incoming requests into a safe, consistently formatted triage plan. Build a baseline, compare prompt versions, score results, and define a release gate.

- [Project 02 — Structured Extraction from Synthetic Work Orders](02_structured_extraction_project.ipynb) — Build a parser that turns short fictional work notes into validated records. Add schema checks, error paths, and deterministic tests before connecting a model.

- [Project 03 — Workflow Orchestration for Safe Ticket Routing](03_workflow_orchestration_project.ipynb) — Convert extraction output into an auditable multi-step workflow. Implement branches, retries, idempotency, and terminal outcomes as explicit state transitions.

- [Project 04 — Semantic Search for the Runbook Catalog](04_embedding_search_project.ipynb) — Build a small local semantic-search project, compare it with lexical matching, and define model-space lifecycle controls.


## Day 2 — Tool use, memory, and retrieval

- [Project 05 — A Bounded Tool-Using Service Desk Agent](05_tool_using_agent_project.ipynb) — Build a read-only research agent with a small tool catalog, strict argument validation, authorization checks, budgets, and deterministic termination.

- [Project 06 — Privacy-Aware Conversation Memory](06_conversation_memory_project.ipynb) — Build short-term conversation state and an explicit, fictional preference store. Add expiry, selective deletion, token-budget compaction, and privacy checks.

- [Project 07 — Grounded Runbook Question Answering](07_grounded_rag_project.ipynb) — Build one inspectable RAG pipeline from fictional source ingestion through retrieval, citation-preserving context, answer checks, and abstention.

- [Project 08 — Retrieval Evaluation and Ranking Experiments](08_retrieval_evaluation_project.ipynb) — Create a reliable offline benchmark, compute ranking metrics correctly per query, compare retrieval strategies, and prepare a LangSmith-ready evaluation record.


## Day 3 — Adaptation and production readiness

- [Project 09 — Preparing a Safe Supervised Adaptation Dataset](09_supervised_adaptation_project.ipynb) — Create a clean synthetic instruction dataset, prevent leakage, define a baseline, and plan a parameter-efficient fine-tuning experiment with explicit go/no-go criteria.

- [Project 10 — Local Model Serving and Provider Portability](10_local_model_serving_project.ipynb) — Design a portable inference client with health checks, deadlines, retries, and policy-aware fallback. Local calls remain optional and use fictional requests only.

- [Project 11 — Multimodal Retrieval from Synthetic Visual Evidence](11_multimodal_evidence_project.ipynb) — Build a provenance-aware index for fictional diagrams, combine OCR and captions with text evidence, and define a safe optional Groq vision call.

- [Project 12 — Tracing, Evaluation, and Production Readiness](12_observability_and_release_project.ipynb) — Operate the complete service desk assistant with privacy-aware traces, quality and latency indicators, canary decisions, deletion reconciliation, and an auditable release gate.

## Added multi-agent architecture projects

- [Project 13 — Agent-to-Agent Protocol Lab](13_agent_to_agent_protocol_lab.ipynb) — Model discoverable agent capabilities, structured message envelopes, task state, and a deterministic client-server handoff.

- [Project 14 — LLM-Free Supervisor Routing](14_supervisor_routing_project.ipynb) — Route requests across research, plotting, and coding workers with explicit policies, bounded delegation, and fallback behavior.

- [Project 15 — Peer Agent Network](15_peer_agent_network_project.ipynb) — Build a directed peer network with role-specific worker nodes and a terminal coordinator.

- [Project 16 — Hierarchical Team Coordination](16_hierarchical_team_coordination_project.ipynb) — Compose nested research and writing teams behind a top-level supervisor, with local-only artifacts and synthetic prompts.
