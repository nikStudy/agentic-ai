# Agentic AI Engineering Workshop

An original, three-day project curriculum for building reliable AI applications. The lessons follow a fictional service-desk assistant from prompt design through structured output, workflows, embeddings, agents, memory, RAG, evaluation, adaptation, local serving, multimodal evidence, and production tracing.

The curriculum uses new synthetic examples and does not include source-repository notebooks, documents, or datasets. No real people, contact details, credentials, or private company data are present in the fixtures.

## Learning path

See [`notebooks/README.md`](notebooks/README.md) for the 12 core project notebooks and 4 added multi-agent architecture labs. Each notebook is a standalone project: define a product contract, implement connected stages, run an end-to-end integration, test failure and adversarial paths, measure results, and produce an acceptance-checked handoff artifact. The curriculum tests every core notebook in order without network access.

## Run locally

```bash
python3 tools/build_curriculum.py
python3 -m unittest discover -s tests -v
```

Open notebooks in Jupyter and run each lesson in order. Core exercises use Python's standard library and fictional local fixtures.

## Optional hosted integrations

Groq generation, Tavily search, and LangSmith tracing are available in `examples/provider_adapters.py`. Hosted requests are disabled by default. To opt in, export the provider keys from `.env.example` and set `RUN_HOSTED_CALLS=true`. The local model lesson has a separate `RUN_LOCAL_MODEL=true` switch for a local Ollama endpoint. Only synthetic prompts are included in the examples.

The multimodal fixture contains descriptions and OCR rather than image files. Set `APPROVED_IMAGE_URL` to an approved synthetic image to exercise the optional vision call.

## Repository map

- `notebooks/` — original project-based lessons.
- `data/` — fictional knowledge, evaluation cases, and visual evidence descriptions.
- `examples/` — optional provider adapters.
- `tools/build_curriculum.py` — deterministic notebook generator.
- `tests/` — curriculum structure and ordered execution checks.
