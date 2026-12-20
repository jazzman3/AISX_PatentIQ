# AISX PatentIQ
**Enterprise Agentic AI Patent Intelligence & Document Processing Platform**

Portfolio reference implementation for Halvik/USPTO AI/ML engineering requirements. Uses synthetic/public data, not USPTO internal systems. Production-oriented source with a tested local vertical slice and optional cloud/GPU integrations; not a certified or fully deployed production service.

## Quick start (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m patentiq.cli ingest
python -m patentiq.cli evaluate
$editor = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
$reviewer = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
$env:PATENTIQ_TOKENS = (@{ $editor = @{tenant='demo';sub='alice';role='editor'}; $reviewer = @{tenant='demo';sub='bob';role='reviewer'} } | ConvertTo-Json -Compress -Depth 5)
$editor
uvicorn patentiq.api:create_app --factory --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 and enter editor token, or http://127.0.0.1:8000/docs for interactive API. Never commit credentials. Example query `thermal sensor`. Draft requires independent review. Use reviewer token for GET `/v1/reviews` and POST `/v1/reviews/{review_id}` with `{"approve":true}`. Tokens are local operator configuration, not user registration.

## Data ingestion
`python -m patentiq.cli ingest data/patents.json` seeds two synthetic patents. JSON accepts objects or list of objects; CSV headers `id,title,body,classification`. JSON optional `inventors`, `technologies`, `citations` arrays. PDF/XML require explicit `--classification public` or `--classification synthetic`; IDs derive from file stems. CLI is trusted operator access and targets tenant `demo`. API allows authenticated editors to ingest normalized documents. Ingest replaces same ID and reindexes chunks. Back up the DB first; no restricted data.

## Bedrock integration
Install AWS CLI independently if needed, authenticate using approved short-lived AWS credentials (e.g. `aws sso login --profile your-profile`), use workload roles for deployed services. Set `AWS_PROFILE`, `AWS_REGION`, `PATENTIQ_PROVIDER=bedrock`, `BEDROCK_MODEL_ID` (approved Converse-capable model ID or inference profile), optional `BEDROCK_EMBED_MODEL` (default Titan v2), optional `BEDROCK_GUARDRAIL_ID` and `BEDROCK_GUARDRAIL_VERSION` together. IAM example in infra is a template requiring edits; inference profiles may require additional region/model ARN permissions. Review costs and region/model access before use. Reingest into a new index DB using the same provider, then start API. Never silently mix embedding spaces. Bedrock API errors propagate instead of switching to another provider. Live AWS calls not run in build environment.

## Agent and MCP
`pip install -r requirements-agent.txt`; set `PATENTIQ_LANGGRAPH=1` for graph execution. The default workflow runs identical steps without LangGraph. Set `PATENTIQ_MCP_PRINCIPAL` to JSON `{"tenant":"demo","sub":"mcp-reader","role":"reader"}`. Run `python -m patentiq.mcp_client` to start stdio server and call search. MCP is a trusted local process; operator env identity is not an internet authentication protocol. Live SDK integration requires validation.

## ML lifecycle (separate Linux CUDA environment)
Install `training/requirements.txt` in dedicated environment with compatible GPU drivers; ensure approved model license and pinned revision. Prepare toy data (not representative for accuracy):
```bash
python training/prepare.py data/sft.jsonl artifacts/sft --method sft
python training/prepare.py data/dpo.jsonl artifacts/dpo --method dpo
python training/train.py --method sft --model HuggingFaceTB/SmolLM2-135M --train artifacts/sft/train.jsonl --eval artifacts/sft/eval.jsonl --output artifacts/sft-model
# DPO using an approved base or separately merged SFT checkpoint
python training/train.py --method dpo --model HuggingFaceTB/SmolLM2-135M --train artifacts/dpo/train.jsonl --eval artifacts/dpo/eval.jsonl --output artifacts/dpo-model
```
Add `--qlora` for 4-bit frozen base; use `torchrun --nproc_per_node=2 training/train.py ...` for DDP; add `--fsdp` for FSDP. FSDP auto-wrap/checkpoint configuration may require model-specific adjustments. BF16-capable GPUs expected. No GPU jobs executed here. Do not publish model weights without approval. `training/benchmark.py MODEL --bits 4` compares actual latency and memory on CUDA; run 8/16 similarly and compare quality using representative datasets. `training/classifier.py` is a small supervised TF-IDF baseline (requires scikit-learn).

For self-hosted inference deploy a reviewed merged checkpoint or compatible adapter with vLLM using private endpoint and API key; set `PATENTIQ_PROVIDER=vllm`, `VLLM_URL` (OpenAI-compatible base URL ending /v1), `VLLM_MODEL`, `VLLM_API_KEY`; local embeddings used in this mode. Use `training/register.py` with `MLFLOW_TRACKING_URI` to record candidate artifacts/metrics. Manual promotion only. GPU scripts and MLflow integration are not runtime-tested.

## Deployment
`docker compose up --build` after setting PATENTIQ_TOKENS in shell. `docker compose exec api python -m patentiq.cli ingest` loads fixtures into persistent state. Loopback-only deployment. GitHub Actions runs local tests, smoke evaluation and container build; cloud deployment requires approved identity, private networking and security gates. Docker build not executed locally here. For actual AWS deployment see docs/ARCHITECTURE.md; no Terraform stack provisioned. 

## Evaluation and engineering workflow
`python -m pytest -q` tests tenant isolation, role permissions, reviews, citation IDs, ingestion, parsing and mocked Bedrock. `python -m patentiq.cli evaluate` reports Recall@5 and MRR for 2 synthetic retrieval cases; not a quality benchmark. `python -m patentiq.coding_harness .` generates Git diff/status review report. Add `--execute-tests` only in authorized sandbox. Dashboard uses semantic HTML, labels, keyboard focus and status announcements; independent accessibility audit required.

## Documentation
- docs/ARCHITECTURE.md: design, threat model, production gaps
- docs/VERIFICATION.md: actual local verification and remaining integration work
- infra/bedrock-policy.example.json: least-privilege IAM starting point

## References
- https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html
- https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base-supported.html
- https://huggingface.co/docs/trl/peft_integration
- https://huggingface.co/docs/trl/en/dpo_trainer
- https://www.section508.gov/
