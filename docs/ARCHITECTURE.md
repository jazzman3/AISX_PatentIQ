# Architecture and production boundary

```mermaid
flowchart TD
 U[Accessible dashboard / API clients] --> A[FastAPI identity and tenant authorization]
 M[MCP stdio reader] --> S[Scoped retrieval service]
 A --> I[Validated ingestion]
 I --> E[Embedding provider]
 E --> D[(SQLite patent and chunk index)]
 A --> S
 S --> D
 S --> G[LangGraph retrieve / generate / validate]
 G --> B[Bedrock Converse or vLLM]
 G --> R[Pending review queue]
 R --> H[Independent human reviewer]
 A --> L[Audit records]
 T[Offline labeled dataset] --> F[SFT / DPO / LoRA / QLoRA]
 F --> V[Evaluation and benchmark]
 V --> C[MLflow candidate artifact]
 C -. approved deployment .-> B
```

Local architecture uses one application instance, SQLite WAL, exact vector scan, hash-token embedding and extractive answers. Real semantic embedding uses Titan V2 with 512 dimensions; reingest on embedding model change. Ranking combines cosine similarity and lexical overlap, not a learned cross-encoder. The graph is a tenant-filtered edge list, not a graph database. LangGraph is an optional explicit workflow; it does not autonomously execute arbitrary tools. The MCP server uses a fixed operator-controlled identity and has no remote transport or write tools. All drafts are visible to the requesting user but never automatically filed or transmitted. Citation ID checks do not prove factual entailment.

## Threat model and release controls
- Use only independently reviewed public or synthetic inputs. Classification labels are attestations, not DLP. PDF extraction lacks OCR; XML is generic, not a USPTO schema parser. Limit file sizes and isolate parsers for hostile inputs.
- API bearer token mapping is a local reference implementation; secrets are supplied by environment. Before external deployment replace with approved OIDC/JWT validation, identity lifecycle, short-lived tokens, TLS and rate limits. Do not expose demo ports publicly. No identity is accepted from request payloads.
- Tenant IDs scope SQL queries; role restricts writes and review; reviewer cannot approve their own draft. Audit records are mutable by database operators. Export to append-only protected central audit system; enforce retention and encryption. Add request IDs and redaction; never log unpublished patent content.
- Treat retrieved content as untrusted. Bedrock guardrail optional; enforce approved guardrails and model access policy at deployment. Citation validation only checks IDs. Test semantic grounding and adversarial instructions; require human review of conclusions. No autonomous patentability or legal decisions.
- Single-node SQLite is not HA. For enterprise scale migrate to PostgreSQL/pgvector or approved OpenSearch, object storage with KMS, managed graph database as needed, private subnets/endpoints, backup/restore drills, queues, workload identity and load tests. Implement observability, alerting, DLP, SBOM, signed images, dependency lock and vulnerability scans. Obtain applicable authorization to operate; no FedRAMP, FISMA, Section 508 or USPTO approval is claimed.
- Training uses synthetic tiny fixtures for smoke tests only. Expand with reviewed labels, family-level train/eval split, provenance, contamination checks, safety and subgroup evaluation. GPU dependencies require a validated CUDA environment and compatible model. Do not send restricted data to third-party services.
- Coding harness is review-only; tests execute repository code, so run inside externally enforced disposable sandbox with no secrets/network. No automated code generation, patch application or commits. Integrate approved coding agent only after sandbox and policy review.
