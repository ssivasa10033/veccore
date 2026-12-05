#!/usr/bin/env python3
"""Zero-dependency VecCore example: Local keyword-style document retrieval with ACL bitmasks.

This is the retrieval half of a RAG pipeline only: there is no language model and no
generation step. Embeddings are hashed character trigrams and word tokens, so matches
are lexical rather than semantic; swap in a real sentence-embedding model for that.

Uses deterministic stdlib-only signed character-trigram + word-token feature hashing
(128-D float32 embeddings) paired with 64-bit `uint64_t` ACL/scope pre-filtering inside
VecCore's C11 engine—requiring zero ML model downloads or external Python packages.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from veccore import Metric, VecStore  # noqa: E402

EMBED_DIM = 128

ACL_FLAGS: dict[str, int] = {
    "PUBLIC": 0,
    "INTERNAL": 1,
    "DOCS": 2,
    "API": 3,
    "RUNBOOK": 4,
    "SECURITY": 5,
    "BILLING": 6,
    "DEPRECATED": 60,  # High 64-bit flag
}

DOCUMENTS: list[dict[str, Any]] = [
    {
        "id": "api-auth-tokens",
        "title": "API Authentication & Token Rotation Guide",
        "text": "Rotate bearer API authentication tokens every 90 days via POST /v2/auth/tokens/rotate. Rate limits apply per token scope.",
        "tags": ["PUBLIC", "DOCS", "API", "SECURITY"],
    },
    {
        "id": "api-rate-limits",
        "title": "API Rate Limits & Retry Backoff",
        "text": "Public REST API endpoints enforce 600 requests per minute per API key. Handle HTTP 429 rate limit responses with exponential backoff.",
        "tags": ["PUBLIC", "DOCS", "API"],
    },
    {
        "id": "api-v1-legacy-auth",
        "title": "[Legacy v1] Static Query-Param API Auth",
        "text": "Legacy v1 API authentication passed static secret tokens in URL query parameters without rotation or rate limit headers.",
        "tags": ["PUBLIC", "DOCS", "API", "DEPRECATED"],
    },
    {
        "id": "api-webhooks",
        "title": "Verifying Signed Webhook Payloads",
        "text": "Validate HMAC-SHA256 webhook signatures using the X-Signature header and reject timestamps older than five minutes.",
        "tags": ["PUBLIC", "DOCS", "API", "SECURITY"],
    },
    {
        "id": "api-pagination",
        "title": "Cursor Pagination for High-Volume Queries",
        "text": "Use opaque cursor tokens instead of offset pagination for consistent low-latency API list traversal.",
        "tags": ["PUBLIC", "DOCS", "API"],
    },
    {
        "id": "docs-quickstart",
        "title": "Quickstart: Indexing Vectors in .vbin Format",
        "text": "Compile JSON embeddings into compact binary .vbin files and load them directly into contiguous memory for fast similarity search.",
        "tags": ["PUBLIC", "DOCS"],
    },
    {
        "id": "docs-bitmask-filtering",
        "title": "64-Bit Bitmask Pre-Filtering Reference",
        "text": "Pack tenant ACL roles, document visibility, and deprecation flags into uint64 bitmasks to filter candidates before float math.",
        "tags": ["PUBLIC", "DOCS", "API"],
    },
    {
        "id": "billing-usage-tiers",
        "title": "Usage-Based Billing & Quota Alerts",
        "text": "Configure monthly invoice alerts and query quota limits in the workspace billing dashboard.",
        "tags": ["PUBLIC", "DOCS", "BILLING"],
    },
    {
        "id": "runbook-token-leak",
        "title": "[SRE Runbook] Emergency API Token Revocation",
        "text": "Internal security incident procedure: revoke compromised API authentication tokens immediately, flush edge rate limit caches, and audit access logs.",
        "tags": ["INTERNAL", "RUNBOOK", "SECURITY", "API"],
    },
    {
        "id": "runbook-db-failover",
        "title": "[SRE Runbook] Primary Replica Failover",
        "text": "Internal database failover checklist: verify replication lag, promote standby replica, and re-point connection poolers.",
        "tags": ["INTERNAL", "RUNBOOK"],
    },
    {
        "id": "runbook-oom-triage",
        "title": "[SRE Runbook] Investigating Native Memory Spikes",
        "text": "Capture heap profiles under AddressSanitizer and Valgrind Memcheck to isolate leaked buffers in native C extensions.",
        "tags": ["INTERNAL", "RUNBOOK"],
    },
    {
        "id": "security-rbac",
        "title": "Role-Based Access Control Matrix",
        "text": "Internal IAM role policies mapping service accounts, API scopes, and production audit log permissions.",
        "tags": ["INTERNAL", "DOCS", "SECURITY"],
    },
]

_WORD_RE = re.compile(r"[a-z0-9]+")


def embed_text(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Deterministic zero-dependency 128-D signed feature-hashing text embedding."""
    vec = [0.0] * dim
    tokens = _WORD_RE.findall(text.lower())

    def _add_feature(feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    for tok in tokens:
        _add_feature(f"w:{tok}", 2.0)
        padded = f"^{tok}$"
        for i in range(len(padded) - 2):
            _add_feature(f"g:{padded[i : i + 3]}", 0.5)

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        inv = 1.0 / norm
        vec = [v * inv for v in vec]
    return vec


def pack_mask(tags: list[str]) -> int:
    mask = 0
    for tag in tags:
        key = tag.strip().upper()
        if not key:
            continue
        if key not in ACL_FLAGS:
            raise SystemExit(f"Unknown ACL flag {key!r}. Valid: {', '.join(ACL_FLAGS)}")
        mask |= 1 << ACL_FLAGS[key]
    return mask


def run_query(
    store: VecStore,
    query: str,
    require_tags: list[str],
    exclude_tags: list[str],
    top_k: int,
) -> None:
    req_mask = pack_mask(require_tags)
    exc_mask = pack_mask(exclude_tags)
    q_vec = embed_text(query)

    t0 = time.perf_counter_ns()
    hits = store.search(
        q_vec,
        top_k=top_k,
        metric=Metric.COSINE,
        required_mask=req_mask,
        excluded_mask=exc_mask,
    )
    elapsed_us = (time.perf_counter_ns() - t0) / 1000.0

    print(f"Query  : {query!r}")
    print(
        f"ACL    : require=[{', '.join(require_tags) or 'NONE'}] (0x{req_mask:x}) | "
        f"exclude=[{', '.join(exclude_tags) or 'NONE'}] (0x{exc_mask:x})"
    )
    print(f"Latency: {elapsed_us:.1f} us ({elapsed_us / 1000.0:.4f} ms) across {store.count} docs ({EMBED_DIM}D)\n")
    for rank, hit in enumerate(hits, start=1):
        doc = DOCUMENTS[hit.id]
        print(f"  #{rank} [{hit.score:.4f}] {doc['title']} ({doc['id']})")
        print(f"       Tags: {', '.join(doc['tags'])}")
        print(f"       Text: {doc['text']}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local zero-dependency document search with ACL bitmasks.")
    parser.add_argument(
        "--query",
        default="how to rotate api authentication token and handle rate limits",
        help="Natural-language search query",
    )
    parser.add_argument("--require", default="PUBLIC,API", help="Required ACL/scope tags")
    parser.add_argument("--exclude", default="DEPRECATED", help="Excluded ACL/scope tags")
    parser.add_argument("--top-k", type=int, default=3, help="Top-K documents to retrieve")
    parser.add_argument(
        "--single",
        action="store_true",
        help="Run only the CLI-specified query instead of showing both Public & Internal ACL views.",
    )
    args = parser.parse_args(argv)

    req_tags = [t.strip().upper() for t in args.require.split(",") if t.strip()]
    exc_tags = [t.strip().upper() for t in args.exclude.split(",") if t.strip()]

    with VecStore(dim=EMBED_DIM, capacity=len(DOCUMENTS)) as store:
        for doc in DOCUMENTS:
            vec = embed_text(f"{doc['title']} {doc['text']}")
            store.add(vec, bitmask=pack_mask(doc["tags"]))

        print("=== View 1: Caller-Scoped Retrieval ===")
        run_query(store, args.query, req_tags, exc_tags, args.top_k)

        if not args.single:
            print("=== View 2: Internal SRE Runbook Scope (Same Query, Different Bitmask) ===")
            run_query(store, args.query, ["INTERNAL", "RUNBOOK"], ["DEPRECATED"], args.top_k)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
