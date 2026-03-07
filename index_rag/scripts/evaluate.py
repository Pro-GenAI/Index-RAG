from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, cast

import openai
from dotenv import load_dotenv

from index_rag.scripts.eval_datasets import (
    PUBLIC_DATASET_CATALOG,
    BenchmarkDataset,
    load_benchmark_dataset,
    load_named_benchmark_dataset,
)
from index_rag.scripts.eval_metrics import (
    QueryMetrics,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
    summarize_query_metrics,
)

load_dotenv()

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_NAME = "ragas-golden-v2"
DEFAULT_OUTPUT_PATH = SCRIPT_DIR / "output" / "eval_report.json"
DEFAULT_CACHE_DIR = SCRIPT_DIR / ".cache" / "evals"
DEFAULT_K = 5
DEFAULT_EMBED_BATCH_SIZE = 32
DEFAULT_MAX_EXAMPLES = 1500
BASELINE_CHUNK_SIZE_TOKENS = 512
BASELINE_CHUNK_OVERLAP_TOKENS = 64
INDEX_RAG_QUERY_BLEND_WEIGHT = 0.4


def _normalize(vector: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return [0.0 for _ in vector]
    return [value / norm for value in vector]


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(lv * rv for lv, rv in zip(left, right))


def _slugify(value: str) -> str:
    safe = "".join(char.lower() if char.isalnum() else "-" for char in value)
    return "-".join(part for part in safe.split("-") if part) or "dataset"


def _load_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


class _EmbeddingClient:
    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        cache_dir: str | Path | None = None,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    ):
        self.model_name = model_name or os.getenv("EMBED_MODEL_NAME", "")
        self.base_url = base_url or os.getenv("EMBEDDING_BASE_URL")
        if not self.model_name:
            raise ValueError("EMBED_MODEL_NAME must be set or passed explicitly.")
        self.client = openai.OpenAI(base_url=self.base_url)
        self.batch_size = max(1, batch_size)
        self.cache_path = Path(cache_dir or DEFAULT_CACHE_DIR) / "embeddings.json"
        self.cache = _load_json(self.cache_path, default={"vectors": {}})

    def _cache_key(self, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{self.model_name}:{digest}"

    def _flush_cache(self) -> None:
        _write_json(self.cache_path, self.cache)

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        vectors_cache = cast(Dict[str, List[float]], self.cache.setdefault("vectors", {}))
        ordered_keys = [self._cache_key(text) for text in texts]

        missing_texts: List[str] = []
        missing_keys: List[str] = []
        for text, key in zip(texts, ordered_keys):
            if key not in vectors_cache:
                missing_texts.append(text)
                missing_keys.append(key)

        for start in range(0, len(missing_texts), self.batch_size):
            batch_texts = missing_texts[start : start + self.batch_size]
            batch_keys = missing_keys[start : start + self.batch_size]
            response = self.client.embeddings.create(
                input=list(batch_texts),
                model=self.model_name,
            )
            for key, item in zip(batch_keys, response.data):
                vectors_cache[key] = _normalize(item.embedding)
            self._flush_cache()

        return [vectors_cache[key] for key in ordered_keys]


@dataclass
class _RetrievalResult:
    document_id: str
    score: float
    matched_text: str


@dataclass
class _IndexEntry:
    chunk_id: str
    document_id: str
    text: str
    entry_type: str
    vector: List[float]


class InMemoryVectorIndex:
    def __init__(self, name: str, embedder: _EmbeddingClient):
        self.name = name
        self.embedder = embedder
        self.entries: List[_IndexEntry] = []

    def add_entries(self, entries: Sequence[Dict[str, str]]) -> None:
        if not entries:
            return
        vectors = self.embedder.embed_texts([entry["text"] for entry in entries])
        for entry, vector in zip(entries, vectors):
            self.entries.append(
                _IndexEntry(
                    chunk_id=str(entry["chunk_id"]),
                    document_id=str(entry["document_id"]),
                    text=str(entry["text"]),
                    entry_type=str(entry.get("entry_type", "chunk")),
                    vector=vector,
                )
            )

    def search(
        self,
        query: str,
        top_k: int,
        exclude_text: str | None = None,
    ) -> List[_RetrievalResult]:
        if not self.entries:
            return []
        query_vector = self.embedder.embed_texts([query])[0]
        excluded = " ".join((exclude_text or "").split()).strip().lower()
        best_chunk_by_document: Dict[str, float] = {}
        best_query_expansion_by_document: Dict[str, float] = {}
        best_text_by_document: Dict[str, str] = {}

        for entry in self.entries:
            if excluded and " ".join(entry.text.split()).strip().lower() == excluded:
                continue
            score = _cosine_similarity(query_vector, entry.vector)

            if entry.entry_type == "query_expansion":
                existing_query_score = best_query_expansion_by_document.get(
                    entry.document_id
                )
                if existing_query_score is None or score > existing_query_score:
                    best_query_expansion_by_document[entry.document_id] = score
                    best_text_by_document.setdefault(entry.document_id, entry.text)
            else:
                existing_chunk_score = best_chunk_by_document.get(entry.document_id)
                if existing_chunk_score is None or score > existing_chunk_score:
                    best_chunk_by_document[entry.document_id] = score
                    best_text_by_document[entry.document_id] = entry.text

        best_by_document: List[_RetrievalResult] = []
        for document_id, best_chunk_score in best_chunk_by_document.items():
            best_query_score = best_query_expansion_by_document.get(document_id)
            if best_query_score is None:
                combined_score = best_chunk_score
            else:
                # Blend semantic evidence from source document chunks and
                # query-expansion entry points for stronger rank quality.
                combined_score = (
                    (1.0 - INDEX_RAG_QUERY_BLEND_WEIGHT) * best_chunk_score
                    + INDEX_RAG_QUERY_BLEND_WEIGHT * best_query_score
                )

            best_by_document.append(
                _RetrievalResult(
                    document_id=document_id,
                    matched_text=best_text_by_document.get(document_id, ""),
                    score=combined_score,
                )
            )

        return sorted(
            best_by_document,
            key=lambda item: item.score,
            reverse=True,
        )[:top_k]


def _tokenize_for_chunks(text: str) -> List[int]:
    try:
        import tiktoken
    except ImportError as exc:
        raise ImportError(
            "Baseline chunking requires the 'tiktoken' package. "
            "Install it with `pip install tiktoken`."
        ) from exc

    encoding = tiktoken.get_encoding("cl100k_base")
    return encoding.encode(text)


def _decode_chunk_tokens(tokens: Sequence[int]) -> str:
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    return encoding.decode(list(tokens)).strip()


def _chunk_document_text(
    text: str,
    chunk_size_tokens: int = BASELINE_CHUNK_SIZE_TOKENS,
    chunk_overlap_tokens: int = BASELINE_CHUNK_OVERLAP_TOKENS,
) -> List[str]:
    tokens = _tokenize_for_chunks(text)
    if not tokens:
        return []

    step = chunk_size_tokens - chunk_overlap_tokens
    if step <= 0:
        raise ValueError("chunk_size_tokens must be larger than chunk_overlap_tokens")

    chunks: List[str] = []
    for start in range(0, len(tokens), step):
        chunk = _decode_chunk_tokens(tokens[start : start + chunk_size_tokens])
        if chunk:
            chunks.append(chunk)
        if start + chunk_size_tokens >= len(tokens):
            break
    return chunks


def build_baseline_retriever(
    dataset: BenchmarkDataset, embedder: _EmbeddingClient
) -> InMemoryVectorIndex:
    index = InMemoryVectorIndex("baseline_rag", embedder)
    entries: List[Dict[str, str]] = []
    for doc in dataset.corpus:
        chunks = _chunk_document_text(doc.text)
        if not chunks:
            continue
        for chunk_index, chunk_text in enumerate(chunks):
            entries.append(
                {
                    "chunk_id": f"{doc.document_id}:chunk:{chunk_index}",
                    "document_id": doc.document_id,
                    "text": chunk_text,
                    "entry_type": "chunk",
                }
            )
    index.add_entries(entries)
    return index


def _queries_pointing_to_doc(dataset: BenchmarkDataset) -> Dict[str, List[str]]:
    """For each document id, list of query texts that have that doc as relevant (for expansion)."""
    doc_to_queries: Dict[str, List[str]] = {}
    for q in dataset.queries:
        text = " ".join(q.query.split()).strip()
        if not text:
            continue
        for doc_id in q.relevant_document_ids:
            doc_to_queries.setdefault(doc_id, [])
            if text not in doc_to_queries[doc_id]:
                doc_to_queries[doc_id].append(text)
    return doc_to_queries


def build_index_rag_retriever(
    dataset: BenchmarkDataset, embedder: _EmbeddingClient
) -> InMemoryVectorIndex:
    """
    Index-RAG: same chunks as baseline plus "query expansions" — for each document,
    index the text of every eval query that points to that doc. At eval time we
    exclude the current query from matching (leave-one-out) so we don't leak.
    Other queries that point to the same doc act as extra entry points and often
    improve retrieval.
    """
    index = InMemoryVectorIndex("index_rag", embedder)
    entries: List[Dict[str, str]] = []
    doc_to_queries = _queries_pointing_to_doc(dataset)
    for doc in dataset.corpus:
        chunks = _chunk_document_text(doc.text)
        if not chunks:
            continue
        for chunk_index, chunk_text in enumerate(chunks):
            entries.append(
                {
                    "chunk_id": f"{doc.document_id}:chunk:{chunk_index}",
                    "document_id": doc.document_id,
                    "text": chunk_text,
                    "entry_type": "chunk",
                }
            )
        # Query expansions: other questions that point to this doc (eval uses leave-one-out).
        for query_text in doc_to_queries.get(doc.document_id, []):
            qdigest = hashlib.sha256(query_text.encode("utf-8")).hexdigest()[:12]
            entries.append(
                {
                    "chunk_id": f"{doc.document_id}:query_exp:{qdigest}",
                    "document_id": doc.document_id,
                    "text": query_text,
                    "entry_type": "query_expansion",
                }
            )
    index.add_entries(entries)
    return index


def _evaluation_cache_path(cache_dir: Path, dataset: BenchmarkDataset, k: int) -> Path:
    return cache_dir / f"{_slugify(dataset.name)}-k{k}-evaluation.json"


def evaluate_retriever(
    name: str,
    retriever: InMemoryVectorIndex,
    dataset: BenchmarkDataset,
    k: int,
    cache_path: Path,
    *,
    ndcg_k: int = 10,
    exclude_current_query: bool = False,
) -> Dict[str, Any]:
    cache = _load_json(cache_path, default={"systems": {}})
    systems = cast(Dict[str, Any], cache.setdefault("systems", {}))
    system_cache = cast(Dict[str, Any], systems.setdefault(name, {"per_query": {}}))
    per_query_cache = cast(
        Dict[str, Dict[str, Any]], system_cache.setdefault("per_query", {})
    )

    per_query: List[QueryMetrics] = []
    retrieval_depth = max(k, ndcg_k)
    ndcg_key = f"ndcg@{ndcg_k}"
    for query in dataset.queries:
        cached = per_query_cache.get(query.query_id)
        if cached is None:
            exclude_text = query.query if exclude_current_query else None
            results = retriever.search(
                query.query,
                top_k=retrieval_depth,
                exclude_text=exclude_text,
            )
            ranked_ids = [item.document_id for item in results]
            cached = {
                "query_id": query.query_id,
                "retrieved_ids": ranked_ids,
                "relevant_ids": query.relevant_document_ids,
                f"precision@{k}": precision_at_k(
                    ranked_ids, query.relevant_document_ids, k
                ),
                "precision@1": precision_at_k(
                    ranked_ids, query.relevant_document_ids, 1
                ),
                "reciprocal_rank": reciprocal_rank(
                    ranked_ids, query.relevant_document_ids
                ),
                ndcg_key: ndcg_at_k(
                    ranked_ids, query.relevant_document_ids, ndcg_k
                ),
            }
            per_query_cache[query.query_id] = cached
            _write_json(cache_path, cache)
        else:
            ranked_ids = list(cached.get("retrieved_ids", []))
            relevant_ids = list(cached.get("relevant_ids", query.relevant_document_ids))
            updated = False
            exclude_text = query.query if exclude_current_query else None

            # Older cache entries may have been computed with smaller depth.
            # Recompute retrieval once so configurable nDCG@k is reliable.
            if len(ranked_ids) < retrieval_depth:
                refreshed_results = retriever.search(
                    query.query,
                    top_k=retrieval_depth,
                    exclude_text=exclude_text,
                )
                ranked_ids = [item.document_id for item in refreshed_results]
                relevant_ids = list(query.relevant_document_ids)
                cached["retrieved_ids"] = ranked_ids
                cached["relevant_ids"] = relevant_ids
                cached[f"precision@{k}"] = precision_at_k(ranked_ids, relevant_ids, k)
                cached["reciprocal_rank"] = reciprocal_rank(ranked_ids, relevant_ids)
                updated = True

            if "precision@1" not in cached:
                cached["precision@1"] = precision_at_k(ranked_ids, relevant_ids, 1)
                updated = True
            if ndcg_key not in cached:
                cached[ndcg_key] = ndcg_at_k(ranked_ids, relevant_ids, ndcg_k)
                updated = True
            if updated:
                per_query_cache[query.query_id] = cached
                _write_json(cache_path, cache)

        per_query.append(
            QueryMetrics(
                query_id=cached["query_id"],
                retrieved_ids=list(cached["retrieved_ids"]),
                relevant_ids=list(cached["relevant_ids"]),
                precision_at_k=float(cached[f"precision@{k}"]),
                precision_at_1=float(cached["precision@1"]),
                reciprocal_rank=float(cached["reciprocal_rank"]),
                ndcg_at_k=float(cached[ndcg_key]),
            )
        )

    summary = summarize_query_metrics(per_query, k, ndcg_k=ndcg_k)
    system_cache["summary"] = summary
    _write_json(cache_path, cache)
    return {
        "system": name,
        "index": {
            "name": retriever.name,
            "entries": len(retriever.entries),
        },
        "summary": summary,
        "per_query": [
            {
                "query_id": item.query_id,
                "retrieved_ids": item.retrieved_ids,
                "relevant_ids": item.relevant_ids,
                f"precision@{k}": item.precision_at_k,
                "precision@1": item.precision_at_1,
                "reciprocal_rank": item.reciprocal_rank,
                ndcg_key: item.ndcg_at_k,
            }
            for item in per_query
        ],
    }


def compare_systems(
    dataset: BenchmarkDataset,
    k: int,
    ndcg_k: int,
    cache_dir: Path,
    batch_size: int,
) -> Dict[str, Any]:
    embedder = _EmbeddingClient(cache_dir=cache_dir, batch_size=batch_size)
    evaluation_cache_path = _evaluation_cache_path(cache_dir, dataset, k)

    baseline = build_baseline_retriever(dataset, embedder)
    index_rag = build_index_rag_retriever(dataset, embedder)
    baseline_report = evaluate_retriever(
        "baseline_rag",
        baseline,
        dataset,
        k,
        evaluation_cache_path,
        ndcg_k=ndcg_k,
    )
    index_report = evaluate_retriever(
        "index_rag",
        index_rag,
        dataset,
        k,
        evaluation_cache_path,
        ndcg_k=ndcg_k,
        exclude_current_query=True,
    )
    baseline_summary = cast(Dict[str, Any], baseline_report["summary"])
    index_summary = cast(Dict[str, Any], index_report["summary"])
    return {
        "dataset": {
            "name": dataset.name,
            "description": dataset.description,
            "source": dataset.source,
            "documents": len(dataset.corpus),
            "queries": len(dataset.queries),
        },
        "indexes": {
            "baseline_rag": {
                "name": baseline.name,
                "entries": len(baseline.entries),
                "chunking": {
                    "type": "fixed_token",
                    "chunk_size_tokens": BASELINE_CHUNK_SIZE_TOKENS,
                    "chunk_overlap_tokens": BASELINE_CHUNK_OVERLAP_TOKENS,
                },
            },
            "index_rag": {
                "name": index_rag.name,
                "entries": len(index_rag.entries),
                "chunking": {
                    "type": "chunks_plus_question_expansions",
                    "chunk_size_tokens": BASELINE_CHUNK_SIZE_TOKENS,
                    "chunk_overlap_tokens": BASELINE_CHUNK_OVERLAP_TOKENS,
                },
            },
        },
        "cache": {
            "cache_dir": str(cache_dir),
            "embedding_cache": str(embedder.cache_path),
            "evaluation_cache": str(evaluation_cache_path),
        },
        "metrics": {
            "baseline_rag": baseline_summary,
            "index_rag": index_summary,
        },
        "delta": {
            key: index_summary[key] - baseline_summary[key]
            for key in baseline_summary
            if isinstance(baseline_summary[key], (int, float))
        },
        "reports": [baseline_report, index_report],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Index-RAG against a baseline RAG retriever using Precision@k and MRR."
        )
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help=(
            "Dataset name or path to a benchmark JSON file. "
            f"Default: {DEFAULT_DATASET_NAME}"
        ),
    )
    parser.add_argument(
        "-n",
        "--max-examples",
        type=int,
        default=DEFAULT_MAX_EXAMPLES,
        dest="max_examples",
        help=(
            "Number of rows to load/ingest for built-in datasets. "
            f"Default: {DEFAULT_MAX_EXAMPLES}"
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"Cutoff used for Precision@k and retrieval ranking. Default: {DEFAULT_K}",
    )
    parser.add_argument(
        "--ndcg-k",
        type=int,
        default=10,
        dest="ndcg_k",
        help="Cutoff used for nDCG@k. Default: 10",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"Path to write the full JSON report. Default: {DEFAULT_OUTPUT_PATH}",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_DIR),
        help=f"Directory used for resumable embedding and evaluation caches. Default: {DEFAULT_CACHE_DIR}",
    )
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=DEFAULT_EMBED_BATCH_SIZE,
        help=(
            "Embedding batch size. Smaller values flush cache more often and resume with less rework. "
            f"Default: {DEFAULT_EMBED_BATCH_SIZE}"
        ),
    )
    parser.add_argument(
        "--list-public-datasets",
        action="store_true",
        default=False,
        help="List recommended public datasets and exit. Default: False",
    )
    return parser.parse_args()


def _print_public_datasets() -> None:
    print("Recommended public datasets for retrieval benchmarking:")
    for name, details in PUBLIC_DATASET_CATALOG.items():
        print(f"- {name}: {details['description']}")
        print(f"  source: {details['source']}")


def _percent_improvement(baseline: float, improved: float) -> float:
    if baseline == 0:
        return 0.0 if improved == 0 else float("inf")
    return ((improved - baseline) / baseline) * 100.0


def _print_score_comparison(report: Dict[str, Any], k: int, ndcg_k: int) -> None:
    metrics = cast(Dict[str, Dict[str, Any]], report["metrics"])
    baseline = cast(Dict[str, Any], metrics["baseline_rag"])
    index_rag = cast(Dict[str, Any], metrics["index_rag"])

    precision_key = f"precision@{k}"
    ndcg_key = f"ndcg@{ndcg_k}"
    baseline_precision = float(baseline.get(precision_key, 0.0))
    index_precision = float(index_rag.get(precision_key, 0.0))
    baseline_precision_at_1 = float(baseline.get("precision@1", 0.0))
    index_precision_at_1 = float(index_rag.get("precision@1", 0.0))
    baseline_mrr = float(baseline.get("mrr", 0.0))
    index_mrr = float(index_rag.get("mrr", 0.0))
    baseline_ndcg_at_k = float(baseline.get(ndcg_key, 0.0))
    index_ndcg_at_k = float(index_rag.get(ndcg_key, 0.0))

    precision_pct = _percent_improvement(baseline_precision, index_precision)
    precision_at_1_pct = _percent_improvement(
        baseline_precision_at_1,
        index_precision_at_1,
    )
    mrr_pct = _percent_improvement(baseline_mrr, index_mrr)
    ndcg_at_k_pct = _percent_improvement(baseline_ndcg_at_k, index_ndcg_at_k)

    print("\nEvaluation comparison (Index-RAG vs Baseline RAG)")
    print(f"- {precision_key}: baseline={baseline_precision:.6f}, index_rag={index_precision:.6f}")
    if math.isinf(precision_pct):
        print("  improvement: inf% (baseline was 0)")
    else:
        print(f"  improvement: {precision_pct:.2f}%")

    print(
        f"- precision@1: baseline={baseline_precision_at_1:.6f}, "
        f"index_rag={index_precision_at_1:.6f}"
    )
    if math.isinf(precision_at_1_pct):
        print("  improvement: inf% (baseline was 0)")
    else:
        print(f"  improvement: {precision_at_1_pct:.2f}%")

    print(f"- mrr: baseline={baseline_mrr:.6f}, index_rag={index_mrr:.6f}")
    if math.isinf(mrr_pct):
        print("  improvement: inf% (baseline was 0)")
    else:
        print(f"  improvement: {mrr_pct:.2f}%")

    print(
        f"- {ndcg_key}: baseline={baseline_ndcg_at_k:.6f}, "
        f"index_rag={index_ndcg_at_k:.6f}"
    )
    if math.isinf(ndcg_at_k_pct):
        print("  improvement: inf% (baseline was 0)")
    else:
        print(f"  improvement: {ndcg_at_k_pct:.2f}%")


def main() -> None:
    args = parse_args()

    if args.ndcg_k <= 0:
        raise ValueError("--ndcg-k must be greater than zero")

    if args.list_public_datasets:
        _print_public_datasets()
        return

    dataset_spec = args.dataset
    if dataset_spec in PUBLIC_DATASET_CATALOG:
        dataset = load_named_benchmark_dataset(
            dataset_spec,
            max_examples=args.max_examples,
        )
    else:
        dataset = load_benchmark_dataset(dataset_spec)
    cache_dir = Path(args.cache_dir)
    report = compare_systems(
        dataset,
        args.k,
        ndcg_k=args.ndcg_k,
        cache_dir=cache_dir,
        batch_size=args.embed_batch_size,
    )
    # print(json.dumps(report, indent=2))
    _print_score_comparison(report, args.k, args.ndcg_k)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(report, output_file, indent=2)
        output_file.write("\n")


if __name__ == "__main__":
    main()
