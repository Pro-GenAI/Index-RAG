from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class _CorpusDocument:
    document_id: str
    text: str
    title: Optional[str] = None
    metadata: Dict[str, str] = field(default_factory=dict)
    question_expansions: List[str] = field(default_factory=list)


@dataclass
class QueryExample:
    query_id: str
    query: str
    relevant_document_ids: List[str]
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class BenchmarkDataset:
    name: str
    description: str
    corpus: List[_CorpusDocument]
    queries: List[QueryExample]
    source: Optional[str] = None


PUBLIC_DATASET_CATALOG: Dict[str, Dict[str, Any]] = {
    "ragas-golden-v2": {
        "format": "ragas",
        "hf_path": "dwb2023/ragas-golden-dataset-v2",
        "hf_split": "train",
        "source": "https://huggingface.co/datasets/dwb2023/ragas-golden-dataset-v2",
        "description": (
            "RAGAS golden dataset v2: RAG evaluation benchmark from arXiv PDFs (AI agents, "
            "agentic AI). Questions and reference contexts from LangChain PDF extraction. "
            "Standard for retrieval-augmented generation evaluation."
        ),
    },
    "squad-v1-dev": {
        "format": "huggingface",
        "hf_path": "rajpurkar/squad",
        "hf_split": "validation",
        "source": "https://huggingface.co/datasets/rajpurkar/squad",
        "description": (
            "Short factual QA benchmark. Convert each context paragraph into a corpus "
            "document and each question into a query with the matching paragraph as relevant."
        ),
    },
    "squad-v2-dev": {
        "format": "huggingface",
        "hf_path": "rajpurkar/squad_v2",
        "hf_split": "validation",
        "source": "https://huggingface.co/datasets/rajpurkar/squad_v2",
        "description": (
            "SQuAD v2 validation split. Includes unanswerable questions; this benchmark "
            "maps each question to its context paragraph for retrieval evaluation."
        ),
    },
}


def load_benchmark_dataset(path: str) -> BenchmarkDataset:
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    corpus = [
        _CorpusDocument(
            document_id=str(item["document_id"]),
            text=item["text"],
            title=item.get("title"),
            metadata=item.get("metadata", {}),
            question_expansions=item.get("question_expansions", []),
        )
        for item in payload["corpus"]
    ]
    queries = [
        QueryExample(
            query_id=str(item["query_id"]),
            query=item["query"],
            relevant_document_ids=[str(doc_id) for doc_id in item["relevant_document_ids"]],
            metadata=item.get("metadata", {}),
        )
        for item in payload["queries"]
    ]
    return BenchmarkDataset(
        name=payload.get("name", dataset_path.stem),
        description=payload.get("description", ""),
        corpus=corpus,
        queries=queries,
        source=payload.get("source"),
    )


def _dataset_doc_id(prefix: str, value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def _load_ragas_benchmark(
    name: str,
    details: Dict[str, Any],
    max_examples: int | None,
) -> BenchmarkDataset:
    """Load a RAGAS-format dataset (user_input, reference_contexts) from Hugging Face."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Loading standard datasets requires the 'datasets' package. "
            "Install it with `pip install datasets`."
        ) from exc

    split = details["hf_split"]
    # Request only N rows at load time so only that many are downloaded/cached
    load_split = f"{split}[:{max_examples}]" if max_examples is not None else split
    rows = load_dataset(details["hf_path"], split=load_split)

    corpus: List[_CorpusDocument] = []
    queries: List[QueryExample] = []
    document_ids_by_key: Dict[str, str] = {}

    for index, row in enumerate(rows):
        user_input = row.get("user_input") or ""
        reference_contexts = row.get("reference_contexts") or []
        if not user_input or not reference_contexts:
            continue

        relevant_ids: List[str] = []
        for ctx in reference_contexts:
            text = " ".join(str(ctx).split())
            if not text:
                continue
            doc_key = text
            document_id = document_ids_by_key.get(doc_key)
            if document_id is None:
                document_id = _dataset_doc_id("doc", doc_key)
                document_ids_by_key[doc_key] = document_id
                corpus.append(
                    _CorpusDocument(
                        document_id=document_id,
                        text=text,
                        metadata={"dataset": name},
                    )
                )
            relevant_ids.append(document_id)

        query_id = str(row.get("id") or f"{name}-q-{index}")
        queries.append(
            QueryExample(
                query_id=query_id,
                query=user_input,
                relevant_document_ids=relevant_ids,
                metadata={"dataset": name},
            )
        )

    return BenchmarkDataset(
        name=name,
        description=details["description"],
        corpus=corpus,
        queries=queries,
        source=details["source"],
    )


def _load_huggingface_squad_style(
    name: str,
    details: Dict[str, Any],
    max_examples: int | None,
) -> BenchmarkDataset:
    """Load SQuAD-style HF dataset (context, question per row)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Loading standard datasets requires the 'datasets' package. "
            "Install it with `pip install datasets`."
        ) from exc

    split = details["hf_split"]
    # Request only N rows at load time so only that many are downloaded/cached
    load_split = f"{split}[:{max_examples}]" if max_examples is not None else split
    rows = load_dataset(details["hf_path"], split=load_split)

    corpus: List[_CorpusDocument] = []
    queries: List[QueryExample] = []
    document_ids_by_key: Dict[str, str] = {}

    for index, row in enumerate(rows):
        context = " ".join(str(row["context"]).split())
        if not context:
            continue

        title = row.get("title")
        doc_key = f"{title or ''}\n{context}"
        document_id = document_ids_by_key.get(doc_key)
        if document_id is None:
            document_id = _dataset_doc_id("doc", doc_key)
            document_ids_by_key[doc_key] = document_id
            corpus.append(
                _CorpusDocument(
                    document_id=document_id,
                    title=title,
                    text=context,
                    metadata={"dataset": name},
                )
            )

        query_id = str(row.get("id") or f"{name}-q-{index}")
        queries.append(
            QueryExample(
                query_id=query_id,
                query=row["question"],
                relevant_document_ids=[document_id],
                metadata={"dataset": name},
            )
        )

    return BenchmarkDataset(
        name=name,
        description=details["description"],
        corpus=corpus,
        queries=queries,
        source=details["source"],
    )


def load_named_benchmark_dataset(
    name: str,
    max_examples: int | None = None,
) -> BenchmarkDataset:
    if name not in PUBLIC_DATASET_CATALOG:
        valid = ", ".join(sorted(PUBLIC_DATASET_CATALOG))
        raise ValueError(f"Unknown dataset '{name}'. Valid dataset names: {valid}")

    details = PUBLIC_DATASET_CATALOG[name]
    fmt = details.get("format")

    if fmt == "ragas":
        return _load_ragas_benchmark(name, details, max_examples)
    if fmt == "huggingface":
        return _load_huggingface_squad_style(name, details, max_examples)

    raise ValueError(
        f"Dataset '{name}' has unsupported format '{fmt}'. "
        "Supported: huggingface, ragas."
    )
