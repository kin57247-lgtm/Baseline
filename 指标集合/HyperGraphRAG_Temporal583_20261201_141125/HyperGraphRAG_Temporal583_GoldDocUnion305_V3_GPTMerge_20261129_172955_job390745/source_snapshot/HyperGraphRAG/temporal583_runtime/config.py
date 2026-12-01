from dataclasses import dataclass
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
SOURCE_COMMIT = "d587cdf8c3fe2be7719557f845324cb3a321f5e2"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
CORPUS_PROFILE = "Temporal583-FullCorpus609"
LLM_MAX_ASYNC = 1


@dataclass(frozen=True)
class InputPaths:
    """Each stage receives its own path; loaders never inspect the gold file."""

    documents: Path = WORKSPACE / "datasets/temporal583/build/documents.jsonl"
    public_metadata: Path = WORKSPACE / "datasets/temporal583/build/public_metadata.jsonl"
    queries: Path = WORKSPACE / "datasets/temporal583/online/queries.jsonl"
    scoring_gold: Path = WORKSPACE / "datasets/temporal583/evaluation/gold.jsonl"
    model_snapshot: Path = WORKSPACE / "models/bge-m3" / MODEL_REVISION
