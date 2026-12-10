"""Pinned model releases and workspace-local model paths."""

from pathlib import Path

DEFAULT_MODELS = {
    "embedding": "BAAI/bge-m3",
    "reranker": "BAAI/bge-reranker-v2-m3",
    "llm": "Qwen/Qwen3-0.6B",
}
REVISIONS = {
    "BAAI/bge-m3": "9a0624b896d81da7492a910ffa53731274b6cf3d",
    "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
}


def model_directory(source):
    return Path(".cache/models") / f"{source.replace('/', '--')}--{REVISIONS[source]}"
