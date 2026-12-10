"""Exact dense search and cross-encoder reranking of the benchmark corpus."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .models import LocalModel


def encode(model, texts, max_length, batch_size, progress=False):
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    output = None
    with torch.inference_mode():
        for index in range(0, len(texts), batch_size):
            batch = order[index:index + batch_size]
            vectors = model.embed([texts[item] for item in batch], max_length).cpu().numpy()
            if output is None:
                output = np.empty((len(texts), vectors.shape[1]), dtype=vectors.dtype)
            output[batch] = vectors
            if progress and (index == 0 or index // batch_size % 100 == 0):
                print(f"Corpus embeddings: {index + len(batch)}/{len(texts)}", file=sys.stderr, flush=True)
    return output


def adapter_identity(path):
    if not path:
        return None
    directory = Path(path)
    digest = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        digest.update((directory / name).read_bytes())
    return digest.hexdigest()


def retrieve(benchmark, questions, args):
    if not questions:
        return []
    passages = list(benchmark.corpus.values())
    with torch.inference_mode():
        embedding = LocalModel("embedding", args.embedding, args.device, args.embedding_adapter,
                               offline=args.offline)
        vectors = encode(embedding, questions, args.retrieval_tokens, args.batch_size)
        key = {
            "corpus": benchmark.hashes["corpus"],
            "embedding": args.embedding,
            "commit": embedding.identity,
            "adapter": adapter_identity(args.embedding_adapter),
            "tokens": args.retrieval_tokens,
            "dtype": str(next(embedding.network.parameters()).dtype),
            "version": 1,
        }
        key_hash = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        index = args.cache_dir / f"dense-{key_hash}.npy"
        # Local mutable models have no immutable revision to identify their weights.
        cacheable = bool(embedding.identity)
        if cacheable and index.exists():
            corpus_vectors = np.load(index, allow_pickle=False)
        else:
            corpus_vectors = encode(embedding, [p.searchable for p in passages],
                                    args.retrieval_tokens, args.batch_size, progress=True)
            if cacheable:
                index.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=index.parent, delete=False) as temporary:
                    np.save(temporary, corpus_vectors, allow_pickle=False)
                    pending = Path(temporary.name)
                pending.replace(index)
        dense_scores = vectors @ corpus_vectors.T
        dense_orders = np.argsort(-dense_scores, axis=-1, kind="stable")[:, :args.candidate_k]
        del embedding, vectors, corpus_vectors, dense_scores
        if args.device == "cuda":
            torch.cuda.empty_cache()
        reranker = None
        if not args.dense_only:
            reranker = LocalModel("reranker", args.reranker, args.device, args.reranker_adapter,
                                  offline=args.offline)
        results = []
        for question, order in zip(questions, dense_orders):
            dense = [passages[index] for index in order]
            ranked = dense
            if reranker:
                texts = [item.searchable for item in dense]
                scores = []
                for start in range(0, len(texts), args.batch_size):
                    scores.extend(reranker.rank(
                        question, texts[start:start + args.batch_size], args.retrieval_tokens
                    ).tolist())
                rank_order = sorted(range(len(dense)), key=lambda index: -scores[index])
                ranked = [dense[index] for index in rank_order]
            results.append((dense, ranked))
    return results
