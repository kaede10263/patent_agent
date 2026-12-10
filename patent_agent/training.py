"""Independent LoRA objectives for dense retrieval, reranking, and answer generation."""

import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import normalized
from .models import LocalModel, runtime_details


def adjacent(first, second):
    first_law, _, first_index = first.rpartition("#")
    second_law, _, second_index = second.rpartition("#")
    return (first_law == second_law and first_index.isdecimal() and second_index.isdecimal()
            and abs(int(first_index) - int(second_index)) <= 1)


def bigrams(text):
    text = normalized(text)
    return set(zip(text, text[1:]))


def examples(benchmark, kind, seed):
    rng = random.Random(seed)
    by_title = defaultdict(list)
    corpus = list(benchmark.corpus.values())
    for passage in corpus:
        by_title[passage.title].append(passage)
    for case in benchmark.splits(seed)["train"]:
        if not case.relevant or not set(case.relevant).issubset(benchmark.corpus):
            continue
        positives = [benchmark.corpus[item] for item in case.relevant]
        related = {
            candidate.id: candidate
            for title in sorted({positive.title for positive in positives})
            for candidate in by_title[title]
            if all(not adjacent(candidate.id, item) and candidate.id != item
                   for item in case.relevant)
        }
        for candidate in rng.sample(corpus, min(16, len(corpus))):
            if all(not adjacent(candidate.id, item) and candidate.id != item for item in case.relevant):
                related.setdefault(candidate.id, candidate)
        # Match Chinese lexical cues even for English inputs, using their training translations.
        query_terms = bigrams(case.zh or case.en)
        negatives = sorted(related.values(), key=lambda item: (
            -len(query_terms & bigrams(item.text)), item.id
        ))[:3]
        if kind == "llm":
            if case.answer and case.zh:
                evidence = positives + negatives[:1]
                rng.shuffle(evidence)
                yield case.zh, evidence, (case.answer, case.relevant)
        elif negatives:
            for _, question in case.questions("both"):
                for positive in positives:
                    yield question, positive, negatives


def loss_for(model, kind, row, args):
    question, positive, negatives = row
    if kind == "embedding":
        texts = [question, positive.searchable, *(p.searchable for p in negatives)]
        vectors = model.embed(texts, args.retrieval_tokens)
        logits = vectors[1:] @ vectors[0] / 0.05
        return F.cross_entropy(logits[None, :], logits.new_zeros((1,), dtype=torch.long))
    if kind == "reranker":
        texts = [positive.searchable, *(p.searchable for p in negatives)]
        logits = model.rank(question, texts, args.retrieval_tokens)
        return F.softplus(logits[1:] - logits[0]).mean()

    answer, relevant = negatives
    prompt, shown = model.prompt_ids(question, "zh", positive, args.prompt_tokens)
    shown_ids = {item.id for item in shown}
    if not set(relevant).issubset(shown_ids):
        return None
    citations = model.tokenizer.encode(
        "\n依據 " + " ".join(f"[{item}]" for item in relevant), add_special_tokens=False
    )
    target = model.tokenizer.encode(answer, add_special_tokens=False) + citations
    if len(target) + 1 > args.new_tokens:
        return None
    target.append(model.tokenizer.eos_token_id)
    inputs = torch.tensor([prompt + target], device=model.device)
    labels = torch.tensor([[-100] * len(prompt) + target], device=model.device)
    return model.network(input_ids=inputs, labels=labels, use_cache=False).loss


def train(benchmark, args):
    kind = args.component
    output = args.out
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}")
    randomizer = random.Random(args.seed)
    torch.manual_seed(args.seed)
    source = getattr(args, kind)
    model = LocalModel(kind, source, args.device, training=True, offline=args.offline)
    if args.device == "cuda":
        model.network.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.network.print_trainable_parameters()
    parameters = [parameter for parameter in model.network.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    rows = list(examples(benchmark, kind, args.seed))
    steps = []
    skipped = 0
    for epoch in range(args.epochs):
        randomizer.shuffle(rows)
        for row in rows:
            loss = loss_for(model, kind, row, args)
            if loss is None:
                skipped += 1
                continue
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at step {len(steps) + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps.append(float(loss.detach()))
            if len(steps) == 1 or len(steps) % 25 == 0:
                print(f"{kind} epoch={epoch + 1} step={len(steps)} loss={steps[-1]:.4f}", flush=True)
            if args.max_steps and len(steps) >= args.max_steps:
                break
        if args.max_steps and len(steps) >= args.max_steps:
            break
    if not steps:
        raise ValueError("No training examples fit the configured token budgets.")
    model.network.save_pretrained(output)
    metadata = {
        "component": kind, "model": source, "model_commit": model.identity,
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "seed": args.seed, "learning_rate": args.lr, "epochs": args.epochs,
        "max_steps": args.max_steps, "retrieval_tokens": args.retrieval_tokens,
        "prompt_tokens": args.prompt_tokens, "new_tokens": args.new_tokens,
        "training_cases": [case.id for case in benchmark.splits(args.seed)["train"]],
        "dataset_sha256": benchmark.hashes, "step_losses": steps, "skipped": skipped,
        "runtime": runtime_details(args.device),
    }
    (Path(output) / "training.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
