"""Commands for reproducing the local legal QA experiments."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

from .config import DEFAULT_MODELS as MODELS, REVISIONS, model_directory
from .data import Benchmark, DEFAULT_DATA, REVISION, download
from .evaluation import answer_metrics, citation_metrics, ranking_metrics, summarize
from .paper import TOP_K, judge_answers, qa_summary

os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def model_args(parser):
    for name, model in MODELS.items():
        parser.add_argument(f"--{name}", default=model)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrieval-tokens", type=positive, default=256)
    parser.add_argument("--prompt-tokens", type=positive, default=2048)
    parser.add_argument("--new-tokens", type=positive, default=384)


def stage_args(parser, default):
    model_args(parser)
    parser.add_argument("--stage", choices=("1", "2", "both"), default=default)
    for name in MODELS:
        parser.add_argument(f"--{name}-adapter")
    parser.add_argument("--dense-only", action="store_true")
    parser.add_argument("--candidate-k", type=positive, default=20)
    parser.add_argument("--context-k", type=positive, default=5)
    parser.add_argument("--batch-size", type=positive, default=16)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/index"))


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download-data")
    commands.add_parser("data-stats")
    models = commands.add_parser("download-models")
    models.add_argument("components", metavar="COMPONENT", nargs="*",
                        help="embedding, reranker or llm (default: all three)")

    ask = commands.add_parser("ask")
    stage_args(ask, "2")
    ask.add_argument("question")
    ask.add_argument("--language", choices=("zh", "en"), default="zh")
    ask.add_argument("--format", choices=("text", "json"), default="text")

    evaluation = commands.add_parser("eval")
    stage_args(evaluation, "both")
    evaluation.add_argument("--split", choices=("dev", "human"), default="dev")
    evaluation.add_argument("--language", choices=("zh", "en", "both"), default="both")
    evaluation.add_argument("--limit", type=positive, help="Limit cases before selecting languages.")
    evaluation.add_argument("--generation-batch-size", type=positive, default=4)
    evaluation.add_argument("--retrieval-only", action="store_true")
    evaluation.add_argument("--paper", action="store_true",
                            help="Dense RAG with LawFactsQA-TW Recall/AP and BLEU reporting.")
    evaluation.add_argument("--paper-rerank", action="store_true",
                            help="Run the reranker while keeping paper evaluation metrics.")
    evaluation.add_argument("--oracle", action="store_true",
                            help="Add the paper's gold-regulations QA control to --paper --stage both.")
    evaluation.add_argument("--out", type=Path, required=True)

    judge = commands.add_parser("paper-judge", help="Score saved paper-eval answers with a local judge.")
    judge.add_argument("report", type=Path)
    judge.add_argument("--judge-model", required=True)
    judge.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    judge.add_argument("--offline", action="store_true")
    judge.add_argument("--batch-size", type=positive, default=2)
    judge.add_argument("--out", type=Path, required=True)

    training = commands.add_parser("train")
    model_args(training)
    training.add_argument("component", choices=MODELS)
    training.add_argument("--epochs", type=positive, default=1)
    training.add_argument("--max-steps", type=positive)
    training.add_argument("--lr", type=float, default=1e-4)
    training.add_argument("--out", type=Path, required=True)
    return parser


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def show_answer(row):
    print(row["question"])
    if "stage_1" in row:
        print("\nStage 1｜閉卷回答\n" + row["stage_1"]["answer"])
    if "stage_2" in row:
        output = row["stage_2"]
        print("\nStage 2｜依據法規片段回答\n" + output["answer"])
        print("\n初篩前五名　" + "、".join(row["dense_ids"][:5]))
        print("精排前五名　" + "、".join(row["ranked_ids"][:5]))
        print("\n送入模型的法規片段")
        for passage in output["evidence"]:
            print(f"[{passage['id']}] {passage['title']}\n{passage['text']}\n")
        if output["invalid_cited_ids"]:
            print("未出現在證據中的引用　" + "、".join(output["invalid_cited_ids"]))


def stage_results(benchmark, items, args):
    from .models import LocalModel
    from .retrieval import retrieve

    has_rag = args.stage != "1"
    if has_rag:
        rankings = retrieve(benchmark, [item[2] for item in items], args)
    else:
        rankings = [([], [])] * len(items)

    model = None
    active_adapter = None
    stages = () if getattr(args, "retrieval_only", False) else (
        ("1", "2") if args.stage == "both" else (args.stage,)
    )
    if getattr(args, "oracle", False):
        stages += ("oracle",)
    rows = [
        {
            "id": case.id if case else None,
            "language": language,
            "question": question,
            "reference_answer_zh": case.answer if case else None,
            "gold_passage_ids": list(case.relevant) if case else [],
            "dense_ids": [passage.id for passage in dense],
            "ranked_ids": [passage.id for passage in ranked],
            "metrics": {},
        }
        for (case, language, question), (dense, ranked) in zip(items, rankings)
    ]
    paper = getattr(args, "paper", False)
    for row in rows:
        if has_rag and row["gold_passage_ids"]:
            for prefix in ("dense",) if paper and args.dense_only else ("dense", "ranked"):
                row["metrics"][prefix] = {
                    name: value
                    for k in (TOP_K if paper else (5, 10, args.candidate_k)) if k <= args.candidate_k
                    for name, value in ranking_metrics(
                        row[prefix + "_ids"], row["gold_passage_ids"], k, paper=paper
                    ).items()
                }
    for stage in stages:
        adapter = args.llm_adapter if stage == "2" else None
        if model is None or active_adapter != adapter:
            del model
            model = LocalModel("llm", args.llm, args.device, adapter, offline=args.offline)
            active_adapter = adapter
        batch_size = getattr(args, "generation_batch_size", 1)
        evidence_by_row = (
            [ranked[:args.context_k] for _, ranked in rankings] if stage == "2" else
            [[benchmark.corpus[item] for item in row["gold_passage_ids"]] for row in rows]
            if stage == "oracle" else [[] for _ in rows]
        )
        for first in range(0, len(rows), batch_size):
            batch = rows[first:first + batch_size]
            items = [
                (row["question"], row["language"], evidence)
                for row, evidence in zip(batch, evidence_by_row[first:first + batch_size])
            ]
            start = perf_counter()
            generated = model.answer_batch(items, args.prompt_tokens, args.new_tokens)
            seconds = round(perf_counter() - start, 3)
            for row, (answer, shown) in zip(batch, generated):
                if stage == "oracle" and len(shown) != len(row["gold_passage_ids"]):
                    raise ValueError(f"Increase --prompt-tokens to fit all gold passages for {row['id']}.")
                record_answer(row, stage, answer, shown, seconds, len(batch), paper=paper)
            if len(rows) > batch_size:
                print(f"Stage {stage}: {first + len(batch)}/{len(rows)} answers", file=sys.stderr, flush=True)
    return rows


def record_answer(row, stage, answer, shown, seconds, batch_size, *, paper=False):
    output = {"answer": answer, "batch_seconds": seconds, "batch_size": batch_size}
    metrics = {} if paper else answer_metrics(answer, row["language"], row["reference_answer_zh"])
    if stage in ("2", "oracle"):
        citations = citation_metrics(answer, [p.id for p in shown], row["gold_passage_ids"])
        if row["id"] and not paper:
            metrics.update(citations["metrics"])
        output.update(
            cited_ids=citations["cited_ids"], invalid_cited_ids=citations["invalid_cited_ids"],
            evidence=[vars(passage) for passage in shown],
        )
    row[f"stage_{stage}"] = output
    if metrics:
        row["metrics"][f"stage_{stage}"] = metrics


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    emit(report["summary"])


def main():
    if sys.stdout.encoding and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = make_parser()
    args = parser.parse_args()
    if args.command == "download-data":
        download(args.data)
        print(args.data)
        return
    if args.command == "download-models":
        from huggingface_hub import snapshot_download
        for kind in args.components or MODELS:
            if kind not in MODELS:
                parser.error(f"Unknown component: {kind}")
            model = MODELS[kind]
            print(snapshot_download(model, revision=REVISIONS[model], local_dir=model_directory(model), allow_patterns=[
                "config.json", "generation_config.json", "tokenizer*", "special_tokens_map.json",
                "sentencepiece.bpe.model", "vocab.json", "merges.txt", "chat_template.jinja",
                "model.safetensors",
            ]))
        return
    if args.command == "data-stats":
        emit(Benchmark(args.data).stats())
        return

    from .models import device_for, runtime_details
    from .retrieval import adapter_identity

    args.device = device_for(args.device)
    if args.command == "paper-judge":
        if args.out.exists():
            parser.error(f"Output already exists: {args.out}")
        report = json.loads(args.report.read_text(encoding="utf-8"))
        if not report["summary"]["settings"].get("paper"):
            parser.error("paper-judge requires a report from eval --paper.")
        same_model = report["summary"]["settings"]["llm"] == args.judge_model
        if same_model:
            print("The judge and generator use the same model. Treat these scores as self-evaluation.",
                  file=sys.stderr)
        judge_info = judge_answers(
            report["rows"], args.judge_model, args.device, args.offline, args.batch_size
        )
        report["summary"]["paper"]["judge"] = dict(judge_info, self_evaluation=same_model)
        report["summary"]["paper"]["qa"] = qa_summary(
            report["rows"], reranked=report["summary"]["settings"].get("paper_rerank", False)
        )
        save_report(args.out, report)
        return
    if args.command == "train":
        from .training import train

        if args.lr <= 0:
            parser.error("--lr must be positive")
        result = train(Benchmark(args.data), args)
        print(f"Saved {len(result['step_losses'])} optimization steps to {args.out}")
        return
    if getattr(args, "paper_rerank", False) and (not args.paper or args.dense_only or args.stage == "1"):
        parser.error("--paper-rerank requires --paper with Stage 2 enabled and without --dense-only.")
    if getattr(args, "paper", False):
        args.dense_only = not args.paper_rerank
        args.candidate_k = max(args.candidate_k, max(TOP_K))
    if getattr(args, "oracle", False) and (not args.paper or args.stage != "both" or args.retrieval_only):
        parser.error("--oracle requires --paper --stage both with answer generation enabled.")
    if args.context_k > args.candidate_k:
        parser.error("--context-k must be at most --candidate-k")
    if getattr(args, "retrieval_only", False) and args.stage != "2":
        parser.error("--retrieval-only requires --stage 2")
    if args.dense_only and args.reranker_adapter:
        parser.error("--dense-only cannot use a reranker adapter")
    if args.command == "eval" and args.out.exists():
        parser.error(f"Evaluation output already exists: {args.out}")
    benchmark = Benchmark(args.data) if args.command == "eval" or args.stage != "1" else None
    if args.command == "ask":
        row = stage_results(benchmark, [(None, args.language, args.question)], args)[0]
        if args.format == "json":
            emit(row)
        else:
            show_answer(row)
        return
    cases = benchmark.splits(args.seed)[args.split][:args.limit]
    items = [(case, language, question) for case in cases for language, question in case.questions(args.language)]
    start = perf_counter()
    rows = stage_results(benchmark, items, args)
    settings = json.loads(json.dumps(vars(args), default=str))
    settings["base_revisions"] = {kind: REVISIONS.get(getattr(args, kind)) for kind in MODELS}
    settings["adapter_sha256"] = {
        kind: adapter_identity(getattr(args, f"{kind}_adapter")) for kind in MODELS
    }
    summary = {
        "dataset_revision": REVISION, "dataset_sha256": benchmark.hashes, "settings": settings,
        "cases": len(cases), "questions": len(items), "seconds": round(perf_counter() - start, 3),
        "metrics": summarize(rows), "runtime": runtime_details(args.device),
    }
    if args.paper:
        summary["paper"] = {
            "retrieval_cutoffs": TOP_K, "ap_denominator": "all_gold_passages",
            "bleu_variant": "zh_character_corpus_unsmoothed", "judge": None,
            "qa": qa_summary(rows, reranked=args.paper_rerank),
        }
    save_report(args.out, {"summary": summary, "rows": rows})


if __name__ == "__main__":
    main()
