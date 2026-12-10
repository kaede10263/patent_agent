"""Read and split the original LawFactsQA-TW release."""

import hashlib
import json
import random
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

REVISION = "54f5012b462072ca9873323cf6f8f12e23375358"
DEFAULT_DATA = Path("data/LawFactsQA-TW")
FILES = {
    "corpus": "Law_TW_corpus.json",
    "human": "LawFact_QA_HumanLabeled.json",
    "synthetic": "LawFact_QA_Sythetic.json",
}


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str

    @property
    def searchable(self):
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True)
class Case:
    id: str
    zh: str
    en: str
    answer: str
    relevant: tuple[str, ...]

    def questions(self, language):
        if language in ("zh", "both") and self.zh:
            yield "zh", self.zh
        if language in ("en", "both") and self.en:
            yield "en", self.en


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    root = f"https://raw.githubusercontent.com/NCHU-NLP-Lab/LawFactsQA-TW/{REVISION}/data"
    for filename in FILES.values():
        with urlopen(f"{root}/{filename}", timeout=90) as response:
            payload = response.read()
        json.loads(payload)
        temporary = directory / (filename + ".tmp")
        temporary.write_bytes(payload)
        temporary.replace(directory / filename)


def normalized(text):
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum()
    )


def question_keys(case):
    return {normalized(text) for _, text in case.questions("both")} - {""}


class Benchmark:
    def __init__(self, directory):
        source = {}
        self.hashes = {}
        for kind, filename in FILES.items():
            content = (directory / filename).read_bytes()
            self.hashes[kind] = hashlib.sha256(content).hexdigest()
            source[kind] = json.loads(content)
        self.corpus = {}
        for row in source["corpus"]:
            passage = Passage(str(row["id"]), row["title"], row["article"])
            if passage.id in self.corpus and self.corpus[passage.id] != passage:
                raise ValueError(f"Conflicting passage ID: {passage.id}")
            self.corpus[passage.id] = passage
        self.human = self._cases(source["human"], "human")
        self.synthetic = self._cases(source["synthetic"], "synthetic")

    def _cases(self, rows, kind):
        cases = []
        for index, row in enumerate(rows):
            references = row.get("reference_law_id") or [
                item["id"] for item in row["reference_law_list"]
            ]
            relevant = tuple(dict.fromkeys(map(str, references)))
            cases.append(Case(
                f"{kind}:{row.get('case_id', index)}:{index}",
                (row.get("query_tw") or "").strip(),
                (row.get("query_en") or "").strip(),
                (row.get("ground_truth_answer") or "").strip(),
                relevant,
            ))
        return cases

    def splits(self, seed=42):
        seen = set().union(*(question_keys(case) for case in self.human))
        eligible = []
        for case in self.synthetic:
            keys = question_keys(case)
            if not keys or keys & seen:
                continue
            seen.update(keys)
            eligible.append(case)
        random.Random(seed).shuffle(eligible)
        dev_count = max(1, round(len(eligible) * 0.1)) if len(eligible) > 1 else 0
        return {"train": eligible[dev_count:], "dev": eligible[:dev_count], "human": self.human}

    def stats(self, seed=42):
        return {
            "corpus": len(self.corpus),
            "synthetic": len(self.synthetic),
            "splits": {
                name: {
                    "cases": len(cases),
                    "missing_reference_cases": sum(
                        not set(case.relevant).issubset(self.corpus) or not case.relevant
                        for case in cases
                    ),
                    "empty_answers": sum(not case.answer for case in cases),
                    "zh_questions": sum(bool(case.zh) for case in cases),
                    "en_questions": sum(bool(case.en) for case in cases),
                }
                for name, cases in self.splits(seed).items()
            },
            "sha256": self.hashes,
        }
