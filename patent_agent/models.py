"""Shared model implementations for local inference and supervised training."""

import torch
import transformers
from torch.nn import functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification
from transformers import AutoTokenizer

from .config import REVISIONS, model_directory

TARGETS = {
    "embedding": ["query", "value"],
    "reranker": ["query", "value"],
    "llm": ["q_proj", "v_proj"],
}
LOADERS = {
    "embedding": AutoModel,
    "reranker": AutoModelForSequenceClassification,
    "llm": AutoModelForCausalLM,
}


def device_for(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Install a CUDA-enabled PyTorch build or select --device cpu.")
    return device


def runtime_details(device):
    return {
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "cuda": torch.version.cuda if device == "cuda" else None,
    }


class LocalModel:
    def __init__(self, kind, source, device, adapter=None, training=False, offline=False):
        dtype = torch.float32
        if device == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        local = model_directory(source) if source in REVISIONS else None
        downloaded = local is not None and (local / "model.safetensors").is_file()
        location = local if downloaded else source
        options = dict(revision=None if downloaded else REVISIONS.get(source), local_files_only=offline)
        self.tokenizer = AutoTokenizer.from_pretrained(location, **options)
        self.network = LOADERS[kind].from_pretrained(
            location, dtype=dtype, use_safetensors=True, **options,
        ).to(device)
        self.identity = REVISIONS.get(source) or self.network.config._commit_hash
        if training or adapter:
            from peft import LoraConfig, PeftModel, get_peft_model

            if adapter:
                self.network = PeftModel.from_pretrained(self.network, adapter, is_trainable=training)
            else:
                self.network = get_peft_model(self.network, LoraConfig(
                    task_type="CAUSAL_LM" if kind == "llm" else None,
                    r=8, lora_alpha=16, lora_dropout=0.05, target_modules=TARGETS[kind],
                ))
        self.network.train(training)
        self.device = device

    def tokens(self, texts, max_length, pairs=None):
        return self.tokenizer(
            texts, text_pair=pairs, padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        ).to(self.device)

    def embed(self, texts, max_length):
        hidden = self.network(**self.tokens(texts, max_length)).last_hidden_state[:, 0]
        return F.normalize(hidden.float(), dim=-1)

    def rank(self, question, passages, max_length):
        inputs = self.tokens([question] * len(passages), max_length, passages)
        return self.network(**inputs).logits.reshape(-1).float()

    def prompt_ids(self, question, language, passages=(), budget=1536):
        system = (
            "你是臺灣法規問答助理。清楚回答並說明重要條件。"
            if language == "zh" else
            "You answer questions about Taiwanese statutes. Answer in English and explain key conditions."
        )
        if passages:
            system += (
                " 根據提供的資料作答，使用 [ID] 引用支持答案的片段。證據不足時指出缺少的資訊。"
                if language == "zh" else
                " Use the supplied passages as evidence. Cite supporting passage IDs in [ID] format."
                " If evidence is insufficient, state what is missing. Preserve relevant exceptions."
            )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]

        def render():
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            return self.tokenizer.encode(prompt, add_special_tokens=False)

        ids = render()
        if len(ids) > budget:
            raise ValueError("Question exceeds the prompt token budget.")
        shown = []
        lines = []
        for passage in passages:
            line = f"[{passage.id}] {passage.searchable}"
            text = "\n\n".join([question, "Evidence:", *lines, line])
            messages[-1]["content"] = text
            candidate_ids = render()
            if len(candidate_ids) <= budget:
                ids = candidate_ids
                shown.append(passage)
                lines.append(line)
        return ids, shown

    @torch.inference_mode()
    def answer_batch(self, items, budget, new_tokens):
        prepared = [self.prompt_ids(question, language, evidence, budget)
                    for question, language, evidence in items]
        width = max(len(ids) for ids, _ in prepared)
        padding = self.tokenizer.pad_token_id
        if padding is None:
            padding = self.tokenizer.eos_token_id
        inputs = torch.tensor([[padding] * (width - len(ids)) + ids for ids, _ in prepared],
                              device=self.device)
        mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids, _ in prepared],
                            device=self.device)
        output = self.network.generate(
            input_ids=inputs, attention_mask=mask, do_sample=False,
            max_new_tokens=new_tokens, pad_token_id=padding,
            temperature=None, top_p=None, top_k=None,
        )
        answers = self.tokenizer.batch_decode(output[:, width:], skip_special_tokens=True)
        return [(answer.strip(), shown) for answer, (_, shown) in zip(answers, prepared)]
