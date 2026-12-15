"""Train FinSight on Kaggle (T4 GPU, Internet ON).

Model: google/flan-t5-base (250M) + LoRA (PEFT)
  rank 8, alpha 16, dropout 0.05, target q/v, lr 1e-4,
  batch 4, grad_accum 4 (effective 16), epochs 5,
  input 768 tokens, output 128 tokens, fp16.

Target: generate the FinQA reasoning program; the safe executor
(executor.py) computes the answer. The model never does arithmetic
in free text.

Kaggle usage (notebook cell):
    !git clone <your finsight repo>   # or upload finsight.zip and unzip
    %cd finsight
    !pip install -q transformers peft accelerate datasets sentencepiece
    !python train_kaggle.py --download --epochs 5 --output-dir /kaggle/working/finsight-lora

Then evaluate the trained adapter:
    !python train_kaggle.py --evaluate --adapter /kaggle/working/finsight-lora --split dev

Heavy deps (torch/transformers/peft) are imported lazily so the rest of
FinSight runs on a weak laptop with zero installs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data import download_finqa, load_split, serialize_input
from retrieval import BM25Retriever, build_evidence

CONFIG = dict(
    base_model="google/flan-t5-base",
    lora_rank=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q", "v"],
    learning_rate=1e-4, batch_size=4, grad_accum=4, epochs=5,
    max_input_len=768, max_output_len=128, fp16=True,
    top_k_evidence=5, seed=42,
)


def build_training_pairs(split: str, data_dir: str, top_k: int = 5,
                         limit=None) -> list[dict]:
    """Input = question + BM25 evidence (E3/E4 format). Same format at
    inference - see app.py ModelPredictor."""
    pairs = []
    for ex in load_split(split, data_dir, limit=limit):
        ev = build_evidence(ex.pre_text, ex.post_text, ex.table)
        hits = BM25Retriever(ev).search(ex.question, top_k=top_k)
        pairs.append({"input": serialize_input(ex, [h.text for h in hits]),
                      "target": ex.program, "id": ex.id})
    return pairs


def train(args) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                              DataCollatorForSeq2Seq, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments)

    print("config:", CONFIG)
    print("cuda:", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only - use Kaggle T4")
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"])
    model = AutoModelForSeq2SeqLM.from_pretrained(CONFIG["base_model"])
    model = get_peft_model(model, LoraConfig(
        r=CONFIG["lora_rank"], lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=CONFIG["target_modules"], task_type="SEQ_2_SEQ_LM"))
    model.print_trainable_parameters()

    train_pairs = build_training_pairs("train", args.data_dir, limit=args.limit)
    dev_pairs = build_training_pairs("dev", args.data_dir,
                                     limit=min(200, args.limit) if args.limit else 200)
    print(f"train pairs={len(train_pairs)} dev pairs={len(dev_pairs)}")

    def tokenize(batch):
        src = tokenizer(batch["input"], max_length=CONFIG["max_input_len"],
                        truncation=True)
        tgt = tokenizer(text_target=batch["target"],
                        max_length=CONFIG["max_output_len"], truncation=True)
        src["labels"] = tgt["input_ids"]
        return src

    train_ds = Dataset.from_list(train_pairs).map(
        tokenize, batched=True, remove_columns=["input", "target", "id"])
    dev_ds = Dataset.from_list(dev_pairs).map(
        tokenize, batched=True, remove_columns=["input", "target", "id"])

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=CONFIG["batch_size"],
            per_device_eval_batch_size=CONFIG["batch_size"],
            gradient_accumulation_steps=CONFIG["grad_accum"],
            learning_rate=CONFIG["learning_rate"],
            num_train_epochs=args.epochs,
            fp16=CONFIG["fp16"] and torch.cuda.is_available(),
            eval_strategy="epoch", save_strategy="epoch",
            logging_steps=50, report_to=[], seed=CONFIG["seed"],
            gradient_checkpointing=False,  # T4 16GB fits flan-t5-base LoRA
        ),
        train_dataset=train_ds, eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    Path(args.output_dir, "finsight_config.json").write_text(
        json.dumps(CONFIG, indent=2))
    print("saved adapter to", args.output_dir)


def evaluate_adapter(args) -> None:
    """E3/E4 evaluation: BM25 + fine-tuned model + executor."""
    from app import ModelPredictor
    from evaluate import evaluate_predictor
    examples = load_split(args.split, args.data_dir, limit=args.limit)
    predictor = ModelPredictor(adapter_path=args.adapter)
    report = evaluate_predictor(examples, predictor.predict_example)
    print(json.dumps(report.to_dict(), indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(
            {**report.to_dict(), "failure_examples": report.failure_examples},
            indent=2, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="FinSight Kaggle training")
    ap.add_argument("--download", action="store_true", help="download FinQA first")
    ap.add_argument("--data-dir", default="data/finqa")
    ap.add_argument("--output-dir", default="/kaggle/working/finsight-lora")
    ap.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    ap.add_argument("--limit", type=int, default=None,
                    help="limit train examples (smoke test: --limit 200 --epochs 1)")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--adapter", default="/kaggle/working/finsight-lora")
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.download:
        download_finqa(args.data_dir)
    if args.evaluate:
        evaluate_adapter(args)
    else:
        train(args)
