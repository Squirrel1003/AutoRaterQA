#!/usr/bin/env python3
"""train a Qwen 3.5 9B SFT lora, w/ unsloth.."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

DEFAULT_MODEL_NAME = "techwithsergiu/Qwen3.5-text-9B-bnb-4bit"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="train qwen 3.5 9B sft w unsloth")
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--train_file", default="sft/data/train.jsonl")
    parser.add_argument("--val_file", default="sft/data/val.jsonl")
    parser.add_argument("--output_dir", default="sft/outputs/qwen3_5_9b_sft")
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--num_train_epochs", type=float, default=2.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset_num_proc", type=int, default=2)
    parser.add_argument("--early_stopping_patience", type=int, default=2)
    return parser.parse_args()


def load_model_and_tokenizer(model_name: str, max_seq_length: int, lora_rank: int, lora_alpha: int):
    import torch
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    if not getattr(tokenizer, "chat_template", None):
        for template_name in ("qwen3-thinking", "qwen3", "qwen3-instruct"):
            try:
                tokenizer = get_chat_template(tokenizer, chat_template=template_name)
                break
            except KeyError:
                continue
        else:
            raise RuntimeError("No compatible Qwen chat template found in this Unsloth version.")
    tokenizer.padding_side = "right"
    return model, tokenizer


def formatting_prompts_func(examples, tokenizer):
    texts = []
    for user, assistant in zip(examples["User"], examples["Assistant"]):
        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
        texts.append(tokenizer.apply_chat_template(messages, tokenize=False))
    return {"text": texts}


def build_sft_config(args, sft_config_cls):
    kwargs = {
        "output_dir": args.output_dir,
        "dataset_text_field": "text",
        "max_seq_length": args.max_seq_length,
        "max_length": args.max_seq_length,
        "packing": False,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": args.warmup_ratio,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "bf16": True,
        "fp16": False,
        "logging_steps": args.logging_steps,
        "evaluation_strategy": "steps",
        "eval_strategy": "steps",
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "seed": args.seed,
        "report_to": "none",
    }
    signature = inspect.signature(sft_config_cls.__init__)
    filtered_kwargs = {key: value for key, value in kwargs.items() if key in signature.parameters}
    return sft_config_cls(**filtered_kwargs)


def build_trainer_kwargs(
    args,
    trainer_cls,
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    training_args,
    callbacks,
):
    kwargs = {
        "model": model,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "args": training_args,
        "callbacks": callbacks,
        "tokenizer": tokenizer,
        "processing_class": tokenizer,
        "dataset_text_field": "text",
        "max_seq_length": args.max_seq_length,
        "packing": False,
    }
    signature = inspect.signature(trainer_cls.__init__)
    return {key: value for key, value in kwargs.items() if key in signature.parameters}


def main() -> None:
    args = parse_args()

    from datasets import load_dataset
    import unsloth  # noqa: F401
    from transformers import EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(
        args.model_name,
        args.max_seq_length,
        args.lora_rank,
        args.lora_alpha,
    )

    data_files = {
        "train": args.train_file,
        "validation": args.val_file,
    }
    dataset = load_dataset("json", data_files=data_files)
    if len(dataset["train"]) == 0:
        raise RuntimeError("Training split is empty.")
    if len(dataset["validation"]) == 0:
        raise RuntimeError("Validation split is empty. Increase data size or lower --val_ratio.")

    train_dataset = dataset["train"].map(
        lambda batch: formatting_prompts_func(batch, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
        num_proc=args.dataset_num_proc,
        desc="applying chat template to train split",
    )
    eval_dataset = dataset["validation"].map(
        lambda batch: formatting_prompts_func(batch, tokenizer),
        batched=True,
        remove_columns=dataset["validation"].column_names,
        num_proc=args.dataset_num_proc,
        desc="Applying chat template to validation split..",
    )
    training_args = build_sft_config(args, SFTConfig)
    callbacks = [EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)]

    trainer = SFTTrainer(
        **build_trainer_kwargs(
            args=args,
            trainer_cls=SFTTrainer,
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            training_args=training_args,
            callbacks=callbacks,
        )
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
