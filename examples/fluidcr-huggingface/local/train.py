"""A plain Hugging Face Trainer finetune. It holds no FluidCR code.

Run it under fluidcr-launcher and it checkpoints on request and comes back on
the same step, epoch and batch, with the optimizer, LR scheduler, loss scaler,
RNG states and TrainerState.

    fluidcr-launcher python train.py

Settings come from the environment so the same file serves the local run and
the Kubernetes examples:

    MODEL_ID     model to finetune (default Qwen/Qwen2.5-0.5B); empty builds a
                 small randomly initialised Llama instead, for a cluster with
                 no access to the Hugging Face hub
    MAX_STEPS    optimizer steps (default 120); 0 uses EPOCHS instead
    EPOCHS       epochs when MAX_STEPS=0 (default 3)
    BATCH        per-device batch size (default 2)
    GRAD_ACCUM   gradient accumulation steps (default 2)
    SEQ_LEN      tokens per sample (default 128)
    PRECISION    bf16, fp16 or fp32 (default bf16)
    LORA         1 trains a LoRA adapter instead of the whole model
    STEP_DELAY   seconds to sleep per step, to keep a demo run slow enough to
                 interrupt by hand (default 0)
"""

import os
import time

import torch
import transformers
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-0.5B")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "120"))
EPOCHS = float(os.environ.get("EPOCHS", "3"))
BATCH = int(os.environ.get("BATCH", "2"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))
SEQ_LEN = int(os.environ.get("SEQ_LEN", "128"))
PRECISION = os.environ.get("PRECISION", "bf16")
LORA = os.environ.get("LORA", "0") == "1"
STEP_DELAY = float(os.environ.get("STEP_DELAY", "0"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/tmp/fluidcr-hf-out")


class TokenBlocks(Dataset):
    """Fixed-length token blocks from a seeded RNG: no dataset to download.

    A small pool of sequences is cycled so the loss falls quickly and a resumed
    run is easy to compare against one that was never interrupted.
    """

    def __init__(self, n_samples, seq_len, vocab_size, seed=1234):
        generator = torch.Generator().manual_seed(seed)
        pool = torch.randint(0, min(vocab_size, 512), (32, seq_len), generator=generator)
        self.data = pool[torch.arange(n_samples) % pool.shape[0]]

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, index):
        ids = self.data[index]
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}


class Progress(TrainerCallback):
    """One line per step, in the shape checkpoint-restore.sh checks."""

    def on_step_end(self, args, state, control, **kwargs):
        epoch = int(state.epoch or 0)
        loss = next((entry["loss"] for entry in reversed(state.log_history)
                     if "loss" in entry), float("nan"))
        print(f"Epoch {epoch} | Step {state.global_step}/{state.max_steps} "
              f"| loss {loss:.4f}", flush=True)
        if STEP_DELAY:
            time.sleep(STEP_DELAY)
        return control


def build_model():
    if MODEL_ID:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
        return model, len(tokenizer)
    # No hub access: a small model of the same shape, randomly initialised.
    config = transformers.LlamaConfig(
        vocab_size=512, hidden_size=256, intermediate_size=512,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
    )
    return AutoModelForCausalLM.from_config(config), config.vocab_size


def main():
    set_seed(42)
    model, vocab_size = build_model()
    if LORA:
        import peft

        model = peft.get_peft_model(model, peft.LoraConfig(
            r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0, task_type="CAUSAL_LM",
        ))
        model.print_trainable_parameters()

    steps = MAX_STEPS or 1000
    dataset = TokenBlocks(BATCH * GRAD_ACCUM * steps * 2, SEQ_LEN, vocab_size)
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        max_steps=(MAX_STEPS if MAX_STEPS else -1),
        num_train_epochs=EPOCHS,
        logging_steps=1,
        save_strategy="no",
        bf16=(PRECISION == "bf16"),
        fp16=(PRECISION == "fp16"),
        optim="adamw_torch",
        report_to=[],
        seed=42,
        data_seed=42,
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset,
                      callbacks=[Progress()])
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model {MODEL_ID or 'tiny-llama'} | {total / 1e6:.1f}M parameters, "
          f"{trainable / 1e6:.3f}M trainable | precision {PRECISION}", flush=True)
    trainer.train()
    print(f"done | final step {trainer.state.global_step} "
          f"| final epoch {trainer.state.epoch}", flush=True)


if __name__ == "__main__":
    main()
