"""LoRA fine-tuning starter for DefenceDoc-AI; run from repository root."""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model

MODEL = "Qwen/Qwen3-0.6B"
DATA = Path("training/train.jsonl")
OUT = "models/defencedoc-qwen3-0.6b-lora"
MAX_LEN = 1024

class TrainingData(Dataset):
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.rows = [json.loads(x) for x in DATA.read_text(encoding="utf-8").splitlines() if x.strip()]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        user = r["instruction"] + "\n\nDOCUMENT TEXT:\n" + r["input"]
        prompt = self.tok.apply_chat_template([{"role":"user","content":user}], tokenize=True,
                                               add_generation_prompt=True, enable_thinking=False)
        full = self.tok.apply_chat_template(
            [{"role":"user","content":user},{"role":"assistant","content":r["output"]}],
            tokenize=True, add_generation_prompt=False, enable_thinking=False)
        ids = full[:MAX_LEN]
        labels = ids.copy()
        labels[:min(len(prompt),len(labels))] = [-100] * min(len(prompt),len(labels))
        return {"input_ids":torch.tensor(ids), "attention_mask":torch.ones(len(ids),dtype=torch.long),
                "labels":torch.tensor(labels)}

def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    dtype = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
             else torch.float16 if torch.cuda.is_available() else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    model.print_trainable_parameters()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=OUT, num_train_epochs=3,
            per_device_train_batch_size=1, gradient_accumulation_steps=8,
            learning_rate=2e-4, logging_steps=1, save_strategy="epoch",
            report_to="none", fp16=(dtype==torch.float16 and torch.cuda.is_available()),
            bf16=(dtype==torch.bfloat16 and torch.cuda.is_available()),
            optim="adamw_torch", remove_unused_columns=False),
        train_dataset=TrainingData(tok),
        data_collator=DataCollatorForSeq2Seq(tokenizer=tok,padding=True,label_pad_token_id=-100),
        processing_class=tok)
    trainer.train()
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    print("SUCCESS: LoRA adapter saved at", Path(OUT).resolve())

if __name__ == "__main__": main()
