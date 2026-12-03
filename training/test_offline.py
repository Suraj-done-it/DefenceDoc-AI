"""Run after the base model has been cached and LoRA training has succeeded."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE="Qwen/Qwen3-0.6B"
ADAPTER="models/defencedoc-qwen3-0.6b-lora"
doc=("The Acceptance of Necessity (AoN) was approved. The Ministry issued a "
     "Request for Information (RFI). The Technical Evaluation Committee (TEC) "
     "examined the technical specifications.")
tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
base=AutoModelForCausalLM.from_pretrained(BASE,torch_dtype="auto",local_files_only=True)
model=PeftModel.from_pretrained(base,ADAPTER,local_files_only=True).eval()
prompt=tok.apply_chat_template([{"role":"user","content":
    "Extract acronyms and summarize only the evidence. Do not invent facts.\n"+doc}],
    tokenize=False,add_generation_prompt=True,enable_thinking=False)
inputs=tok(prompt,return_tensors="pt")
with torch.no_grad():
    out=model.generate(**inputs,max_new_tokens=180,do_sample=False,
                       pad_token_id=tok.eos_token_id)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:],skip_special_tokens=True))
