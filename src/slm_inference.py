
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen3-0.6B"

ADAPTER_PATH = (
    "/content/DefenceDoc-AI/models/defencedoc-qwen3-0.6b-lora"
)

class DefenceSLM:

    def __init__(self):

        print("Loading DefenceDoc-AI model...")

        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            ADAPTER_PATH
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            dtype=torch.float16 if self.device == "cuda"
            else torch.float32
        )

        self.model = PeftModel.from_pretrained(
            base_model,
            ADAPTER_PATH
        )

        self.model.to(self.device)
        self.model.eval()

        print("DefenceDoc-AI model loaded successfully!")

    def answer_question(self, document_text, question):

        instruction = f"""
You are DefenceDoc-AI, an assistant for defence procurement documents.

Answer the user's question using ONLY the supplied document.

Rules:
1. Do not invent facts.
2. If evidence is missing, say information is not available.
3. Keep answers clear and concise.
4. Mention page references when available.

DOCUMENT:
{document_text}

QUESTION:
{question}
"""

        messages = [
            {
                "role": "user",
                "content": instruction
            }
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(self.device)

        with torch.no_grad():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        answer = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        return answer.strip()


if __name__ == "__main__":

    ai = DefenceSLM()

    document = """
    The Acceptance of Necessity (AoN) was approved
    by the competent authority.
    """

    question = "What does AoN mean?"

    response = ai.answer_question(
        document,
        question
    )

    print("\nDEFENCEDOC-AI RESPONSE:")
    print(response)
