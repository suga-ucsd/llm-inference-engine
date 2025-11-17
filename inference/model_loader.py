# inference/model_loader.py
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import torch

class ModelLoader:
    def __init__(self, model_name="gpt2", device=None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._load()

    def _load(self):
        print(f"Loading model {self.model_name} to {self.device} ...")
        self.tokenizer = GPT2TokenizerFast.from_pretrained(self.model_name)
        # Make sure tokenizer has pad token
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        self.model = GPT2LMHeadModel.from_pretrained(self.model_name)
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded.")

    def encode(self, text):
        return self.tokenizer.encode(text, return_tensors="pt").to(self.device)

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

