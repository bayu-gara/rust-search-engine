"""Generate independent reference data from original BERT weights, offline."""
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import transformers
from transformers import BertModel, BertTokenizer

root = Path(".stage1")
torch.set_num_threads(1)
# Use the Python WordPiece implementation, independent of the Rust tokenizer.
tokenizer = BertTokenizer.from_pretrained(root, local_files_only=True)
model = BertModel.from_pretrained(root, local_files_only=True,
                                  use_safetensors=True).eval()
cases = [
    {"query": "How do I reduce database connection contention?"},
    {"title": "Connection pools", "body": "Reuse existing database connections."},
    {"title": "", "body": "Café naïve — 東京, Δ and UTF-8."},
    {"query": "Why?"},
    # Two special tokens bring these to 511, 512 and 513 before truncation.
    *({"title": "", "body": "first " + "test " * (n - 2) + "last"}
      for n in (509, 510, 511)),
]
with torch.inference_mode():
    for case in cases:
        if "query" in case:
            text = "Represent this sentence for searching relevant passages: " + case["query"]
        else:
            text = "\n".join(filter(None, [case["title"], case["body"]]))
        inputs = tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
        cls = model(**inputs).last_hidden_state[0, 0]
        case["ids"] = inputs.input_ids[0].tolist()
        case["mask"] = inputs.attention_mask[0].tolist()
        case["vector"] = torch.nn.functional.normalize(cls, dim=0).tolist()

assert [len(c["ids"]) for c in cases[-3:]] == [511, 512, 512]
assert cases[-1]["ids"][1] == tokenizer.convert_tokens_to_ids("first")
assert cases[-1]["ids"][-2] == tokenizer.convert_tokens_to_ids("test")
fixture = root / "reference.json"
fixture.write_text(json.dumps(cases, allow_nan=False, ensure_ascii=False), encoding="utf-8")
print("PyTorch", torch.__version__, "Transformers", transformers.__version__)
print("Lengths", [len(c["ids"]) for c in cases])
print("Fixture SHA256", hashlib.sha256(fixture.read_bytes()).hexdigest())
