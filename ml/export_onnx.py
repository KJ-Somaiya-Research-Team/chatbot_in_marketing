"""Export the fine-tuned embedder to 8-bit ONNX, so the web app can run without PyTorch."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from rag.onnx_embedder import OnnxEmbedder  # noqa: E402

SOURCE = ROOT / "artifacts" / "embedder"
TARGET = ROOT / "backend" / "model"


class ClsEmbedding(torch.nn.Module):
    """bge models use the first token's vector as the sentence embedding."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids, attention_mask):
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]


def main() -> None:
    TARGET.mkdir(exist_ok=True)
    encoder = AutoModel.from_pretrained(SOURCE, attn_implementation="eager").eval()
    sample = AutoTokenizer.from_pretrained(SOURCE)(["one", "a longer example"], padding=True, return_tensors="pt")
    axes = {0: "batch", 1: "tokens"}
    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "model.onnx"
        torch.onnx.export(
            ClsEmbedding(encoder),
            (sample["input_ids"], sample["attention_mask"]),
            str(full),
            input_names=["input_ids", "attention_mask"],
            output_names=["embedding"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "embedding": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(str(full), str(TARGET / "model.onnx"), weight_type=QuantType.QInt8)
    shutil.copy(SOURCE / "tokenizer.json", TARGET / "tokenizer.json")

    texts = ["How do I get a refund?", "My order arrived late and the food was cold.", "Change the delivery address"]
    original = SentenceTransformer(str(SOURCE), device="cpu").encode(texts, normalize_embeddings=True)
    exported = OnnxEmbedder(TARGET).encode(texts)
    print("cosine similarity to original:", np.round((original * exported).sum(axis=1), 3))
    print(f"model size: {(TARGET / 'model.onnx').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
