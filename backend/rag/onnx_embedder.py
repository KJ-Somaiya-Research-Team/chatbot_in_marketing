"""Runs the exported embedding model with ONNX Runtime. Matches the SentenceTransformer encode call."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MAX_TOKENS = 512


class OnnxEmbedder:
    def __init__(self, folder: Path) -> None:
        self.tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False  # keeps memory low on small servers
        self.session = ort.InferenceSession(
            str(Path(folder) / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts: str | list[str], **_) -> np.ndarray:
        single = isinstance(texts, str)
        rows = []
        for text in [texts] if single else texts:
            encoded = self.tokenizer.encode(text)
            rows.append(
                self.session.run(
                    None,
                    {
                        "input_ids": np.array([encoded.ids], dtype=np.int64),
                        "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
                    },
                )[0][0]
            )
        vectors = np.stack(rows)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors[0] if single else vectors
