"""Reproducible local passage and query encoding for LawPilot."""
import hashlib
import json
import os
from pathlib import Path
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = tomllib.loads((ROOT / "config/lawpilot.toml").read_text(encoding="utf-8"))["search"]
DATA = ROOT / "data"
MODEL = DATA / "e5"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
CORPUS = ROOT / "corpus/chunks.jsonl"
CACHE = ROOT / "index/embeddings.npz"
DIM = CFG["dimensions"]
MODEL_FILES = ("config.json", "model.safetensors", "modules.json", "1_Pooling/config.json",
               "sentence_bert_config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
               "tokenizer.json", "tokenizer_config.json")


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def corpus_hash():
    return hashlib.sha256(CORPUS.read_bytes()).hexdigest()


def prepare():
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=CFG["encoder"], revision=REVISION, local_dir=MODEL,
                      allow_patterns=list(MODEL_FILES))
    (MODEL / "revision.txt").write_text(REVISION, encoding="utf-8")


def encoder():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if not all((MODEL / name).is_file() for name in (*MODEL_FILES, "revision.txt")):
        raise FileNotFoundError("Спочатку виконайте python src/embeddings.py download")
    if (MODEL / "revision.txt").read_text(encoding="utf-8").strip() != REVISION:
        raise ValueError("Інша версія моделі")
    import torch
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(MODEL), device="cpu", local_files_only=True)
    if model.get_sentence_embedding_dimension() != DIM:
        raise ValueError("Неправильна розмірність моделі")
    return model


def encode(model, texts, prefix):
    inputs = [prefix + text for text in texts]
    lengths = model.tokenizer(inputs, truncation=False, padding=False, return_length=True)["length"]
    if max(lengths) > model.max_seq_length:
        raise ValueError("Вхід перевищує ліміт токенів E5")
    result = model.encode(inputs, normalize_embeddings=True, batch_size=16,
                          show_progress_bar=False, convert_to_numpy=True)
    if result.shape != (len(inputs), DIM) or not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-5):
        raise ValueError("Некоректні вектори")
    return result


def build_vectors():
    model = encoder()
    docs = read_rows(CORPUS)
    names = {r["doc_id"]: r["text"].splitlines()[0] for r in docs if r["chunk_index"] == 1}
    print(f"Кодування {len(docs)} фрагментів...", flush=True)
    body = encode(model, [r["text"] for r in docs], "passage: ")
    print(f"Кодування {len(names)} заголовків...", flush=True)
    headings = encode(model, list(names.values()), "passage: ")
    lookup = dict(zip(names, headings))
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, content=body, title=np.stack([lookup[r["doc_id"]] for r in docs]),
             corpus=corpus_hash(), revision=REVISION)
    print(f"Готово: {len(body)} × {DIM}")


def vectors(weight):
    if not 0 <= weight <= 1:
        raise ValueError(weight)
    with np.load(CACHE, allow_pickle=False) as cache:
        if str(cache["corpus"]) != corpus_hash() or str(cache["revision"]) != REVISION:
            raise ValueError("Кеш не відповідає корпусу або моделі")
        matrix = (1 - weight) * cache["content"] + weight * cache["title"]
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "build"])
    if parser.parse_args().action == "download":
        prepare()
    else:
        build_vectors()
