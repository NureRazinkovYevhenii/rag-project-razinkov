"""Dense and lexical search over the same LawPilot chunks."""
from collections import defaultdict
from contextlib import closing
import re

import numpy as np
from rank_bm25 import BM25Okapi

from embeddings import CFG, CORPUS, encode, encoder, read_rows
from search import connect, retrieve

TOKEN = re.compile(r"[^\W_]+(?:['-][^\W_]+)*")
STOP = set("а і й та у в на до за із зі з про по від для що як які яка чи це при але або його їх її він я йому коли той таке може має щоб якщо вона цю треба мені можна".split())


def terms(text, width=CFG["prefix_chars"]):
    normalized = text.lower().replace("’", "'").replace("ʼ", "'")
    return [w[:width] if width and w.isalpha() else w
            for w in TOKEN.findall(normalized) if w not in STOP]


def fuse(dense, sparse, limit, k=60):
    """Input pairs are (chunk_id, native_score). Only one-based ranks affect RRF."""
    if limit <= 0 or k < 0:
        raise ValueError("Перевірте параметри RRF")
    scores = defaultdict(float)
    for ranking in (dense, sparse):
        seen = set()
        for position, (key, _) in enumerate(ranking, 1):
            if key in seen:
                raise ValueError(f"Повтор у списку: {key}")
            seen.add(key)
            scores[key] += 1 / (k + position)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]


class Hybrid:
    def __init__(self):
        self.rows = read_rows(CORPUS)
        self.by_id = {r["chunk_id"]: r for r in self.rows}
        self.bm25 = BM25Okapi([terms(r["text"]) for r in self.rows],
                              k1=CFG["bm25_k1"], b=CFG["bm25_b"])
        self.model = encoder()

    def lexical(self, question, limit, index=None, width=CFG["prefix_chars"]):
        scores = (index if index is not None else self.bm25).get_scores(terms(question, width))
        order = np.argsort(-scores, kind="stable")[:limit]
        return [(self.rows[i]["chunk_id"], float(scores[i])) for i in order if scores[i] > 0]

    def dense(self, question, limit=5):
        """Return K chunks from the lab 3 index without fusion."""
        if not question.strip() or limit < 1:
            raise ValueError("Потрібні непорожній запит і додатна глибина пошуку")
        vector = encode(self.model, [question], "query: ")[0]
        with closing(connect()) as db:
            return [{**self.by_id[p.payload["chunk_id"]], "cosine": p.score}
                    for p in retrieve(db, vector, limit)]

    def many(self, questions, limit=5):
        if not questions or any(not q.strip() for q in questions) or limit < 1:
            raise ValueError("Потрібні непорожні запити й додатна глибина пошуку")
        depth = max(CFG["candidate_depth"], limit)
        vectors = encode(self.model, questions, "query: ")
        results = []
        with closing(connect()) as db:
            for question, vector in zip(questions, vectors):
                dense = [(p.payload["chunk_id"], p.score) for p in retrieve(db, vector, depth)]
                sparse = self.lexical(question, depth)
                results.append({"dense": dense, "bm25": sparse,
                                "rrf": fuse(dense, sparse, limit, CFG["rrf_k"])})
        return results

    def search(self, question, limit=5):
        """Return the top K hybrid chunks including text and metadata."""
        ranked = self.many([question], limit)[0]["rrf"]
        return [{**self.by_id[key], "rrf_score": score} for key, score in ranked]


def positions(ranking):
    return {key: i for i, (key, _) in enumerate(ranking, 1)}


def compare(engine, items):
    results = engine.many([q["query"] for q in items], limit=10)
    observations = []
    for q, result in zip(items, results):
        target = q["relevant_chunk_id"]
        if q["evidence"] not in engine.by_id[target]["text"]:
            raise ValueError(f"Хибна розмітка {q['id']}")
        positions_by_method = {m: positions(r).get(target) for m, r in result.items()}
        observations.append({"id": q["id"], "target": target, "rank": positions_by_method,
                             "top10": {m: r[:10] for m, r in result.items()}})
    counts = {}
    for method in ("dense", "bm25", "rrf"):
        counts[method] = {str(k): sum((o["rank"][method] or k + 1) <= k for o in observations)
                          for k in (CFG["context_chunks"], 5, 10)}
    trials = []
    for width in (0, 4, 5, 6, 7):
        index = BM25Okapi([terms(r["text"], width) for r in engine.rows],
                          k1=CFG["bm25_k1"], b=CFG["bm25_b"])
        dev_ranks = []
        for q, ranking in zip(items, results):
            if q["split"] != "dev":
                continue
            sparse = engine.lexical(q["query"], CFG["candidate_depth"], index, width)
            merged = fuse(ranking["dense"], sparse, CFG["context_chunks"], CFG["rrf_k"])
            dev_ranks.append(positions(merged).get(q["relevant_chunk_id"]))
        trials.append({"prefix_chars": width, "hits": sum(r is not None for r in dev_ranks),
                       "n": len(dev_ranks), "context_ranks": dev_ranks})
    return {"n": len(items), "hits": counts, "observations": observations, "dev": trials}, results
