"""LawPilot dense retrieval, local Qdrant storage and Recall@k experiment."""
import argparse
from contextlib import closing
import json
import sqlite3
import uuid

import numpy as np
from qdrant_client import QdrantClient, models

from embeddings import CFG, ROOT, DIM, CORPUS, REVISION, read_rows, encoder, encode, vectors, corpus_hash

STORE = ROOT / CFG["storage"]
SET = ROOT / "tests/eval-set.jsonl"
REPORT = ROOT / "reports/lab-3"
MANIFEST = ROOT / "index/manifest.json"
COLLECTION = "lawpilot_lab3"
WEIGHTS = (0.0, 0.15, 0.30, 0.45, 0.60)
DEMO = ("Q01", "Q02", "Q03", "Q04", "Q05")


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def cases(rows):
    items = read_rows(SET)
    lookup = {r["chunk_id"]: r for r in rows}
    if len(lookup) != len(rows) or len(set(q["id"] for q in items)) != len(items):
        raise ValueError("Повторний ідентифікатор")
    if len({q["query"] for q in items}) != len(items):
        raise ValueError("Повторне запитання")
    for q in items:
        if not q["evidence"] or q["evidence"] not in lookup[q["relevant_chunk_id"]]["text"]:
            raise ValueError(q["id"])
    if {q["split"] for q in items} != {"dev", "test"}:
        raise ValueError("Потрібні дві підвибірки")
    return items


def metrics(ranks):
    return {"n": len(ranks), "hits5": sum(r <= 5 for r in ranks),
            "hits10": sum(r <= 10 for r in ranks),
            "mrr": round(sum(1/r for r in ranks)/len(ranks), 6)}


def choose(trials):
    # No control queries here. Prefer the smaller weight in case of a tie.
    return max(trials, key=lambda t: (t["hits5"], t["hits10"], t["mrr"], -t["weight"]))


def tune(rows, items, queries):
    ids = {r["chunk_id"]: i for i, r in enumerate(rows)}
    dev = [(ids[q["relevant_chunk_id"]], v) for q, v in zip(items, queries) if q["split"] == "dev"]
    trials = []
    for weight in WEIGHTS:
        matrix = vectors(weight)
        ranks = []
        for target, query in dev:
            scores = matrix @ query
            order = np.argsort(-scores, kind="stable")
            ranks.append(int(np.flatnonzero(order == target)[0]) + 1)
        trials.append(dict(weight=weight, **metrics(ranks), ranks=ranks))
    return trials


def point_id(chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "lawpilot/" + chunk_id))


def local_client():
    # Python 3.11+ exposes SQLite's thread mode. Avoid a redundant in-memory probe.
    return QdrantClient(path=str(STORE), force_disable_check_same_thread=sqlite3.threadsafety == 3)


def build(rows, weight):
    matrix = vectors(weight)
    if matrix.shape != (len(rows), DIM) or not np.isfinite(matrix).all():
        raise ValueError("Некоректна матриця")
    if CFG["distance"] != "cosine":
        raise ValueError("Очікується косинусна подібність")
    with closing(local_client()) as db:
        if not db.collection_exists(COLLECTION):
            db.create_collection(COLLECTION, vectors_config=models.VectorParams(
                size=DIM, distance=models.Distance.COSINE))
        existing = db.count(COLLECTION).count
        if existing not in (0, len(rows)):
            raise ValueError("Інший корпус у сховищі. Виберіть новий каталог storage.")
        for start in range(0, len(rows), 128):
            batch = rows[start:start+128]
            db.upsert(COLLECTION, points=[
                models.PointStruct(id=point_id(row["chunk_id"]), vector=v.tolist(), payload=row)
                for row, v in zip(batch, matrix[start:start+len(batch)])
            ])
        if db.count(COLLECTION).count != len(rows):
            raise ValueError("Змінився набір ключів")
        # Confirm all stored metadata and vectors before serving the index.
        for start in range(0, len(rows), 128):
            batch = rows[start:start+128]
            saved = db.retrieve(COLLECTION, ids=[point_id(r["chunk_id"]) for r in batch],
                                with_vectors=True, with_payload=True)
            lookup = {p.id:p for p in saved}
            for i, row in enumerate(batch):
                p = lookup[point_id(row["chunk_id"])]
                if p.payload != row or not np.allclose(p.vector, matrix[start+i], atol=1e-6):
                    raise ValueError(row["chunk_id"])
    save(STORE / "lawpilot.json", manifest(weight, len(rows)))
    print(f"Qdrant: {len(rows)} × {DIM}, вага заголовка {weight:.2f}")


def manifest(weight, count):
    return dict(weight=weight, count=count, dimensions=DIM, model=CFG["encoder"],
                revision=REVISION, corpus=corpus_hash(), distance=CFG["distance"])


def current():
    meta = json.loads(MANIFEST.read_text("utf-8"))
    if meta != manifest(meta["weight"], meta["count"]):
        raise ValueError("Параметри індексу не відповідають даним")
    return meta


def connect():
    local = STORE / "lawpilot.json"
    if not local.exists() or json.loads(local.read_text("utf-8")) != current():
        raise ValueError("Спочатку виконайте python src/search.py --restore")
    return local_client()


def retrieve(db, query, limit=5):
    return db.query_points(collection_name=COLLECTION, query=query.tolist(),
                           limit=limit, with_payload=True).points


def check(items):
    """Recalculate top-k from the persisted index without tuning or rewriting it."""
    queries = encode(encoder(), [q["query"] for q in items], "query: ")
    ranks = []
    with closing(connect()) as db:
        count = db.count(COLLECTION).count
        if count != current()["count"]:
            raise ValueError("Неповна колекція")
        print(f"Qdrant | {count} векторів | {DIM} виміри")
        for item, query in zip(items, queries):
            ids = [p.payload["chunk_id"] for p in retrieve(db, query, 10)]
            key = item["relevant_chunk_id"]
            rank = ids.index(key) + 1 if key in ids else None
            if not rank or rank > 5:
                print(f"{item['id']}   {key}   позиція {rank or '>10'}")
            ranks.append(rank)
    for split in ("dev", "test", "all"):
        group = [r for item, r in zip(items, ranks) if split == "all" or item["split"] == split]
        for k in (5, 10):
            n = sum(r is not None and r <= k for r in group)
            print(f"{split:4}  Recall@{k:<2}  {n}/{len(group)}  {n / len(group):.2%}")
    return ranks


def evaluate(rows, items):
    queries = encode(encoder(), [q["query"] for q in items], "query: ")
    trials = tune(rows, items, queries)
    for t in trials:
        print(f"dev: вага {t['weight']:.2f} | top-5 {t['hits5']}/{t['n']} | "
              f"top-10 {t['hits10']}/{t['n']} | MRR {t['mrr']:.4f}")
    best = choose(trials)
    weight = best["weight"]
    build(rows, weight)
    save(MANIFEST, manifest(weight, len(rows)))
    results = []
    with closing(connect()) as db:
        for item, query in zip(items, queries):
            points = db.query_points(COLLECTION, query=query.tolist(), limit=len(rows),
                                     with_payload=["chunk_id"]).points
            ids = [p.payload["chunk_id"] for p in points]
            target = item["relevant_chunk_id"]
            rank = ids.index(target) + 1
            results.append({**item, "rank":rank, "score":points[rank-1].score,
                            "top10":[{"chunk_id":p.payload["chunk_id"], "score":p.score}
                                     for p in points[:10]]})
    groups = {g:metrics([r["rank"] for r in results if g=="all" or r["split"]==g])
              for g in ("dev", "test", "all")}
    if [r["rank"] for r in results if r["split"]=="dev"] != best["ranks"]:
        raise ValueError("Позиції Qdrant відрізняються від результатів точного пошуку")
    size = sum(p.stat().st_size for p in STORE.rglob("*") if p.is_file()
               and p.name not in (".lock", "lawpilot.json"))
    for name, g in groups.items():
        print(f"{name}: Recall@5 = {g['hits5'] / g['n']:.2%}, Recall@10 = {g['hits10'] / g['n']:.2%}")
    print(f"Розмір індексу Qdrant: {size} байт")
    save(REPORT/"stats.json", dict(**current(), storage_bytes=size, trials=trials,
                                   metrics=groups, results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--restore", action="store_true", help="Відновити локальне сховище")
    group.add_argument("--evaluate", action="store_true", help="Підібрати вагу та оцінити пошук")
    group.add_argument("--check", action="store_true", help="Перевірити Recall без змін індексу")
    group.add_argument("--demo", action="store_true", help="Показати п’ять прикладів")
    parser.add_argument("--brief", action="store_true", help="Стисла видача для демонстрації")
    args = parser.parse_args()
    if args.query and (args.restore or args.evaluate or args.demo or args.check):
        parser.error("Виберіть запит або один зі службових режимів")
    if args.check:
        check(cases(read_rows(CORPUS)))
        return
    if args.restore or args.evaluate:
        rows = read_rows(CORPUS)
        if args.restore:
            build(rows, current()["weight"])
        else:
            evaluate(rows, cases(rows))
        return
    if args.demo:
        prompts = [q["query"] for q in read_rows(SET) if q["id"] in DEMO]
    elif args.query and args.query.strip():
        prompts = [args.query.strip()]
    else:
        parser.error("Введіть запит у лапках")
    queries = encode(encoder(), prompts, "query: ")
    with closing(connect()) as db:
        for prompt, query in zip(prompts, queries):
            print("\n" + prompt)
            for i, point in enumerate(retrieve(db, query), 1):
                r = point.payload
                print(f"{i}. {point.score:.5f}  {r['chunk_id']}  {r['act']}, ст. {r['article']}")
                if not args.brief:
                    print(r["text"], r["url"], sep="\n")


if __name__ == "__main__":
    main()
