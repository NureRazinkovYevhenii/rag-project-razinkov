"""Reproduce the retrieval comparison and seven live generation cases."""
import argparse
from pathlib import Path

from hybrid import Hybrid, compare
from embeddings import ROOT, CFG
from search import cases, save
from rag import local_model, answer, display, GEN

EXAMPLES = ("Q02", "Q06", "Q08", "Q12", "Q15", "Q03")
NEGATIVE = "Скільки гривень коштує доставка посилки масою два кілограми з Києва до Львова Новою поштою?"


def run(out):
    engine = Hybrid()
    items = cases(engine.rows)
    stats, ranks = compare(engine, items)
    stats["config"] = dict(CFG)
    print(stats["hits"], flush=True)
    save(out/"stats.json", stats)
    selected = {q["id"]:(q["query"], r) for q,r in zip(items, ranks)}
    client = local_model()
    model = next(m for m in client.list().models if m.model == GEN["model"])
    results = []
    for key in (*EXAMPLES, "N01"):
        question, ranking = selected.get(key, (NEGATIVE, None))
        if ranking is None:
            ranking = engine.many([question], limit=10)[0]
        result = answer(engine, question, ranking, client)
        display(result)
        results.append(dict(id=key, **result,
                            top5={m:r[:5] for m,r in ranking.items()}))
        save(out/"examples.json", {"model_digest":model.digest,"cases":results})
        print(f"{key}: {result['validation_errors']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"data/lab4-run")
    run(parser.parse_args().output)
