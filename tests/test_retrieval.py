"""Offline regression checks, including the complete local collection."""
import json
import sys
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import search


class RetrievalTests(unittest.TestCase):
    def test_cutoffs(self):
        stats = search.metrics([1, 5, 6, 10, 11])
        self.assertEqual((stats["hits5"], stats["hits10"]), (2, 4))

    def test_labels(self):
        rows = search.read_rows(search.CORPUS)
        cases = search.cases(rows)
        self.assertEqual(len(cases), 25)
        self.assertEqual(len({q["relevant_chunk_id"] for q in cases}), 25)
        self.assertEqual(sum(q["split"] == "test" for q in cases), 10)
        with self.assertRaises((KeyError, ValueError)):
            search.cases(rows + [rows[0]])

    def test_stored_ranks(self):
        stats = json.loads((search.REPORT / "stats.json").read_text("utf-8"))
        self.assertEqual(search.choose(stats["trials"])["weight"], search.current()["weight"])
        for group, expected in stats["metrics"].items():
            results = [r for r in stats["results"] if group in ("all", r["split"])]
            self.assertEqual(search.metrics([r["rank"] for r in results]), expected)
            for r in results:
                top = [h["chunk_id"] for h in r["top10"]]
                self.assertEqual(len(set(top)), 10)
                if r["rank"] <= 10:
                    self.assertEqual(top[r["rank"]-1], r["relevant_chunk_id"])
                else:
                    self.assertNotIn(r["relevant_chunk_id"], top)

    def test_roundtrip(self):
        docs = search.read_rows(search.CORPUS)
        matrix = search.vectors(search.current()["weight"])
        self.assertEqual(matrix.shape, (len(docs), search.DIM))
        with closing(search.connect()) as db:
            self.assertEqual(db.count(search.COLLECTION).count, len(docs))
            for i in range(0, len(docs), 128):
                group = docs[i:i+128]
                saved = db.retrieve(search.COLLECTION,
                                    ids=[search.point_id(r["chunk_id"]) for r in group],
                                    with_vectors=True, with_payload=True)
                points = {p.id:p for p in saved}
                for j, doc in enumerate(group):
                    point = points[search.point_id(doc["chunk_id"])]
                    self.assertEqual(point.payload, doc)
                    np.testing.assert_allclose(point.vector, matrix[i+j], atol=1e-6)
            hits = search.retrieve(db, matrix[0])
            self.assertEqual(len(hits), 5)
            self.assertEqual(hits[0].payload["chunk_id"], docs[0]["chunk_id"])


if __name__ == "__main__":
    unittest.main()
