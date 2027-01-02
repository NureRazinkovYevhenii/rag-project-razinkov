"""Offline checks of ranking and the Ollama response contract."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hybrid import fuse, terms
from rag import generate, validate

QUESTION = "Коли відчиняється крамниця?"
TEXT = "Крамниця працює з дев’ятої години."
CONTEXT = [dict(chunk_id=str(i), text=text, act="a", law="l", article=str(i),
                revision="2026", url=f"test/{i}")
           for i, text in enumerate(["Інший фрагмент.", TEXT, "Третій фрагмент."], 1)]


def payload(citations, answer=TEXT):
    return json.dumps(dict(citations=citations, answer=answer))


def response(raw):
    return SimpleNamespace(message=SimpleNamespace(content=raw))


class RankingTests(unittest.TestCase):
    def test_rrf_ranks_not_scores(self):
        result = fuse([("a", 1), ("b", 0)], [("b", 500), ("c", 40)], 2)
        self.assertEqual([k for k, _ in result], ["b", "a"])
        self.assertAlmostEqual(result[0][1], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(result[1][1], 1 / 61)

    def test_tie_and_missing_list(self):
        self.assertEqual(fuse([("b", 1)], [("a", 1)], 1)[0][0], "a")
        self.assertEqual(fuse([("b", 1)], [], 2), [("b", 1 / 61)])
        with self.assertRaises(ValueError):
            fuse([("b", 1), ("b", 1)], [], 1)

    def test_normalization(self):
        self.assertEqual(terms("Чи РЕКЛАМНИЙ лист 2026?"), ["рекла", "лист", "2026"])
        self.assertEqual(terms("зв’язок"), terms("зв'язок"))
        self.assertEqual(terms("покупцеві", 0), ["покупцеві"])


class ContractTests(unittest.TestCase):
    def test_metadata_from_current_context(self):
        result = validate(payload([2], TEXT.replace("’", "'")), CONTEXT)
        self.assertEqual(result["citations"][0]["url"], "test/2")
        self.assertEqual(result["status"], "answered")

    def test_wrong_id_or_text(self):
        for ids in ([], [0], [-1], [1], [2, 2], [2, 1], [4], ["2"], [True]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                validate(payload(ids), CONTEXT)
        for text in ("", TEXT + " [99]", "Працює з восьмої години.", TEXT + "; зайві слова тут"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                validate(payload([2], text), CONTEXT)

    def test_retry(self):
        client = Mock()
        client.chat.side_effect = [response(payload([9])), response(payload([2]))]
        result = generate(QUESTION, CONTEXT, client)
        self.assertEqual((result["status"], result["attempts"]), ("answered", 2))
        self.assertEqual(len(result["validation_errors"]), 1)

    def test_stop_after_two_failures(self):
        client = Mock()
        client.chat.side_effect = [response("bad json"), response(payload([1]))]
        result = generate(QUESTION, CONTEXT, client)
        self.assertEqual((result["status"], client.chat.call_count), ("unverified", 2))
        self.assertEqual(result["citations"], [])
        self.assertNotIn(TEXT, result["answer"])

    def test_refusal(self):
        client = Mock()
        client.chat.return_value = response(payload([], ""))
        result = generate(QUESTION, CONTEXT, client)
        self.assertEqual((result["status"], client.chat.call_count), ("refused", 1))

    def test_no_server_is_not_a_refusal(self):
        client = Mock()
        client.chat.side_effect = ConnectionError
        with self.assertRaises(ConnectionError):
            generate(QUESTION, CONTEXT, client)


if __name__ == "__main__":
    unittest.main()
