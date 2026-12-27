"""Перевірка локальної генерації з одним наперед заданим фрагментом."""
import json
import sys
import tomllib
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "ч. 1 ст. 7 Закону України «Про електронну комерцію»"
LINK = "https://zakon.rada.gov.ua/laws/show/675-19#Text"
# Дослівний уривок із переліку відомостей про продавця.
EXCERPT = ("щодо включення податків у розрахунок вартості товару, роботи, "
           "послуги та, у разі доставки товару, - інформація про вартість доставки")
CASES = [
    ("Яку інформацію про доставку товару має надати продавець?", "вартість доставки"),
    ("Який граничний строк доставки у днях встановлено в уривку?", None),
]


def generate(question, settings):
    prompt = (
        "Знайди в уривку дослівну коротку відповідь на запитання. "
        "Поверни JSON з полями quote (точна цитата без змін) і source (номер джерела 1). "
        "Якщо в уривку немає відповіді, поверни порожній рядок quote та source 0. "
        "Не додавай пояснень.\n"
        f"Уривок [1] {EXCERPT}\nЗапитання: {question}"
    )
    schema = {
        "type": "object",
        "properties": {"quote": {"type": "string"},
                       "source": {"type": "integer", "enum": [0, 1]}},
        "required": ["quote", "source"],
        "additionalProperties": False,
    }
    payload = dict(model=settings["model"], prompt=prompt, stream=False,
                   format=schema, options=dict(temperature=settings["temperature"],
                                               seed=42, num_predict=200))
    req = Request("http://127.0.0.1:11434/api/generate",
                  data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as reply:
        return json.loads(json.load(reply)["response"])


def validate(result):
    if not isinstance(result, dict):
        raise ValueError("Очікувався об’єкт JSON")
    ref, quote = result.get("source"), result.get("quote")
    if type(ref) is not int or not isinstance(quote, str):
        raise ValueError("Неправильний тип поля")
    if ref == 0 and quote == "":
        return None
    if ref == 1 and quote.strip() and quote in EXCERPT:
        return quote
    raise ValueError("Цитату або номер джерела не підтверджено")


def main():
    with (ROOT / "config/lawpilot.toml").open("rb") as file:
        settings = tomllib.load(file)["generation"]
    print(f'LawPilot | {settings["model"]} | Один фіксований уривок, без пошуку')
    print(f"[1] {SOURCE}\n{LINK}\n«{EXCERPT}»")
    passed = 0
    for question, expected in CASES:
        print(f"\n{question}", flush=True)
        try:
            quote = validate(generate(question, settings))
        except (URLError, OSError, KeyError, ValueError, TypeError) as error:
            print(f"Помилка перевірки: {error}", file=sys.stderr)
            continue
        print(f"«{quote}» [1]" if quote else "В уривку бракує відомостей для відповіді.")
        ok = quote is None if expected is None else bool(quote and expected in quote)
        passed += int(ok)
    print(f"Пройдено перевірок: {passed}/{len(CASES)}")
    return int(passed != len(CASES))


if __name__ == "__main__":
    sys.exit(main())
