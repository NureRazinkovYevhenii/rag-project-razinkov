"""Build and audit LawPilot's frozen Ukrainian legislation corpus (Python 3.11+)."""
import argparse
import hashlib
import html
import json
import random
import re
import statistics
import tomllib
import unicodedata
from bisect import bisect_right
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "corpus"
SNAPSHOT = OUT / "rada-2026-12-27.zip"
REPORT = ROOT / "reports/lab-2"
CFG = tomllib.loads((ROOT / "config/lawpilot.toml").read_text("utf-8"))["corpus"]
SOURCE = "https://data.rada.gov.ua/ogd/zak/perv/"
TOKENIZER = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/tokenizer.json"
TOKEN_HASH = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
# Inclusive ranges include subarticles with hyphenated numbers.
RANGES = {
    "435-15": [(50, 112), (177, 268), (418, 1129)],
    "2755-17": [(15, 21), (42, 60), (177, 177), (291, 300)],
    "675-19": [(1, 19)],
    "755-15": [(1, 37)],
    "851-15": [(1, 18)],
}
SEED = 2026
HEADING = re.compile(r"^Стаття (\d+(?:-\d+)*)\.\s*(.*)$")
SECTION = re.compile(r"^(?:§|(?:Глава|Розділ|Книга|Підрозділ|Прикінцеві положення)\s)", re.I)
WORD = re.compile(r"[а-яіїєґ]+(?:[’'][а-яіїєґ]+)*")


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def download(url, path):
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())


def freeze():
    """Keep five original files and the corresponding rows from the public register."""
    if SNAPSHOT.exists():
        raise FileExistsError("Знімок уже існує. Для повторного запуску виконайте build.")
    download(SOURCE + "text/texts.zip", RAW / "texts.zip")
    download(SOURCE + "texts.json", RAW / "texts.json")
    rows = json.loads((RAW / "texts.json").read_bytes())
    selected = [r for r in rows if r["nreg"] in RANGES]
    if Counter(r["nreg"] for r in selected) != Counter(RANGES.keys()):
        raise ValueError("Реєстр має містити один запис на кожний акт")
    OUT.mkdir(exist_ok=True)
    with ZipFile(RAW / "texts.zip") as source:
        files = {}
        for row in selected:
            name = row["file"]
            if not re.fullmatch(r"d\d+\.htm", name):
                raise ValueError(name)
            data = source.read(name)
            if len(data) != row["size"] or row["datred"] > 20261227:
                raise ValueError(f"Невідповідність версії або розміру {name}")
            files[name] = data
    with ZipFile(SNAPSHOT, "x", ZIP_DEFLATED) as target:
        target.writestr("registry.json", json.dumps(selected, ensure_ascii=False, indent=2))
        for name, data in files.items():
            target.writestr(name, data)


def plain(fragment):
    fragment = re.sub(r"<br\s*/?>", " ", fragment, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", "", fragment))
    return " ".join(unicodedata.normalize("NFC", text).replace("\u00ad", "").split())


def candidates(raw, row):
    """Parse Rada's paragraph markup, preserving inline hyphens and article anchors."""
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("cp1251")
    nreg = row["nreg"]
    revision = date.fromisoformat(str(row["datred"])).isoformat()
    title = plain(re.search(r"<title>(.*?)</title>", content, re.S)[1])
    name, number = title.split(" | від ")
    doc = None
    for match in re.finditer(r"<p\b[^>]*>(.*?)</p>", content, re.I | re.S):
        fragment = match[1]
        text = plain(fragment)
        heading = HEADING.match(text)
        if heading or SECTION.match(text):
            if doc:
                yield doc
                doc = None
            if not heading:
                continue
            art = heading[1]
            base = int(art.split("-")[0])
            if not any(a <= base <= b for a, b in RANGES[nreg]):
                continue
            anchor = re.search(r'<a name="(n\d+)"', fragment)[1]
            doc = dict(doc_id=f"{nreg}:{revision}:{art}", nreg=nreg, law=name,
                       act=number.split("№ ")[-1], revision=revision, article=art,
                       url=f"https://zakon.rada.gov.ua/laws/show/{nreg}/ed{row['datred']}#{anchor}",
                       paragraphs=[text])
        elif doc and text:
            doc["paragraphs"].append(text)
    if doc:
        yield doc


def clean(doc):
    paragraphs = doc.pop("paragraphs")
    if re.search(r"виключено|втратила чинність", paragraphs[0], re.I):
        return "excluded"
    parts = []
    for line in paragraphs:
        if line.startswith(("{", "/-{")):
            continue
        line = re.sub(r"\{[^{}]*\}", "", line).strip()
        if not line or re.fullmatch(r"[\d.\- ]+(?:виключено[.;]?)?", line, re.I):
            continue
        parts.append(line)
    doc["text"] = "\n".join(parts)
    if len(doc["text"]) < 100:
        return "short"
    return "kept"


def documents():
    docs, counts = [], {}
    with ZipFile(SNAPSHOT) as archive:
        registry = {r["nreg"]: r for r in json.loads(archive.read("registry.json"))}
        for name in RANGES:
            row = registry[name]
            counts[name] = dict(raw=0, excluded=0, short=0, kept=0, chunks=0)
            for doc in candidates(archive.read(row["file"]), row):
                counts[name]["raw"] += 1
                status = clean(doc)
                counts[name][status] += 1
                if status == "kept":
                    docs.append(doc)
    if len(set(d["doc_id"] for d in docs)) != len(docs) or not 500 <= len(docs) <= 10000:
        raise ValueError("Перевірте унікальність та кількість статей")
    return docs, counts


def load_tokenizer():
    from tokenizers import Tokenizer
    path = RAW / "tokenizer.json"
    download(TOKENIZER, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != TOKEN_HASH:
        raise ValueError("Файл токенізатора змінився")
    return Tokenizer.from_file(str(path))


def chunks(doc, tokenizer):
    # Round edges to a whitespace boundary. Keep the original text, including newlines.
    size, overlap = CFG["chunk_tokens"], CFG["overlap_tokens"]
    text = doc["text"]
    encoded = tokenizer.encode(text, add_special_tokens=False)
    offsets = encoded.offsets
    # SentencePiece may encode a space as a standalone token. Keep it with its word.
    boundaries = [i for i, token in enumerate(encoded.tokens) if token.startswith("▁")]
    boundaries = sorted(set([0, *boundaries, len(offsets)]))
    start = idx = 0
    while start < len(offsets):
        end = boundaries[bisect_right(boundaries, start + size) - 1]
        if end <= start:
            raise ValueError(f"Надто довге слово {doc['doc_id']}")
        left = offsets[start][0]
        right = offsets[end - 1][1]
        while text[left].isspace():
            left += 1
        idx += 1
        yield {**doc, "chunk_id": f"{doc['doc_id']}:{idx:04}", "chunk_index": idx,
               "token_start": start, "token_end": end, "token_count": end-start,
               "char_start": left, "char_end": right, "text": text[left:right]}
        if end == len(offsets):
            break
        start2 = boundaries[bisect_right(boundaries, end - overlap) - 1]
        if start2 <= start:
            raise ValueError("Неможливо забезпечити перекриття")
        start = start2


def sample(docs):
    return random.Random(SEED).sample(docs, 10)


def build():
    tokenizer = load_tokenizer()
    docs, counts = documents()
    records = []
    words = Counter()
    for doc in docs:
        words.update(WORD.findall(doc["text"].lower().replace("'", "’")))
        pieces = list(chunks(doc, tokenizer))
        counts[doc["nreg"]]["chunks"] += len(pieces)
        records.extend(pieces)
    sizes = [r["token_count"] for r in records]
    overlaps = [a["token_end"]-b["token_start"] for a,b in zip(records,records[1:])
                if a["doc_id"] == b["doc_id"]]
    stats = dict(by_act=counts, total={k: sum(v[k] for v in counts.values())
                                      for k in next(iter(counts.values()))},
                 mean=round(statistics.mean(sizes), 2), median=statistics.median(sizes),
                 min=min(sizes), max=max(sizes), overlap=[min(overlaps), max(overlaps)],
                 unique_tokens=sum(sizes)-sum(overlaps), indexed_tokens=sum(sizes),
                 top20=words.most_common(20), sample=[d["doc_id"] for d in sample(docs)])
    with (OUT/"chunks.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for piece in records:
            f.write(json.dumps(piece, ensure_ascii=False) + "\n")
    save_json(REPORT/"stats.json", stats)
    print("До очищення:", stats["total"]["raw"], "| Після:", len(docs))
    print(f"Фрагментів: {len(sizes)} | Середній розмір: {stats['mean']} токена")
    print(f"Перекриття: {min(overlaps)}–{max(overlaps)} токенів")


def verify():
    """Check the delivered JSONL against the frozen source, not just the summary."""
    tokenizer = load_tokenizer()
    docs, counts = documents()
    seen = set()
    sizes, overlaps = [], []
    with (OUT/"chunks.jsonl").open(encoding="utf-8") as f:
        for doc in docs:
            token_ids = tokenizer.encode(doc["text"], add_special_tokens=False).ids
            previous_end = idx = 0
            while previous_end < len(token_ids):
                idx += 1
                row = json.loads(next(f))
                key = f"{doc['doc_id']}:{idx:04}"
                start, end = row["token_start"], row["token_end"]
                left, right = row["char_start"], row["char_end"]
                if previous_end:
                    overlap = previous_end - start
                    if not 0.1 <= overlap / CFG["chunk_tokens"] <= 0.2:
                        raise ValueError(f"Перекриття {key}")
                    overlaps.append(overlap)
                elif start != 0 or left != 0:
                    raise ValueError(f"Початок {key}")
                if (key in seen or row["chunk_id"] != key or row["chunk_index"] != idx
                        or any(row[k] != v for k, v in doc.items() if k != "text")
                        or row["text"] != doc["text"][left:right]
                        or not 0 <= start < end <= len(token_ids) or end <= previous_end
                        or end-start != row["token_count"] or end-start > CFG["chunk_tokens"]
                        or tokenizer.encode(row["text"], add_special_tokens=False).ids != token_ids[start:end]
                        or re.search(r"[<>�{}]", row["text"])):
                    raise ValueError(key)
                previous_end = end
                seen.add(key)
                sizes.append(end-start)
                counts[doc["nreg"]]["chunks"] += 1
            if right != len(doc["text"]):
                raise ValueError(f"Кінець {key}")
        if f.read().strip():
            raise ValueError("Зайві записи JSONL")
    stats = json.loads((REPORT/"stats.json").read_text("utf-8"))
    if (counts != stats["by_act"] or sum(sizes) != stats["indexed_tokens"]
            or sum(sizes)-sum(overlaps) != stats["unique_tokens"]
            or [d["doc_id"] for d in sample(docs)] != stats["sample"]):
        raise ValueError("Статистика не відповідає корпусу")
    print(f"Перевірено статей: {len(docs)} | Унікальних фрагментів: {len(seen)}")
    print(f"Перевірено сусідніх пар: {len(overlaps)} | Розбіжностей не виявлено")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "build", "sample", "show", "verify"])
    parser.add_argument("article", nargs="?", help="Наприклад, 675-19:7")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "build":
        build()
    elif args.action == "verify":
        verify()
    elif args.action == "sample":
        for d in sample(documents()[0]):
            print(d["doc_id"], d["url"], d["text"], "", sep="\n")
    else:
        with (OUT/"chunks.jsonl").open(encoding="utf-8") as f:
            rows = [r for r in map(json.loads, f)
                    if f"{r['nreg']}:{r['article']}" == (args.article or "675-19:7")]
        if not rows:
            parser.error("Статтю не знайдено")
        print(rows[0]["law"], rows[0]["url"], sep="\n")
        for r in rows:
            print(f"{r['chunk_id']}  [{r['token_start']}, {r['token_end']})  {r['token_count']} ток.")
        if len(rows) > 1:
            first, second = rows[:2]
            repeated = first["text"][second["char_start"]:]
            print(f"Спільна частина перших двох фрагментів "
                  f"({first['token_end'] - second['token_start']} токенів)")
            print(repeated)
        else:
            print(rows[0]["text"])


if __name__ == "__main__":
    main()
