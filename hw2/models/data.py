import csv
import gzip
import hashlib
import heapq
import json
import shutil
import tarfile
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve


DATA_URL = "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
DATA_FILES = ("user_ratings.gz", "item_meta.gz")


def prepare_data(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = {name: directory / name for name in DATA_FILES}
    missing = {name for name, path in files.items() if not path.is_file()}
    if not missing:
        return files

    archive = directory / "zen_dataset.tar.gz"
    if not archive.is_file():
        partial = archive.with_suffix(".gz.part")
        urlretrieve(DATA_URL, partial)
        with partial.open("rb") as source:
            if source.read(2) != b"\x1f\x8b":
                raise ValueError("По ссылке Дзена не удалось скачать архив gzip.")
        partial.replace(archive)

    # В архиве есть служебные файлы, для эксперимента нужны только два CSV.
    with tarfile.open(archive, mode="r|gz") as bundle:
        for member in bundle:
            name = Path(member.name).name
            if name not in missing or not member.isfile():
                continue
            partial = files[name].with_suffix(".gz.part")
            with bundle.extractfile(member) as source, partial.open("wb") as target:
                shutil.copyfileobj(source, target, length=2**20)
            partial.replace(files[name])
            missing.remove(name)
            if not missing:
                return files
    raise ValueError(f"В архиве отсутствуют файлы: {sorted(missing)}")


def csv_rows(path, required_columns):
    # Один словарь оценок может занимать много места в поле CSV.
    previous_limit = csv.field_size_limit(16 * 1024 * 1024)
    try:
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if not set(required_columns).issubset(rows.fieldnames or ()):
                raise ValueError(f"В {path.name} нет нужных колонок: {', '.join(required_columns)}")
            yield from rows
    finally:
        csv.field_size_limit(previous_limit)


def decode_ratings(value):
    # В CSV оценки записаны как словарь с одинарными кавычками вокруг ID.
    return json.loads(value.replace("'", '"')) if value else {}


def stable_number(seed, value):
    digest = hashlib.blake2b(f"{seed}:{value}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def load_users(path, max_users, seed):
    items = set()
    ratings = Counter()
    lengths = Counter()
    selected = []
    total = 0

    for index, row in enumerate(csv_rows(path, ("userId", "trainRatings", "testRatings"))):
        user = row["userId"]
        train = decode_ratings(row["trainRatings"])
        items.update(train)
        ratings.update(train.values())
        lengths[len(train)] += 1
        total += 1

        if len(train) < 5:
            continue
        # В памяти остаются только пользователи с наименьшими хешами.
        priority = (-stable_number(seed, user), index)
        entry = (*priority, user, train, row["testRatings"])
        if len(selected) < max_users:
            heapq.heappush(selected, entry)
        elif priority > selected[0][:2]:
            heapq.heapreplace(selected, entry)

    if not selected:
        raise ValueError("В trainRatings нет пользователей с пятью или более оценками.")

    ordered = sorted(selected, key=lambda entry: entry[2])
    users = {user: train for _, _, user, train, _ in ordered}
    test = {user: raw for _, _, user, _, raw in ordered}
    summary = {"users": total, "items": len(items), "ratings": ratings, "lengths": lengths}
    return users, test, summary


def load_metadata(path, catalog):
    metadata = {}
    for row in csv_rows(path, ("itemId", "title", "content")):
        item = row["itemId"]
        if item not in catalog:
            continue
        title = " ".join((row["title"] or "").split())
        body = " ".join((row["content"] or "").split())
        text = " ".join(dict.fromkeys(filter(None, (title, body))))[:600]
        if item not in metadata or len(text) > len(metadata[item][1]):
            metadata[item] = (title or text[:120], text)
    if not any(text for _, text in metadata.values()):
        raise ValueError("В item_meta.gz нет текстов для публикаций из истории.")
    return metadata


def split_train(users, seed):
    history, training, validation = {}, {}, {}
    for user, ratings in users.items():
        # В выгрузке нет времени. Хеш даёт одно и то же разбиение при каждом запуске.
        items = sorted(ratings, key=lambda item: stable_number(seed, (user, item)))
        history_end, train_end = int(len(items) * .6), int(len(items) * .8)
        history[user] = {item: ratings[item] for item in items[:history_end]}
        training[user] = {item: ratings[item] for item in items[history_end:train_end]}
        validation[user] = {item: ratings[item] for item in items[train_end:]}
    return history, training, validation


def select_anchors(history, limit, seed):
    return {
        user: sorted((item for item, score in ratings.items() if score == 1),
                     key=lambda item: stable_number(seed, (user, item)))[:limit]
        for user, ratings in history.items()
    }
