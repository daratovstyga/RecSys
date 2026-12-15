"""Обучение моделей, сборка рекомендаций и оценка качества."""

from collections import defaultdict
from heapq import nsmallest
from math import log2

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from .candidates import ATTR_FEATURES, REL_FEATURES
from .data import decode_ratings, stable_number


PERSONAL_FEATURES = ["rrf_attractiveness", "rrf_relevance", "popularity", "like_rate"]


def catboost_device(task_type):
    return {"task_type": "GPU", "devices": "0", "gpu_ram_part": .8} if task_type == "GPU" else {}


def fit_relevance(labeled, seed, threads, *, task_type="CPU", verbose=False):
    train = labeled[(labeled["fold"] == "train") & (labeled["label"] >= 0)]
    if train["label"].nunique() < 2:
        raise ValueError("Для релевантности нужны оба класса. Проверьте тексты или увеличьте выборку.")
    model = CatBoostClassifier(
        iterations=250, depth=5, learning_rate=.08,
        random_seed=seed, thread_count=threads, verbose=verbose, allow_writing_files=False,
        **catboost_device(task_type),
    )
    model.fit(train[REL_FEATURES], train["label"])
    return model


def item_lists(pairs, items, score, threshold=None):
    if threshold is not None:
        pairs = pairs[pairs["relevance"] >= threshold]
    ordered = pairs.sort_values(
        ["anchor", score, "candidate"], ascending=[True, False, True], kind="stable",
    )
    return lists_from_order(ordered, items)


def lists_from_order(ordered, items):
    return {items[anchor]: [items[item] for item in part["candidate"]]
            for anchor, part in ordered.groupby("anchor", sort=False)}


def score_pairs(pairs, space, model, columns, *, probability=False, batch_size=16_000):
    # Считаем признаки порциями, чтобы не держать в памяти всю таблицу пар.
    scores = np.empty(len(pairs))
    for start in range(0, len(pairs), batch_size):
        batch = pairs.iloc[start:start + batch_size]
        features = space.pair_features(batch["anchor"].to_numpy(), batch["candidate"].to_numpy())
        if probability:
            batch_scores = model.predict_proba(features[columns], thread_count=space.threads)[:, 1]
        else:
            batch_scores = model.predict(features[columns], thread_count=space.threads)
        scores[start:start + len(batch)] = batch_scores
    return scores


def rrf_scores(anchors, lists, seen, rrf_k):
    score = defaultdict(float)
    for anchor in anchors:
        for rank, item in enumerate(lists.get(anchor, ()), 1):
            if item not in seen:
                score[item] += 1 / (rrf_k + rank)
    return score


def merge_lists(anchors, lists, seen, limit, rrf_k=60):
    score = rrf_scores(anchors, lists, seen, rrf_k)
    return nsmallest(limit, score, key=lambda item: (-score[item], item))


def recall_at(recommendations, targets, k):
    return sum(item in targets for item in recommendations[:k]) / len(targets)


def ndcg_at(recommendations, targets, k):
    gains = [1 / log2(rank + 2) for rank in range(k)]
    actual = sum(gain for item, gain in zip(recommendations, gains) if item in targets)
    return actual / sum(gains[:min(k, len(targets))])


def eligible_targets(scores, seen, catalog):
    targets, counts = {}, {"users": len(scores), "outside_catalog": 0, "already_seen": 0,
                           "all_positives": 0, "eligible_positives": 0}
    for user, rated in scores.items():
        positive = {item for item, score in rated.items() if score == 1}
        seen_here = positive & seen[user]
        outside = (positive - seen_here) - catalog
        eligible = positive - seen_here - outside
        counts["all_positives"] += len(positive)
        counts["already_seen"] += len(seen_here)
        counts["outside_catalog"] += len(outside)
        counts["eligible_positives"] += len(eligible)
        if eligible:
            targets[user] = eligible
    counts["eligible_users"] = len(targets)
    counts["excluded_users"] = len(scores) - len(targets)
    return targets, counts


def candidate_recall(lists, targets, anchors, seen, limit):
    if not targets:
        raise ValueError("На валидации нет допустимых положительных целей. Проверьте разбиение и каталог.")
    return float(np.mean([
        recall_at(merge_lists(anchors[user], lists, seen[user], limit), items, limit)
        for user, items in targets.items()
    ]))


def label_summary(labeled):
    valid = labeled[labeled["label"] >= 0]
    return len(valid), float(valid["label"].mean())


def choose_threshold(pairs, labeled, space, validation, anchors, seen, limit, min_retention=.95):
    # При смене порога выбывают кандидаты, порядок остальных сохраняется.
    ordered = pairs.sort_values(["anchor", "relevance", "candidate"], ascending=[True, False, True])
    baseline = lists_from_order(ordered, space.items)
    base_recall = candidate_recall(baseline, validation, anchors, seen, limit)
    calibration = labeled[labeled["fold"] == "calibration"]
    values = pairs["relevance"].to_numpy()
    cuts = np.unique(np.r_[np.nextafter(values.min(), np.inf),
                          np.quantile(values, [.05, .10, .20, .30, .45, .60, .75])])
    rows = []
    for threshold in np.r_[0, cuts]:
        filtered = lists_from_order(ordered[ordered["relevance"] >= threshold], space.items)
        kept = calibration[calibration["relevance"] >= threshold]
        labeled_count, precision = label_summary(kept)
        rows.append({
            "Порог": threshold, "Доля связанных": precision, "Размечено пар": labeled_count,
            "Пар в списках": sum(map(len, filtered.values())),
            f"Recall@{limit}": candidate_recall(filtered, validation, anchors, seen, limit),
        })
    expected_recall = base_recall * min_retention
    table = pd.DataFrame(rows)
    effective = table[(table["Пар в списках"] < len(pairs)) & (table["Размечено пар"] > 0)]
    acceptable = effective[effective[f"Recall@{limit}"] >= expected_recall]
    if not acceptable.empty:
        order = ["Доля связанных", f"Recall@{limit}", "Порог"]
        chosen = acceptable.sort_values(order, ascending=False).iloc[0]
        reason = "Максимальная доля связанных при сохранении не менее 95% исходного Recall"
    elif not effective.empty:
        order = [f"Recall@{limit}", "Доля связанных", "Порог"]
        chosen = effective.sort_values(order, ascending=False).iloc[0]
        reason = "Ни один рабочий порог не сохранил 95% Recall. Выбран порог с наибольшим Recall."
    else:
        raise ValueError("Нет размеченных пар после пробных порогов. Увеличьте выборку пар.")
    return float(chosen["Порог"]), table, reason


def filter_report(pairs, labeled, space, threshold, validation, anchors, seen, limit):
    audit = labeled[labeled["fold"] == "audit"]
    anchor_count = len({item for history in anchors.values() for item in history})
    rows = []
    for name, minimum in (("До фильтра", 0), ("После фильтра", threshold)):
        lists = item_lists(pairs, space.items, "relevance", minimum)
        label_count, precision = label_summary(audit[audit["relevance"] >= minimum])
        rows.append({
            "Этап": name, "Доля связанных": precision, "Размечено пар": label_count,
            "Средняя длина i2i": sum(map(len, lists.values())) / anchor_count,
            "Пустые i2i": anchor_count - len(lists),
            f"Recall@{limit}": candidate_recall(lists, validation, anchors, seen, limit),
        })
    return pd.DataFrame(rows)


def rating_groups(scores, anchors, space, seed, max_per_class=None):
    rows = []
    group = 0
    for user, rated in scores.items():
        positives = [item for item, score in rated.items() if score == 1 and item in space.catalog]
        negatives = [item for item, score in rated.items() if score == 0 and item in space.catalog]
        if not positives or not negatives:
            continue
        examples = []
        for label, items in ((1, positives), (0, negatives)):
            if max_per_class is not None and len(items) > max_per_class:
                items = nsmallest(max_per_class, items, key=lambda item: stable_number(seed, (user, item)))
            examples.append((label, items))
        for anchor in anchors[user]:
            for label, items in examples:
                rows.extend((group, space.index[anchor], space.index[item], label)
                            for item in items if item != anchor)
            group += 1
    return pd.DataFrame(rows, columns=["group", "anchor", "candidate", "label"])


def fit_attractiveness(groups, space, seed, threads, *, task_type="CPU", verbose=False):
    if groups.empty:
        raise ValueError("В части обучения нет групп с оценками 1 и 0. Увеличьте MAX_USERS.")
    features = space.features_for(groups)
    train = Pool(features[ATTR_FEATURES], label=groups["label"], group_id=groups["group"])
    return fit_pair_ranker(train, seed, threads, task_type, verbose)


def fit_pair_ranker(train, seed, threads, task_type, verbose):
    model = CatBoostRanker(
        loss_function="PairLogit", iterations=250, depth=5, learning_rate=.08,
        random_seed=seed, thread_count=threads, verbose=verbose, allow_writing_files=False,
        **catboost_device(task_type),
    )
    model.fit(train)
    return model


def attractiveness_report(groups, filtered_pairs, *, include_example=False):
    all_groups = groups["group"].nunique()
    active = groups.merge(
        filtered_pairs[["anchor", "candidate", "relevance", "attractiveness"]],
        on=["anchor", "candidate"], how="inner", validate="many_to_one",
    )
    scores = {name: [] for name in ("relevance", "attractiveness")}
    example = fallback = None
    for _, group in active.groupby("group", sort=False):
        if group["label"].nunique() < 2:
            continue
        targets = set(group.loc[group["label"] == 1, "candidate"])
        orders = {
            name: group.sort_values([name, "candidate"], ascending=[False, True])["candidate"].tolist()
            for name in scores
        }
        for name, order in orders.items():
            scores[name].append(ndcg_at(order, targets, 10))
        if include_example and example is None:
            if fallback is None or len(group) < len(fallback[0]):
                fallback = (group, orders)
            # Для иллюстрации ищем небольшую группу, где лайк вышел на первое место.
            if (len(group) <= 6 and orders["relevance"][0] not in targets
                    and orders["attractiveness"][0] in targets):
                example = (group, orders)
    report = [{"Порядок": title, "Групп с 0 и 1 в отложенных оценках": all_groups,
               "Групп с 0 и 1 после": len(scores[name]),
               "NDCG@10": np.mean(scores[name]) if scores[name] else np.nan}
              for name, title in (("relevance", "Релевантность"), ("attractiveness", "Аттрактивность"))]
    report = pd.DataFrame(report)
    if not include_example:
        return report
    selected = example or fallback
    if selected is None:
        return report, None

    group, orders = selected
    example_rows = group[["anchor", "candidate", "label"]].copy()
    for name, order in orders.items():
        ranks = {item: rank for rank, item in enumerate(order, 1)}
        example_rows[f"{name}_rank"] = example_rows["candidate"].map(ranks)
    return report, example_rows.nsmallest(6, "attractiveness_rank")


def personal_candidates(anchors, seen, space, relevance_lists, attractiveness_lists, limit, *, ratings=None):
    rows = []
    log_popularity = np.log1p(space.popularity)
    for user, user_anchors in anchors.items():
        attraction = rrf_scores(user_anchors, attractiveness_lists, seen[user], 60)
        candidates = nsmallest(limit, attraction, key=lambda item: (-attraction[item], item))
        if ratings is not None:
            rated = ratings[user]
            # Для обучения берём только кандидатов с выставленной оценкой.
            candidates = [item for item in candidates if item in rated]
            if {rated[item] for item in candidates} != {0, 1}:
                continue
        relevance = rrf_scores(user_anchors, relevance_lists, seen[user], 60)
        for item in candidates:
            index = space.index[item]
            row = (user, item, attraction[item], relevance[item],
                   log_popularity[index], space.like_rate[index])
            rows.append(row if ratings is None else (*row, rated[item]))
    columns = ["user", "item", *PERSONAL_FEATURES]
    if ratings is not None:
        columns.append("label")
    return pd.DataFrame(rows, columns=columns)


def fit_personal_ranker(groups, seed, threads, *, task_type="CPU"):
    if groups.empty:
        raise ValueError("После объединения кандидатов нет обучающих пользователей с оценками 0 и 1. Увеличьте MAX_USERS.")
    train = Pool(groups[PERSONAL_FEATURES], label=groups["label"],
                 group_id=groups["user"].astype(str))
    return fit_pair_ranker(train, seed, threads, task_type, verbose=False)


def personal_top(candidates, model, threads, limit=10):
    if candidates.empty:
        return {}
    scores = model.predict(candidates[PERSONAL_FEATURES], thread_count=threads)
    ordered = candidates[["user", "item"]].assign(score=scores).sort_values(
        ["user", "score", "item"], ascending=[True, False, True],
    )
    top = ordered.groupby("user", sort=False).head(limit)
    return top.groupby("user", sort=False)["item"].agg(list).to_dict()


def final_report(raw_test, known, space, anchors, lists, *, user_rankings=None):
    test = {user: decode_ratings(rated) for user, rated in raw_test.items()}
    targets, exclusions = eligible_targets(test, known, space.catalog)
    if not targets:
        raise ValueError("Нет допустимых тестовых целей после применения правил каталога и истории")
    scores = defaultdict(list)
    for user, positives in targets.items():
        seen = known[user]
        popularity = []
        for item in space.popular_order:
            if item not in seen:
                popularity.append(item)
            if len(popularity) == 10:
                break
        variants = {"Популярность": popularity}
        for name, candidates in lists.items():
            variants[name] = merge_lists(anchors[user], candidates, seen, 10)
        if user_rankings is not None:
            variants.update({name: ranking.get(user, ()) for name, ranking in user_rankings.items()})
        for name, top in variants.items():
            scores[name].append((recall_at(top, positives, 10), ndcg_at(top, positives, 10), len(top)))
    return pd.DataFrame([
        {"Вариант": name, "Recall@10": recall, "NDCG@10": ndcg, "Средняя длина": length,
         "Пользователей": len(targets)}
        for name, values in scores.items()
        for recall, ndcg, length in [np.mean(values, axis=0)]
    ]), exclusions
