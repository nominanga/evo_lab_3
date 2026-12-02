"""Обучение правил и сравнение точности со сложностью."""
import argparse
import csv
import json
import statistics as st
from pathlib import Path
from time import perf_counter

from data import read_table
from rules import Evaluator, best_single_condition, complexity, run


def write_csv(path, rows):
    """Сохранить записи с одинаковым набором полей как одну таблицу."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def representatives(examples):
    """Выбрать для отчёта до трёх моделей, показывающих обмен сложности на точность."""
    # Идём от простых решений к сложным. Если модель с C=5 дала 85 %,
    # то модель с C=6 и теми же 85 % можно пропустить.
    frontier = []
    best_acc = -1
    for size, (acc, model, seed) in sorted(examples.items()):
        if acc > best_acc:
            frontier.append((size, model, seed))
            best_acc = acc
    if len(frontier) <= 3:
        return frontier
    midpoint = (frontier[0][0] + frontier[-1][0]) / 2
    # Для среднего примера ищем ближайшую к середине сложность среди внутренних точек.
    middle = min(frontier[1:-1], key=lambda point: abs(point[0] - midpoint))
    return [frontier[0], middle, frontier[-1]]


def main():
    """Обучить модели на разных seed, сравнить с одиночным правилом и записать результаты."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--runs", type=int)
    parser.add_argument("--seed-base", type=int)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    runs = cfg["runs"] if args.runs is None else args.runs
    first = cfg["seed_base"] if args.seed_base is None else args.seed_base
    if runs < 1:
        parser.error("--runs должен быть положительным")
    data = read_table(args.config.parent / cfg["data"])
    train = Evaluator(data["train"], cfg["thresholds"])
    test = Evaluator(data["test"], cfg["thresholds"])
    args.out.mkdir(parents=True, exist_ok=True)

    def metrics(model):
        """После отбора измерить точность готовой модели на обеих выборках."""
        accuracy = train.accuracy(model)
        size = complexity(model)
        return dict(complexity=size, train_accuracy=accuracy, test_accuracy=test.accuracy(model),
                    fitness=accuracy - cfg["penalty"] * size, rules=json.dumps(model))

    rows = []
    examples = {}
    for seed in range(first, first + runs):
        start = perf_counter()
        model, evals, candidates = run(train, cfg, seed)
        elapsed = perf_counter() - start
        rows.append(dict(seed=seed, **metrics(model), evals=evals, seconds=round(elapsed, 6)))
        for size, (acc, candidate) in candidates.items():
            # Сводим кандидатов всех запусков по обучающей точности. Тестовые
            # метки понадобятся лишь для описания уже выбранных примеров.
            if size not in examples or acc > examples[size][0]:
                examples[size] = (acc, candidate, seed)
    write_csv(args.out / "ga_runs.csv", rows)
    write_csv(args.out / "examples.csv", [dict(seed=seed, **metrics(model))
              for _, model, seed in representatives(examples)])
    baseline = best_single_condition(train)
    write_csv(args.out / "baseline.csv", [dict(**metrics(baseline), evals=len(train.matches))])
    summary = []
    for metric in ("train_accuracy", "test_accuracy", "complexity", "fitness"):
        # По одному значению метрики от каждого seed. pstdev показывает,
        # насколько эти значения разбросаны вокруг среднего по данной серии.
        values = [r[metric] for r in rows]
        summary.append(dict(metric=metric, min=min(values), mean=st.mean(values),
                            median=st.median(values), std=st.pstdev(values), max=max(values)))
    write_csv(args.out / "summary.csv", summary)


if __name__ == "__main__":
    main()
