"""Построить графики точности по CSV из отчётной серии."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_runs(folder):
    rows = read_rows(folder / "ga_runs.csv")
    seeds = [int(row["seed"]) for row in rows]
    accuracy = [100 * float(row["test_accuracy"]) for row in rows]
    baseline = 100 * float(read_rows(folder / "baseline.csv")[0]["test_accuracy"])
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.scatter(seeds, accuracy, color="#176d81", label="Итоговая модель ГА")
    ax.axhline(mean(accuracy), color="#176d81", linestyle=":", label="Среднее по запускам")
    ax.axhline(baseline, color="#a24a19", linestyle="--", label="Одиночное условие")
    ax.set_xticks(seeds[::max(1, len(seeds) // 10)])
    ax.set(xlabel="Seed запуска", ylabel="Точность на тесте, %", title="Точность итоговых моделей")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=3, fontsize=9)
    fig.savefig(folder / "test_accuracy.png", dpi=160)
    plt.close(fig)


def plot_examples(folder):
    rows = read_rows(folder / "examples.csv")
    sizes = [int(row["complexity"]) for row in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for field, marker, color, label in [
        ("train_accuracy", "o", "#176d81", "Обучение"),
        ("test_accuracy", "D", "#a24a19", "Тест"),
    ]:
        accuracy = [100 * float(row[field]) for row in rows]
        ax.scatter(sizes, accuracy, marker=marker, color=color, s=48, label=label)
    ax.set_xticks(sizes)
    ax.set(xlabel="Сложность C (правила + условия)", ylabel="Точность, %",
           title="Три набора правил из отчёта")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(folder / "complexity.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot_runs(Path("results"))
    plot_examples(Path("results"))
