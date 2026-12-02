"""Искусственная таблица показаний печатного станка."""
import csv
import random
from pathlib import Path

FEATURES = ("temperature", "speed", "vibration")


def generate(path):
    """Записать размеченные показания станка. Seed 303 воспроизводит ту же таблицу."""
    rng = random.Random(303)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("split", *FEATURES, "defect"))
        for split, count in (("train", 320), ("test", 160)):
            for _ in range(count):
                temp, speed, vib = (rng.randrange(10) for _ in FEATURES)
                overheated = temp >= 8
                fast_with_vibration = speed >= 5 and vib >= 5
                slow_with_vibration = speed <= 2 and vib >= 2
                defect = overheated or fast_with_vibration or slow_with_vibration
                # В 4 % случаев в среднем метка меняется. Алгоритм учится по таким
                # наблюдениям; эти три условия известны только генератору данных.
                if rng.random() < 0.04:
                    defect = not defect
                writer.writerow((split, temp, speed, vib, int(defect)))


def read_table(path):
    """Разложить строки по выборкам. Одна запись имеет вид ((температура, скорость, вибрация), метка)."""
    splits = {"train": [], "test": []}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            values = tuple(int(row[f]) for f in FEATURES)
            splits[row["split"]].append((values, int(row["defect"])))
    return splits


if __name__ == "__main__":
    generate(Path(__file__).with_name("data.csv"))
