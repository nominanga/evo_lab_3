"""Правило объединяет условия через И, модель объединяет правила через ИЛИ.

Например, условие (2, ">=", 5) проверяет вибрацию. Правило из условий
(1, ">=", 5) и (2, ">=", 5) сработает при высокой скорости И высокой вибрации.
Срабатывания любого правила модели достаточно для прогноза «брак».
"""
import random

from data import FEATURES


def complexity(model):
    """Два правила с одним и двумя условиями имеют сложность 2 + (1 + 2) = 5."""
    condition_count = sum(len(rule) for rule in model)
    return len(model) + condition_count


class Evaluator:
    """Бит i показывает, выполняется ли условие для строки i таблицы."""
    def __init__(self, rows, thresholds):
        self.count = len(rows)
        # Упакуем все ответы в одно целое число, по биту на строку. Младший бит
        # справа соответствует строке 0. Например, метки [1, 1, 0] дают 0b011.
        self.labels = 0
        for i, (_, label) in enumerate(rows):
            if label == 1:
                self.labels |= 1 << i
        # Один раз найдём строки, подходящие под каждое простое условие.
        # Этими результатами пользуются все особи, сколько бы правил у них ни было.
        self.matches = {}
        for feature in range(len(FEATURES)):
            for op in ("<=", ">="):
                for threshold in thresholds:
                    mask = 0
                    for i, (x, _) in enumerate(rows):
                        hit = x[feature] <= threshold if op == "<=" else x[feature] >= threshold
                        if hit:
                            mask |= 1 << i  # добавить строку i к уже отмеченным строкам
                    self.matches[feature, op, threshold] = mask

    def accuracy(self, model):
        """Доля верных прогнозов. Битовые операции проверяют сразу все строки выборки."""
        predicted = 0
        for rule in model:
            mask = self.matches[rule[0]]
            for condition in rule[1:]:
                # И внутри правила: 0b110 & 0b011 = 0b010. Обоим условиям
                # удовлетворяет только строка 1 (средний бит).
                mask &= self.matches[condition]
            # ИЛИ между правилами: добавляем все строки, где сработало это правило.
            predicted |= mask
        # XOR оставляет единицы на местах расхождений. Для прогноза 0b010
        # и меток 0b011 получим 0b001: одна ошибка, две верных строки из трёх.
        mismatches = predicted ^ self.labels
        errors = mismatches.bit_count()
        return (self.count - errors) / self.count


def canonical(rules, limit):
    """Удалить повторы, оставить первые limit разных правил и упорядочить их для записи."""
    # Ключи словаря сохраняют порядок появления. Обрезаем список до сортировки,
    # чтобы в потомке сохранились первые унаследованные правила.
    unique = dict.fromkeys(rules)
    return tuple(sorted(list(unique)[:limit]))


def random_rule(rng, cfg):
    """Выбрать разные признаки и для каждого сгенерировать знак сравнения и порог."""
    count = rng.randint(1, cfg["max_conditions"])
    features = rng.sample(range(len(FEATURES)), count)
    conditions = []
    for feature in features:
        operator = rng.choice(("<=", ">="))
        threshold = rng.choice(cfg["thresholds"])
        conditions.append((feature, operator, threshold))
    return tuple(sorted(conditions))


def mutate(model, rng, cfg):
    """Случайно изменить одно правило или число правил в модели."""
    rules = list(model)
    # Пустую модель можно только дополнить, а при полной модели доступны
    # удаление и замена. Выбор делается среди допустимых действий.
    actions = []
    if rules:
        actions.extend(["replace", "delete"])
    if len(rules) < cfg["max_rules"]:
        actions.append("add")
    action = rng.choice(actions)
    if action == "add":
        rules.append(random_rule(rng, cfg))
    elif action == "delete":
        rules.pop(rng.randrange(len(rules)))
    else:
        rules[rng.randrange(len(rules))] = random_rule(rng, cfg)
    return canonical(rules, cfg["max_rules"])


def run(train, cfg, seed):
    """Вырастить популяцию классификаторов на обучающей выборке за один запуск."""
    rng = random.Random(seed)
    # Для отчёта сохраняем по одному потомку с лучшей точностью каждой сложности.
    examples = {}
    evaluations = 0

    def evaluate(model):
        nonlocal evaluations
        evaluations += 1
        acc = train.accuracy(model)
        size = complexity(model)
        # Например, при точности 0.90 и сложности 5 фитнес = 0.90 − 0.008 × 5 = 0.86.
        fitness = acc - cfg["penalty"] * size
        # Python сравнивает пары слева направо. При равном фитнесе для max()
        # выигрывает более короткая модель: −5 больше, чем −8.
        selection_key = (fitness, -size)
        return selection_key, model, acc

    pop = []
    for _ in range(cfg["pop_size"]):
        initial = [random_rule(rng, cfg) for _ in range(rng.randint(1, cfg["max_rules"]))]
        pop.append(evaluate(canonical(initial, cfg["max_rules"])))

    def parent():
        tournament = rng.choices(pop, k=cfg["tournament_k"])
        return max(tournament, key=lambda entry: entry[0])[1]

    for _ in range(cfg["generations"]):
        # Первое место — у лучшей готовой модели, остальные места займут потомки.
        children = [max(pop, key=lambda entry: entry[0])]
        while len(children) < cfg["pop_size"]:
            model = parent()
            if rng.random() < cfg["crossover_prob"]:
                other = parent()
                cut = rng.randrange(len(model) + 1)
                start = rng.randrange(len(other) + 1)
                # Например, начало [A] от родителя [A, B] и конец [D] от [C, D]
                # дают [A, D]. Каждая буква — целое правило со всеми его условиями.
                model = canonical(model[:cut] + other[start:], cfg["max_rules"])
            if rng.random() < cfg["mutation_prob"]:
                model = mutate(model, rng, cfg)
            entry = evaluate(model)
            children.append(entry)
            size = complexity(model)
            train_accuracy = entry[2]
            if model and (size not in examples or train_accuracy > examples[size][0]):
                examples[size] = (train_accuracy, model)
        pop = children
    best = max(pop, key=lambda entry: entry[0])
    return best[1], evaluations, examples


def best_single_condition(train):
    """Перебрать одиночные условия и выбрать самое точное на обучении для сравнения с ГА."""
    # Два уровня вложенности: модель содержит одно правило, оно содержит одно условие.
    candidates = [((condition,),) for condition in train.matches]
    return max(candidates, key=train.accuracy)
