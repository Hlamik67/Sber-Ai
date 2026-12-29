
import csv
import json
from pathlib import Path

import search
from eval import load_questions, check_index_ids

DATA = Path("data")
REPORT = Path("report")

THRESHOLDS = [
    0.70, 0.72, 0.74, 0.75, 0.76,
    0.77, 0.78, 0.79, 0.80, 0.81,
    0.82, 0.83, 0.84, 0.85, 0.90
]

NEGATIVE = {
    "нерелевантный": [
        "Какая погода в Лондоне?",
        "Как приготовить шарлотку?",
        "Какой курс доллара завтра?",
        "Кто выиграл чемпионат мира?",
        "Сколько стоит нефть?",
        "Почему небо голубое?",
        "Как выращивать помидоры?",
        "Какая столица Австралии?",
        "Как научиться играть на гитаре?",
        "Кто написал Войну и мир?",
        "Как испечь хлеб?",
        "Сколько спутников у Юпитера?",
        "Как выбрать корм для кошки?",
        "Почему происходит солнечное затмение?",
        "Как перевести текст на испанский?"
    ],
    "тематически близкий без ответа": [
        "Сколько дней составляет ежегодный оплачиваемый отпуск?",
        "Как рассчитываются отпускные?",
        "Каков размер суточных в командировке?",
        "Сколько оплачивают за день больничного?",
        "Как оформить отпуск на Марсе?",
        "Какова максимальная продолжительность испытательного срока?",
        "Как начисляется зарплата на испытательном сроке?",
        "Как часто необходимо менять корпоративный пароль?",
        "Какой антивирус установлен на рабочих компьютерах?",
        "Какой марки ноутбуки выдают сотрудникам?",
        "Какова максимальная стоимость курса обучения?",
        "Сколько дней в неделю можно работать удалённо?",
        "Компенсирует ли компания расходы на домашний интернет?",
        "Какой номер телефона технической поддержки?",
        "Какой штраф предусмотрен за потерю рабочего ноутбука?"
    ],
    "неоднозначный": [
        "Когда подавать заявление?",
        "Кому отправить документы?",
        "Сколько дней ждать?",
        "Что нужно согласовать?",
        "Какой номер указать?",
        "Когда нужно сообщить руководителю?",
        "Как получить разрешение?",
        "Что делать после окончания?",
        "Какие бумаги приложить?",
        "Можно ли продлить?",
        "Кто должен подписать?",
        "Как оформить заявку?",
        "Когда будет встреча?",
        "Что делать, если не успел?",
        "Куда передать отчёт?"
    ]
}

HOLDOUT = {
    "релевантный": [
        "Нужно ли заново писать заявление об отсутствии при продлении больничного?",
        "Кто обсуждает результаты адаптации на итоговой встрече?",
        "Кто согласовывает заявку на получение рабочего монитора?",
        "Можно ли пересылать служебные документы через личную почту?",
        "Кто согласовывает расходы на платное профессиональное обучение?",
        "Когда обращение в техническую поддержку считается критическим?",
        "Сколько рабочих дней руководитель рассматривает заявление на удалёнку?",
        "Можно ли самостоятельно перейти на удалённую работу?",
        "Кто отвечает за сохранность оборудования до его возврата?"
    ],
    "нерелевантный": [
        "Как приготовить овощной суп?",
        "Сколько океанов на Земле?",
        "Как ухаживать за комнатными растениями?",
        "Кто изобрёл радио?",
        "Как рассчитать площадь круга?"
    ],
    "тематически близкий без ответа": [
        "Какой размер премии положен наставнику?",
        "Можно ли работать удалённо из другой страны?",
        "Сколько стоит замена потерянного пропуска?",
        "Какой процент расходов на обучение компенсирует организация?",
        "Каков максимальный срок ремонта рабочего ноутбука?"
    ],
    "неоднозначный": [
        "Когда это нужно сделать?",
        "Куда обращаться?",
        "Кто это согласовывает?",
        "Что необходимо предоставить?",
        "Можно ли так поступить?"
    ]
}


def make_records(groups, split):
    return [
        {
            "question": question,
            "category": category,
            "expected": int(category == "релевантный"),
            "split": split
        }
        for category, questions in groups.items()
        for question in questions
    ]


def save_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_queries(rows):
    for i, row in enumerate(rows, 1):
        results = search.semantic_search(
            row["question"],
            top_k=1,
            threshold=-1.0
        )

        if not results:
            raise RuntimeError("Не удалось получить исходный score")

        row["score"] = results[0].score
        row["found_chunk_id"] = results[0].chunk_id

        print(
            f"[{i}/{len(rows)}] "
            f"{row['score']:.4f} | {row['question']}"
        )

    return rows


def divide(a, b):
    return a / b if b else 0.0


def calculate(rows, threshold):
    tp = tn = fp = fn = 0

    for row in rows:
        accepted = row["score"] >= threshold
        expected = row["expected"]

        if accepted and expected:
            tp += 1
        elif accepted and not expected:
            fp += 1
        elif not accepted and expected:
            fn += 1
        else:
            tn += 1

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)

    return {
        "threshold": threshold,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": divide(tp + tn, len(rows)),
        "Precision": precision,
        "Recall": recall,
        "F1": divide(2 * precision * recall, precision + recall),
        "FPR": divide(fp, fp + tn),
        "FNR": divide(fn, fn + tp)
    }


def markdown_table(rows):
    keys = list(rows[0])
    lines = [
        "| " + " | ".join(keys) + " |",
        "| " + " | ".join(["---"] * len(keys)) + " |"
    ]

    for row in rows:
        values = [
            f"{value:.4f}" if isinstance(value, float)
            else str(value)
            for value in row.values()
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def save_graph(rows):
    width, height = 900, 480

    def x(value):
        return 70 + (value - 0.70) / 0.20 * 780

    def y(value):
        return 410 - value * 350

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial" font-size="12" fill="#222">',
        '<text x="450" y="25" text-anchor="middle" '
        'font-size="18">Threshold experiment</text>'
    ]

    for i in range(6):
        value = i / 5
        yy = y(value)
        svg.append(
            f'<line x1="70" y1="{yy}" x2="850" y2="{yy}" '
            'stroke="#dddddd"/>'
        )
        svg.append(
            f'<text x="60" y="{yy + 4}" '
            f'text-anchor="end">{value:.1f}</text>'
        )

    for row in rows:
        threshold = row["threshold"]
        svg.append(
            f'<text x="{x(threshold)}" y="430" '
            f'text-anchor="middle">{threshold:.2f}</text>'
        )

    colors = {
        "Accuracy": "#2563eb",
        "F1": "#16a34a",
        "FPR": "#dc2626",
        "FNR": "#9333ea"
    }

    for i, (metric, color) in enumerate(colors.items()):
        points = " ".join(
            f'{x(row["threshold"])},{y(row[metric])}'
            for row in rows
        )

        svg.append(
            f'<polyline points="{points}" fill="none" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )

        for row in rows:
            svg.append(
                f'<circle cx="{x(row["threshold"])}" '
                f'cy="{y(row[metric])}" r="3" fill="{color}"/>'
            )

        svg.append(
            f'<text x="{150 + i * 180}" y="465" '
            f'fill="{color}">{metric}</text>'
        )

    svg.append("</g></svg>")

    (REPORT / "threshold_graph.svg").write_text(
        "\n".join(svg), encoding="utf-8"
    )


def main():
    questions = load_questions()
    check_index_ids(questions)

    search.load_embeddings()

    if len(questions) != 55:
        raise RuntimeError("Ожидалось 55 вопросов")

    if len(search._chunks_data) != 54:
        raise RuntimeError("Ожидалось 54 чанка")

    positives = [
        {
            "question": q["question"],
            "category": "релевантный",
            "expected": 1,
            "split": "selection"
        }
        for q in questions
    ]

    negatives = make_records(NEGATIVE, "selection")
    holdout = make_records(HOLDOUT, "holdout")

    selection = positives + negatives

    save_jsonl(DATA / "negative_queries.jsonl", negatives)
    save_jsonl(DATA / "threshold_holdout.jsonl", holdout)

    print("\n=== Выборка для подбора порога ===")
    score_queries(selection)

    metrics = [
        calculate(selection, t)
        for t in THRESHOLDS
    ]

    # Критерий фиксируется до проверки holdout:
    # максимум F1, затем минимум FPR,
    # затем минимум FNR.
    best = max(
        metrics,
        key=lambda r: (r["F1"], -r["FPR"], -r["FNR"])
    )

    chosen = best["threshold"]

    print("\n=== Результаты подбора ===")
    print(markdown_table(metrics))
    print(f"\nПредлагаемый порог: {chosen:.2f}")

    print("\n=== Независимая проверка ===")
    score_queries(holdout)

    holdout_thresholds = sorted({0.78, 0.79, chosen})
    holdout_metrics = [
        calculate(holdout, t)
        for t in holdout_thresholds
    ]

    print(markdown_table(holdout_metrics))

    save_csv(REPORT / "threshold_scores.csv", selection)
    save_csv(REPORT / "threshold_holdout_scores.csv", holdout)
    save_csv(REPORT / "threshold_metrics.csv", metrics)
    save_csv(
        REPORT / "threshold_holdout_metrics.csv",
        holdout_metrics
    )

    save_graph(metrics)

    category_lines = []

    for category in sorted({r["category"] for r in selection}):
        scores = [
            r["score"] for r in selection
            if r["category"] == category
        ]

        category_lines.append(
            f"| {category} | {len(scores)} | "
            f"{min(scores):.4f} | {max(scores):.4f} |"
        )

    report = [
        "# Эксперимент с порогом семантического поиска",
        "",
        "Корпус: 10 документов, 54 чанка.",
        "Модель: intfloat/multilingual-e5-base.",
        "Подбор: 55 релевантных и 45 негативных запросов.",
        "Независимая проверка: 24 новых запроса.",
        "",
        "Score — максимальная cosine similarity до отсечения.",
        "Положительный класс — запрос, имеющий ответ в корпусе.",
        "Неоднозначные запросы считаются отрицательными, "
        "поскольку требуют уточнения.",
        "",
        "## Диапазоны исходных scores",
        "",
        "| Категория | Количество | Min | Max |",
        "|---|---|---|---|",
        *category_lines,
        "",
        "## Подбор порога",
        "",
        markdown_table(metrics),
        "",
        "![График метрик](threshold_graph.svg)",
        "",
        f"Предлагаемый порог: **{chosen:.2f}**.",
        "",
        "Критерий: максимум F1, при равенстве — "
        "минимум FPR, затем минимум FNR.",
        "",
        "## Независимая проверка",
        "",
        markdown_table(holdout_metrics),
        "",
        "Проверочная выборка не использовалась для выбора порога.",
        "",
        "## Ограничения",
        "",
        "Метрики классификации не равны метрикам ранжирования.",
        "Принятый запрос не гарантирует нахождение правильного чанка.",
        "Один порог не гарантирует обнаружение всех вопросов без ответа.",
        "Выборки составлены вручную и не отражают "
        "полное распределение реальных пользовательских запросов."
    ]

    (REPORT / "threshold_table.md").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

    print("\nВсе результаты сохранены.")


if __name__ == "__main__":
    main()
