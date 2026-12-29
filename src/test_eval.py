
import json
from unittest.mock import Mock

import pytest

import eval as eval_module


# ============================================================
# Загрузка эталонных вопросов
# ============================================================

def test_load_questions_valid(tmp_path, monkeypatch):
    """Проверка загрузки корректного JSONL."""

    questions = [
        {
            "question": "Как оформить отпуск?",
            "chunk_id": "chunk_1"
        },
        {
            "question": "Как оформить командировку?",
            "chunk_id": "chunk_2"
        }
    ]

    qa_file = tmp_path / "qa.jsonl"

    qa_file.write_text(
        "\n".join(
            json.dumps(q, ensure_ascii=False)
            for q in questions
        ),
        encoding="utf-8"
    )

    monkeypatch.setattr(
        eval_module, "QA_FILE", str(qa_file)
    )

    result = eval_module.load_questions()

    assert result == questions
    assert len(result) == 2


def test_load_questions_missing_file(tmp_path, monkeypatch):
    """Проверка отсутствующего файла."""

    qa_file = tmp_path / "missing.jsonl"

    monkeypatch.setattr(
        eval_module, "QA_FILE", str(qa_file)
    )

    with pytest.raises(SystemExit) as exc:
        eval_module.load_questions()

    assert exc.value.code == 1


def test_load_questions_empty_file(tmp_path, monkeypatch):
    """Проверка пустого файла."""

    qa_file = tmp_path / "qa.jsonl"
    qa_file.write_text("", encoding="utf-8")

    monkeypatch.setattr(
        eval_module, "QA_FILE", str(qa_file)
    )

    with pytest.raises(SystemExit) as exc:
        eval_module.load_questions()

    assert exc.value.code == 1


# ============================================================
# Валидация эталонных вопросов
# ============================================================

@pytest.mark.parametrize("content", [
    '{"question": "Отпуск",',
    '[]',
    '{"chunk_id": "chunk_1"}',
    '{"question": "", "chunk_id": "chunk_1"}',
    '{"question": "   ", "chunk_id": "chunk_1"}',
    '{"question": 123, "chunk_id": "chunk_1"}',
    '{"question": "Отпуск"}',
    '{"question": "Отпуск", "chunk_id": ""}',
    '{"question": "Отпуск", "chunk_id": "   "}',
    '{"question": "Отпуск", "chunk_id": 123}'
])
def test_load_questions_invalid_content(
    tmp_path, monkeypatch, content
):
    """Проверка некорректных записей JSONL."""

    qa_file = tmp_path / "qa.jsonl"
    qa_file.write_text(content, encoding="utf-8")

    monkeypatch.setattr(
        eval_module, "QA_FILE", str(qa_file)
    )

    with pytest.raises(SystemExit) as exc:
        eval_module.load_questions()

    assert exc.value.code == 1


def test_load_questions_skips_comments_and_empty_lines(
    tmp_path, monkeypatch
):
    """Проверка пропуска комментариев и пустых строк."""

    question = {
        "question": "Как оформить отпуск?",
        "chunk_id": "chunk_1"
    }

    qa_file = tmp_path / "qa.jsonl"

    qa_file.write_text(
        "# Комментарий\n\n"
        + json.dumps(question, ensure_ascii=False)
        + "\n\n",
        encoding="utf-8"
    )

    monkeypatch.setattr(
        eval_module, "QA_FILE", str(qa_file)
    )

    assert eval_module.load_questions() == [question]


def test_load_questions_only_comments(tmp_path, monkeypatch):
    """Проверка файла без эталонных вопросов."""

    qa_file = tmp_path / "qa.jsonl"

    qa_file.write_text(
        "# Комментарий\n\n   \n",
        encoding="utf-8"
    )

    monkeypatch.setattr(
        eval_module, "QA_FILE", str(qa_file)
    )

    with pytest.raises(SystemExit) as exc:
        eval_module.load_questions()

    assert exc.value.code == 1


# ============================================================
# Проверка эталонных ID в Elasticsearch
# ============================================================

def test_check_index_ids_valid(monkeypatch):
    """Все эталонные ID существуют в индексе."""

    questions = [
        {"question": "Отпуск", "chunk_id": "chunk_1"},
        {"question": "Командировка", "chunk_id": "chunk_2"}
    ]

    fake_es = Mock()
    fake_es.ping.return_value = True

    fake_es.search.return_value = {
        "hits": {"hits": [{"_id": "found"}]}
    }

    monkeypatch.setattr(
        eval_module, "Elasticsearch",
        Mock(return_value=fake_es)
    )

    assert eval_module.check_index_ids(questions) is True

    assert fake_es.search.call_count == 2

    fake_es.search.assert_any_call(
        index=eval_module.config.ES_INDEX_NAME,
        body={"query": {"match": {"chunk_id": "chunk_1"}}}
    )

    fake_es.search.assert_any_call(
        index=eval_module.config.ES_INDEX_NAME,
        body={"query": {"match": {"chunk_id": "chunk_2"}}}
    )


def test_check_index_ids_missing(monkeypatch, capsys):
    """Один из эталонных ID отсутствует в индексе."""

    questions = [
        {"question": "Отпуск", "chunk_id": "chunk_1"},
        {"question": "Командировка", "chunk_id": "missing_id"}
    ]

    fake_es = Mock()
    fake_es.ping.return_value = True

    fake_es.search.side_effect = [
        {"hits": {"hits": [{"_id": "found"}]}},
        {"hits": {"hits": []}}
    ]

    monkeypatch.setattr(
        eval_module, "Elasticsearch",
        Mock(return_value=fake_es)
    )

    with pytest.raises(SystemExit) as exc:
        eval_module.check_index_ids(questions)

    assert exc.value.code == 1

    output = capsys.readouterr().out

    assert "missing_id" in output
    assert "Оценка остановлена" in output


def test_check_index_ids_es_unavailable(monkeypatch):
    """Elasticsearch недоступен."""

    fake_es = Mock()
    fake_es.ping.return_value = False

    monkeypatch.setattr(
        eval_module, "Elasticsearch",
        Mock(return_value=fake_es)
    )

    with pytest.raises(SystemExit) as exc:
        eval_module.check_index_ids([
            {"question": "Отпуск", "chunk_id": "chunk_1"}
        ])

    assert exc.value.code == 1

    fake_es.search.assert_not_called()


def test_check_index_ids_search_error(monkeypatch):
    """Техническая ошибка при проверке ID."""

    fake_es = Mock()
    fake_es.ping.return_value = True

    fake_es.search.side_effect = RuntimeError(
        "Ошибка Elasticsearch"
    )

    monkeypatch.setattr(
        eval_module, "Elasticsearch",
        Mock(return_value=fake_es)
    )

    with pytest.raises(SystemExit) as exc:
        eval_module.check_index_ids([
            {"question": "Отпуск", "chunk_id": "chunk_1"}
        ])

    assert exc.value.code == 1


# ============================================================
# Проверка расчёта метрик
# ============================================================

@pytest.mark.parametrize(
    "found_ids, expected_hit1, expected_precision, expected_recall",
    [
        (["correct", "a", "b"], 1.0, 1 / 3, 1.0),
        (["a", "correct", "b"], 0.0, 1 / 3, 1.0),
        (["a", "b", "correct"], 0.0, 1 / 3, 1.0),
        (["a", "b", "c", "correct"], 0.0, 0.0, 0.0),
        (["a", "b", "c"], 0.0, 0.0, 0.0),
        ([], 0.0, 0.0, 0.0),
        (["correct"], 1.0, 1 / 3, 1.0)
    ]
)
def test_evaluate_method_metrics(
    found_ids,
    expected_hit1,
    expected_precision,
    expected_recall
):
    """Проверка метрик при разных позициях чанка."""

    questions = [
        {
            "question": "Тестовый вопрос",
            "chunk_id": "correct"
        }
    ]

    fake_search = Mock(return_value=found_ids)

    result = eval_module.evaluate_method(
        fake_search, questions, 3, "Тестовый метод"
    )

    assert result["method"] == "Тестовый метод"
    assert result["hit1"] == pytest.approx(expected_hit1)
    assert result["precision"] == pytest.approx(expected_precision)
    assert result["recall"] == pytest.approx(expected_recall)

    fake_search.assert_called_once_with(
        "Тестовый вопрос", 3
    )


def test_evaluate_method_average_metrics():
    """Проверка усреднения метрик по нескольким вопросам."""

    questions = [
        {"question": "Вопрос 1", "chunk_id": "chunk_1"},
        {"question": "Вопрос 2", "chunk_id": "chunk_2"},
        {"question": "Вопрос 3", "chunk_id": "chunk_3"}
    ]

    fake_search = Mock(side_effect=[
        ["chunk_1", "a", "b"],
        ["a", "chunk_2", "b"],
        ["a", "b", "c"]
    ])

    result = eval_module.evaluate_method(
        fake_search, questions, 3, "Тестовый метод"
    )

    assert result["hit1"] == pytest.approx(1 / 3)
    assert result["precision"] == pytest.approx(2 / 9)
    assert result["recall"] == pytest.approx(2 / 3)

    assert fake_search.call_count == 3


def test_evaluate_method_empty_questions():
    """Проверка оценки без эталонных вопросов."""

    fake_search = Mock()

    result = eval_module.evaluate_method(
        fake_search, [], 3, "Тестовый метод"
    )

    assert result is None
    fake_search.assert_not_called()


# ============================================================
# Проверка функций-обёрток поиска
# ============================================================

@pytest.mark.parametrize("wrapper, search_name", [
    ("search_by_words", "word_search"),
    ("search_by_semantic", "semantic_search"),
    ("search_hybrid", "hybrid_search")
])
def test_search_wrappers(monkeypatch, wrapper, search_name):
    """Проверка преобразования результатов в список ID."""

    fake_search = Mock(return_value=[
        Mock(chunk_id="chunk_1"),
        Mock(chunk_id="chunk_2")
    ])

    monkeypatch.setattr(
        eval_module, search_name, fake_search
    )

    search_func = getattr(eval_module, wrapper)

    result = search_func("Тестовый запрос", 3)

    assert result == ["chunk_1", "chunk_2"]

    fake_search.assert_called_once_with(
        "Тестовый запрос", top_k=3
    )


@pytest.mark.parametrize("wrapper, search_name, error_message", [
    (
        "search_by_words",
        "word_search",
        "Сбой поиска по словам"
    ),
    (
        "search_by_semantic",
        "semantic_search",
        "Сбой семантического поиска"
    ),
    (
        "search_hybrid",
        "hybrid_search",
        "Сбой гибридного поиска"
    )
])
def test_search_wrappers_error(
    monkeypatch, wrapper, search_name, error_message
):
    """Проверка обработки технических ошибок поиска."""

    fake_search = Mock(
        side_effect=ConnectionError("Технический сбой")
    )

    monkeypatch.setattr(
        eval_module, search_name, fake_search
    )

    search_func = getattr(eval_module, wrapper)

    with pytest.raises(RuntimeError, match=error_message) as exc:
        search_func("Тестовый запрос", 3)

    assert "Технический сбой" in str(exc.value)


# ============================================================
# Остановка оценки при технической ошибке
# ============================================================

def test_evaluate_method_stops_on_error(capsys):
    """Оценка прекращается при техническом сбое."""

    questions = [
        {"question": "Вопрос 1", "chunk_id": "chunk_1"},
        {"question": "Вопрос 2", "chunk_id": "chunk_2"},
        {"question": "Вопрос 3", "chunk_id": "chunk_3"}
    ]

    fake_search = Mock(side_effect=[
        ["chunk_1"],
        RuntimeError("Технический сбой"),
        ["chunk_3"]
    ])

    with pytest.raises(SystemExit) as exc:
        eval_module.evaluate_method(
            fake_search,
            questions,
            3,
            "Тестовый метод"
        )

    assert exc.value.code == 1

    # Третий вопрос не должен обрабатываться
    assert fake_search.call_count == 2

    output = capsys.readouterr().out

    assert "Оценка прервана" in output
    assert "Технический сбой" in output
    assert "Таблица метрик НЕ будет сохранена" in output


# ============================================================
# Проверка сохранения отчёта
# ============================================================

@pytest.fixture
def evaluation_report(tmp_path, monkeypatch):
    """Создание временного отчёта и эталонных вопросов."""

    monkeypatch.chdir(tmp_path)

    report_dir = tmp_path / "report"
    report_dir.mkdir()

    report_file = report_dir / "eval_metrics.md"
    report_file.write_text(
        "Предыдущие результаты оценки",
        encoding="utf-8"
    )

    questions = [
        {
            "question": "Тестовый вопрос",
            "chunk_id": "chunk_1"
        }
    ]

    monkeypatch.setattr(
        eval_module, "load_questions",
        Mock(return_value=questions)
    )

    return report_file


def test_main_preserves_report_on_missing_ids(
    monkeypatch, evaluation_report
):
    """Отчёт сохраняется при отсутствии эталонных ID."""

    old_content = evaluation_report.read_bytes()

    fake_es = Mock()
    fake_es.ping.return_value = True
    fake_es.search.return_value = {
        "hits": {"hits": []}
    }

    monkeypatch.setattr(
        eval_module, "Elasticsearch",
        Mock(return_value=fake_es)
    )

    fake_evaluate = Mock()

    monkeypatch.setattr(
        eval_module, "evaluate_method", fake_evaluate
    )

    with pytest.raises(SystemExit) as exc:
        eval_module.main()

    assert exc.value.code == 1
    assert evaluation_report.read_bytes() == old_content

    fake_evaluate.assert_not_called()


def test_main_preserves_report_on_search_error(
    monkeypatch, evaluation_report
):
    """Отчёт сохраняется при технической ошибке поиска."""

    old_content = evaluation_report.read_bytes()

    monkeypatch.setattr(
        eval_module, "check_index_ids",
        Mock(return_value=True)
    )

    monkeypatch.setattr(
        eval_module, "search_by_words",
        Mock(return_value=["chunk_1"])
    )

    monkeypatch.setattr(
        eval_module, "search_by_semantic",
        Mock(side_effect=RuntimeError(
            "Технический сбой"
        ))
    )

    fake_hybrid = Mock()

    monkeypatch.setattr(
        eval_module, "search_hybrid", fake_hybrid
    )

    with pytest.raises(SystemExit) as exc:
        eval_module.main()

    assert exc.value.code == 1
    assert evaluation_report.read_bytes() == old_content

    fake_hybrid.assert_not_called()


def test_main_saves_successful_report(
    monkeypatch, evaluation_report
):
    """Отчёт обновляется после успешной оценки."""

    monkeypatch.setattr(
        eval_module, "check_index_ids",
        Mock(return_value=True)
    )

    monkeypatch.setattr(
        eval_module, "search_by_words",
        Mock(return_value=["chunk_1"])
    )

    monkeypatch.setattr(
        eval_module, "search_by_semantic",
        Mock(return_value=["other", "chunk_1"])
    )

    monkeypatch.setattr(
        eval_module, "search_hybrid",
        Mock(return_value=[])
    )

    eval_module.main()

    content = evaluation_report.read_text(
        encoding="utf-8"
    )

    assert "Предыдущие результаты оценки" not in content

    assert "| Метод | Hit@1 | Precision@3 | Recall@3 |" in content

    assert (
        "| Поиск по словам | 1.0000 | 0.3333 | 1.0000 |"
        in content
    )

    assert (
        "| Поиск по смыслу | 0.0000 | 0.3333 | 1.0000 |"
        in content
    )

    assert (
        "| Гибридный поиск | 0.0000 | 0.0000 | 0.0000 |"
        in content
    )
