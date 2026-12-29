
from unittest.mock import Mock

import pytest

import search as search_module
from search import SearchResult


# ============================================================
# Вспомогательная функция создания результатов
# ============================================================

def make_result(chunk_id, score):
    return SearchResult(
        chunk_id=chunk_id,
        document_id="test_document",
        file_name="test.md",
        text="Тестовый текст",
        section_path=[],
        page_number=None,
        score=score
    )


# ============================================================
# Проверка формулы RRF
# ============================================================

def test_hybrid_rrf_score(monkeypatch):
    """Проверка корректности вычисления RRF."""

    words_results = [
        make_result("chunk_1", 10.0)
    ]

    semantic_results = [
        make_result("chunk_1", 0.95)
    ]

    monkeypatch.setattr(
        search_module, "search",
        Mock(return_value=words_results)
    )

    monkeypatch.setattr(
        search_module, "semantic_search",
        Mock(return_value=semantic_results)
    )

    results = search_module.hybrid_search(
        "Тестовый запрос",
        top_k=1
    )

    expected_score = 1 / 61 + 3 / 61

    assert len(results) == 1
    assert results[0].chunk_id == "chunk_1"
    assert results[0].score == pytest.approx(expected_score)


# ============================================================
# Веса, ранжирование и отсутствие дубликатов
# ============================================================

def test_hybrid_semantic_weight(monkeypatch):
    """Проверка приоритета семантического поиска."""

    words_results = [
        make_result("chunk_1", 100.0)
    ]

    semantic_results = [
        make_result("chunk_2", 0.85)
    ]

    monkeypatch.setattr(
        search_module, "search",
        Mock(return_value=words_results)
    )

    monkeypatch.setattr(
        search_module, "semantic_search",
        Mock(return_value=semantic_results)
    )

    results = search_module.hybrid_search(
        "Тестовый запрос",
        top_k=2
    )

    assert [result.chunk_id for result in results] == [
        "chunk_2",
        "chunk_1"
    ]

    assert results[0].score == pytest.approx(3 / 61)
    assert results[1].score == pytest.approx(1 / 61)


def test_hybrid_ranking_and_no_duplicates(monkeypatch):
    """Проверка ранжирования и объединения чанков."""

    words_results = [
        make_result("chunk_1", 10.0),
        make_result("chunk_2", 8.0),
        make_result("chunk_3", 5.0)
    ]

    semantic_results = [
        make_result("chunk_2", 0.95),
        make_result("chunk_4", 0.90),
        make_result("chunk_1", 0.85)
    ]

    monkeypatch.setattr(
        search_module, "search",
        Mock(return_value=words_results)
    )

    monkeypatch.setattr(
        search_module, "semantic_search",
        Mock(return_value=semantic_results)
    )

    results = search_module.hybrid_search(
        "Тестовый запрос",
        top_k=5
    )

    result_ids = [
        result.chunk_id for result in results
    ]

    assert len(results) == 4
    assert len(result_ids) == len(set(result_ids))

    assert result_ids == [
        "chunk_2",
        "chunk_1",
        "chunk_4",
        "chunk_3"
    ]

    expected_scores = [
        1 / 62 + 3 / 61,
        1 / 61 + 3 / 63,
        3 / 62,
        1 / 63
    ]

    assert [
        result.score for result in results
    ] == pytest.approx(expected_scores)


# ============================================================
# Ограничение top_k
# ============================================================

@pytest.mark.parametrize("top_k, expected_count", [
    (1, 1),
    (2, 2),
    (3, 3),
    (10, 3),
    (0, 0)
])
def test_hybrid_top_k(monkeypatch, top_k, expected_count):
    """Проверка ограничения количества результатов."""

    words_results = [
        make_result("chunk_1", 10.0),
        make_result("chunk_2", 8.0)
    ]

    semantic_results = [
        make_result("chunk_2", 0.95),
        make_result("chunk_3", 0.85)
    ]

    fake_words = Mock(return_value=words_results)
    fake_semantic = Mock(return_value=semantic_results)

    monkeypatch.setattr(
        search_module, "search", fake_words
    )

    monkeypatch.setattr(
        search_module, "semantic_search", fake_semantic
    )

    results = search_module.hybrid_search(
        "Тестовый запрос",
        top_k=top_k
    )

    assert len(results) == expected_count

    expected_ids = ["chunk_2", "chunk_3", "chunk_1"]

    assert [result.chunk_id for result in results] == (
        expected_ids[:expected_count]
    )

    fake_words.assert_called_once_with(
        "Тестовый запрос", top_k=top_k * 2
    )

    fake_semantic.assert_called_once_with(
        "Тестовый запрос", top_k=top_k * 2
    )


# ============================================================
# Отклонение нерелевантных запросов
# ============================================================

def test_hybrid_rejects_irrelevant_query(monkeypatch):
    """Отклонение запроса при отсутствии семантических результатов."""

    words_results = [
        make_result("chunk_1", 10.0)
    ]

    monkeypatch.setattr(
        search_module, "search",
        Mock(return_value=words_results)
    )

    monkeypatch.setattr(
        search_module, "semantic_search",
        Mock(return_value=[])
    )

    results = search_module.hybrid_search(
        "Как оформить отпуск на Марсе?"
    )

    assert results == []


def test_hybrid_without_lexical_results(monkeypatch):
    """Поиск при наличии только семантических результатов."""

    semantic_results = [
        make_result("chunk_1", 0.95),
        make_result("chunk_2", 0.85)
    ]

    monkeypatch.setattr(
        search_module, "search",
        Mock(return_value=[])
    )

    monkeypatch.setattr(
        search_module, "semantic_search",
        Mock(return_value=semantic_results)
    )

    results = search_module.hybrid_search(
        "Тестовый запрос",
        top_k=2
    )

    assert [result.chunk_id for result in results] == [
        "chunk_1",
        "chunk_2"
    ]

    assert [result.score for result in results] == pytest.approx(
        [3 / 61, 3 / 62]
    )

# ============================================================
# Пустые запросы
# ============================================================

@pytest.mark.parametrize("query", [
    "",
    "   ",
    "\t\n"
])
def test_hybrid_empty_query(monkeypatch, query):
    """Проверка обработки пустых запросов."""

    fake_es = Mock()
    fake_model = Mock()

    monkeypatch.setattr(
        search_module, "get_es_client", fake_es
    )

    monkeypatch.setattr(
        search_module, "get_semantic_model", fake_model
    )

    results = search_module.hybrid_search(query)

    assert results == []

    fake_es.assert_not_called()
    fake_model.assert_not_called()


# ============================================================
# Технические ошибки
# ============================================================

def test_hybrid_lexical_error(monkeypatch):
    """Проверка ошибки лексического поиска."""

    fake_words = Mock(
        side_effect=RuntimeError(
            "Elasticsearch недоступен"
        )
    )

    fake_semantic = Mock()

    monkeypatch.setattr(
        search_module, "search", fake_words
    )

    monkeypatch.setattr(
        search_module, "semantic_search", fake_semantic
    )

    with pytest.raises(
        RuntimeError,
        match="Elasticsearch недоступен"
    ):
        search_module.hybrid_search("Тестовый запрос")

    fake_semantic.assert_not_called()


def test_hybrid_semantic_error(monkeypatch):
    """Проверка ошибки семантического поиска."""

    words_results = [
        make_result("chunk_1", 10.0)
    ]

    monkeypatch.setattr(
        search_module, "search",
        Mock(return_value=words_results)
    )

    monkeypatch.setattr(
        search_module, "semantic_search",
        Mock(side_effect=RuntimeError(
            "Ошибка семантического поиска"
        ))
    )

    with pytest.raises(
        RuntimeError,
        match="Ошибка семантического поиска"
    ):
        search_module.hybrid_search("Тестовый запрос")
