
from unittest.mock import Mock

import numpy as np
import pytest
import sys
from types import SimpleNamespace
import search as search_module
from search import SearchResult


# ============================================================
# Сброс кеша семантического поиска
# ============================================================

def test_reset_semantic_cache(monkeypatch):
    """Проверка очистки чанков и эмбеддингов."""

    monkeypatch.setattr(
        search_module,
        "_chunks_data",
        [{"chunk_id": "test_chunk", "text": "Тестовый текст"}]
    )

    monkeypatch.setattr(
        search_module,
        "_chunks_embeddings",
        np.array([[1.0, 0.0]])
    )

    search_module.reset_semantic_cache()

    assert search_module._chunks_data == []
    assert search_module._chunks_embeddings is None


# ============================================================
# Загрузка модели E5
# ============================================================

def test_load_semantic_model(monkeypatch):
    """Проверка загрузки правильной модели E5."""

    fake_model = Mock()
    constructor = Mock(return_value=fake_model)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=constructor)
    )

    monkeypatch.setattr(search_module, "_semantic_model", None)
    monkeypatch.setattr(search_module.os, "makedirs", Mock())

    model = search_module.get_semantic_model()

    assert model is fake_model

    constructor.assert_called_once_with(
        "intfloat/multilingual-e5-base",
        cache_folder="models"
    )


def test_semantic_model_reuse(monkeypatch):
    """Проверка повторного использования модели."""

    fake_model = Mock()
    constructor = Mock(return_value=fake_model)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=constructor)
    )

    monkeypatch.setattr(search_module, "_semantic_model", None)
    monkeypatch.setattr(search_module.os, "makedirs", Mock())

    first_model = search_module.get_semantic_model()
    second_model = search_module.get_semantic_model()

    assert first_model is second_model
    assert first_model is fake_model

    constructor.assert_called_once()


# ============================================================
# Создание и повторное использование кеша
# ============================================================

def test_load_embeddings(monkeypatch):
    """Проверка вычисления эмбеддингов и создания кеша."""

    chunks = [
        {"chunk_id": "chunk_1", "text": "Порядок отпуска"},
        {"chunk_id": "chunk_2", "text": "Правила командировки"}
    ]

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    fake_es = Mock()
    fake_es.search.return_value = {
        "hits": {
            "hits": [
                {"_source": chunk}
                for chunk in chunks
            ]
        }
    }

    fake_model = Mock()
    fake_model.encode.return_value = embeddings

    monkeypatch.setattr(
        search_module, "get_es_client",
        Mock(return_value=fake_es)
    )

    monkeypatch.setattr(
        search_module, "get_semantic_model",
        Mock(return_value=fake_model)
    )

    monkeypatch.setattr(search_module, "_chunks_data", [])
    monkeypatch.setattr(search_module, "_chunks_embeddings", None)

    search_module.load_embeddings()

    fake_es.search.assert_called_once_with(
        index=search_module.config.ES_INDEX_NAME,
        body={"query": {"match_all": {}}, "size": 10000}
    )

    fake_model.encode.assert_called_once_with(
        [
            "passage: Порядок отпуска",
            "passage: Правила командировки"
        ],
        normalize_embeddings=True
    )

    assert search_module._chunks_data == chunks

    np.testing.assert_array_equal(
        search_module._chunks_embeddings,
        embeddings
    )


def test_load_embeddings_reuses_cache(monkeypatch):
    """Проверка использования уже существующего кеша."""

    chunks = [
        {"chunk_id": "chunk_1", "text": "Порядок отпуска"}
    ]

    embeddings = np.array([[1.0, 0.0]])

    monkeypatch.setattr(search_module, "_chunks_data", chunks)
    monkeypatch.setattr(
        search_module, "_chunks_embeddings", embeddings
    )

    fake_get_es = Mock()
    fake_get_model = Mock()

    monkeypatch.setattr(
        search_module, "get_es_client", fake_get_es
    )

    monkeypatch.setattr(
        search_module, "get_semantic_model", fake_get_model
    )

    search_module.load_embeddings()

    fake_get_es.assert_not_called()
    fake_get_model.assert_not_called()

    assert search_module._chunks_data is chunks
    assert search_module._chunks_embeddings is embeddings


# ============================================================
# Обновление кеша и восстановление после ошибки
# ============================================================

def test_cache_reload_after_reset(monkeypatch):
    """Проверка загрузки новых чанков после сброса кеша."""

    old_chunks = [
        {"chunk_id": "old_chunk", "text": "Старый документ"}
    ]

    new_chunks = [
        {"chunk_id": "new_chunk", "text": "Новый документ"}
    ]

    new_embeddings = np.array([[0.0, 1.0]])

    monkeypatch.setattr(
        search_module, "_chunks_data", old_chunks
    )
    monkeypatch.setattr(
        search_module, "_chunks_embeddings",
        np.array([[1.0, 0.0]])
    )

    fake_es = Mock()
    fake_es.search.return_value = {
        "hits": {
            "hits": [{"_source": chunk} for chunk in new_chunks]
        }
    }

    fake_model = Mock()
    fake_model.encode.return_value = new_embeddings

    monkeypatch.setattr(
        search_module, "get_es_client",
        Mock(return_value=fake_es)
    )

    monkeypatch.setattr(
        search_module, "get_semantic_model",
        Mock(return_value=fake_model)
    )

    search_module.reset_semantic_cache()
    search_module.load_embeddings()

    assert search_module._chunks_data == new_chunks

    np.testing.assert_array_equal(
        search_module._chunks_embeddings,
        new_embeddings
    )

    fake_es.search.assert_called_once()

    fake_model.encode.assert_called_once_with(
        ["passage: Новый документ"],
        normalize_embeddings=True
    )


def test_load_embeddings_retry_after_error(monkeypatch):
    """Проверка повторной загрузки после ошибки модели."""

    chunks = [
        {"chunk_id": "chunk_1", "text": "Порядок отпуска"}
    ]

    embeddings = np.array([[1.0, 0.0]])

    fake_es = Mock()
    fake_es.search.return_value = {
        "hits": {
            "hits": [{"_source": chunk} for chunk in chunks]
        }
    }

    fake_model = Mock()

    fake_model.encode.side_effect = [
        RuntimeError("Ошибка вычисления эмбеддингов"),
        embeddings
    ]

    monkeypatch.setattr(
        search_module, "get_es_client",
        Mock(return_value=fake_es)
    )

    monkeypatch.setattr(
        search_module, "get_semantic_model",
        Mock(return_value=fake_model)
    )

    monkeypatch.setattr(search_module, "_chunks_data", [])
    monkeypatch.setattr(search_module, "_chunks_embeddings", None)

    # Первая попытка завершается ошибкой
    with pytest.raises(
        RuntimeError,
        match="Ошибка вычисления эмбеддингов"
    ):
        search_module.load_embeddings()

    assert search_module._chunks_data == []
    assert search_module._chunks_embeddings is None

    # Повторная попытка проходит успешно
    search_module.load_embeddings()

    assert search_module._chunks_data == chunks

    np.testing.assert_array_equal(
        search_module._chunks_embeddings,
        embeddings
    )

    assert fake_model.encode.call_count == 2
    assert fake_es.search.call_count == 2


# ============================================================
# Ранжирование результатов и ограничение top_k
# ============================================================

@pytest.fixture
def semantic_test_data(monkeypatch):
    """Подготовка тестовых чанков и эмбеддингов."""

    chunks = [
        {"chunk_id": "chunk_1", "text": "Командировка"},
        {"chunk_id": "chunk_2", "text": "Отпуск"},
        {"chunk_id": "chunk_3", "text": "График отпусков"}
    ]

    embeddings = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
        [0.8, 0.6]
    ])

    monkeypatch.setattr(
        search_module, "_chunks_data", chunks
    )

    monkeypatch.setattr(
        search_module, "_chunks_embeddings", embeddings
    )

    fake_model = Mock()
    fake_model.encode.return_value = np.array([1.0, 0.0])

    monkeypatch.setattr(
        search_module, "get_semantic_model",
        Mock(return_value=fake_model)
    )

    return fake_model


def test_semantic_search_ranking(semantic_test_data):
    """Проверка порядка результатов и значений score."""

    results = search_module.semantic_search(
        "Как оформить отпуск?",
        top_k=3
    )

    assert [result.chunk_id for result in results] == [
        "chunk_2",
        "chunk_3",
        "chunk_1"
    ]

    assert [result.score for result in results] == pytest.approx(
        [1.0, 0.8, 0.0]
    )

    assert all(
        isinstance(result, SearchResult)
        for result in results
    )

    semantic_test_data.encode.assert_called_once_with(
        "query: Как оформить отпуск?",
        normalize_embeddings=True
    )


@pytest.mark.parametrize("top_k, expected_count", [
    (1, 1),
    (2, 2),
    (3, 3),
    (10, 3),
    (0, 0)
])
def test_semantic_search_top_k(
    semantic_test_data,
    top_k,
    expected_count
):
    """Проверка ограничения количества результатов."""

    results = search_module.semantic_search(
        "Как оформить отпуск?",
        top_k=top_k
    )

    assert len(results) == expected_count

    expected_ids = ["chunk_2", "chunk_3", "chunk_1"]

    assert [result.chunk_id for result in results] == (
        expected_ids[:expected_count]
    )

# ============================================================
# Порог релевантности
# ============================================================

@pytest.mark.parametrize("score, expected_found", [
    (0.78, False),
    (0.79, True),
    (0.80, True)
])
def test_semantic_search_threshold(
    monkeypatch,
    score,
    expected_found
):
    """Проверка поведения на границе порога."""

    chunks = [
        {"chunk_id": "chunk_1", "text": "Тестовый документ"}
    ]

    embeddings = np.array([
        [score, np.sqrt(1 - score ** 2)]
    ])

    monkeypatch.setattr(
        search_module, "_chunks_data", chunks
    )

    monkeypatch.setattr(
        search_module, "_chunks_embeddings", embeddings
    )

    fake_model = Mock()
    fake_model.encode.return_value = np.array([1.0, 0.0])

    monkeypatch.setattr(
        search_module, "get_semantic_model",
        Mock(return_value=fake_model)
    )

    results = search_module.semantic_search(
        "Тестовый запрос",
        top_k=1,
        threshold=0.79
    )

    if expected_found:
        assert len(results) == 1
        assert results[0].chunk_id == "chunk_1"
        assert results[0].score == pytest.approx(score)
    else:
        assert results == []


# ============================================================
# Пустые запросы
# ============================================================

@pytest.mark.parametrize("query", [
    "",
    "   ",
    "\t\n"
])
def test_semantic_search_empty_query(
    semantic_test_data,
    query
):
    """Пустой запрос не должен запускать поиск."""

    results = search_module.semantic_search(query)

    assert results == []

    semantic_test_data.encode.assert_not_called()


# ============================================================
# Пустой индекс и технические ошибки
# ============================================================

def test_semantic_search_empty_index(monkeypatch):
    """Проверка поиска при отсутствии документов."""

    fake_es = Mock()
    fake_es.search.return_value = {
        "hits": {"hits": []}
    }

    fake_model = Mock()
    fake_model.encode.return_value = np.array([])

    monkeypatch.setattr(
        search_module, "get_es_client",
        Mock(return_value=fake_es)
    )

    monkeypatch.setattr(
        search_module, "get_semantic_model",
        Mock(return_value=fake_model)
    )

    monkeypatch.setattr(search_module, "_chunks_data", [])
    monkeypatch.setattr(search_module, "_chunks_embeddings", None)

    results = search_module.semantic_search(
        "Как оформить отпуск?"
    )

    assert results == []
    fake_es.search.assert_called_once()


def test_semantic_search_elasticsearch_error(monkeypatch):
    """Проверка обработки недоступности Elasticsearch."""

    fake_es = Mock()

    fake_es.search.side_effect = ConnectionError(
        "Elasticsearch недоступен"
    )

    monkeypatch.setattr(
        search_module, "get_es_client",
        Mock(return_value=fake_es)
    )

    fake_get_model = Mock()

    monkeypatch.setattr(
        search_module, "get_semantic_model",
        fake_get_model
    )

    monkeypatch.setattr(search_module, "_chunks_data", [])
    monkeypatch.setattr(search_module, "_chunks_embeddings", None)

    with pytest.raises(
        ConnectionError,
        match="Elasticsearch недоступен"
    ):
        search_module.semantic_search(
            "Как оформить отпуск?"
        )

    assert search_module._chunks_data == []
    assert search_module._chunks_embeddings is None

    fake_get_model.assert_not_called()


def test_semantic_search_query_encoding_error(
    semantic_test_data
):
    """Проверка ошибки вычисления эмбеддинга запроса."""

    semantic_test_data.encode.side_effect = RuntimeError(
        "Ошибка обработки запроса"
    )

    with pytest.raises(
        RuntimeError,
        match="Ошибка обработки запроса"
    ):
        search_module.semantic_search(
            "Как оформить отпуск?"
        )
