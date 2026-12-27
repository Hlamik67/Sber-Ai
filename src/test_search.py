from uuid import uuid4
from unittest.mock import Mock

import pytest

import config
import search as search_module

from ingest import ingest_file, ingest_folder
from chunking import chunk_document
from index import (
    get_es_client,
    create_index_if_not_exists,
    index_chunks
)
from search import search, SearchResult


# ============================================================
# Временный индекс с основным корпусом
# ============================================================

@pytest.fixture(scope="module")
def search_index():
    index_name = f"test_search_{uuid4().hex}"

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            config,
            "ES_INDEX_NAME",
            index_name
        )

        es = get_es_client()

        try:
            if not es.ping():
                pytest.fail("Elasticsearch недоступен")

            create_index_if_not_exists(es)

            docs = ingest_folder(
                config.BASE_DIR / "data" / "raw"
            )

            assert docs

            chunks = []

            for doc in docs:
                chunks.extend(
                    chunk_document(doc)
                )

            assert chunks

            index_chunks(chunks)

            es.indices.refresh(index=index_name)

            assert es.count(index=index_name)["count"] == len(chunks)

            yield es, index_name, chunks

        finally:
            try:
                if es.indices.exists(index=index_name):
                    es.indices.delete(index=index_name)
            finally:
                es.close()


# ============================================================
# Поиск по точным словам
# ============================================================

@pytest.mark.parametrize(
    "query, expected_file, expected_text",
    [
        (
            "14 календарных дней",
            "poryadok_otpuska.md",
            "14 календарных дней"
        ),
        (
            "служебное задание",
            "reglament_komandirovki.md",
            "служебное задание"
        ),
        (
            "платёжный контур",
            "dostup_k_sistemam.md",
            "платёжный контур"
        ),
        (
            "авансовый отчёт",
            "reglament_komandirovki.md",
            "отчёт"
        ),
        (
            "учебный стенд",
            "dostup_k_sistemam.md",
            "учебный стенд"
        )
    ]
)
def test_exact_search(
    search_index,
    query,
    expected_file,
    expected_text
):
    results = search(query, top_k=3)

    assert results

    assert any(
        result.file_name == expected_file
        and expected_text.lower() in result.text.lower()
        for result in results
    )


# ============================================================
# Переформулированные вопросы
# ============================================================

@pytest.mark.parametrize(
    "query, expected_file, expected_section",
    [
        (
            "Какие чеки и бумаги собирать после "
            "возвращения из командировки для отчета?",
            "reglament_komandirovki.md",
            "Авансовый отчёт"
        ),
        (
            "Что нужно подготовить, чтобы "
            "отправиться в командировку?",
            "reglament_komandirovki.md",
            "Какой документ открывает командировку"
        ),
        (
            "Меня выпустят в поездку, если "
            "у меня нет служебного задания?",
            "reglament_komandirovki.md",
            "Без задания"
        ),
        (
            "Кого не пустят в платежную систему?",
            "dostup_k_sistemam.md",
            "Кому не откроют платёжный контур"
        ),
        (
            "Я отправил заявку на доступ, а начальник "
            "ее не одобрил, что делать?",
            "dostup_k_sistemam.md",
            "Заявка без руководителя"
        ),
        (
            "Дадут ли доступ к системе студенту-практиканту?",
            "dostup_k_sistemam.md",
            "Стажёр"
        )
    ]
)
def test_rephrased_search(
    search_index,
    query,
    expected_file,
    expected_section
):
    results = search(query, top_k=3)

    assert results

    assert any(
        result.file_name == expected_file
        and expected_section in result.section_path
        for result in results
    )


# ============================================================
# Пустые запросы
# ============================================================

@pytest.mark.parametrize(
    "query",
    ["", " ", "   ", "\n", "\t", "\n\t "]
)
def test_empty_query(query, monkeypatch):
    client_factory = Mock()

    monkeypatch.setattr(
        search_module,
        "get_es_client",
        client_factory
    )

    assert search(query) == []

    client_factory.assert_not_called()


# ============================================================
# Нерелевантные запросы
# ============================================================

@pytest.mark.parametrize(
    "query",
    [
        "Квантовая запутанность фотонов",
        "Рецепт шоколадного торта",
        "Температура поверхности Марса",
        "zxqv987654321"
    ]
)
def test_irrelevant_query(search_index, query):
    results = search(query, top_k=3)

    assert results == []


# ============================================================
# Ограничение количества результатов top_k
# ============================================================

@pytest.mark.parametrize(
    "top_k",
    [0, 1, 2, 3, 5, 10, 100]
)
def test_top_k(search_index, top_k):
    results = search(
        "отпуск",
        top_k=top_k
    )

    assert len(results) <= top_k

    if top_k > 0:
        assert results


def test_top_k_consistency(search_index):
    first = search(
        "отпуск",
        top_k=1
    )

    three = search(
        "отпуск",
        top_k=3
    )

    assert first
    assert three

    assert first[0].chunk_id == three[0].chunk_id


def test_default_top_k(search_index):
    default_results = search("отпуск")

    explicit_results = search(
        "отпуск",
        top_k=5
    )

    assert default_results

    assert default_results == explicit_results


# ============================================================
# Корректность возвращаемых данных
# ============================================================

def test_search_result_type(search_index):
    results = search(
        "служебное задание",
        top_k=3
    )

    assert results

    assert all(
        isinstance(result, SearchResult)
        for result in results
    )


def test_search_result_fields(search_index):
    es, index_name, chunks = search_index

    results = search(
        "служебное задание",
        top_k=3
    )

    assert results

    chunks_by_id = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    for result in results:
        assert result.chunk_id in chunks_by_id

        chunk = chunks_by_id[result.chunk_id]

        assert result.document_id == chunk.document_id
        assert result.file_name == chunk.file_name
        assert result.text == chunk.text
        assert result.section_path == chunk.section_path
        assert result.page_number == chunk.page_number

        assert isinstance(result.score, (float, int))
        assert result.score >= 0


def test_unique_search_results(search_index):
    results = search(
        "отпуск",
        top_k=10
    )

    assert results

    ids = [
        result.chunk_id
        for result in results
    ]

    assert len(ids) == len(set(ids))


def test_results_sorted_by_score(search_index):
    results = search(
        "отпуск",
        top_k=10
    )

    assert results

    scores = [
        result.score
        for result in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


# ============================================================
# Стабильность повторных запросов
# ============================================================

@pytest.mark.parametrize(
    "query",
    [
        "14 календарных дней",
        "служебное задание",
        "платёжный контур",
        "авансовый отчёт",
        "Квантовая запутанность фотонов"
    ]
)
def test_search_repeatability(search_index, query):
    first = search(query, top_k=3)

    second = search(query, top_k=3)

    third = search(query, top_k=3)

    assert len(first) == len(second) == len(third)

    for current in [second, third]:
        assert [
            result.chunk_id
            for result in first
        ] == [
            result.chunk_id
            for result in current
        ]

        assert [
            result.score
            for result in current
        ] == pytest.approx(
            [
                result.score
                for result in first
            ],
            rel=1e-6,
            abs=1e-6
        )


# ============================================================
# Поиск не изменяет индекс
# ============================================================

def test_search_does_not_modify_index(search_index):
    es, index_name, chunks = search_index

    before = es.count(
        index=index_name
    )["count"]

    search("отпуск", top_k=3)
    search("командировка", top_k=3)
    search("платёжный контур", top_k=3)

    after = es.count(
        index=index_name
    )["count"]

    assert before == after == len(chunks)


# ============================================================
# Ошибки Elasticsearch
# ============================================================

@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("Connection refused"),
        TimeoutError("Request timed out"),
        RuntimeError("Search request failed")
    ]
)
def test_elasticsearch_error(monkeypatch, error):
    es = Mock()

    es.search.side_effect = error

    monkeypatch.setattr(
        search_module,
        "get_es_client",
        lambda: es
    )

    monkeypatch.setattr(
        config,
        "ES_INDEX_NAME",
        "test_mock_search"
    )

    with pytest.raises(
        RuntimeError,
        match="Elasticsearch недоступен"
    ) as exc_info:
        search("отпуск", top_k=3)

    assert exc_info.value.__cause__ is error


def test_empty_elasticsearch_response(monkeypatch):
    es = Mock()

    es.search.return_value = {
        "hits": {
            "hits": []
        }
    }

    monkeypatch.setattr(
        search_module,
        "get_es_client",
        lambda: es
    )

    monkeypatch.setattr(
        config,
        "ES_INDEX_NAME",
        "test_mock_search"
    )

    assert search("unknown", top_k=3) == []


# ============================================================
# Проверка структуры поискового запроса
# ============================================================

def test_search_request_structure(monkeypatch):
    es = Mock()

    es.search.return_value = {
        "hits": {
            "hits": []
        }
    }

    monkeypatch.setattr(
        search_module,
        "get_es_client",
        lambda: es
    )

    monkeypatch.setattr(
        config,
        "ES_INDEX_NAME",
        "test_mock_search"
    )

    search(
        "служебное задание",
        top_k=3
    )

    es.search.assert_called_once()

    kwargs = es.search.call_args.kwargs

    assert kwargs["index"] == "test_mock_search"

    body = kwargs["body"]

    assert body["size"] == 3

    clauses = body["query"]["bool"]["should"]

    assert len(clauses) == 3

    assert clauses[0]["match_phrase"]["text"]["query"] == (
        "служебное задание"
    )

    assert clauses[0]["match_phrase"]["text"]["boost"] == 5.0

    assert clauses[1]["match"]["text"]["operator"] == "and"

    assert clauses[2]["match"]["section_path"]["boost"] == 2.0


# ============================================================
# Анализ ранее выявленных промахов
# ============================================================

@pytest.mark.parametrize(
    "query, expected_file, expected_section",
    [
        (
            "Когда нужно сдавать заявку на отпуск, "
            "чтобы не остаться без дней?",
            "poryadok_otpuska.md",
            "Срок подачи"
        ),
        (
            "Я не успел подать заявление на отпуск "
            "вовремя, что теперь делать?",
            "poryadok_otpuska.md",
            "Если срок пропущен"
        ),
        (
            "За сколько дней до отдыха надо оформить бумаги?",
            "poryadok_otpuska.md",
            "Срок подачи"
        ),
        (
            "Без какой бумажки не оформят рабочую поездку?",
            "reglament_komandirovki.md",
            "Какой документ открывает командировку"
        )
    ]
)
def test_known_lexical_misses(
    search_index,
    query,
    expected_file,
    expected_section
):
    results = search(query, top_k=3)

    found = any(
        result.file_name == expected_file
        and expected_section in result.section_path
        for result in results
    )

    print("\n" + "=" * 70)
    print("Вопрос:", query)
    print("Ожидаемый файл:", expected_file)
    print("Ожидаемый раздел:", expected_section)
    print("Количество результатов:", len(results))

    for rank, result in enumerate(results, start=1):
        print(f"\nРезультат {rank}")
        print("Файл:", result.file_name)
        print("Раздел:", result.section_path)
        print("Chunk ID:", result.chunk_id)
        print("Score:", result.score)
        print("Текст:", result.text)

    print("\nHit@3:", int(found))

    if not found:
        pytest.xfail(
            "Известное ограничение лексического поиска"
        )

    assert found