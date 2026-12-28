"""Интеграционные тесты взаимодействия компонентов проекта."""

import json
from uuid import uuid4

import pytest
from elasticsearch import helpers

import config
import ingest
import chunking
import index
import search
import eval as evaluation
import app


def _index_snapshot(es, index_name):
    """Сохраняет состояние индекса для проверки его неизменности."""
    if not es.indices.exists(index=index_name):
        return None

    info = es.indices.get(index=index_name)

    documents = {
        hit["_id"]: hit["_source"]
        for hit in helpers.scan(
            es,
            index=index_name,
            query={"query": {"match_all": {}}},
        )
    }

    return {
        "uuid": info[index_name]["settings"]["index"]["uuid"],
        "documents": documents,
    }


@pytest.fixture
def integration_index(monkeypatch):
    """Изолирует тесты от основного индекса Elasticsearch."""
    es = index.get_es_client()

    assert es.ping(), "Elasticsearch недоступен"

    original_index = config.ES_INDEX_NAME
    original_snapshot = _index_snapshot(es, original_index)

    test_index = f"test_integration_{uuid4().hex}"

    assert test_index != original_index
    assert not es.indices.exists(index=test_index)

    monkeypatch.setattr(config, "ES_INDEX_NAME", test_index)

    search.reset_semantic_cache()

    try:
        index.create_index_if_not_exists(es)
        yield es, test_index

    finally:
        try:
            if es.indices.exists(index=test_index):
                es.indices.delete(index=test_index)
        finally:
            search.reset_semantic_cache()

        assert not es.indices.exists(index=test_index)

        assert (
            _index_snapshot(es, original_index)
            == original_snapshot
        ), "Основной индекс был изменён"


def test_full_document_pipeline(integration_index, tmp_path):
    """Чтение документа, чанкинг, индексация и поиск."""
    es, test_index = integration_index

    text = (
        "Заявление на отпуск необходимо подать "
        "за 14 календарных дней."
    )

    file_path = tmp_path / "integration_vacation.md"

    file_path.write_text(
        f"# Отпуск\n\n{text}",
        encoding="utf-8",
    )

    document = ingest.ingest_file(file_path)
    assert document is not None

    chunks = chunking.chunk_document(document)
    assert chunks

    index.index_chunks(chunks)

    expected_ids = {chunk.chunk_id for chunk in chunks}

    assert es.count(index=test_index)["count"] == len(chunks)

    results = search.search(text, top_k=3)

    assert results
    assert results[0].chunk_id in expected_ids
    assert results[0].file_name == file_path.name
    assert text in results[0].text


def test_application_upload_and_update(integration_index):
    """Загрузка через приложение, поиск и обновление кэша."""
    es, test_index = integration_index

    filename = "integration_training.md"

    old_text = (
        "Сотруднику предоставляется 10 календарных "
        "дней на профессиональное обучение."
    )

    new_text = (
        "Сотруднику предоставляется 20 календарных "
        "дней на профессиональное обучение."
    )

    methods = ("words", "semantic", "hybrid")

    # Первичная загрузка через приложение.
    uploaded = app.send(
        filename,
        f"# Обучение\n\n{old_text}".encode("utf-8"),
    )

    assert uploaded["status"] == "ok", uploaded
    assert not uploaded["index_error"]
    assert not uploaded["cache_error"]
    assert uploaded["chunks"]

    old_ids = {
        chunk["chunk_id"]
        for chunk in uploaded["chunks"]
    }

    # Поиск до обновления, включая заполнение кэша.
    for method in methods:
        response = app.ask(old_text, method=method, top_k=3)

        assert response["status"] == "ok", response
        assert response["results"], method

        result = response["results"][0]

        assert result["chunk_id"] in old_ids
        assert result["file"] == filename
        assert old_text in result["text"]

    # Повторная загрузка изменённого документа.
    updated = app.send(
        filename,
        f"# Обучение\n\n{new_text}".encode("utf-8"),
    )

    assert updated["status"] == "ok", updated
    assert not updated["index_error"]
    assert not updated["cache_error"]
    assert updated["chunks"]

    new_ids = {
        chunk["chunk_id"]
        for chunk in updated["chunks"]
    }

    assert old_ids.isdisjoint(new_ids)
    assert es.count(index=test_index)["count"] == len(new_ids)

    # Кэш вручную не сбрасываем:
    # это должно сделать приложение при загрузке.
    for method in methods:
        response = app.ask(new_text, method=method, top_k=3)

        assert response["status"] == "ok", response
        assert response["results"], method

        result = response["results"][0]

        assert result["chunk_id"] in new_ids
        assert result["file"] == filename
        assert new_text in result["text"]

        found_ids = {
            item["chunk_id"]
            for item in response["results"]
        }

        assert found_ids.isdisjoint(old_ids)


def test_application_and_evaluation_consistency(
    integration_index,
    tmp_path,
    monkeypatch,
):
    """Согласованность результатов приложения и модуля оценки."""
    text = (
        "Сотруднику для выполнения рабочих обязанностей "
        "предоставляется служебный ноутбук."
    )

    uploaded = app.send(
        "integration_equipment.md",
        f"# Оборудование\n\n{text}".encode("utf-8"),
    )

    assert uploaded["status"] == "ok", uploaded
    assert not uploaded["index_error"]
    assert not uploaded["cache_error"]
    assert len(uploaded["chunks"]) == 1

    expected_id = uploaded["chunks"][0]["chunk_id"]

    question = {
        "question": text,
        "chunk_id": expected_id,
        "scenario": "document",
        "wording": "exact",
    }

    qa_path = tmp_path / "qa.jsonl"

    qa_path.write_text(
        json.dumps(question, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(evaluation, "QA_FILE", str(qa_path))

    questions = evaluation.load_questions()

    assert questions == [question]
    assert evaluation.check_index_ids(questions)

    app_report = app.run_check(
        qa_path=str(qa_path),
        top_k=3,
    )

    methods = {
        "words": evaluation.search_by_words,
        "semantic": evaluation.search_by_semantic,
        "hybrid": evaluation.search_hybrid,
    }

    for method_name, search_func in methods.items():
        metrics = evaluation.evaluate_method(
            search_func,
            questions,
            3,
            method_name,
        )

        app_result = app_report[method_name][0]

        assert app_result["hit_1"]
        assert app_result["hit_k"]
        assert expected_id in app_result["found_ids"]

        assert metrics["hit1"] == pytest.approx(1.0)
        assert metrics["precision"] == pytest.approx(1 / 3)
        assert metrics["recall"] == pytest.approx(1.0)

        assert metrics["hit1"] == float(app_result["hit_1"])
        assert metrics["recall"] == float(app_result["hit_k"])