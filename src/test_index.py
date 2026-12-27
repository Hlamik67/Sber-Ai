from uuid import uuid4
from unittest.mock import Mock

import pytest

import config
import index as index_module

from ingest import ingest_file
from chunking import chunk_document

from index import (
    get_es_client,
    create_index_if_not_exists,
    check_index_compatibility,
    index_chunks
)


# ============================================================
# Вспомогательные функции
# ============================================================

def create_chunks(
    tmp_path,
    text,
    name="document.md",
    chunk_size=400
):
    path = tmp_path / name

    path.write_text(
        text,
        encoding="utf-8"
    )

    doc = ingest_file(path)

    assert doc is not None

    chunks = chunk_document(
        doc,
        chunk_size=chunk_size
    )

    assert chunks

    return chunks


def get_indexed_ids(es, index_name):
    result = es.search(
        index=index_name,
        query={"match_all": {}},
        size=1000
    )

    return {
        hit["_id"]
        for hit in result["hits"]["hits"]
    }


# ============================================================
# Временный индекс Elasticsearch
# ============================================================

@pytest.fixture
def temporary_index(monkeypatch):
    index_name = f"test_index_{uuid4().hex}"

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

        yield es, index_name

    finally:
        try:
            if es.indices.exists(index=index_name):
                es.indices.delete(index=index_name)
        finally:
            es.close()


# ============================================================
# Первоначальная индексация
# ============================================================

def test_initial_indexing(tmp_path, temporary_index):
    es, index_name = temporary_index

    chunks = create_chunks(
        tmp_path,
        "# Heading\n\n"
        + "Important information. " * 30,
        chunk_size=100
    )

    assert es.count(index=index_name)["count"] == 0

    index_chunks(chunks)

    count = es.count(
        index=index_name
    )["count"]

    assert count == len(chunks)

    assert get_indexed_ids(es, index_name) == {
        chunk.chunk_id
        for chunk in chunks
    }


def test_indexed_fields(tmp_path, temporary_index):
    es, index_name = temporary_index

    chunks = create_chunks(
        tmp_path,
        "# Heading\n\nImportant information."
    )

    index_chunks(chunks)

    for chunk in chunks:
        result = es.get(
            index=index_name,
            id=chunk.chunk_id
        )

        source = result["_source"]

        assert result["_id"] == chunk.chunk_id

        assert source["chunk_id"] == chunk.chunk_id
        assert source["document_id"] == chunk.document_id
        assert source["source_id"] == chunk.source_id
        assert source["file_name"] == chunk.file_name
        assert source["text"] == chunk.text
        assert source["section_path"] == chunk.section_path
        assert source["page_number"] == chunk.page_number


# ============================================================
# Повторная индексация
# ============================================================

def test_repeated_indexing(tmp_path, temporary_index):
    es, index_name = temporary_index

    chunks = create_chunks(
        tmp_path,
        "# Heading\n\n"
        + "Important information. " * 30,
        chunk_size=100
    )

    index_chunks(chunks)

    first_count = es.count(
        index=index_name
    )["count"]

    first_ids = get_indexed_ids(
        es,
        index_name
    )

    index_chunks(chunks)

    second_count = es.count(
        index=index_name
    )["count"]

    second_ids = get_indexed_ids(
        es,
        index_name
    )

    assert first_count == len(chunks)
    assert second_count == first_count
    assert second_ids == first_ids


# ============================================================
# Одинаковое содержимое разных документов
# ============================================================

def test_identical_content_different_files(
    tmp_path,
    temporary_index
):
    es, index_name = temporary_index

    text = "# Heading\n\nIdentical content."

    first = create_chunks(
        tmp_path,
        text,
        name="first.md"
    )

    second = create_chunks(
        tmp_path,
        text,
        name="second.md"
    )

    assert first[0].document_id == second[0].document_id

    assert first[0].source_id != second[0].source_id

    first_ids = {
        chunk.chunk_id
        for chunk in first
    }

    second_ids = {
        chunk.chunk_id
        for chunk in second
    }

    assert first_ids.isdisjoint(second_ids)

    index_chunks(first)
    index_chunks(second)

    assert es.count(index=index_name)["count"] == (
        len(first) + len(second)
    )

    assert get_indexed_ids(
        es,
        index_name
    ) == first_ids | second_ids


def test_same_filename_different_directories(
    tmp_path,
    temporary_index
):
    es, index_name = temporary_index

    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first_dir.mkdir()
    second_dir.mkdir()

    first = create_chunks(
        first_dir,
        "Identical content."
    )

    second = create_chunks(
        second_dir,
        "Identical content."
    )

    assert first[0].file_name == second[0].file_name

    assert first[0].source_id != second[0].source_id

    index_chunks(first)
    index_chunks(second)

    assert es.count(index=index_name)["count"] == 2

    assert get_indexed_ids(es, index_name) == {
        first[0].chunk_id,
        second[0].chunk_id
    }


# ============================================================
# Обновление документа
# ============================================================

def test_document_update(tmp_path, temporary_index):
    es, index_name = temporary_index

    original = create_chunks(
        tmp_path,
        "# Heading\n\n"
        + "Original information. " * 30,
        chunk_size=100
    )

    index_chunks(original)

    updated = create_chunks(
        tmp_path,
        "# Heading\n\nUpdated information.",
        chunk_size=100
    )

    assert original[0].source_id == updated[0].source_id

    assert original[0].document_id != updated[0].document_id

    index_chunks(updated)

    assert es.count(index=index_name)["count"] == len(updated)

    assert get_indexed_ids(es, index_name) == {
        chunk.chunk_id
        for chunk in updated
    }


def test_remove_stale_chunks(tmp_path, temporary_index):
    es, index_name = temporary_index

    original = create_chunks(
        tmp_path,
        "Original information. " * 50,
        chunk_size=100
    )

    index_chunks(original)

    original_ids = {
        chunk.chunk_id
        for chunk in original
    }

    updated = create_chunks(
        tmp_path,
        "Updated information."
    )

    index_chunks(updated)

    updated_ids = {
        chunk.chunk_id
        for chunk in updated
    }

    stale_ids = original_ids - updated_ids

    assert stale_ids

    for chunk_id in stale_ids:
        assert not es.exists(
            index=index_name,
            id=chunk_id
        )


def test_update_preserves_other_sources(
    tmp_path,
    temporary_index
):
    es, index_name = temporary_index

    first = create_chunks(
        tmp_path,
        "Original first document. " * 20,
        name="first.md",
        chunk_size=100
    )

    second = create_chunks(
        tmp_path,
        "Second document.",
        name="second.md"
    )

    index_chunks(first)
    index_chunks(second)

    updated_first = create_chunks(
        tmp_path,
        "Updated first document.",
        name="first.md"
    )

    index_chunks(updated_first)

    expected_ids = {
        chunk.chunk_id
        for chunk in updated_first + second
    }

    assert get_indexed_ids(
        es,
        index_name
    ) == expected_ids

    assert es.count(index=index_name)["count"] == (
        len(updated_first) + len(second)
    )


# ============================================================
# Защита от несовместимого индекса
# ============================================================

def test_compatible_index(temporary_index):
    es, index_name = temporary_index

    check_index_compatibility(es)

    assert es.count(index=index_name)["count"] == 0


def test_legacy_index_rejected(temporary_index):
    es, index_name = temporary_index

    es.index(
        index=index_name,
        id="legacy_chunk",
        document={
            "chunk_id": "legacy_chunk",
            "document_id": "old_document",
            "file_name": "old.md",
            "text": "Legacy information."
        },
        refresh=True
    )

    with pytest.raises(
        RuntimeError,
        match="устаревших чанков без source_id"
    ):
        check_index_compatibility(es)

    assert es.exists(
        index=index_name,
        id="legacy_chunk"
    )


def test_indexing_blocked_for_legacy_index(
    tmp_path,
    temporary_index
):
    es, index_name = temporary_index

    es.index(
        index=index_name,
        id="legacy_chunk",
        document={
            "chunk_id": "legacy_chunk",
            "text": "Legacy information."
        },
        refresh=True
    )

    chunks = create_chunks(
        tmp_path,
        "New document."
    )

    with pytest.raises(
        RuntimeError,
        match="устаревших чанков без source_id"
    ):
        index_chunks(chunks)

    assert es.count(index=index_name)["count"] == 1

    assert es.exists(
        index=index_name,
        id="legacy_chunk"
    )

    for chunk in chunks:
        assert not es.exists(
            index=index_name,
            id=chunk.chunk_id
        )


# ============================================================
# Модульные тесты без реального Elasticsearch
# ============================================================

@pytest.fixture
def mocked_es(monkeypatch):
    es = Mock()

    es.count.return_value = {
        "count": 0
    }

    es.delete_by_query.return_value = {
        "deleted": 0,
        "failures": [],
        "version_conflicts": 0
    }

    monkeypatch.setattr(
        config,
        "ES_INDEX_NAME",
        "test_mock_index"
    )

    monkeypatch.setattr(
        index_module,
        "get_es_client",
        lambda: es
    )

    return es


# ============================================================
# Пустой список чанков
# ============================================================

def test_empty_chunks(monkeypatch):
    client_factory = Mock()

    monkeypatch.setattr(
        index_module,
        "get_es_client",
        client_factory
    )

    index_chunks([])

    client_factory.assert_not_called()


# ============================================================
# Отсутствие source_id
# ============================================================

def test_missing_source_id(tmp_path, mocked_es, monkeypatch):
    chunks = create_chunks(
        tmp_path,
        "Important information."
    )

    chunks[0].source_id = ""

    bulk_mock = Mock()

    monkeypatch.setattr(
        index_module.helpers,
        "bulk",
        bulk_mock
    )

    with pytest.raises(
        ValueError,
        match="Отсутствует source_id"
    ):
        index_chunks(chunks)

    bulk_mock.assert_not_called()

    mocked_es.delete_by_query.assert_not_called()


# ============================================================
# Ошибки записи чанков
# ============================================================

def test_bulk_write_exception(
    tmp_path,
    mocked_es,
    monkeypatch
):
    chunks = create_chunks(
        tmp_path,
        "Important information."
    )

    bulk_mock = Mock(
        side_effect=RuntimeError("Bulk write failed")
    )

    monkeypatch.setattr(
        index_module.helpers,
        "bulk",
        bulk_mock
    )

    with pytest.raises(
        RuntimeError,
        match="Bulk write failed"
    ):
        index_chunks(chunks)

    mocked_es.indices.refresh.assert_not_called()
    mocked_es.delete_by_query.assert_not_called()


def test_bulk_failed_count(
    tmp_path,
    mocked_es,
    monkeypatch
):
    chunks = create_chunks(
        tmp_path,
        "Important information."
    )

    monkeypatch.setattr(
        index_module.helpers,
        "bulk",
        Mock(return_value=(0, 1))
    )

    with pytest.raises(
        RuntimeError,
        match="Ошибка индексации чанков"
    ):
        index_chunks(chunks)

    mocked_es.indices.refresh.assert_not_called()
    mocked_es.delete_by_query.assert_not_called()


# ============================================================
# Ошибки удаления устаревших чанков
# ============================================================

@pytest.mark.parametrize(
    "delete_result",
    [
        {
            "deleted": 0,
            "failures": [
                {"reason": "Delete failed"}
            ],
            "version_conflicts": 0
        },
        {
            "deleted": 0,
            "failures": [],
            "version_conflicts": 1
        }
    ]
)
def test_delete_failures(
    tmp_path,
    mocked_es,
    monkeypatch,
    delete_result
):
    chunks = create_chunks(
        tmp_path,
        "Updated information."
    )

    monkeypatch.setattr(
        index_module.helpers,
        "bulk",
        Mock(return_value=(len(chunks), 0))
    )

    mocked_es.delete_by_query.return_value = delete_result

    with pytest.raises(
        RuntimeError,
        match="Не удалось удалить все устаревшие чанки"
    ):
        index_chunks(chunks)

    mocked_es.delete_by_query.assert_called_once()


def test_delete_exception(
    tmp_path,
    mocked_es,
    monkeypatch
):
    chunks = create_chunks(
        tmp_path,
        "Updated information."
    )

    monkeypatch.setattr(
        index_module.helpers,
        "bulk",
        Mock(return_value=(len(chunks), 0))
    )

    mocked_es.delete_by_query.side_effect = RuntimeError(
        "Delete request failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Delete request failed"
    ):
        index_chunks(chunks)


# ============================================================
# Ошибки Elasticsearch
# ============================================================

def test_es_client_error(tmp_path, monkeypatch):
    chunks = create_chunks(
        tmp_path,
        "Important information."
    )

    monkeypatch.setattr(
        index_module,
        "get_es_client",
        Mock(
            side_effect=ConnectionError(
                "Elasticsearch unavailable"
            )
        )
    )

    with pytest.raises(
        ConnectionError,
        match="Elasticsearch unavailable"
    ):
        index_chunks(chunks)


def test_index_creation_error(mocked_es):
    mocked_es.indices.create.side_effect = RuntimeError(
        "Index creation failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Index creation failed"
    ):
        create_index_if_not_exists(mocked_es)


def test_existing_index_mapping(mocked_es):
    mocked_es.indices.create.side_effect = RuntimeError(
        "resource_already_exists_exception"
    )

    create_index_if_not_exists(mocked_es)

    mocked_es.indices.put_mapping.assert_called_once_with(
        index=config.ES_INDEX_NAME,
        properties={
            "source_id": {
                "type": "keyword"
            }
        }
    )


def test_compatibility_request_error(
    tmp_path,
    mocked_es,
    monkeypatch
):
    chunks = create_chunks(
        tmp_path,
        "Important information."
    )

    mocked_es.count.side_effect = ConnectionError(
        "Count request failed"
    )

    bulk_mock = Mock()

    monkeypatch.setattr(
        index_module.helpers,
        "bulk",
        bulk_mock
    )

    with pytest.raises(
        ConnectionError,
        match="Count request failed"
    ):
        index_chunks(chunks)

    bulk_mock.assert_not_called()
    mocked_es.delete_by_query.assert_not_called()


def test_refresh_error(
    tmp_path,
    mocked_es,
    monkeypatch
):
    chunks = create_chunks(
        tmp_path,
        "Important information."
    )

    monkeypatch.setattr(
        index_module.helpers,
        "bulk",
        Mock(return_value=(len(chunks), 0))
    )

    mocked_es.indices.refresh.side_effect = RuntimeError(
        "Refresh failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Refresh failed"
    ):
        index_chunks(chunks)

    mocked_es.delete_by_query.assert_not_called()


# ============================================================
# Порядок записи и удаления
# ============================================================

def test_write_before_delete(
    tmp_path,
    mocked_es,
    monkeypatch
):
    chunks = create_chunks(
        tmp_path,
        "Updated information."
    )

    operations = []

    def fake_bulk(*args, **kwargs):
        operations.append("write")
        return len(chunks), 0

    def fake_refresh(*args, **kwargs):
        operations.append("refresh")

    def fake_delete(*args, **kwargs):
        operations.append("delete")

        return {
            "deleted": 0,
            "failures": [],
            "version_conflicts": 0
        }

    monkeypatch.setattr(
        index_module.helpers,
        "bulk",
        fake_bulk
    )

    mocked_es.indices.refresh.side_effect = fake_refresh

    mocked_es.delete_by_query.side_effect = fake_delete

    index_chunks(chunks)

    assert operations == [
        "write",
        "refresh",
        "delete"
    ]