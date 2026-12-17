# Суть файла: запись кусков в Elasticsearch и выдача их обратно. Elasticsearch — это база, в которой лежат нарезанные куски документов и по которой идёт поиск.
"""Индексация кусков документов в Elasticsearch."""

"""Индексация кусков документов в Elasticsearch."""

import logging
from typing import List

from elasticsearch import Elasticsearch, helpers
from chunking import Chunk
import config

logger = logging.getLogger("index")


def get_es_client() -> Elasticsearch:
    """Создать клиент Elasticsearch с увеличенным таймаутом."""
    return Elasticsearch(
        config.ES_HOST,
        request_timeout=60,
        retry_on_timeout=True,
        max_retries=3
    )


def create_index_if_not_exists(es: Elasticsearch) -> None:
    """Создать индекс с настройками для русского и английского языков."""
    mapping = {
        "properties": {
            "chunk_id": {"type": "keyword"},
            "document_id": {"type": "keyword"},
            "source_id": {"type": "keyword"},
            "file_name": {"type": "keyword"},
            "text": {
                "type": "text",
                "analyzer": "russian"
            },
            "section_path": {
                "type": "text",
                "analyzer": "russian"
            },
            "page_number": {"type": "integer"}
        }
    }

    try:
        es.indices.create(index=config.ES_INDEX_NAME, mappings=mapping)
        logger.info("Индекс %s создан", config.ES_INDEX_NAME)
    except Exception as e:
        # Если индекс уже существует, ES выкинет ошибку. Это нормально.
        if "resource_already_exists_exception" in str(e):
            es.indices.put_mapping(index=config.ES_INDEX_NAME, properties={"source_id": {"type": "keyword"}})
            logger.info("Индекс %s уже существует", config.ES_INDEX_NAME)
        else:
            logger.error("Ошибка создания индекса: %s", e)
            raise

def check_index_compatibility(es) -> None:
    """Проверить наличие записей старой версии индекса."""

    result = es.count(
        index=config.ES_INDEX_NAME,
        query={
            "bool": {
                "must_not": [
                    {"exists": {"field": "source_id"}}
                ]
            }
        }
    )

    legacy_count = result["count"]

    if legacy_count > 0:
        raise RuntimeError(
            f"В индексе обнаружено {legacy_count} "
            "устаревших чанков без source_id. "
            "Необходимо выполнить миграцию "
            "или чистую переиндексацию."
        )

def index_chunks(chunks: List[Chunk]) -> None:
    """Записать новые чанки и удалить устаревшие версии."""
    if not chunks:
        return
    es = get_es_client()
    create_index_if_not_exists(es)
    check_index_compatibility(es)
    actions = []
    sources = {}
    for chunk in chunks:
        if not chunk.source_id:
            raise ValueError("Отсутствует source_id документа")
        sources.setdefault(chunk.source_id, []).append(chunk.chunk_id)
        actions.append({
            "_index": config.ES_INDEX_NAME,
            "_id": chunk.chunk_id,
            "_source": {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "source_id": chunk.source_id,
                "file_name": chunk.file_name,
                "text": chunk.text,
                "section_path": chunk.section_path,
                "page_number": chunk.page_number
            }
        })

    # Сначала записываем актуальные чанки
    success, failed = helpers.bulk(
        es,
        actions,
        stats_only=True,
        raise_on_error=True
    )

    if failed:
        raise RuntimeError("Ошибка индексации чанков")

    es.indices.refresh(index=config.ES_INDEX_NAME)

    # После успешной записи удаляем устаревшие чанки
    for source_id, actual_ids in sources.items():
        result = es.delete_by_query(
            index=config.ES_INDEX_NAME,
            query={
                "bool": {
                    "filter": [
                        {"term": {"source_id": source_id}}
                    ],
                    "must_not": [
                        {"terms": {"chunk_id": actual_ids}}
                    ]
                }
            },
            refresh=True
        )

        if result.get("failures") or result.get("version_conflicts"):
            raise RuntimeError("Не удалось удалить все устаревшие чанки")
        logger.info("Удалено устаревших чанков: %d",result["deleted"])
    logger.info("Проиндексировано: %d кусков. Ошибок: %d",success, failed)
