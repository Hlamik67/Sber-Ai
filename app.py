"""Экран сотрудника (Ники): загрузка документа и вопрос.

Цепочка загрузки: файл -> временный файл -> ingest_file (Лиза Р) -> Document
                  -> chunk_document (Лиза Р) -> список Chunk -> index_chunks (Elasticsearch).
Цепочка вопроса:  поле вопроса -> search (Лиза Р) -> список кусков с оценкой и источником.

Экран в две колонки: слева загрузка (нарезанные фрагменты свернуты под стрелкой),
справа вопрос, ответ с источником (файл, раздел, страница) и пояснение, если ничего не
найдено. Раскрытие стрелки слева не сдвигает поле вопроса.

Запуск из корня репозитория:
    docker compose up -d
    streamlit run app.py     # сайт для сотрудника
    python app.py            # проверка трёх способов поиска без экрана (для отчёта)
"""
import argparse
import dataclasses
import html
import json
import logging
import re
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

# Код Лизы импортирует соседние модули без префикса (import config, from ingest import ...),
# поэтому добавляем src в путь и импортируем так же, как это делает её run_all_from_data.py.
sys.path.insert(0, str(Path(__file__).parent / "src"))

import config  # noqa: E402
from ingest import ingest_file  # noqa: E402
from chunking import chunk_document  # noqa: E402
from index import index_chunks  # noqa: E402
import search as search_module  # noqa: E402
from search import hybrid_search, get_es_client  # noqa: E402
from elasticsearch import ConnectionError as ESConnectionError, NotFoundError  # noqa: E402
import hashlib

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

ALLOWED = ["pdf", "docx", "md", "txt"]

# Кнопка загрузчика у Streamlit подписана «Upload», и поменять подпись настройкой нельзя. Ниже стиль,
# который заменяет её надпись на «Выбрать файл». Он зависит от внутренней разметки Streamlit, поэтому
# по умолчанию выключен: поставьте True, откройте сайт и посмотрите на кнопку; если вид сломался, верните False.
RUSSIAN_UPLOAD_BUTTON = False
_CSS_RU_BUTTON = """
[data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * { font-size: 0 !important; }
[data-testid="stFileUploaderDropzone"] button::after { content: "Выбрать файл"; font-size: .95rem; }
"""
MAX_MB = getattr(config, "MAX_FILE_SIZE_MB", 50)  # то же значение, что в src/config.py
TOP_K = 5  # сколько кандидатов берет связка; сотруднику показываем один лучший


# ---------------------------------------------------------------------------
# Логика: загрузка и поиск
# ---------------------------------------------------------------------------
@st.cache_resource
def _pending_refresh() -> dict:
    """Состояние восстановления поиска общее для повторных запусков страницы и сессий."""
    return {}


def _recover_search() -> bool:
    """Не запускаем поиск по устаревшему кэшу после неудачного обновления."""
    pending = _pending_refresh()
    index = config.ES_INDEX_NAME
    if not pending.get(index):
        return True
    refreshed = _refresh_index()
    cleared = reset_semantic_cache()
    if refreshed and cleared:
        pending.pop(index, None)
        return True
    return False


def _refresh_index(attempts: int = 2) -> bool:
    """Просим Elasticsearch обновить поиск сразу. Сбой повторяем один раз; True, если обновилось."""
    for n in range(1, attempts + 1):
        try:
            get_es_client().indices.refresh(index=config.ES_INDEX_NAME)
            return True
        except Exception:
            _log.exception("Не удалось обновить индекс после записи (попытка %d из %d)", n, attempts)
            if n < attempts:
                time.sleep(0.5)
    return False


def send(filename: str, data: bytes) -> dict:
    """Файл -> ingest_file -> chunk_document -> index_chunks -> формат экрана.

    Успех:  {"status": "ok", "filename": str, "index_error": str | None,
             "chunks": [{chunk_id, text, section, page}]}
            index_error заполнен, если куски нарезались, но в базу не сохранились (или не полностью);
            cache_error заполнен, если куски записаны, но поиск по ним обновить не удалось.
    Ошибка: {"status": "error", "code": str, "message": str}
    """
    name = Path(filename).name
    original_name = name  # под этим именем файл должен остаться в базе и в источнике ответа

    # ingest у Лизы знает md/pdf/docx. Если txt не поддержан, но md поддержан,
    # читаем txt как md: простой текст обрабатывается как markdown. Это только для чтения:
    # в базе и в источнике ответа имя остаётся исходным (см. _set_file_name ниже).
    supported = {e.lower() for e in config.SUPPORTED_EXTENSIONS}
    if Path(name).suffix.lower() == ".txt" and ".txt" not in supported and ".md" in supported:
        name = Path(name).stem + ".md"

    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / name
            path.write_bytes(data)
            doc = ingest_file(path)  # возвращает Document или None при любой проблеме
            if doc is None:
                return {"status": "error", "code": "ingest_failed",
                        "message": "Не удалось прочитать файл: он повреждён или не подходит по формату "
                                   "либо размеру. Подробности записаны в терминале, "
                                   "где запущен streamlit."}
            doc = _set_file_name(doc, original_name)
            # Стабильный идентификатор источника,
            # не зависящий от временной папки
            doc.source_id = hashlib.sha256(
                f"upload:{original_name}".encode("utf-8")
            ).hexdigest()
            chunks = chunk_document(doc)
            chunks = [_set_file_name(c, original_name) for c in chunks]
            if any(c.file_name != original_name for c in chunks):
                raise FileNameError("У части фрагментов осталось чужое имя файла")
    except FileNameError:
        _log.exception("Не удалось сохранить исходное имя файла %s", original_name)
        return {"status": "error", "code": "name_failed",
                "message": "Не удалось сохранить исходное имя файла. Файл не загружен, чтобы в источнике ответа "
                           "не оказалось неверное имя. Подробности записаны в терминале, где запущен streamlit."}
    except Exception:
        _log.exception("Не удалось обработать файл %s", original_name)
        return {"status": "error", "code": "transfer_failed",
                "message": "Не удалось обработать файл. Проверьте, что он не повреждён, и загрузите его "
                           "ещё раз. Подробности записаны в терминале, где запущен streamlit."}

    # Кладем куски в Elasticsearch. Если база недоступна, куски все равно возвращаем,
    # но с явной ошибкой: по плану недели они должны лежать в базе.
    index_error = None  # фрагменты не записаны (или записаны не полностью)
    cache_error = None  # фрагменты записаны, но поиск по ним обновить не удалось
    if chunks:
        may_be_written = False  # могли ли фрагменты уже оказаться в базе
        try:
            index_chunks(chunks)
            may_be_written = True
        except ESConnectionError:
            # Соединение могло пропасть уже после частичной записи.
            may_be_written = True
            index_error = ("База недоступна: сохранение фрагментов не подтверждено. Проверьте, что Elasticsearch запущен "
                           "(docker compose up -d), и отправьте файл снова.")
        except Exception:
            _log.exception("Не удалось сохранить фрагменты в базу")
            may_be_written = True  # index_chunks мог записать часть до сбоя, например при удалении старых версий
            index_error = ("Не удалось полностью сохранить фрагменты в базу. Повторите загрузку. "
                           "Подробности записаны в терминале, где запущен streamlit.")
        if may_be_written:
            # Что бы ни случилось с обновлением, кэш поиска по смыслу сбрасываем: иначе он останется
            # со старым составом базы, и новый документ не найдётся по смыслу.
            _pending_refresh()[config.ES_INDEX_NAME] = True
            refreshed = _refresh_index()
            cleared = reset_semantic_cache()
            if refreshed and cleared:
                _pending_refresh().pop(config.ES_INDEX_NAME, None)
            if not cleared:
                cache_error = ("Фрагменты записаны в базу, но поиск по смыслу обновить не удалось: новый документ "
                               "может не находиться по смыслу. Повторите вопрос: приложение попробует обновить поиск.")
            elif not refreshed and index_error is None:
                cache_error = ("Фрагменты записаны в базу, но принудительно обновить поиск не удалось: документ "
                               "может появиться в поиске с задержкой в несколько секунд. Если он не находится, "
                               "повторите вопрос чуть позже.")

    return {
        "status": "ok",
        "filename": filename,
        "index_error": index_error,
        "cache_error": cache_error,
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "text": c.text,
                "section": _section(c.section_path),
                "page": c.page_number,
            }
            for c in chunks
        ],
    }


_log = logging.getLogger("screen")


def _section(path) -> str:
    """Путь раздела одной строкой; пустые элементы выбрасываем."""
    return " / ".join(str(p).strip() for p in (path or []) if str(p).strip())


class FileNameError(RuntimeError):
    """Загруженному файлу не удалось вернуть исходное имя (иначе в источнике появилось бы чужое имя)."""


def _set_file_name(obj, file_name: str):
    """Вернуть документу или куску исходное имя файла (например, .txt вместо подставленного .md).

    Идентификаторы и нарезку не трогаем: меняется только имя, которое увидит сотрудник.
    Если объект нельзя изменить (замороженный dataclass), берём его копию с новым именем.
    Если имя вернуть не получилось, это ошибка (FileNameError): молча продолжать нельзя."""
    if not hasattr(obj, "file_name"):
        raise FileNameError(f"У объекта {type(obj).__name__} нет поля file_name")
    if obj.file_name == file_name:
        return obj
    try:
        obj.file_name = file_name
    except Exception:
        try:
            obj = dataclasses.replace(obj, file_name=file_name)
        except Exception as e2:
            raise FileNameError(f"Не удалось вернуть имя файла {file_name}") from e2
    if obj.file_name != file_name:
        raise FileNameError(f"Имя файла осталось {obj.file_name!r} вместо {file_name!r}")
    return obj


# Способы поиска. Экран сотрудника ВСЕГДА использует связку ("hybrid") и способ не выбирает:
# переключателя на экране нет. "words" и "semantic" нужны только для проверки и отчёта (run_check).
METHODS = {
    "words": ("По словам", lambda q, k: search_module.search(q, top_k=k)),
    "semantic": ("По смыслу", lambda q, k: search_module.semantic_search(q, top_k=k)),
    "hybrid": ("Связка", lambda q, k: hybrid_search(q, top_k=k)),
}


def ask(question: str, method: str = "hybrid", top_k: int = TOP_K) -> dict:
    """Вопрос -> выбранный способ поиска. Только поиск, без объяснений.

    method: "hybrid" - связка Лизы К (по умолчанию, её использует экран);
            "words" - по словам (Лиза Р), "semantic" - по смыслу (Лиза К): только для проверки.

    Успех:  {"status": "ok", "results": [{chunk_id, text, file, section, page, score}]}
            results пустой, если ничего не нашлось.
    Ошибка: {"status": "error", "code": str, "message": str}
    """
    if method not in METHODS:
        raise ValueError(f"Неизвестный способ поиска: {method}")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError(f"top_k должен быть целым числом больше нуля, получено: {top_k!r}")
    if not (question or "").strip():
        return {"status": "ok", "results": []}
    if not _recover_search():
        return {"status": "error", "code": "cache_pending",
                "message": "Поиск ещё не обновлён. Повторите вопрос чуть позже."}
    try:
        found = METHODS[method][1](question, top_k)
    except Exception as e:
        return {"status": "error", "code": "search_failed",
                "message": f"Поиск не сработал ({type(e).__name__}: {e})."}
    try:
        results = [
            {
                "chunk_id": r.chunk_id,
                "text": r.text,
                "file": r.file_name,
                "section": _section(r.section_path),
                "page": r.page_number,
                "score": r.score,
            }
            for r in found
        ]
    except Exception as e:  # поиск вернул что-то неожиданное (нет поля, не тот тип)
        _log.exception("Не удалось разобрать результаты поиска")
        return {"status": "error", "code": "bad_results",
                "message": f"Результаты поиска не удалось разобрать ({type(e).__name__}: {e})."}
    return {"status": "ok", "results": results}


def process_upload(uploaded) -> dict:
    """Проверки + отправка файла. Результат кладется в session_state,
    чтобы статус и фрагменты не пропадали, когда человек задает вопрос.

    failed=True значит, что выбранный файл не попал в базу. stage говорит, на каком шаге:
    "read"  - файл не прочитался / не нарезался / не принят (пустой, слишком большой);
    "index" - файл прочитан и нарезан, но в базу не записался (или записался не полностью);
    "cache" - фрагменты записаны, но поиск по ним обновить не удалось (failed при этом False).
    Это нужно, чтобы потом объяснить пустой ответ на вопрос."""
    if uploaded is None:
        return {"messages": [("error", "Файл не выбран. Выберите документ и нажмите «Отправить».")],
                "chunks": [], "failed": False, "stage": None}
    suffix = Path(uploaded.name).suffix.lower().lstrip(".")
    if suffix not in ALLOWED:
        shown = f".{suffix}" if suffix else "без расширения"
        return {"messages": [("error", f"Формат файла ({shown}) не поддерживается. "
                                       "Загрузите документ в формате PDF, DOCX, MD или TXT.")],
                "chunks": [], "failed": True, "stage": "read", "filename": uploaded.name}
    if uploaded.size == 0:
        return {"messages": [("error", "Файл пустой. Выберите файл с текстом и отправьте его снова.")], "chunks": [], "failed": True,
                "stage": "read", "filename": uploaded.name}
    if uploaded.size > MAX_MB * 1024 * 1024:
        size_mb = uploaded.size / (1024 * 1024)
        return {"messages": [("error", f"Файл слишком большой: {size_mb:.1f} МБ. Допустимо не больше {MAX_MB} МБ. "
                                       "Обработка не начата: загрузите файл меньшего размера.")],
                "chunks": [], "failed": True, "stage": "read", "filename": uploaded.name}
    if base_state() == "unavailable":  # не нарезаем файл, если сохранить его всё равно некуда
        return {"messages": [("error", "База недоступна: файл не отправлен. Проверьте, что Elasticsearch запущен "
                                       "(docker compose up -d), и отправьте файл снова.")],
                "chunks": [], "failed": True, "stage": "index", "filename": uploaded.name}

    with st.spinner("Отправляем и нарезаем файл…"):
        res = send(uploaded.name, uploaded.getvalue())

    if res["status"] == "error":
        return {"messages": [("error", res.get("message", "Файл не удалось нарезать."))],
                "chunks": [], "failed": True, "stage": "read", "filename": uploaded.name}

    chunks = res.get("chunks") or []
    filename = res.get("filename", uploaded.name)
    if not chunks:
        return {"messages": [("warning", "Файл принят, но фрагментов не получилось. Проверьте, что в документе "
                                         "есть текст (слишком короткий текст отбрасывается при нарезке).")],
                "chunks": [], "failed": True, "stage": "read", "filename": filename}
    if res.get("index_error"):
        messages = [("info", f"Получено фрагментов: {len(chunks)}"), ("error", res["index_error"])]
        if res.get("cache_error"):
            messages.append(("warning", res["cache_error"]))
        failed, stage = True, "index"
    elif res.get("cache_error"):  # записано, но поиск не обновлён: полным успехом не считаем
        messages = [("info", f"Получено фрагментов: {len(chunks)}"), ("warning", res["cache_error"])]
        failed, stage = False, "cache"
    else:
        messages = [("success", f"Готово: получено фрагментов — {len(chunks)}, сохранено в базе.")]
        failed, stage = False, None
    return {"messages": messages, "chunks": chunks, "filename": filename,
            "failed": failed, "stage": stage}


# ---------------------------------------------------------------------------
# Ответ на вопрос и причины пустого результата.
# Все фразы про пустой результат берутся ТОЛЬКО отсюда: экран их не придумывает,
# а показывает то, что вернула answer_question(). Каждая причина выглядит по-своему:
# свой цвет плашки (level), метка категории (tag) и заголовок (title).
# ---------------------------------------------------------------------------
REASONS = {
    "cache_pending": {
        "level": "warning", "tag": "Поиск", "title": "Поиск ещё не обновлён",
        "message": "Не удалось восстановить актуальность поиска после загрузки. "
                   "Повторите вопрос чуть позже. Если не поможет, перезапустите приложение.",
    },
    "empty_question": {
        "level": "info", "tag": "Вопрос", "title": "Введите вопрос",
        "message": "Поле вопроса пустое. Напишите вопрос своими словами и нажмите «Найти».",
    },
    "db_unavailable": {
        "level": "error", "tag": "База", "title": "База недоступна",
        "message": "Поиск не смог обратиться к базе. Проверьте, что Elasticsearch запущен "
                   "(docker compose up -d), и повторите вопрос.",
    },
    "diagnosis_failed": {
        "level": "warning", "tag": "Проверка", "title": "Причину определить не удалось",
        "message": "Поиск ничего не нашёл, но выяснить причину не получилось: база не ответила на проверку. "
                   "Повторите вопрос чуть позже.",
    },
    "search_failed": {
        "level": "error", "tag": "Поиск", "title": "Поиск не сработал",
        "message": "Во время поиска произошла ошибка. Повторите вопрос. Если не поможет, "
                   "сообщите команде: подробности в терминале, где запущен streamlit.",
    },
    "file_unreadable": {
        "level": "error", "tag": "Файл", "title": "Файл не прочитался",
        "message": "Последний загруженный файл не удалось прочитать или нарезать, поэтому искать в нём "
                   "нельзя. Причина указана слева у загрузки. Исправьте файл и загрузите его заново.",
    },
    "file_not_indexed": {
        "level": "error", "tag": "Файл", "title": "Файл не сохранился в базе",
        "message": "Файл прочитан и нарезан, но записать его в базу не удалось, поэтому искать в нём "
                   "нельзя. Когда база заработает, загрузите файл ещё раз.",
    },
    "index_missing": {
        "level": "info", "tag": "База", "title": "База ещё не создана",
        "message": "Индекс базы пока не создан: документы ещё не загружались. "
                   "Загрузите документ слева и повторите вопрос.",
    },
    "db_empty": {
        "level": "info", "tag": "База", "title": "База пока пустая",
        "message": "Искать негде: ни один документ ещё не загружен. "
                   "Загрузите документ слева и повторите вопрос.",
    },
    "no_common_words": {
        "level": "warning", "tag": "Поиск", "title": "Нет общих слов с документами",
        "message": "Ни одного слова из вашего вопроса нет в загруженных документах, и по смыслу "
                   "ничего достаточно близкого тоже не нашлось. Попробуйте спросить иначе "
                   "или уточнить, о чём вопрос.",
    },
    "partial_words": {
        "level": "warning", "tag": "Поиск", "title": "Слова есть, подходящего фрагмента нет",
        "message": "Отдельные слова вашего вопроса в документах встречаются, но подходящего "
                   "фрагмента не нашлось. Попробуйте спросить короче или другими словами.",
    },
}
for _code, _reason in REASONS.items():
    _reason["code"] = _code


def _words_reason(es, index: str, question: str) -> str | None:
    """no_common_words: в базе нет ни одного слова вопроса; partial_words: слова есть, но не вместе.
    None, если проверить не удалось (analyze или count завершились ошибкой): тогда нельзя утверждать,
    что слов вопроса в документах нет."""
    try:
        tokens = es.indices.analyze(index=index, analyzer="russian", text=question)["tokens"]
        terms = list(dict.fromkeys(t["token"] for t in tokens))[:10]
        for term in terms:
            if es.count(index=index, query={"term": {"text": term}})["count"] > 0:
                return "partial_words"
    except Exception:
        _log.exception("Не удалось разобрать слова вопроса")
        return None
    return "no_common_words"


def diagnose_empty(question: str, last_upload: dict | None) -> dict:
    """Почему поиск ничего не вернул. Проверки идут по порядку, берется первая сработавшая:

    1) база недоступна; 2) последний загруженный файл не прочитался / не сохранился
    (ошибка при загрузке или не все его куски найдены в индексе); 3) индекса нет совсем;
    4) индекс есть, но пустой; 5) база работает и не пуста: либо в вопросе нет общих слов с документами,
       либо слова есть, но не вместе в одном куске.
    """
    try:
        es = get_es_client()
        if not es.ping():
            return REASONS["db_unavailable"]
        index = config.ES_INDEX_NAME
        index_exists = bool(es.indices.exists(index=index))
        total = es.count(index=index)["count"] if index_exists else 0

        if last_upload and last_upload.get("failed"):
            return REASONS["file_not_indexed" if last_upload.get("stage") == "index" else "file_unreadable"]
        ids = [c["chunk_id"] for c in (last_upload or {}).get("chunks", [])]
        if ids:
            found = es.count(index=index, query={"ids": {"values": ids}})["count"] if index_exists else 0
            if found < len(ids):
                return REASONS["file_not_indexed"]

        if not index_exists:
            return REASONS["index_missing"]
        if total == 0:
            return REASONS["db_empty"]
        reason = _words_reason(es, index, question)
        return REASONS[reason] if reason else REASONS["diagnosis_failed"]
    except ESConnectionError:
        _log.exception("База не ответила при определении причины пустого результата")
        return REASONS["db_unavailable"]
    except Exception:
        _log.exception("Не удалось определить причину пустого результата")
        return REASONS["diagnosis_failed"]


def reset_semantic_cache() -> bool:
    """Поиск по смыслу (Лиза К) считает векторы кусков один раз за запуск и потом не видит
    новые файлы. После загрузки просим его сбросить кэш (функция Лизы К в search.py),
    чтобы новый документ искался и по смыслу. Возвращает True, если кэш сброшен: при сбое экран
    не должен сообщать об успешной загрузке."""
    try:
        search_module.reset_semantic_cache()
        return True
    except Exception:
        _log.exception("Не удалось сбросить кэш поиска по смыслу")
        return False


def diagnose_failure() -> dict:
    """Поиск упал с ошибкой: если база не отвечает, говорим про базу, иначе общая ошибка поиска."""
    try:
        if not get_es_client().ping():
            return REASONS["db_unavailable"]
    except Exception:
        return REASONS["db_unavailable"]
    return REASONS["search_failed"]


def base_state() -> str:
    """Состояние базы до поиска, без загрузки модели:
    "unavailable" - Elasticsearch не отвечает; "no_index" - индекса нет совсем;
    "empty" - индекс есть, документов в нём нет; "ready" - можно искать."""
    try:
        es = get_es_client()
        # короткий таймаут и без повторов: если база выключена, говорим об этом за пару секунд
        if not es.options(request_timeout=2, max_retries=0).ping():
            return "unavailable"
        index = config.ES_INDEX_NAME
        if not es.indices.exists(index=index):
            return "no_index"
        if es.count(index=index)["count"] == 0:
            return "empty"
        return "ready"
    except Exception:
        _log.exception("Не удалось проверить состояние базы")
        return "unavailable"


def answer_question(question: str, last_upload: dict | None) -> dict:
    """Единая точка для экрана: вопрос -> куски или причина, почему их нет.

    {"status": "found", "results": [...], "reason": None}
    {"status": "empty" | "error", "results": [], "reason": {code, level, tag, title, message}}
    """
    question = (question or "").strip()
    if not question:
        return {"status": "error", "results": [], "reason": REASONS["empty_question"]}

    # Сначала смотрим на базу. Если искать заведомо негде, говорим об этом сразу:
    # поиск не запускается, модель по смыслу не загружается.
    state = base_state()
    if state == "unavailable":
        return {"status": "error", "results": [], "reason": REASONS["db_unavailable"]}
    if state in ("no_index", "empty"):
        return {"status": "empty", "results": [], "reason": diagnose_empty(question, last_upload)}

    res = ask(question)
    if res["status"] == "error":
        if res.get("code") == "cache_pending":
            return {"status": "error", "results": [], "reason": REASONS["cache_pending"]}
        _log.error("%s", res.get("message"))
        return {"status": "error", "results": [], "reason": diagnose_failure()}
    if not res["results"]:
        return {"status": "empty", "results": [], "reason": diagnose_empty(question, last_upload)}
    return {"status": "found", "results": res["results"], "reason": None}


def db_summary() -> dict:
    """Что лежит в базе: сколько кусков и из каких файлов.

    {"status": "ok", "total": int, "files": [(имя файла, число кусков), ...]}
    {"status": "no_index"}, если индекса ещё нет; {"status": "unavailable"}, если база не отвечает.
    """
    try:
        es = get_es_client().options(request_timeout=5, max_retries=0)  # без долгих повторов
        resp = es.search(index=config.ES_INDEX_NAME, size=0, track_total_hits=True,
                         aggs={"files": {"terms": {"field": "file_name", "size": 50}}})
    except NotFoundError:  # индекса ещё нет: ничего не загружали
        return {"status": "no_index", "total": 0, "files": []}
    except Exception:
        return {"status": "unavailable"}
    total = resp["hits"]["total"]["value"]
    files = [(b["key"], b["doc_count"]) for b in resp["aggregations"]["files"]["buckets"]]
    return {"status": "ok", "total": total, "files": files}


# ---------------------------------------------------------------------------
# Оформление (зеленая тема)
# ---------------------------------------------------------------------------
CSS = """
:root {
    --g: #21A038;                      /* основной зелёный */
    --tint: rgba(33,160,56,.08);       /* лёгкая зелёная подложка: видна и на светлом, и на тёмном фоне */
    --tint-strong: rgba(33,160,56,.18);
    --line: rgba(33,160,56,.40);
    /* Зелёный текст: зелёный смешивается с цветом текста текущей темы.
       Светлая тема -> тёмно-зелёный, тёмная тема -> светло-зелёный. */
    --green-text: color-mix(in srgb, #21A038 62%, currentColor);
}

/* Фон приложения не перекрашиваем (его задаёт тема Streamlit), только добавляем зелёный оттенок сверху */
[data-testid="stAppViewContainer"] { background-image: linear-gradient(180deg, var(--tint-strong) 0%, transparent 55%); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1200px; }

.hero { background: linear-gradient(120deg, #0f6b2a 0%, #21A038 60%, #5cc77a 100%);
        border-radius: 18px; padding: 1.6rem 2rem; margin-bottom: 1.6rem;
        box-shadow: 0 6px 18px rgba(15,107,42,.25); }
.hero h1 { color: #ffffff !important; margin: 0 0 .3rem 0 !important; padding: 0 !important;
           font-size: 2rem; }
.hero p { color: #e7f7ec !important; margin: 0 !important; font-size: 1.02rem; }

.section-title { font-size: 1.2rem; font-weight: 600; color: var(--green-text); margin: .2rem 0 .7rem; }
.step { display: inline-flex; width: 1.7rem; height: 1.7rem; align-items: center;
        justify-content: center; border-radius: 50%; background: var(--g); color: #fff;
        font-size: .95rem; margin-right: .5rem; }

button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--g) !important; border: 1px solid var(--g) !important;
    color: #ffffff !important; border-radius: 10px !important; font-weight: 600; }
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background: #0f6b2a !important; border-color: #0f6b2a !important; }

/* Streamlit по умолчанию пишет «Limit 200MB per file»: у проекта лимит другой (MAX_FILE_SIZE_MB),
   поэтому скрываем эту строку и показываем свою подпись под загрузчиком. */
[data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
[data-testid="stFileUploaderDropzone"] { background: var(--tint); border: 1.5px dashed var(--g);
                                         border-radius: 12px; }
[data-testid="stForm"] { background: var(--tint); border: 1px solid var(--line); border-radius: 14px; }
div[data-baseweb="input"]:focus-within { border-color: var(--g) !important; }
[data-testid="stTextInput"] input:focus { box-shadow: none !important; }

[data-testid="stExpander"] { background: var(--tint); border: 1px solid var(--line); border-radius: 12px; }
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p { color: var(--green-text) !important; font-weight: 600; }

/* Карточки: фон и рамка прозрачные-зелёные, текст берёт цвет темы */
.card { background: var(--tint); border: 1px solid var(--line); border-left: 5px solid var(--g);
        border-radius: 12px; padding: .9rem 1.1rem; margin: .6rem 0; }
.card-text { line-height: 1.55; font-size: .97rem; }
.card-text p { margin: .25rem 0 .5rem; }
.card-text ul, .card-text ol { margin: .25rem 0 .5rem 1.2rem; padding: 0; }
.card-text code { background: var(--tint-strong); border-radius: 4px; padding: 0 .25rem; }
.md-h { font-weight: 700; color: var(--green-text); margin: .1rem 0 .4rem; }
.md-h1 { font-size: 1.15rem; }
.md-h2 { font-size: 1.05rem; }
.md-h3 { font-size: .98rem; }
.card-meta { margin-top: .6rem; opacity: .65; font-size: .8rem; }
.match { display: flex; align-items: center; gap: .7rem; margin-bottom: .6rem; }
.match-bar { flex: 1; height: 8px; background: var(--tint-strong); border-radius: 999px; overflow: hidden; }
.match-fill { height: 100%; background: linear-gradient(90deg, #21A038, #5cc77a); border-radius: 999px; }
.match-label { font-size: .8rem; color: var(--green-text); font-weight: 600; white-space: nowrap; }

.answer-label { font-size: .8rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
                color: var(--green-text); margin: .4rem 0 -.2rem; }
.card-answer { background: var(--tint-strong); border-left-width: 8px; }
.card-answer .card-text { font-size: 1.02rem; }
.card-answer .card-meta { opacity: .85; font-weight: 600; }

.dbbox { border: 1px dashed var(--line); border-radius: 12px; padding: .6rem .9rem; margin: .8rem 0;
         font-size: .9rem; line-height: 1.5; }
.dbbox b { color: var(--green-text); }

/* Плашки сообщений: цветной полупрозрачный фон + текст цвета темы, читаются в светлой и тёмной теме */
.note { border-radius: 12px; padding: .8rem 1rem; margin: .5rem 0; font-size: .95rem;
        line-height: 1.45; border: 1px solid; border-left-width: 5px; }
.note-tag { font-size: .7rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; opacity: .7; }
.note-success { background: rgba(33,160,56,.14);  border-color: rgba(33,160,56,.65); }
.note-error   { background: rgba(229,57,53,.14);  border-color: rgba(229,57,53,.70); }
.note-warning { background: rgba(255,179,0,.18);  border-color: rgba(255,179,0,.75); }
.note-info    { background: rgba(30,136,229,.14); border-color: rgba(30,136,229,.70); }
"""


def esc(text: str) -> str:
    """Безопасный текст для HTML-карточки: без тегов, переносы строк через <br>."""
    return html.escape(text).replace("\n", "<br>").replace("$", "&#36;")


def _clean(value):
    """Пустые значения и строки None / null не показываем сотруднику."""
    if value is None:
        return None
    text = str(value).strip()
    return None if text == "" or text.lower() in ("none", "null", "nan") else text


def _source_items(file, section, page, chunk_id) -> list:
    """Откуда взят кусок: файл, раздел, страница (только если она есть у формата), номер куска."""
    items = [("файл", _clean(file) or "не указан"), ("раздел", _clean(section) or "не указан")]
    if _clean(page):  # у md / txt / docx страниц нет: такую пустую строку не выводим
        items.append(("страница", _clean(page)))
    if _clean(chunk_id):
        items.append(("номер фрагмента", _clean(chunk_id)))
    return items


def meta_line(file, section, page, chunk_id) -> str:
    return " · ".join(f"{label.capitalize()}: {value}" for label, value in _source_items(file, section, page, chunk_id))


def source_line(file, section, page, chunk_id) -> str:
    """Откуда взят ответ: файл, раздел, страница (если есть), номер куска."""
    items = _source_items(file, section, page, chunk_id)
    rest = "".join(f" · {label}: {value}" for label, value in items[1:])
    return f"Источник: {items[0][1]}{rest}"


_RE_BOLD = re.compile(r"\*\*(.+?)\*\*")
_RE_CODE = re.compile(r"`([^`]+)`")
_RE_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def _inline(text: str) -> str:
    """Строчная разметка (уже экранированного) текста: **жирный**, `код`, [ссылка](адрес)."""
    text = _RE_LINK.sub(r"\1 (\2)", text)
    text = _RE_CODE.sub(r"<code>\1</code>", text)
    text = _RE_BOLD.sub(r"<b>\1</b>", text)
    return text.replace("$", "&#36;")


def md_to_html(text: str) -> str:
    """Читаемый вид куска: заголовки, абзацы, списки и таблицы без служебных символов Markdown (#, ##, **, -).

    Только отображение: слова и их порядок остаются теми же, что в документе. Любой HTML из документа
    экранируется. Результат в одной строке, чтобы Markdown на странице его не ломал."""
    out, para, list_tag = [], [], None

    def flush_para():
        if para:
            out.append("<p>" + "<br>".join(para) + "</p>")
            para.clear()

    def close_list():
        nonlocal list_tag
        if list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None

    for raw in (text or "").replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if not line:
            flush_para()
            close_list()
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        bullet = re.match(r"^[-*+•]\s+(.*)$", line)
        number = re.match(r"^\d+[.)]\s+(.*)$", line)
        if heading:
            flush_para()
            close_list()
            level = min(len(heading.group(1)), 3)
            out.append(f'<div class="md-h md-h{level}">{_inline(html.escape(heading.group(2)))}</div>')
        elif bullet or number:
            flush_para()
            tag = "ul" if bullet else "ol"
            if list_tag != tag:
                close_list()
                out.append(f"<{tag}>")
                list_tag = tag
            out.append(f"<li>{_inline(html.escape((bullet or number).group(1)))}</li>")
        elif re.fullmatch(r"[-*_]{3,}", line):  # горизонтальная линия
            flush_para()
            close_list()
        elif line.startswith("|"):  # строка таблицы: ячейки через « · », строку-разделитель |---| пропускаем
            if re.fullmatch(r"[|:\-\s]+", line):
                continue
            flush_para()
            close_list()
            cells = [c.strip() for c in line.strip("|").split("|")]
            out.append("<p>" + _inline(html.escape(" · ".join(c for c in cells if c))) + "</p>")
        else:
            close_list()
            para.append(_inline(html.escape(line)))
    flush_para()
    close_list()
    return "".join(out)


def card(text: str, meta: str, share: float | None = None, label: str = "",
         highlight: bool = False) -> None:
    """Карточка с текстом куска (Markdown показан как заголовки и списки, без символов #).
    HTML держим в одной строке, чтобы Markdown его не ломал. highlight=True: главный ответ."""
    bar = ""
    if share is not None:
        bar = (f'<div class="match"><div class="match-bar"><div class="match-fill" '
               f'style="width:{share * 100:.0f}%"></div></div>'
               f'<span class="match-label">{esc(label)}</span></div>')
    cls = "card card-answer" if highlight else "card"
    st.markdown(
        f'<div class="{cls}">{bar}<div class="card-text">{md_to_html(text)}</div>'
        f'<div class="card-meta">{esc(meta)}</div></div>',
        unsafe_allow_html=True,
    )


def notice(level: str, text: str, title: str | None = None, tag: str | None = None) -> None:
    """Плашка с сообщением (success / error / warning / info) в зелёной гамме, читается в светлой и тёмной теме.
    tag: короткая метка категории над заголовком (Файл, База, Поиск, Вопрос)."""
    head = (f'<span class="note-tag">{esc(tag)}</span><br>' if tag else "")
    head += f"<b>{esc(title)}</b><br>" if title else ""
    st.markdown(f'<div class="note note-{level}">{head}{esc(text)}</div>', unsafe_allow_html=True)


def db_box() -> None:
    """Строка «что сейчас лежит в базе»: видно, в каких документах идёт поиск."""
    info = db_summary()
    if info["status"] == "no_index":
        body = "<b>В базе:</b> база ещё не создана, документов нет"
    elif info["status"] != "ok":
        body = "<b>В базе:</b> база недоступна"
    elif info["total"] == 0:
        body = "<b>В базе:</b> пока нет документов"
    else:
        files = info["files"]
        names = ", ".join(f"{esc(str(n))} ({c})" for n, c in files[:8])
        more = f" и ещё {len(files) - 8}" if len(files) > 8 else ""
        body = (f"<b>В базе сейчас:</b> фрагментов — {info['total']}. "
                f"Файлы (фрагментов в каждом): {names}{more}")
    st.markdown(f'<div class="dbbox">{body}</div>', unsafe_allow_html=True)


def section_title(number: str, title: str) -> None:
    st.markdown(f'<div class="section-title"><span class="step">{number}</span>{title}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Экран
# ---------------------------------------------------------------------------
def main() -> None:
    """Экран сотрудника (запускается только как сайт: streamlit run app.py)."""
    st.set_page_config(page_title="Сбер ИИ", page_icon="📄", layout="wide")
    st.markdown(f"<style>{CSS}{_CSS_RU_BUTTON if RUSSIAN_UPLOAD_BUTTON else ''}</style>", unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1>Ассистент по документам</h1>'
        '<p>Загрузите документ и задайте вопрос: ответ найдём в документах и покажем, откуда он взят.</p></div>',
        unsafe_allow_html=True,
    )

    NOTICE = {lvl: (lambda text, lvl=lvl: notice(lvl, text)) for lvl in ("success", "error", "warning", "info")}

    left, right = st.columns([1, 1.5], gap="large")

    # Слева: загрузка. Фрагменты свернуты под стрелкой, поле вопроса справа от этого не сдвигается.
    with left:
        section_title("1", "Документ")
        # Ключ загрузчика меняется после каждой отправки: поле очищается, файл из него пропадает.
        uploader_key = f"uploader_{st.session_state.get('uploader_n', 0)}"
        uploaded = st.file_uploader("Выберите файл (PDF, DOCX, MD, TXT)", key=uploader_key)
        st.caption(f"Форматы: PDF, DOCX, MD, TXT. Максимальный размер файла: {MAX_MB} МБ.")
        if st.button("Отправить", type="primary"):
            st.session_state["upload"] = process_upload(uploaded)
            if uploaded is not None:
                # После загрузки прежний ответ может относиться к старой версии документа.
                st.session_state.pop("answer", None)
                st.session_state["uploader_n"] = st.session_state.get("uploader_n", 0) + 1
                st.rerun()

        up = st.session_state.get("upload")
        if up:
            if up.get("filename"):
                st.caption(f"Последний отправленный файл: {up['filename']}")
            for level, text in up["messages"]:
                NOTICE[level](text)

        db_box()

        if up and up["chunks"]:
            with st.expander(f"Показать нарезанные фрагменты ({len(up['chunks'])})", expanded=False):
                for c in up["chunks"]:
                    card(c["text"], meta_line(up["filename"], c["section"], c["page"], c["chunk_id"]))

    # Справа: вопрос и найденные куски.
    with right:
        section_title("2", "Вопрос")
        with st.form("ask_form"):
            question = st.text_input("Ваш вопрос", placeholder="Например: какой срок рассмотрения обращения?")
            asked = st.form_submit_button("Найти", type="primary")

        if asked:
            first = getattr(search_module, "_semantic_model", None) is None
            wait = ("Ищем… Первый вопрос после запуска идёт дольше: загружается модель поиска по смыслу."
                    if first else "Ищем…")
            with st.spinner(wait):
                st.session_state["answer"] = {
                    "question": question.strip(),
                    "ans": answer_question(question, st.session_state.get("upload")),
                }

        ans_state = st.session_state.get("answer")
        if ans_state:
            ans = ans_state["ans"]
            if ans_state["question"]:
                st.caption(f"Ваш вопрос: «{ans_state['question']}»")
            if ans["status"] != "found":
                # Фраза и вид плашки приходят из answer_question(): экран сам ничего не подставляет.
                r = ans["reason"]
                notice(r["level"], r["message"], title=r["title"], tag=r["tag"])
            else:
                # Один ответ: лучший найденный кусок и откуда он взят. Текст не сочиняется.
                best = ans["results"][0]
                st.markdown('<div class="answer-label">Ответ</div>', unsafe_allow_html=True)
                card(
                    best["text"],
                    source_line(best["file"], best["section"], best["page"], best["chunk_id"]),
                    highlight=True,
                )


# ---------------------------------------------------------------------------
# Проверка трёх способов без экрана сотрудника.
#   python app.py                      - прогон data/qa.jsonl по трём способам
#   python app.py --out result.json    - то же и сохранить подробный результат
# Запускать из корня проекта; Elasticsearch должен работать, документы корпуса быть в базе.
# Экран (streamlit run app.py) этим выбором не пользуется: он всегда вызывает связку.
# ---------------------------------------------------------------------------
def _share(items: list, key: str) -> str:
    n = len(items)
    hits = sum(1 for x in items if x[key])
    return f"{hits}/{n} ({hits / n:.0%})" if n else "нет данных"


def _check_ids(rows: list) -> None:
    """Как src/eval.py: если эталонных номеров кусков нет в базе, цифры были бы нулями не из-за поиска.
    Тогда проверку останавливаем и называем номера вопросов."""
    ids = sorted({r["chunk_id"] for r in rows})
    try:
        es = get_es_client()
        found = {h["_id"] for h in es.search(index=config.ES_INDEX_NAME, query={"ids": {"values": ids}},
                                             size=len(ids), source=False)["hits"]["hits"]}
    except Exception as e:
        raise RuntimeError(f"База не ответила, проверка остановлена ({type(e).__name__}: {e}).") from e
    missing = [(n, r["chunk_id"]) for n, r in enumerate(rows, 1) if r["chunk_id"] not in found]
    if missing:
        lines = "\n".join(f"  вопрос №{n}: {cid}" for n, cid in missing[:10])
        raise RuntimeError(f"Эталонных номеров кусков нет в базе: {len(missing)} из {len(rows)} вопросов. "
                           f"Таблица не строится: она показала бы не качество поиска, а несовпадение номеров.\n{lines}")


QA_REQUIRED = ("question", "chunk_id", "scenario", "wording")


def _load_qa(qa_path: str) -> list:
    """Читает qa.jsonl и проверяет его: файл есть и не пуст, каждая строка это JSON-объект,
    обязательные поля заполнены, вопрос и chunk_id корректные. Все найденные ошибки показываем
    сразу (с номерами строк), а не по одной. Как и в src/eval.py: BOM и строки с # пропускаем."""
    path = Path(qa_path)
    if not path.is_file():
        raise RuntimeError(f"Файл с вопросами не найден: {qa_path}")
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError as e:
        raise RuntimeError(f"Файл с вопросами не читается как UTF-8: {qa_path} ({e})") from e
    rows, errors = [], []
    for num, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"строка {num}: неверный JSON")
            continue
        if not isinstance(row, dict):
            errors.append(f"строка {num}: запись не является объектом")
            continue
        for field in QA_REQUIRED:
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"строка {num}: поле «{field}» отсутствует или пустое")
        chunk_id = row.get("chunk_id")
        if isinstance(chunk_id, str) and any(ch.isspace() for ch in chunk_id):
            errors.append(f"строка {num}: в chunk_id есть пробелы")
        rows.append(row)
    if errors:
        more = f"\n  … и ещё {len(errors) - 10}" if len(errors) > 10 else ""
        raise RuntimeError(f"В файле вопросов {qa_path} найдены ошибки ({len(errors)}):\n  "
                           + "\n  ".join(errors[:10]) + more)
    if not rows:
        raise RuntimeError(f"Файл с вопросами пуст: {qa_path}")
    return rows


def run_check(qa_path: str = "data/qa.jsonl", top_k: int = 5,
              methods: tuple = ("words", "semantic", "hybrid"), out_path: str | None = None) -> dict:
    """Прогоняет вопросы из qa.jsonl через каждый способ поиска отдельно.

    Считает, как часто нужный кусок оказывается первым (hit@1) и среди top_k (hit@k),
    отдельно по тому, как задан вопрос и к какому сценарию он относится.
    Это быстрая проверка поверх того же кода поиска, который вызывает экран. Официальные
    метрики для отчёта (precision@k, recall) считает src/eval.py Лизы К.
    """
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise RuntimeError(f"top_k должен быть целым числом больше нуля, получено: {top_k!r}")
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise RuntimeError(f"Неизвестные способы поиска: {', '.join(unknown)}")
    rows = _load_qa(qa_path)
    _check_ids(rows)
    report: dict = {m: [] for m in methods}
    for m in methods:
        for row in rows:
            res = ask(row["question"], method=m, top_k=top_k)
            if res["status"] != "ok":
                raise RuntimeError(f"Способ «{METHODS[m][0]}» не сработал на вопросе: {row['question']}")
            ids = [r["chunk_id"] for r in res["results"]][:top_k]  # Hit@K считаем только по первым K
            report[m].append({**row, "found_ids": ids,
                              "hit_1": bool(ids) and ids[0] == row["chunk_id"],
                              "hit_k": row["chunk_id"] in ids})

    print(f"\nВопросов: {len(rows)}, top_k = {top_k}")
    print("Для сравнения с src/eval.py (там K = 3) запускайте с --top-k 3: тогда hit@1 и hit@3 "
          "совпадают с его Hit@1 и Recall@3. Цифры при разных K нельзя считать одинаковыми.\n")
    print(f"{'Способ':<12}{'hit@1':<16}{'hit@' + str(top_k):<16}")
    for m in methods:
        print(f"{METHODS[m][0]:<12}{_share(report[m], 'hit_1'):<16}{_share(report[m], 'hit_k'):<16}")

    for field, title in (("wording", "Как задан вопрос"), ("scenario", "Сценарий")):
        values = sorted({r[field] for r in rows})
        print(f"\n{title} (hit@{top_k}):")
        print(f"{'':<12}" + "".join(f"{v:<24}" for v in values))
        for m in methods:
            cells = [_share([x for x in report[m] if x[field] == v], "hit_k") for v in values]
            print(f"{METHODS[m][0]:<12}" + "".join(f"{c:<24}" for c in cells))

    for m in methods:
        misses = [x for x in report[m] if not x["hit_k"]]
        print(f"\n{METHODS[m][0]}: не нашёл нужный кусок в {len(misses)} из {len(rows)}")
        for x in misses:
            got = ", ".join(x["found_ids"][:3]) or "ничего не найдено"
            print(f"  - [{x['wording']}] {x['question']}\n      ожидался {x['chunk_id']}, найдено: {got}")

    if out_path:
        Path(out_path).write_text(
            json.dumps({"top_k": top_k, "results": report}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"\nПодробный результат сохранён: {out_path}")
    return report


def cli(argv: list | None = None) -> None:
    # Тише: без строки на каждый запрос к базе и без полос загрузки (остаются только итоги).
    logging.getLogger().setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(
        description="Проверка трёх способов поиска (по словам, по смыслу, связка) без экрана.")
    parser.add_argument("--qa", default="data/qa.jsonl", help="файл с вопросами (по умолчанию data/qa.jsonl)")
    parser.add_argument("--top-k", type=int, default=5, help="сколько кусков брать у каждого способа")
    parser.add_argument("--methods", default="words,semantic,hybrid",
                        help="какие способы запускать через запятую: words, semantic, hybrid")
    parser.add_argument("--out", default=None, help="сохранить подробный результат в JSON-файл")
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k должен быть целым числом больше нуля")
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        parser.error(f"неизвестные способы: {', '.join(unknown)}")
    try:
        run_check(args.qa, args.top_k, methods, args.out)
    except RuntimeError as e:
        print(f"\n[ОШИБКА] {e}")
        sys.exit(1)


def _running_in_streamlit() -> bool:
    """True, если файл запущен как сайт (streamlit run app.py), False при python app.py или импорте."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        try:
            ctx = get_script_run_ctx(suppress_warning=True)  # без предупреждения "missing ScriptRunContext"
        except TypeError:  # старые версии Streamlit без этого параметра
            ctx = get_script_run_ctx()
        return ctx is not None
    except Exception:
        return False


if _running_in_streamlit():
    main()          # сайт: экран сотрудника, один ответ из связки
elif __name__ == "__main__":
    cli()           # python app.py: проверка без экрана