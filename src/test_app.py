"""Проверки экрана: без Elasticsearch и E5, кроме явно интеграционных тестов."""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
import pymupdf
from docx import Document
from streamlit.testing.v1 import AppTest

import app
import config
import eval as evaluation
import index
import search
from elasticsearch import ConnectionError as ESConnectionError


TEXT = "Сотруднику предоставляется десять рабочих дней на обучение."
ROW = {"question": "Сколько дней?", "chunk_id": "id1",
       "scenario": "training", "wording": "exact"}


@pytest.fixture(autouse=True)
def reset_pending():
    """Состояние восстановления не должно переходить между тестами."""
    app._pending_refresh().clear()
    yield
    app._pending_refresh().clear()


def uploaded(name, data=b"text", size=None):
    return SimpleNamespace(name=name, size=len(data) if size is None else size,
                           getvalue=Mock(return_value=data))


def result(cid="id1", name="training.pdf", page=2):
    return search.SearchResult(cid, "doc", name, TEXT, ["Обучение"], page, 0.9)


def file_bytes(extension):
    if extension == "docx":
        doc = Document()
        doc.add_heading("Training", level=1)
        doc.add_paragraph(TEXT)
        out = io.BytesIO()
        doc.save(out)
        return out.getvalue()
    if extension == "pdf":
        # ASCII avoids dependence on installed Cyrillic fonts.
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((72, 72), "Training: employees receive ten working days for training.")
            return pdf.tobytes()
    return f"# Обучение\n\n{TEXT}".encode("utf-8")


@pytest.fixture
def upload_mocks(monkeypatch):
    writer = Mock()
    monkeypatch.setattr(app, "index_chunks", writer)
    monkeypatch.setattr(app, "base_state", lambda: "ready")
    monkeypatch.setattr(app, "_refresh_index", Mock(return_value=True))
    monkeypatch.setattr(app, "reset_semantic_cache", Mock(return_value=True))
    return writer


@pytest.mark.parametrize("extension", ["pdf", "docx", "md", "txt"])
def test_upload_formats(extension, upload_mocks):
    name = f"training.{extension}"
    response = app.process_upload(uploaded(name, file_bytes(extension)))
    assert not response["failed"]
    assert response["stage"] is None
    assert response["filename"] == name
    assert response["chunks"]
    assert response["messages"][0][0] == "success"
    assert "Готово" in response["messages"][0][1]
    chunks = upload_mocks.call_args.args[0]
    assert len(chunks) == len(response["chunks"])
    assert all(c.file_name == name for c in chunks)
    assert all(c.source_id == hashlib.sha256(f"upload:{name}".encode()).hexdigest()
               for c in chunks)
    assert all(c.text.strip() for c in chunks)
    assert all((c.page_number is not None) == (extension == "pdf") for c in chunks)
    assert [c.chunk_id for c in chunks] == [c["chunk_id"] for c in response["chunks"]]


@pytest.mark.parametrize("file, phrase", [
    (None, "Файл не выбран"),
    (uploaded("empty.md", b""), "Файл пустой"),
    (uploaded("large.md", size=50 * 1024 * 1024 + 1), "Файл слишком большой"),
    (uploaded("wrong.xlsx"), "не поддерживается"),
    (uploaded("no_extension"), "не поддерживается"),
])
def test_rejected_upload(file, phrase, monkeypatch):
    send = Mock()
    monkeypatch.setattr(app, "send", send)
    response = app.process_upload(file)
    assert response["messages"][0][0] == "error"
    assert phrase in response["messages"][0][1]
    assert response["chunks"] == []
    send.assert_not_called()


def test_size_boundary(monkeypatch):
    monkeypatch.setattr(app, "base_state", lambda: "ready")
    send = Mock(return_value={"status": "ok", "chunks": [{"chunk_id": "x"}]})
    monkeypatch.setattr(app, "send", send)
    file = uploaded("limit.md", size=app.MAX_MB * 1024 * 1024)
    assert not app.process_upload(file)["failed"]
    send.assert_called_once_with("limit.md", b"text")


def test_upload_database_unavailable(monkeypatch):
    monkeypatch.setattr(app, "base_state", lambda: "unavailable")
    send = Mock()
    monkeypatch.setattr(app, "send", send)
    response = app.process_upload(uploaded("file.md"))
    assert response["failed"] and response["stage"] == "index"
    assert "База недоступна" in response["messages"][0][1]
    send.assert_not_called()


@pytest.mark.parametrize("failure, code", [
    ("unreadable", "ingest_failed"), ("exception", "transfer_failed"),
    ("name", "name_failed"), ("chunking", "transfer_failed"),
])
def test_read_errors(failure, code, upload_mocks, monkeypatch):
    if failure == "unreadable":
        monkeypatch.setattr(app, "ingest_file", Mock(return_value=None))
    elif failure == "exception":
        monkeypatch.setattr(app, "ingest_file", Mock(side_effect=OSError("read")))
    elif failure == "name":
        monkeypatch.setattr(app, "_set_file_name", Mock(side_effect=app.FileNameError()))
    else:
        monkeypatch.setattr(app, "chunk_document", Mock(side_effect=RuntimeError("chunk")))
    response = app.send("training.md", file_bytes("md"))
    assert response["status"] == "error"
    assert response["code"] == code
    upload_mocks.assert_not_called()
    screen = app.process_upload(uploaded("training.md", file_bytes("md")))
    assert screen["failed"] and screen["stage"] == "read"
    assert screen["messages"][0][0] == "error"


def test_no_chunks(upload_mocks, monkeypatch):
    monkeypatch.setattr(app, "chunk_document", lambda doc: [])
    response = app.process_upload(uploaded("training.md", file_bytes("md")))
    assert response["failed"] and response["stage"] == "read"
    assert response["messages"][0][0] == "warning"
    upload_mocks.assert_not_called()


@pytest.mark.parametrize("error", [RuntimeError("bulk"), ESConnectionError("offline")])
def test_index_error(error, upload_mocks):
    upload_mocks.side_effect = error
    response = app.process_upload(uploaded("training.md", file_bytes("md")))
    assert response["failed"] and response["stage"] == "index"
    assert response["chunks"]
    assert "error" in [level for level, _ in response["messages"]]
    assert "success" not in [level for level, _ in response["messages"]]


@pytest.mark.parametrize("failure", ["refresh", "cache"])
def test_recovery_after_upload_failure(failure, upload_mocks, monkeypatch):
    failing = app._refresh_index if failure == "refresh" else app.reset_semantic_cache
    failing.return_value = False
    response = app.process_upload(uploaded("training.md", file_bytes("md")))
    assert response["stage"] == "cache"
    assert response["chunks"]
    assert "warning" in [level for level, _ in response["messages"]]
    assert "success" not in [level for level, _ in response["messages"]]
    app.reset_semantic_cache.assert_called()
    backend = Mock(return_value=[result("new")])
    monkeypatch.setattr(app, "hybrid_search", backend)
    # Даже в другой сессии поиск не выдаёт старый фрагмент как актуальный.
    answer = app.answer_question("Обучение?", None)
    assert answer["reason"]["code"] == "cache_pending"
    assert answer["results"] == []
    backend.assert_not_called()
    failing.return_value = True
    answer = app.answer_question("Обучение?", response)
    assert answer["status"] == "found"
    assert answer["results"][0]["chunk_id"] == "new"
    assert not app._pending_refresh().get(config.ES_INDEX_NAME)


@pytest.mark.parametrize("attempts, expected", [
    ([RuntimeError("offline"), None], True),
    ([RuntimeError("offline"), RuntimeError("offline")], False),
])
def test_refresh_retry(attempts, expected, monkeypatch):
    es = Mock()
    es.indices.refresh.side_effect = attempts
    monkeypatch.setattr(app, "get_es_client", lambda: es)
    monkeypatch.setattr(app.time, "sleep", Mock())
    assert app._refresh_index() is expected
    assert es.indices.refresh.call_count == 2


def test_cache_reset_error(monkeypatch):
    monkeypatch.setattr(search, "reset_semantic_cache", Mock(side_effect=RuntimeError("cache")))
    assert app.reset_semantic_cache() is False


@pytest.mark.parametrize("question", ["", "  ", None])
def test_empty_question(question, monkeypatch):
    backend = Mock()
    monkeypatch.setattr(app, "hybrid_search", backend)
    assert app.ask(question)["results"] == []
    assert app.answer_question(question, None)["reason"]["code"] == "empty_question"
    backend.assert_not_called()


@pytest.mark.parametrize("method, module, attr", [
    ("words", search, "search"),
    ("semantic", search, "semantic_search"),
    ("hybrid", app, "hybrid_search"),
])
def test_ask_success(method, module, attr, monkeypatch):
    backend = Mock(return_value=[result()])
    monkeypatch.setattr(module, attr, backend)
    response = app.ask("Обучение", method, 3)
    backend.assert_called_once_with("Обучение", top_k=3)
    assert response == {"status": "ok", "results": [{
        "chunk_id": "id1", "text": TEXT, "file": "training.pdf",
        "section": "Обучение", "page": 2, "score": 0.9}]}


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "3", None])
def test_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        app.ask("Вопрос", top_k=top_k)
    with pytest.raises(RuntimeError, match="top_k"):
        app.run_check(top_k=top_k)


def test_unknown_method():
    with pytest.raises(ValueError, match="Неизвестный"):
        app.ask("Вопрос", method="unknown")
    with pytest.raises(RuntimeError, match="Неизвестные"):
        app.run_check(methods=("unknown",))


@pytest.mark.parametrize("bad", [None, [{}], [object()], 12])
def test_bad_search_results(bad, monkeypatch):
    monkeypatch.setattr(app, "hybrid_search", lambda *a, **k: bad)
    assert app.ask("Вопрос")["code"] == "bad_results"


def fake_es(monkeypatch, ping=True, exists=True, count=3):
    es = Mock()
    es.options.return_value = es
    es.ping.return_value = ping
    es.indices.exists.return_value = exists
    es.count.return_value = {"count": count}
    monkeypatch.setattr(app, "get_es_client", lambda: es)
    return es


@pytest.mark.parametrize("ping, exists, count, state, code", [
    (False, True, 3, "unavailable", "db_unavailable"),
    (True, False, 0, "no_index", "index_missing"),
    (True, True, 0, "empty", "db_empty"),
])
def test_database_states(ping, exists, count, state, code, monkeypatch):
    fake_es(monkeypatch, ping, exists, count)
    backend = Mock()
    monkeypatch.setattr(app, "hybrid_search", backend)
    assert app.base_state() == state
    assert app.answer_question("Вопрос", None)["reason"]["code"] == code
    backend.assert_not_called()


@pytest.mark.parametrize("count, code", [(0, "no_common_words"), (1, "partial_words")])
def test_empty_results(count, code, monkeypatch):
    es = fake_es(monkeypatch)
    es.count.side_effect = [{"count": 3}, {"count": 3}, {"count": count}]
    es.indices.analyze.return_value = {"tokens": [{"token": "обучение"}]}
    monkeypatch.setattr(app, "hybrid_search", lambda *a, **k: [])
    response = app.answer_question("Вопрос", None)
    assert response["status"] == "empty"
    assert response["reason"]["code"] == code


@pytest.mark.parametrize("where", ["analyze", "count"])
def test_diagnosis_error(where, monkeypatch):
    es = fake_es(monkeypatch)
    es.indices.analyze.return_value = {"tokens": [{"token": "обучение"}]}
    if where == "analyze":
        es.indices.analyze.side_effect = RuntimeError("analyze")
    else:
        es.count.side_effect = [{"count": 3}, RuntimeError("count")]
    assert app.diagnose_empty("Вопрос", None)["code"] == "diagnosis_failed"


@pytest.mark.parametrize("stage, code", [("read", "file_unreadable"), ("index", "file_not_indexed")])
def test_failed_upload_diagnosis(stage, code, monkeypatch):
    fake_es(monkeypatch)
    assert app.diagnose_empty("Вопрос", {"failed": True, "stage": stage})["code"] == code


def test_missing_uploaded_ids(monkeypatch):
    es = fake_es(monkeypatch)
    es.count.side_effect = [{"count": 3}, {"count": 0}]
    assert app.diagnose_empty("Вопрос", {"chunks": [{"chunk_id": "missing"}]})["code"] == "file_not_indexed"


def test_search_error(monkeypatch):
    fake_es(monkeypatch)
    monkeypatch.setattr(app, "hybrid_search", Mock(side_effect=RuntimeError("search")))
    assert app.ask("Вопрос")["code"] == "search_failed"
    assert app.answer_question("Вопрос", None)["reason"]["code"] == "search_failed"


def test_answer_success(monkeypatch):
    fake_es(monkeypatch)
    backend = Mock(return_value=[result(), result("second")])
    monkeypatch.setattr(app, "hybrid_search", backend)
    response = app.answer_question("  Вопрос  ", None)
    assert response["status"] == "found" and response["reason"] is None
    assert response["results"][0]["chunk_id"] == "id1"
    backend.assert_called_once_with("Вопрос", top_k=app.TOP_K)


@pytest.mark.parametrize("page", [None, "None", "null", "", 2])
def test_source(page):
    line = app.source_line("training.pdf", "Обучение", page, "id1")
    assert "Источник: training.pdf" in line
    assert "раздел: Обучение" in line
    assert "номер фрагмента: id1" in line
    assert ("страница: 2" in line) == (page == 2)
    assert "None" not in line and "null" not in line


@pytest.fixture
def qa_file(tmp_path):
    path = tmp_path / "qa.jsonl"
    path.write_text(json.dumps(ROW, ensure_ascii=False), encoding="utf-8")
    return path


def test_load_qa_valid(qa_file):
    qa_file.write_text("\ufeff# comment\n\n" + json.dumps(ROW), encoding="utf-8")
    assert app._load_qa(str(qa_file)) == [ROW]


def test_missing_qa(tmp_path):
    with pytest.raises(RuntimeError, match="не найден"):
        app._load_qa(str(tmp_path / "missing.jsonl"))


@pytest.mark.parametrize("content", ["", "# comment\n", "{bad", "[]"])
def test_invalid_qa_content(qa_file, content):
    qa_file.write_text(content, encoding="utf-8")
    with pytest.raises(RuntimeError):
        app._load_qa(str(qa_file))


@pytest.mark.parametrize("field", app.QA_REQUIRED)
@pytest.mark.parametrize("value", [None, "", "  ", 42])
def test_invalid_qa_field(field, value, qa_file):
    row = dict(ROW)
    if value is None:
        row.pop(field)
    else:
        row[field] = value
    qa_file.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(RuntimeError, match=field):
        app._load_qa(str(qa_file))


def test_invalid_chunk_id(qa_file):
    qa_file.write_text(json.dumps({**ROW, "chunk_id": "id 1"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="chunk_id"):
        app._load_qa(str(qa_file))


def test_check_ids(monkeypatch):
    es = fake_es(monkeypatch)
    es.search.return_value = {"hits": {"hits": [{"_id": "id1"}]}}
    app._check_ids([ROW])
    es.search.return_value = {"hits": {"hits": []}}
    with pytest.raises(RuntimeError, match="Эталонных"):
        app._check_ids([ROW])
    es.search.side_effect = RuntimeError("offline")
    with pytest.raises(RuntimeError, match="База не ответила"):
        app._check_ids([ROW])


def test_run_check_error(qa_file, monkeypatch, tmp_path):
    monkeypatch.setattr(app, "_check_ids", Mock())
    monkeypatch.setattr(app, "hybrid_search", Mock(side_effect=RuntimeError("search")))
    out = tmp_path / "result.json"
    out.write_text("previous", encoding="utf-8")
    with pytest.raises(RuntimeError, match="не сработал"):
        app.run_check(str(qa_file), 3, ("hybrid",), str(out))
    assert out.read_text(encoding="utf-8") == "previous"


@pytest.mark.parametrize("method, evaluator_attr", [
    ("words", "word_search"), ("semantic", "semantic_search"), ("hybrid", "hybrid_search"),
])
def test_run_check_metrics(qa_file, monkeypatch, method, evaluator_attr):
    rows = [{**ROW, "question": f"q{i}"} for i in range(4)]
    qa_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    answers = {"q0": ["id1"], "q1": ["other", "id1"], "q2": ["a", "b", "c", "id1"], "q3": []}
    def backend(q, top_k):
        assert top_k == 3
        return [result(cid) for cid in answers[q]]
    monkeypatch.setattr(app, "_check_ids", Mock())
    module, attr = {"words": (search, "search"), "semantic": (search, "semantic_search"),
                    "hybrid": (app, "hybrid_search")}[method]
    monkeypatch.setattr(module, attr, backend)
    monkeypatch.setattr(evaluation, evaluator_attr, backend)
    evaluate = {"words": evaluation.search_by_words, "semantic": evaluation.search_by_semantic,
                "hybrid": evaluation.search_hybrid}[method]
    report = app.run_check(str(qa_file), 3, (method,))[method]
    metrics = evaluation.evaluate_method(evaluate, rows, 3, method)
    assert [r["hit_1"] for r in report] == [True, False, False, False]
    assert [r["hit_k"] for r in report] == [True, True, False, False]
    assert report[2]["found_ids"] == ["a", "b", "c"]
    assert sum(r["hit_1"] for r in report) / 4 == metrics["hit1"] == 0.25
    assert sum(r["hit_k"] for r in report) / 4 == metrics["recall"] == 0.5


@pytest.fixture
def temporary_index(monkeypatch):
    """Реальный Elasticsearch, только уникальный временный индекс."""
    es = index.get_es_client()
    if not es.options(request_timeout=2, max_retries=0).ping():
        pytest.skip("Elasticsearch недоступен: интеграционный тест требует запущенную базу")
    original = config.ES_INDEX_NAME
    name = f"test_app_{uuid4().hex}"
    assert name != original
    monkeypatch.setattr(config, "ES_INDEX_NAME", name)
    try:
        index.create_index_if_not_exists(es)
        yield es, name
    finally:
        try:
            if es.indices.exists(index=name):
                es.indices.delete(index=name)
            assert not es.indices.exists(index=name)
        finally:
            search.reset_semantic_cache()


@pytest.mark.parametrize("extension", ["pdf", "docx", "md", "txt"])
def test_real_upload_formats(temporary_index, extension):
    es, name = temporary_index
    filename = f"training.{extension}"
    upload = app.process_upload(uploaded(filename, file_bytes(extension)))
    assert not upload["failed"] and upload["stage"] is None
    ids = {c["chunk_id"] for c in upload["chunks"]}
    assert ids and es.count(index=name)["count"] == len(ids)
    query = "training" if extension == "pdf" else "обучение"
    response = app.ask(query, "words", 3)
    assert response["status"] == "ok" and response["results"]
    best = response["results"][0]
    assert best["file"] == filename
    assert best["chunk_id"] in ids
    assert (best["page"] is not None) == (extension == "pdf")


def test_real_upload_repeat_update(temporary_index):
    es, name = temporary_index
    old = app.send("training.txt", file_bytes("txt"))
    assert old["status"] == "ok" and not old["index_error"] and not old["cache_error"]
    ids = {c["chunk_id"] for c in old["chunks"]}
    assert ids
    repeated = app.send("training.txt", file_bytes("txt"))
    assert not repeated["index_error"] and not repeated["cache_error"]
    assert {c["chunk_id"] for c in repeated["chunks"]} == ids
    assert es.count(index=name)["count"] == len(ids)
    new_text = "Сотруднику предоставляется двадцать рабочих дней на повышение квалификации."
    updated = app.send("training.txt", new_text.encode("utf-8"))
    assert not updated["index_error"] and not updated["cache_error"]
    new_ids = {c["chunk_id"] for c in updated["chunks"]}
    assert new_ids and ids.isdisjoint(new_ids)
    assert es.count(index=name)["count"] == len(new_ids)
    assert es.count(index=name, query={"ids": {"values": list(ids)}})["count"] == 0
    answer = app.ask(new_text, "words", 3)
    assert answer["status"] == "ok" and answer["results"]
    assert answer["results"][0]["file"] == "training.txt"
    assert new_text in answer["results"][0]["text"]
    copy = app.send("copy.txt", new_text.encode("utf-8"))
    assert not copy["index_error"] and not copy["cache_error"]
    copy_ids = {c["chunk_id"] for c in copy["chunks"]}
    assert copy_ids and copy_ids.isdisjoint(new_ids)
    assert es.count(index=name)["count"] == len(new_ids | copy_ids)


def test_screen_answer_and_refusal(monkeypatch):
    es = fake_es(monkeypatch)
    es.search.return_value = {"hits": {"total": {"value": 54}},
                              "aggregations": {"files": {"buckets": [
                                  {"key": "training.pdf", "doc_count": 9},
                                  *[{"key": f"file_{i}.md", "doc_count": 5} for i in range(9)]
                              ]}}}
    # AppTest запускает app.py заново, поэтому подменяем импортируемые функции.
    monkeypatch.setattr(search, "get_es_client", lambda: es)
    monkeypatch.setattr(search, "hybrid_search", lambda q, **k:
                        [] if q == "Посторонний вопрос" else [result(), result("second")])
    es.indices.analyze.return_value = {"tokens": []}
    page = AppTest.from_file(str(Path(app.__file__).resolve())).run()
    assert not page.exception
    assert any("54" in x.value and "В базе сейчас" in x.value and "и ещё 2" in x.value
               for x in page.markdown)
    page.text_input[0].set_value("Обучение?")
    next(b for b in page.button if b.label == "Найти").click().run()
    assert not page.exception
    assert any("Источник: training.pdf" in x.value for x in page.markdown)
    assert not any("номер фрагмента: second" in x.value for x in page.markdown)
    page.text_input[0].set_value("Посторонний вопрос")
    next(b for b in page.button if b.label == "Найти").click().run()
    assert not page.exception
    assert any("Нет общих слов с документами" in x.value for x in page.markdown)
    assert not any("Источник: training.pdf" in x.value for x in page.markdown)
    page.text_input[0].set_value("")
    next(b for b in page.button if b.label == "Найти").click().run()
    assert not page.exception
    assert any("Введите вопрос" in x.value for x in page.markdown)

def test_screen_upload_and_fragments(monkeypatch):
    es = fake_es(monkeypatch)
    es.search.return_value = {"hits": {"total": {"value": 0}},
                              "aggregations": {"files": {"buckets": []}}}
    monkeypatch.setattr(search, "get_es_client", lambda: es)
    monkeypatch.setattr(search, "hybrid_search", lambda *a, **k: [result()])
    writer = Mock()
    monkeypatch.setattr(index, "index_chunks", writer)
    monkeypatch.setattr(search, "reset_semantic_cache", Mock())
    page = AppTest.from_file(str(Path(app.__file__).resolve())).run()
    next(b for b in page.button if b.label == "Отправить").click().run()
    assert any("Файл не выбран" in x.value for x in page.markdown)
    page.text_input[0].set_value("Обучение?")
    next(b for b in page.button if b.label == "Найти").click().run()
    assert any("Источник:" in x.value for x in page.markdown)
    page.get("file_uploader")[0].upload("training.txt", file_bytes("txt"), "text/plain").run()
    next(b for b in page.button if b.label == "Отправить").click().run()
    assert not page.exception
    writer.assert_called_once()
    chunks = writer.call_args.args[0]
    assert chunks
    assert any(f"Показать нарезанные фрагменты ({len(chunks)})" == exp.label
               for exp in page.expander)
    assert any(TEXT in x.value and "training.txt" in x.value for x in page.markdown)
    assert any("Готово" in x.value for x in page.markdown)
    assert not any("Источник:" in x.value for x in page.markdown)
