from pathlib import Path

import pytest
import pymupdf
from docx import Document as DocxDocument

import config
from ingest import ingest_file, ingest_folder, process_data_folder


# ============================================================
# Чтение Markdown
# ============================================================

def test_ingest_md(tmp_path):
    path = tmp_path / "document.md"

    path.write_text(
        "# Main heading\n\n"
        "Introduction text.\n\n"
        "## Section one\n\n"
        "Important information.\n\n"
        "## Section two\n\n"
        "Additional information.",
        encoding="utf-8"
    )

    doc = ingest_file(path)

    assert doc is not None
    assert doc.file_name == "document.md"
    assert doc.file_type == "md"
    assert doc.pages is None
    assert doc.used_ocr is False
    assert len(doc.file_hash) == 64

    assert "Introduction text." in doc.text
    assert "Important information." in doc.text
    assert "Additional information." in doc.text

    assert [(s.level, s.title) for s in doc.sections] == [
        (1, "Main heading"),
        (2, "Section one"),
        (2, "Section two")
    ]


# ============================================================
# Чтение PDF
# ============================================================

def test_ingest_pdf(tmp_path):
    path = tmp_path / "document.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Main heading",
            fontsize=20
        )

        page.insert_text(
            (72, 120),
            "First paragraph.",
            fontsize=11
        )

        page.insert_text(
            (72, 160),
            "Second paragraph.",
            fontsize=11
        )

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "Information on page two.",
            fontsize=11
        )

        pdf.save(str(path))

    doc = ingest_file(path)

    assert doc is not None
    assert doc.file_type == "pdf"
    assert doc.used_ocr is False
    assert doc.pages is not None
    assert len(doc.pages) == 2

    assert doc.metadata["page_count"] == 2

    assert doc.pages[0].page_number == 1
    assert doc.pages[1].page_number == 2

    assert "Main heading" in doc.text
    assert "First paragraph." in doc.pages[0].text
    assert "Second paragraph." in doc.pages[0].text
    assert "Information on page two." in doc.pages[1].text

    assert any(
        s.title == "Main heading"
        and s.page_number == 1
        for s in doc.sections
    )


# ============================================================
# Чтение DOCX
# ============================================================

def test_ingest_docx(tmp_path):
    path = tmp_path / "document.docx"

    word = DocxDocument()

    word.add_heading("Main heading", level=1)
    word.add_paragraph("Introduction text.")

    word.add_heading("Section one", level=2)
    word.add_paragraph("Important information.")

    word.save(path)

    doc = ingest_file(path)

    assert doc is not None
    assert doc.file_type == "docx"
    assert doc.pages is None
    assert doc.used_ocr is False

    assert "Introduction text." in doc.text
    assert "Important information." in doc.text

    assert [(s.level, s.title) for s in doc.sections] == [
        (1, "Main heading"),
        (2, "Section one")
    ]


def test_ingest_docx_table(tmp_path):
    path = tmp_path / "table.docx"

    word = DocxDocument()

    word.add_paragraph("Text before table.")

    table = word.add_table(rows=2, cols=2)

    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Limit"
    table.cell(1, 1).text = "100"

    word.add_paragraph("Text after table.")

    word.save(path)

    doc = ingest_file(path)

    assert doc is not None

    assert "| Name | Value |" in doc.text
    assert "| Limit | 100 |" in doc.text

    assert (
        doc.text.index("Text before table.")
        < doc.text.index("| Name | Value |")
        < doc.text.index("Text after table.")
    )


# ============================================================
# Пустые документы
# ============================================================

@pytest.mark.parametrize("extension", ["md", "docx", "pdf"])
def test_empty_document(tmp_path, extension):
    path = tmp_path / f"empty.{extension}"

    if extension == "md":
        path.write_text("", encoding="utf-8")

    elif extension == "docx":
        DocxDocument().save(path)

    elif extension == "pdf":
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.save(str(path))

    doc = ingest_file(path)

    assert doc is not None
    assert doc.text.strip() == ""
    assert doc.sections == []


# ============================================================
# Поврежденные документы
# ============================================================

@pytest.mark.parametrize("extension", ["pdf", "docx"])
def test_corrupted_document(tmp_path, extension):
    path = tmp_path / f"corrupted.{extension}"

    path.write_bytes(b"Invalid file content")

    assert ingest_file(path) is None


# ============================================================
# Неподдерживаемые форматы
# ============================================================

@pytest.mark.parametrize(
    "extension",
    ["txt", "exe", "jpg", "xlsx", "json"]
)
def test_unsupported_format(tmp_path, extension):
    path = tmp_path / f"document.{extension}"

    path.write_bytes(b"Test content")

    assert ingest_file(path) is None


# ============================================================
# Несуществующий файл
# ============================================================

def test_missing_file(tmp_path):
    path = tmp_path / "missing.md"

    assert ingest_file(path) is None


# ============================================================
# Ограничение размера файла
# ============================================================

def test_file_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        config,
        "MAX_FILE_SIZE_MB",
        1
    )

    path = tmp_path / "large.md"

    path.write_bytes(
        b"A" * (1024 * 1024 + 1)
    )

    assert ingest_file(path) is None


def test_file_size_below_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        config,
        "MAX_FILE_SIZE_MB",
        1
    )

    path = tmp_path / "small.md"

    path.write_text(
        "Valid document.",
        encoding="utf-8"
    )

    assert ingest_file(path) is not None


# ============================================================
# Исключение служебных файлов
# ============================================================

def test_exclude_readme(tmp_path):
    files = [
        "document.md",
        "README.md",
        "readme_test.md",
        ".hidden.md",
        "~$temporary.md"
    ]

    for name in files:
        (tmp_path / name).write_text(
            "Test document.",
            encoding="utf-8"
        )

    docs = ingest_folder(tmp_path)

    assert len(docs) == 1
    assert docs[0].file_name == "document.md"


def test_recursive_ingest(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()

    (tmp_path / "first.md").write_text(
        "First document.",
        encoding="utf-8"
    )

    (nested / "second.md").write_text(
        "Second document.",
        encoding="utf-8"
    )

    docs = ingest_folder(tmp_path)

    assert len(docs) == 2

    assert {doc.file_name for doc in docs} == {
        "first.md",
        "second.md"
    }


def test_default_data_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(
        config,
        "DATA_DIR",
        tmp_path
    )

    (tmp_path / "document.md").write_text(
        "Main corpus document.",
        encoding="utf-8"
    )

    (tmp_path / "README.md").write_text(
        "Service information.",
        encoding="utf-8"
    )

    docs = process_data_folder()

    assert len(docs) == 1
    assert docs[0].file_name == "document.md"


# ============================================================
# Нормализация LF и CRLF
# ============================================================

def test_lf_crlf_normalization(tmp_path):
    path = tmp_path / "document.md"

    text = (
        "# Heading\n\n"
        "First paragraph.\n\n"
        "Second paragraph.\n"
    )

    path.write_bytes(text.encode("utf-8"))

    doc_lf = ingest_file(path)

    path.write_bytes(
        text.replace("\n", "\r\n").encode("utf-8")
    )

    doc_crlf = ingest_file(path)

    assert doc_lf is not None
    assert doc_crlf is not None

    assert doc_lf.file_hash == doc_crlf.file_hash
    assert doc_lf.text == doc_crlf.text
    assert doc_lf.sections == doc_crlf.sections


# ============================================================
# Сохранение значимых символов
# ============================================================

@pytest.mark.parametrize(
    "value",
    [
        "1234567890123456",
        "192.168.100.200",
        "Section ........ 15",
        "Wait for response....",
        "ID: ABC-123456789",
        "API_KEY = test_value",
        "user@example.com",
        "https://example.com/api",
        "C:\\Users\\test",
        "Amount: 100.50"
    ]
)
def test_preserve_significant_text(tmp_path, value):
    path = tmp_path / "document.md"

    path.write_text(
        f"# Technical information\n\n{value}\n",
        encoding="utf-8"
    )

    doc = ingest_file(path)

    assert doc is not None
    assert value in doc.text


def test_preserve_significant_pdf_text(tmp_path):
    path = tmp_path / "technical.pdf"

    values = [
        "1234567890123456",
        "192.168.100.200",
        "Section ........ 15",
        "Wait for response...."
    ]

    with pymupdf.open() as pdf:
        for value in values:
            page = pdf.new_page()
            page.insert_text((72, 72), value)

        pdf.save(str(path))

    doc = ingest_file(path)

    assert doc is not None
    assert len(doc.pages) == len(values)

    for value, page in zip(values, doc.pages):
        assert value in page.text
        assert value in doc.text


# ============================================================
# Очистка текста
# ============================================================

def test_text_cleaning(tmp_path):
    path = tmp_path / "document.md"

    path.write_text(
        "# Heading\n\n"
        "<!-- Hidden comment -->\n\n"
        "Important   information.\n\n\n\n"
        "Second\u00a0paragraph.\n"
        "Text\u200b.",
        encoding="utf-8"
    )

    doc = ingest_file(path)

    assert doc is not None

    assert "Hidden comment" not in doc.text
    assert "Important information." in doc.text
    assert "Second paragraph." in doc.text
    assert "Text." in doc.text

    assert "\u200b" not in doc.text
    assert "\u00a0" not in doc.text
    assert "\n\n\n" not in doc.text


# ============================================================
# Обработка дубликатов
# ============================================================

def test_duplicate_document(tmp_path):
    path = tmp_path / "document.md"

    path.write_text(
        "Duplicate document.",
        encoding="utf-8"
    )

    doc = ingest_file(
        path,
        is_duplicate=lambda file_hash: True
    )

    assert doc is None


def test_force_ingest_duplicate(tmp_path):
    path = tmp_path / "document.md"

    path.write_text(
        "Duplicate document.",
        encoding="utf-8"
    )

    doc = ingest_file(
        path,
        is_duplicate=lambda file_hash: True,
        force=True
    )

    assert doc is not None