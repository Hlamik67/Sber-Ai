import hashlib

import pytest
import pymupdf
from docx import Document as DocxDocument

import config
from ingest import ingest_file
from chunking import chunk_document


# ============================================================
# Вспомогательные функции
# ============================================================

def create_md(tmp_path, text, name="document.md"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")

    doc = ingest_file(path)

    assert doc is not None

    return doc


def without_whitespace(text):
    return "".join(text.split())


# ============================================================
# Максимальный размер чанка
# ============================================================

@pytest.mark.parametrize("chunk_size", [10, 50, 100, 200, 400, 800])
def test_max_chunk_size(tmp_path, chunk_size):
    doc = create_md(
        tmp_path,
        "# Heading\n\n"
        + "Important information. " * 100
    )

    chunks = chunk_document(
        doc,
        chunk_size=chunk_size
    )

    assert chunks

    assert all(
        len(chunk.text) <= chunk_size
        for chunk in chunks
    )


@pytest.mark.parametrize("chunk_size", [0, -1, -100])
def test_invalid_chunk_size(tmp_path, chunk_size):
    doc = create_md(
        tmp_path,
        "Important information."
    )

    with pytest.raises(ValueError):
        chunk_document(
            doc,
            chunk_size=chunk_size
        )


# ============================================================
# Отсутствие пустых чанков
# ============================================================

def test_no_empty_chunks(tmp_path):
    doc = create_md(
        tmp_path,
        "# Heading\n\n\n\n"
        "First paragraph.\n\n\n\n"
        "Second paragraph."
    )

    chunks = chunk_document(
        doc,
        chunk_size=20
    )

    assert chunks

    assert all(
        chunk.text.strip()
        for chunk in chunks
    )


@pytest.mark.parametrize("text", ["", " ", "\n\n", "\t\n "])
def test_empty_document(tmp_path, text):
    doc = create_md(tmp_path, text)

    chunks = chunk_document(doc)

    assert chunks == []


# ============================================================
# Отсутствие потери текста
# ============================================================

@pytest.mark.parametrize("chunk_size", [5, 20, 50, 100, 400])
def test_no_text_loss(tmp_path, chunk_size):
    doc = create_md(
        tmp_path,
        "Introduction before heading.\n\n"
        "# Main heading\n\n"
        "First paragraph. Important information.\n\n"
        "## Subheading\n\n"
        "Second paragraph. Additional information.\n\n"
        "1234567890123456\n"
        "192.168.100.200\n"
        "Section ........ 15"
    )

    chunks = chunk_document(
        doc,
        chunk_size=chunk_size
    )

    restored_text = "".join(
        chunk.text
        for chunk in chunks
    )

    assert without_whitespace(restored_text) == (
        without_whitespace(doc.text)
    )


def test_chunk_offsets(tmp_path):
    doc = create_md(
        tmp_path,
        "Introduction text.\n\n"
        "# Heading\n\n"
        + "Important information. " * 30
    )

    chunks = chunk_document(
        doc,
        chunk_size=50
    )

    previous_end = 0

    for chunk in chunks:
        assert chunk.start_char >= previous_end
        assert chunk.end_char > chunk.start_char

        assert (
            doc.text[chunk.start_char:chunk.end_char]
            == chunk.text
        )

        previous_end = chunk.end_char


# ============================================================
# Короткие и длинные разделы
# ============================================================

def test_short_section(tmp_path):
    doc = create_md(
        tmp_path,
        "# A\n\n"
        "OK\n\n"
        "# B\n\n"
        "Yes"
    )

    chunks = chunk_document(
        doc,
        chunk_size=400
    )

    assert len(chunks) == 2

    assert "OK" in chunks[0].text
    assert "Yes" in chunks[1].text


def test_long_section(tmp_path):
    doc = create_md(
        tmp_path,
        "# Long section\n\n"
        + "Important information. " * 100
    )

    chunks = chunk_document(
        doc,
        chunk_size=100
    )

    assert len(chunks) > 1

    assert all(
        len(chunk.text) <= 100
        for chunk in chunks
    )

    assert all(
        chunk.section_path == ["Long section"]
        for chunk in chunks
    )


def test_long_word(tmp_path):
    word = "A" * 1000

    doc = create_md(
        tmp_path,
        word
    )

    chunks = chunk_document(
        doc,
        chunk_size=100
    )

    assert len(chunks) == 10

    assert all(
        len(chunk.text) <= 100
        for chunk in chunks
    )

    assert "".join(
        chunk.text
        for chunk in chunks
    ) == word


# ============================================================
# Документы без заголовков
# ============================================================

def test_document_without_headings(tmp_path):
    doc = create_md(
        tmp_path,
        "Ordinary document without headings. " * 20
    )

    chunks = chunk_document(
        doc,
        chunk_size=100
    )

    assert chunks

    assert all(
        chunk.section_path == []
        for chunk in chunks
    )

    assert without_whitespace(
        "".join(chunk.text for chunk in chunks)
    ) == without_whitespace(doc.text)


def test_text_before_first_heading(tmp_path):
    doc = create_md(
        tmp_path,
        "Important introduction.\n\n"
        "# Heading\n\n"
        "Main text."
    )

    chunks = chunk_document(
        doc,
        chunk_size=400
    )

    assert len(chunks) == 2

    assert "Important introduction." in chunks[0].text
    assert chunks[0].section_path == []

    assert "Main text." in chunks[1].text
    assert chunks[1].section_path == ["Heading"]


# ============================================================
# Сохранение структуры разделов
# ============================================================

def test_md_section_paths(tmp_path):
    doc = create_md(
        tmp_path,
        "# Main heading\n\n"
        "Main text.\n\n"
        "## First subsection\n\n"
        "First text.\n\n"
        "### Nested subsection\n\n"
        "Nested text.\n\n"
        "## Second subsection\n\n"
        "Second text."
    )

    chunks = chunk_document(
        doc,
        chunk_size=400
    )

    assert len(chunks) == 4

    assert [chunk.section_path for chunk in chunks] == [
        ["Main heading"],
        ["Main heading", "First subsection"],
        [
            "Main heading",
            "First subsection",
            "Nested subsection"
        ],
        ["Main heading", "Second subsection"]
    ]


def test_docx_section_paths(tmp_path):
    path = tmp_path / "document.docx"

    word = DocxDocument()

    word.add_heading("Main heading", level=1)
    word.add_paragraph("Main text.")

    word.add_heading("Subsection", level=2)
    word.add_paragraph("Additional information.")

    word.save(path)

    doc = ingest_file(path)

    assert doc is not None

    chunks = chunk_document(
        doc,
        chunk_size=400
    )

    assert len(chunks) == 2

    assert chunks[0].section_path == [
        "Main heading"
    ]

    assert chunks[1].section_path == [
        "Main heading",
        "Subsection"
    ]


def test_repeated_docx_headings(tmp_path):
    path = tmp_path / "document.docx"

    word = DocxDocument()

    word.add_heading("Repeated heading", level=1)
    word.add_paragraph("First section content.")

    word.add_heading("Repeated heading", level=1)
    word.add_paragraph("Second section content.")

    word.save(path)

    doc = ingest_file(path)

    assert doc is not None

    chunks = chunk_document(
        doc,
        chunk_size=400
    )

    assert len(chunks) == 2

    assert "First section content." in chunks[0].text
    assert "Second section content." in chunks[1].text

    assert chunks[0].chunk_id != chunks[1].chunk_id


# ============================================================
# Сохранение информации о страницах PDF
# ============================================================

def test_pdf_page_numbers(tmp_path):
    path = tmp_path / "document.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            "First page information."
        )

        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            "Second page information."
        )

        pdf.save(str(path))

    doc = ingest_file(path)

    assert doc is not None

    chunks = chunk_document(
        doc,
        chunk_size=400
    )

    assert len(chunks) == 2

    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2

    assert "First page information." in chunks[0].text
    assert "Second page information." in chunks[1].text


def test_pdf_short_and_empty_pages(tmp_path):
    path = tmp_path / "document.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "OK")

        pdf.new_page()

        page = pdf.new_page()
        page.insert_text((72, 72), "Important ID: 123")

        pdf.save(str(path))

    doc = ingest_file(path)

    assert doc is not None

    chunks = chunk_document(
        doc,
        chunk_size=400
    )

    assert len(chunks) == 2

    assert chunks[0].text == "OK"
    assert chunks[0].page_number == 1

    assert chunks[1].text == "Important ID: 123"
    assert chunks[1].page_number == 3


def test_pdf_section_path(tmp_path):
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

        pdf.save(str(path))

    doc = ingest_file(path)

    assert doc is not None

    chunks = chunk_document(
        doc,
        chunk_size=400
    )

    assert chunks

    assert all(
        chunk.section_path == ["Main heading"]
        for chunk in chunks
    )


# ============================================================
# Уникальность chunk_id
# ============================================================

def test_unique_chunk_ids(tmp_path):
    doc = create_md(
        tmp_path,
        "# Heading\n\n"
        + "Repeated text. " * 100
    )

    chunks = chunk_document(
        doc,
        chunk_size=50
    )

    ids = [
        chunk.chunk_id
        for chunk in chunks
    ]

    assert len(ids) == len(set(ids))

    assert all(
        len(chunk_id) == 16
        for chunk_id in ids
    )


def test_chunk_id_formula(tmp_path):
    doc = create_md(
        tmp_path,
        "Important information."
    )

    chunks = chunk_document(doc)

    assert len(chunks) == 1

    chunk = chunks[0]

    raw_id = (
        f"{chunk.source_id}:"
        f"{doc.file_hash}:"
        f"{chunk.start_char}:"
        f"{chunk.text}"
    )

    expected_id = hashlib.sha256(
        raw_id.encode("utf-8")
    ).hexdigest()[:16]

    assert chunk.chunk_id == expected_id
    assert chunk.document_id == doc.file_hash


# ============================================================
# Стабильность повторной нарезки
# ============================================================

def test_repeated_chunking(tmp_path):
    doc = create_md(
        tmp_path,
        "# Heading\n\n"
        + "Important information. " * 30
    )

    first = chunk_document(
        doc,
        chunk_size=100
    )

    second = chunk_document(
        doc,
        chunk_size=100
    )

    assert first
    assert first == second


def test_repeated_ingest_and_chunking(tmp_path):
    doc1 = create_md(
        tmp_path,
        "# Heading\n\nImportant information."
    )

    doc2 = ingest_file(doc1.file_path)

    assert doc2 is not None

    assert chunk_document(doc1) == chunk_document(doc2)


# ============================================================
# Формирование source_id
# ============================================================

def test_source_id_formula(tmp_path, monkeypatch):
    monkeypatch.setattr(
        config,
        "BASE_DIR",
        tmp_path
    )

    doc = create_md(
        tmp_path,
        "Important information."
    )

    chunks = chunk_document(doc)

    expected_id = hashlib.sha256(
        b"document.md"
    ).hexdigest()

    assert chunks

    assert all(
        chunk.source_id == expected_id
        for chunk in chunks
    )


def test_source_id_external_path(tmp_path, monkeypatch):
    base_dir = tmp_path / "project"
    base_dir.mkdir()

    monkeypatch.setattr(
        config,
        "BASE_DIR",
        base_dir
    )

    doc = create_md(
        tmp_path,
        "External document."
    )

    chunks = chunk_document(doc)

    absolute_path = (
        tmp_path / "document.md"
    ).resolve().as_posix()

    expected_id = hashlib.sha256(
        absolute_path.encode("utf-8")
    ).hexdigest()

    assert chunks[0].source_id == expected_id


def test_explicit_source_id(tmp_path):
    doc = create_md(
        tmp_path,
        "Uploaded document."
    )

    doc.source_id = hashlib.sha256(
        b"upload:document.md"
    ).hexdigest()

    chunks = chunk_document(doc)

    assert chunks

    assert all(
        chunk.source_id == doc.source_id
        for chunk in chunks
    )


def test_same_content_different_sources(tmp_path):
    text = "# Heading\n\nIdentical content."

    doc1 = create_md(
        tmp_path,
        text,
        name="first.md"
    )

    doc2 = create_md(
        tmp_path,
        text,
        name="second.md"
    )

    chunks1 = chunk_document(doc1)
    chunks2 = chunk_document(doc2)

    assert doc1.file_hash == doc2.file_hash

    assert chunks1[0].source_id != chunks2[0].source_id

    ids1 = {
        chunk.chunk_id
        for chunk in chunks1
    }

    ids2 = {
        chunk.chunk_id
        for chunk in chunks2
    }

    assert ids1.isdisjoint(ids2)


def test_same_filename_different_directories(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first_dir.mkdir()
    second_dir.mkdir()

    doc1 = create_md(
        first_dir,
        "Identical content."
    )

    doc2 = create_md(
        second_dir,
        "Identical content."
    )

    chunks1 = chunk_document(doc1)
    chunks2 = chunk_document(doc2)

    assert doc1.file_name == doc2.file_name
    assert doc1.file_hash == doc2.file_hash

    assert chunks1[0].source_id != chunks2[0].source_id
    assert chunks1[0].chunk_id != chunks2[0].chunk_id


def test_source_id_after_document_update(tmp_path):
    doc1 = create_md(
        tmp_path,
        "Original content."
    )

    chunks1 = chunk_document(doc1)

    doc2 = create_md(
        tmp_path,
        "Updated content."
    )

    chunks2 = chunk_document(doc2)

    assert doc1.file_hash != doc2.file_hash

    assert chunks1[0].source_id == chunks2[0].source_id

    assert chunks1[0].chunk_id != chunks2[0].chunk_id


# ============================================================
# Стабильность LF и CRLF
# ============================================================

def test_chunk_ids_lf_crlf(tmp_path):
    path = tmp_path / "document.md"

    text = (
        "# Heading\n\n"
        "First paragraph.\n\n"
        "Second paragraph.\n"
    )

    path.write_bytes(
        text.encode("utf-8")
    )

    doc_lf = ingest_file(path)

    path.write_bytes(
        text.replace("\n", "\r\n").encode("utf-8")
    )

    doc_crlf = ingest_file(path)

    assert doc_lf is not None
    assert doc_crlf is not None

    chunks_lf = chunk_document(doc_lf)
    chunks_crlf = chunk_document(doc_crlf)

    assert doc_lf.file_hash == doc_crlf.file_hash

    assert chunks_lf
    assert chunks_lf == chunks_crlf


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
        "API_KEY = test_value"
    ]
)
def test_preserve_significant_text(tmp_path, value):
    doc = create_md(
        tmp_path,
        f"# Technical information\n\n{value}"
    )

    chunks = chunk_document(
        doc,
        chunk_size=400
    )

    assert any(
        value in chunk.text
        for chunk in chunks
    )


# ============================================================
# Отсутствие изменения исходного документа
# ============================================================

def test_document_not_modified(tmp_path):
    doc = create_md(
        tmp_path,
        "# Heading\n\nImportant information."
    )

    original_text = doc.text
    original_hash = doc.file_hash
    original_sections = list(doc.sections)

    chunk_document(
        doc,
        chunk_size=10
    )

    assert doc.text == original_text
    assert doc.file_hash == original_hash
    assert doc.sections == original_sections