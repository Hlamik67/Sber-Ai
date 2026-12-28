"""Автоматизированные тесты конфигурации проекта."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import config


# --- Пути ---


def test_base_dir():
    expected = Path(config.__file__).resolve().parent.parent

    assert config.BASE_DIR == expected
    assert config.BASE_DIR.is_absolute()
    assert config.BASE_DIR.is_dir()


def test_data_dir():
    assert config.DATA_DIR == config.BASE_DIR / "data" / "raw"
    assert config.DATA_DIR.is_dir()


@pytest.mark.parametrize(
    "relative_path",
    [
        "src",
        "data/raw",
        "report",
        "app.py",
        "requirements.txt",
        "Dockerfile",
        "docker-compose.yml",
        "pytest.ini",
    ],
)
def test_required_project_paths(relative_path):
    assert (config.BASE_DIR / relative_path).exists()


# --- Поддерживаемые форматы ---


def test_supported_extensions():
    assert config.SUPPORTED_EXTENSIONS == {
        ".md",
        ".pdf",
        ".docx",
    }


# --- Кодировка ---


def test_text_encoding():
    assert config.TEXT_ENCODING == "utf-8"

    text = "Проверка кодировки"

    assert text.encode(config.TEXT_ENCODING).decode(
        config.TEXT_ENCODING
    ) == text


# --- OCR ---


def test_ocr_min_chars():
    assert config.OCR_MIN_CHARS == 50


def test_ocr_languages():
    assert config.OCR_LANGS == "rus+eng"


# --- PDF ---


def test_header_footer_lines():
    assert config.HEADER_FOOTER_LINES == 2


def test_header_footer_threshold():
    assert config.HEADER_FOOTER_THRESHOLD == pytest.approx(0.7)


def test_column_split_ratio():
    assert config.COLUMN_SPLIT_RATIO == pytest.approx(0.5)


def test_pdf_heading_size_factor():
    assert config.PDF_HEADING_SIZE_FACTOR == pytest.approx(1.15)


# --- Ограничения ---


def test_max_file_size():
    assert config.MAX_FILE_SIZE_MB == 50


# --- Elasticsearch ---


def test_es_index_name():
    assert config.ES_INDEX_NAME == "documents"


@pytest.mark.parametrize(
    "env_host, expected",
    [
        (None, "http://localhost:9200"),
        (
            "http://elasticsearch:9200",
            "http://elasticsearch:9200",
        ),
        (
            "http://127.0.0.1:9201",
            "http://127.0.0.1:9201",
        ),
    ],
)
def test_es_host_configuration(env_host, expected):
    env = os.environ.copy()

    if env_host is None:
        env.pop("ES_HOST", None)
    else:
        env["ES_HOST"] = env_host

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import config; print(config.ES_HOST)",
        ],
        cwd=config.BASE_DIR / "src",
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )

    assert result.stdout.strip() == expected


# --- Chunking ---


def test_chunk_size():
    assert config.CHUNK_SIZE == 400


def test_chunk_overlap():
    assert config.CHUNK_OVERLAP == 0


def test_chunk_parameters_compatibility():
    assert config.CHUNK_SIZE > 0
    assert 0 <= config.CHUNK_OVERLAP < config.CHUNK_SIZE