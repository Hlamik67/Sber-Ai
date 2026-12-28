"""Нарезка документа на куски (чанки)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional

from ingest import Document
from config import CHUNK_SIZE
from pathlib import Path
import config

@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    file_name: str
    text: str
    section_path: list[str]
    page_number: Optional[int]
    start_char: int
    end_char: int
    source_id: str = ""


def chunk_document(
    doc: Document,
    chunk_size: int = CHUNK_SIZE,
) -> list[Chunk]:
    """Разбить документ с учётом страниц и разделов."""
    chunks: list[Chunk] = []
    global_char_offset = 0

    if chunk_size <= 0:
        raise ValueError(
            "Размер чанка должен быть положительным"
        )

    if doc.pages:
        current_stack = []

        for page in doc.pages:
            page_text = _clean_text(page.text)

            if not page_text.strip():
                continue

            page_chunks, current_stack = (
                _split_pdf_page_by_sections(
                    text=page_text,
                    doc=doc,
                    chunk_size=chunk_size,
                    page_number=page.page_number,
                    page_section_path=page.section_path,
                    start_offset=global_char_offset,
                    current_stack=current_stack
                )
            )

            chunks.extend(page_chunks)

            global_char_offset += len(page_text) + 2

    else:
        clean_text = _clean_text(doc.text)

        chunks = _split_by_sections(
            clean_text,
            doc,
            chunk_size
        )

    return chunks


def _split_pdf_page_by_sections(
    text: str,
    doc: Document,
    chunk_size: int,
    page_number: int,
    page_section_path: list[str],
    start_offset: int,
    current_stack: list[tuple[int, str]]
) -> tuple[list[Chunk], list[tuple[int, str]]]:
    """Разбить страницу PDF по внутренним разделам."""
    chunks = []
    header_positions = []

    # 1. Выбираем заголовки текущей страницы
    page_sections = [
        section
        for section in doc.sections
        if section.page_number == page_number
    ]

    # 2. Определяем позиции заголовков
    search_start = 0

    for section in page_sections:
        pattern = re.compile(
            r"^"
            + re.escape(section.title.strip())
            + r"[ \t]*$",
            re.MULTILINE
        )

        match = pattern.search(
            text,
            search_start
        )

        if match:
            header_positions.append(
                (
                    match.start(),
                    section.level,
                    section.title
                )
            )

            search_start = match.end()

    # 3. Восстанавливаем путь раздела,
    # если он ещё не был определён
    if not current_stack and page_section_path:
        current_stack = [
            (level, title)
            for level, title in enumerate(
                page_section_path,
                start=1
            )
        ]

    # 4. Страница без новых заголовков
    if not header_positions:
        section_path = [
            title for _, title in current_stack
        ]

        if not section_path:
            section_path = page_section_path

        chunks = _split_by_chars(
            text=text,
            chunk_size=chunk_size,
            doc=doc,
            section_path=section_path,
            page_number=page_number,
            start_offset=start_offset
        )

        return chunks, current_stack

    # 5. Сохраняем текст перед первым заголовком
    first_header_pos = header_positions[0][0]

    if first_header_pos > 0:
        intro_text = text[:first_header_pos]

        chunks.extend(
            _split_by_chars(
                text=intro_text,
                chunk_size=chunk_size,
                doc=doc,
                section_path=[
                    title
                    for _, title in current_stack
                ],
                page_number=page_number,
                start_offset=start_offset
            )
        )

    # 6. Нарезаем каждый раздел отдельно
    for i, (pos, level, title) in enumerate(
        header_positions
    ):
        current_stack = [
            (saved_level, saved_title)
            for saved_level, saved_title
            in current_stack
            if saved_level < level
        ]

        current_stack.append(
            (level, title)
        )

        end = (
            header_positions[i + 1][0]
            if i + 1 < len(header_positions)
            else len(text)
        )

        section_text = text[pos:end]

        section_path = [
            saved_title
            for _, saved_title in current_stack
        ]

        chunks.extend(
            _split_by_chars(
                text=section_text,
                chunk_size=chunk_size,
                doc=doc,
                section_path=section_path,
                page_number=page_number,
                start_offset=start_offset + pos
            )
        )

    return chunks, current_stack


def _split_by_sections(
    text: str,
    doc: Document,
    chunk_size: int
) -> list[Chunk]:
    """Разбивает текст по разделам с сохранением всего содержимого."""
    chunks = []
    header_positions = []
    # 1. Поиск заголовков Markdown
    if doc.file_type == "md":
        current_pos = 0
        for line in text.splitlines(keepends=True):
            match = re.match(
                r"^\s*(#{1,6})\s+(.+?)\s*$",
                line
            )
            if match:
                level = len(match.group(1))
                title = match.group(2).rstrip("#").strip()
                if title:
                    header_positions.append(
                        (current_pos, level, title)
                    )
            current_pos += len(line)
    # 2. Поиск заголовков DOCX
    else:
        search_start = 0
        for sec in doc.sections:
            pattern = re.compile(
                r"^" + re.escape(sec.title.strip()) + r"[ \t]*$",
                re.MULTILINE
            )
            match = pattern.search(text, search_start)
            if match:
                header_positions.append(
                    (match.start(), sec.level, sec.title)
                )
                search_start = match.end()
    # 3. Документ без заголовков
    if not header_positions:
        return _split_by_chars(
            text,
            chunk_size,
            doc,
            [],
            None,
            0
        )
    # 4. Сохранение текста до первого заголовка
    first_header_pos = header_positions[0][0]
    if first_header_pos > 0:
        intro_text = text[:first_header_pos]
        chunks.extend(
            _split_by_chars(
                intro_text,
                chunk_size,
                doc,
                [],
                None,
                0
            )
        )
    # 5. Формирование разделов
    current_stack = []
    for i, (pos, level, title) in enumerate(header_positions):
        current_stack = [
            (saved_level, saved_title)
            for saved_level, saved_title in current_stack
            if saved_level < level
        ]
        current_stack.append((level, title))
        start = pos
        end = (
            header_positions[i + 1][0]
            if i + 1 < len(header_positions)
            else len(text)
        )
        section_text = text[start:end]
        section_path = [
            saved_title
            for _, saved_title in current_stack
        ]
        # 6. Нарезка текста раздела
        chunks.extend(
            _split_by_chars(
                section_text,
                chunk_size,
                doc,
                section_path,
                None,
                start
            )
        )

    return chunks


def _split_by_chars(
    text: str,
    chunk_size: int,
    doc: Document,
    section_path: list[str],
    page_number: Optional[int],
    start_offset: int
) -> list[Chunk]:
    """Режет текст по размеру без перекрытия и потери содержимого."""
    if chunk_size <= 0:
        raise ValueError("Размер чанка должен быть положительным")
    source_id = _generate_source_id(doc)
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Ищем подходящую границу разбиения
        if end < text_len:
            lookback_start = max(start, end - 300)
            chunk_str = text[lookback_start:end]
            cut_idx = max(
                chunk_str.rfind('. '),
                chunk_str.rfind('.\n'),
                chunk_str.rfind('\n\n')
            )
            if cut_idx != -1:
                end = lookback_start + cut_idx + 1
            else:
                space_idx = chunk_str.rfind(' ')
                if space_idx != -1:
                    candidate = lookback_start + space_idx
                    if candidate > start:
                        end = candidate

        # Защита от отсутствия продвижения
        if end <= start:
            end = min(start + chunk_size, text_len)
        raw_text = text[start:end]
        chunk_text = raw_text.strip()

        # Сохраняем все непустые фрагменты
        if chunk_text:
            actual_start = start + len(raw_text) - len(raw_text.lstrip())
            actual_end = start + len(raw_text.rstrip())
            chunk_id = _generate_chunk_id(
                doc.file_hash,
                chunk_text,
                start_offset + actual_start,
                source_id
            )
            chunks.append(Chunk(
                chunk_id=chunk_id,
                document_id=doc.file_hash,
                file_name=doc.file_name,
                text=chunk_text,
                section_path=section_path,
                page_number=page_number,
                start_char=start_offset + actual_start,
                end_char=start_offset + actual_end,
                source_id=source_id
            ))

        # Следующий фрагмент начинается там,
        # где закончился предыдущий
        start = end

    return chunks


def _clean_text(text: str) -> str:
    """Минимальная очистка с сохранением полезного текста."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(
        r"<!--.*?-->",
        "",
        text,
        flags=re.DOTALL
    )
    return text


def _generate_source_id(doc: Document) -> str:
    """Стабильный идентификатор источника документа."""
    if doc.source_id:
        return doc.source_id
    path = Path(doc.file_path).resolve()
    try:
        relative_path = path.relative_to(config.BASE_DIR.resolve())
        source = relative_path.as_posix()
    except ValueError:
        source = path.as_posix()
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _generate_chunk_id(file_hash: str, text: str, position: int, source_id: str) -> str:
    """Стабильный идентификатор чанка с учётом источника."""
    raw_id = f"{source_id}:{file_hash}:{position}:{text}"
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]

