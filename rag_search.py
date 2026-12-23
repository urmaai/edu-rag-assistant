"""Поиск по учебным PDF. PDF кладутся в папку data/."""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# multilingual, работает с русским и английским
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DATA_DIR = Path(__file__).parent / "data"

# конец предложения, кроме номеров разделов вида "5."
SENTENCE_END = re.compile(r"(?<=[.!?…])(?<!\d\.)\s+")


@dataclass
class Chunk:
    text: str
    source: str
    page: int


class PDFLoader:

    def load(self, path: Path) -> list[tuple[int, str]]:
        reader = PdfReader(str(path))
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((number, " ".join(text.split())))
        return pages


class TextChunker:
    # v1: фиксированная длина в символах, с перекрытием

    def __init__(self, chunk_size: int = 800, overlap: int = 150):
        if overlap >= chunk_size:
            raise ValueError("overlap должен быть меньше chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str, source: str, page: int) -> list[Chunk]:
        chunks = []
        step = self.chunk_size - self.overlap
        for start in range(0, len(text), step):
            piece = text[start:start + self.chunk_size].strip()
            if piece:
                chunks.append(Chunk(piece, source, page))
            if start + self.chunk_size >= len(text):
                break
        return chunks


class SentenceChunker:
    # v2: фрагменты из целых предложений, перекрытие в overlap_sentences предложений

    def __init__(self, max_chars: int = 800, overlap_sentences: int = 1):
        self.max_chars = max_chars
        self.overlap_sentences = overlap_sentences

    def split(self, text: str, source: str, page: int) -> list[Chunk]:
        sentences = self._sentences(text)
        chunks: list[Chunk] = []
        current: list[str] = []
        for sentence in sentences:
            if current and len(" ".join(current + [sentence])) > self.max_chars:
                chunks.append(Chunk(" ".join(current), source, page))
                current = current[-self.overlap_sentences:] if self.overlap_sentences else []
                if len(" ".join(current + [sentence])) > self.max_chars:
                    current = []
            current.append(sentence)
        if current:
            chunks.append(Chunk(" ".join(current), source, page))
        return chunks

    def _sentences(self, text: str) -> list[str]:
        result = []
        for sentence in SENTENCE_END.split(text):
            sentence = sentence.strip()
            # очень длинные куски (таблицы, код) режем по словам
            while len(sentence) > self.max_chars:
                cut = sentence.rfind(" ", 0, self.max_chars)
                cut = cut if cut > 0 else self.max_chars
                result.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                result.append(sentence)
        return result


class VectorIndex:

    def __init__(self, model_name: str = MODEL_NAME, model: SentenceTransformer | None = None):
        if model is None:
            print("Загружаю модель эмбеддингов (первый раз скачивается ~470 МБ)...")
            model = SentenceTransformer(model_name)
        self.model = model
        self.embeddings: np.ndarray | None = None
        self.chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Нет фрагментов для индексации")
        self.chunks = chunks
        self.embeddings = self._encode([c.text for c in chunks])

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        query_vec = self._encode([query])[0]
        # векторы нормированы, поэтому dot product = cosine similarity
        scores = self.embeddings @ query_vec
        top_ids = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top_ids]

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=len(texts) > 20
        )
        return np.asarray(vectors, dtype="float32")


def build_chunks(folder: Path, chunker=None) -> list[Chunk]:
    loader = PDFLoader()
    chunker = chunker or SentenceChunker()
    chunks: list[Chunk] = []
    for pdf in sorted(folder.glob("*.pdf")):
        pages = loader.load(pdf)
        before = len(chunks)
        for page_number, text in pages:
            chunks.extend(chunker.split(text, pdf.name, page_number))
        print(f"{pdf.name}: страниц с текстом {len(pages)}, фрагментов {len(chunks) - before}")
    return chunks


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if not any(DATA_DIR.glob("*.pdf")):
        print(f"Положите хотя бы один PDF в папку {DATA_DIR} и запустите снова.")
        return

    chunks = build_chunks(DATA_DIR)
    if not chunks:
        print("Текст не извлёкся. Возможно, PDF отсканирован.")
        return

    index = VectorIndex()
    index.build(chunks)
    print(f"\nГотово: проиндексировано {len(chunks)} фрагментов.")

    while True:
        query = input("\nВаш вопрос (пустая строка для выхода): ").strip()
        if not query:
            break
        for rank, (chunk, score) in enumerate(index.search(query), start=1):
            preview = chunk.text[:400] + ("..." if len(chunk.text) > 400 else "")
            print(f"\n[{rank}] {chunk.source}, стр. {chunk.page} (сходство {score:.2f})")
            print(preview)


if __name__ == "__main__":
    main()
