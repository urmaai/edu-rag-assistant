"""Генерация ответа: LLM отвечает на вопрос, опираясь на найденные фрагменты (RAG)."""
import torch
from transformers import pipeline

from rag_search import Chunk, VectorIndex

# Небольшая открытая модель с хорошим русским; помещается на бесплатный GPU в Colab
LLM_NAME = "Qwen/Qwen2.5-3B-Instruct"

SYSTEM_PROMPT = (
    "Ты помощник студента. Отвечай на вопрос только по приведённым фрагментам "
    "учебных материалов. Пиши по-русски, коротко и понятно, 2–5 предложений. "
    "После ответа укажи источники в формате [файл, стр. N]. "
    "Если во фрагментах нет ответа, так и скажи: «В материалах нет ответа на этот вопрос». "
    "Ничего не придумывай."
)


class AnswerGenerator:
    """Обёртка над языковой моделью Hugging Face."""

    def __init__(self, model_name: str = LLM_NAME):
        if not torch.cuda.is_available():
            print("Внимание: GPU не найден, ответы будут генерироваться очень медленно.")
        print(f"Загружаю языковую модель {model_name} (первый раз ~6 ГБ, несколько минут)...")
        self.pipe = pipeline("text-generation", model=model_name, dtype="auto", device_map="auto")

    def generate(self, question: str, chunks: list[Chunk], max_new_tokens: int = 300) -> str:
        context = "\n\n".join(
            f"[{c.source}, стр. {c.page}]\n{c.text}" for c in chunks
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Фрагменты:\n{context}\n\nВопрос: {question}"},
        ]
        output = self.pipe(messages, max_new_tokens=max_new_tokens, do_sample=False)
        return output[0]["generated_text"][-1]["content"].strip()


class RAGAssistant:
    """Поиск + генерация: находит фрагменты и просит LLM ответить по ним."""

    def __init__(self, index: VectorIndex, generator: AnswerGenerator, k: int = 3):
        self.index = index
        self.generator = generator
        self.k = k

    def ask(self, question: str) -> tuple[str, list[tuple[Chunk, float]]]:
        found = self.index.search(question, k=self.k)
        answer = self.generator.generate(question, [chunk for chunk, _ in found])
        return answer, found
