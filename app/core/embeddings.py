"""Получение векторных представлений через локальную ONNX-модель.

Поддерживается несколько семейств моделей с разными требованиями к
формату входа:

* ``intfloat/multilingual-e5-large`` и другие модели семейства E5 —
  к запросам и пассажам добавляются разные префиксы (``query: ...``,
  ``passage: ...``). Это официальная рекомендация авторов модели; без
  префиксов качество retrieval заметно падает.
* ``BAAI/bge-m3`` / ``deepvk/USER-bge-m3`` и прочие модели семейства
  BGE-M3 — обучены на «голом» тексте: для пассажей и запросов
  ожидается ввод без каких-либо префиксов. Добавление E5-стиля к
  такому энкодеру смещает все векторы и существенно ухудшает поиск.
* Прочие модели — по умолчанию используется «без префиксов»;
  поведение можно переопределить явным параметром ``prefix_style``.

Стиль определяется автоматически по имени папки модели (например,
``multilingual``/``e5`` → ``e5``, ``bge``/``user-bge`` → ``bge``).
Это поведение позволяет добавлять новые профили эмбеддингов через
веб-интерфейс без правок кода — достаточно отразить семейство
модели в имени директории.

Реализация делает то же, что ``sentence-transformers`` под капотом:

1. Токенизация через ``tokenizers.Tokenizer`` (загружается из
   ``tokenizer.json``).
2. Прогон через ONNX Runtime (CPU-провайдер).
3. Mean-pooling по token embeddings с учётом attention mask.
4. L2-нормализация — после неё косинусное сходство сводится к
   скалярному произведению.

Всё работает офлайн, не требует ``torch`` / ``sentence-transformers``.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence


logger = logging.getLogger(__name__)


_LOCK = threading.Lock()
_MODELS: dict[str, "OnnxEmbedder"] = {}

# Файлы ONNX-моделей перебираются по приоритету: сначала самые
# «честные» FP-варианты, в конце — квантизованные (меньше точность).
_PREFERRED_ONNX_FILES = (
    "model.onnx",
    "model_O4.onnx",
    "model_qint8_avx512_vnni.onnx",
    "model_quantized.onnx",
    "model_int8.onnx",
)

# Порог в байтах: ONNX-«заглушки» со ссылками на external data весят
# единицы килобайт. Реальные веса — десятки/сотни мегабайт.
_MIN_ONNX_BYTES = 5 * 1024 * 1024  # 5 MB


@dataclass
class _Loaded:
    session: object  # onnxruntime.InferenceSession
    tokenizer: object  # tokenizers.Tokenizer
    input_names: tuple[str, ...]
    has_token_type_ids: bool
    max_length: int


class OnnxEmbedder:
    """Высокоуровневая обёртка над ONNX-моделью эмбеддингов."""

    def __init__(self, model_path: str | Path, *, max_length: int = 512) -> None:
        self._model_path = Path(model_path)
        self._max_length = max_length
        self._loaded: _Loaded | None = None

    @property
    def model_dir(self) -> Path:
        return self._model_path

    def _load(self) -> _Loaded:
        if self._loaded is not None:
            return self._loaded

        try:
            import onnxruntime as ort  # type: ignore
            from tokenizers import Tokenizer  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Для локальных эмбеддингов нужны пакеты onnxruntime и tokenizers. "
                "Установите: pip install onnxruntime tokenizers"
            ) from exc

        if not self._model_path.exists():
            raise FileNotFoundError(
                f"Папка с моделью эмбеддингов не найдена: {self._model_path}"
            )

        tokenizer_file = self._model_path / "tokenizer.json"
        if not tokenizer_file.exists():
            raise FileNotFoundError(
                f"Не найден tokenizer.json в папке: {self._model_path}"
            )

        onnx_file = self._select_onnx_file()
        logger.info("Загружаем ONNX-модель эмбеддингов: %s", onnx_file)

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 0  # пусть ORT сам решает

        session = ort.InferenceSession(
            str(onnx_file),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        input_names = tuple(inp.name for inp in session.get_inputs())
        has_token_type_ids = "token_type_ids" in input_names

        tokenizer = Tokenizer.from_file(str(tokenizer_file))
        tokenizer.enable_truncation(max_length=self._max_length)
        tokenizer.enable_padding(length=None)  # padding до max в батче

        self._loaded = _Loaded(
            session=session,
            tokenizer=tokenizer,
            input_names=input_names,
            has_token_type_ids=has_token_type_ids,
            max_length=self._max_length,
        )
        return self._loaded

    def _select_onnx_file(self) -> Path:
        candidates: list[Path] = []
        for name in _PREFERRED_ONNX_FILES:
            p = self._model_path / name
            if p.exists() and p.stat().st_size >= _MIN_ONNX_BYTES:
                candidates.append(p)
        if candidates:
            return candidates[0]

        # Фоллбэк: любой *.onnx файл достаточного размера
        for p in sorted(self._model_path.glob("*.onnx")):
            if p.stat().st_size >= _MIN_ONNX_BYTES:
                return p

        raise FileNotFoundError(
            f"В папке {self._model_path} нет ONNX-файлов с реальными весами "
            f"(размер ≥ {_MIN_ONNX_BYTES // (1024 * 1024)} МБ)."
        )

    def encode(self, texts: Sequence[str], *, batch_size: int = 16) -> List[List[float]]:
        if not texts:
            return []
        loaded = self._load()
        results: List[List[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            results.extend(self._encode_batch(loaded, batch))
        return results

    @staticmethod
    def _encode_batch(loaded: _Loaded, batch: List[str]) -> List[List[float]]:
        import numpy as np  # type: ignore

        encodings = loaded.tokenizer.encode_batch(batch)

        max_len = max(len(e.ids) for e in encodings)
        input_ids = np.array(
            [e.ids + [1] * (max_len - len(e.ids)) for e in encodings],  # 1 = <pad> для XLM-R
            dtype=np.int64,
        )
        attention_mask = np.array(
            [e.attention_mask + [0] * (max_len - len(e.attention_mask)) for e in encodings],
            dtype=np.int64,
        )

        feed: dict = {"input_ids": input_ids, "attention_mask": attention_mask}
        if loaded.has_token_type_ids:
            feed["token_type_ids"] = np.zeros_like(input_ids)
        feed = {name: feed[name] for name in loaded.input_names if name in feed}

        outputs = loaded.session.run(None, feed)
        token_embeddings = outputs[0]  # (B, L, H)

        mask = attention_mask.astype(np.float32)[:, :, None]
        summed = (token_embeddings * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        sentence_embeddings = summed / counts

        norms = np.linalg.norm(sentence_embeddings, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-12, a_max=None)
        normalized = sentence_embeddings / norms

        return normalized.astype(np.float32).tolist()


def _get_embedder(model_path: str | Path) -> OnnxEmbedder:
    key = str(Path(model_path).resolve())
    if key in _MODELS:
        return _MODELS[key]
    with _LOCK:
        if key not in _MODELS:
            _MODELS[key] = OnnxEmbedder(model_path)
    return _MODELS[key]


# Допустимые значения параметра ``prefix_style``.
# ``e5``  — добавлять ``query:`` / ``passage:`` (модели семейства E5);
# ``bge`` — передавать «голый» текст (BGE-M3 и его адаптации);
# ``none``— то же, что ``bge``: просто без префиксов.
_KNOWN_STYLES = {"e5", "bge", "none"}


def _detect_prefix_style(model_path: str | Path) -> str:
    """Определить ожидаемый формат входа модели по имени её папки.

    Возвращает ``e5``, если в имени каталога встречается ``e5`` или
    оно совпадает с историческим именем ``multilingual`` (по умолчанию
    в проекте — multilingual-e5-large); ``bge`` — если в имени есть
    подстрока ``bge``; иначе ``none``.
    """
    name = Path(str(model_path)).name.lower()
    if "bge" in name:
        return "bge"
    if "e5" in name or name == "multilingual":
        return "e5"
    return "none"


def _resolve_style(model_path: str | Path, prefix_style: str | None) -> str:
    if prefix_style:
        style = prefix_style.strip().lower()
        if style in _KNOWN_STYLES:
            return style
        logger.warning(
            "Неизвестный prefix_style=%r, переключаюсь на автодетекцию.",
            prefix_style,
        )
    return _detect_prefix_style(model_path)


def encode_passages(
    texts: Sequence[str],
    *,
    model_path: str | Path,
    batch_size: int = 16,
    prefix_style: str | None = None,
) -> List[List[float]]:
    """Эмбеддинги для индексируемых фрагментов документов.

    ``prefix_style`` задаёт стиль форматирования входа модели
    (см. модуль docstring). По умолчанию определяется автоматически по
    имени папки модели.
    """
    if not texts:
        return []
    embedder = _get_embedder(model_path)
    style = _resolve_style(model_path, prefix_style)
    if style == "e5":
        prepared = [f"passage: {t}" for t in texts]
    else:
        prepared = list(texts)
    return embedder.encode(prepared, batch_size=batch_size)


def encode_query(
    text: str,
    *,
    model_path: str | Path,
    prefix_style: str | None = None,
) -> List[float]:
    """Эмбеддинг пользовательского запроса (темы теста).

    См. ``encode_passages`` относительно параметра ``prefix_style``.
    """
    embedder = _get_embedder(model_path)
    style = _resolve_style(model_path, prefix_style)
    if style == "e5":
        prepared = [f"query: {text}"]
    else:
        prepared = [text]
    vectors = embedder.encode(prepared, batch_size=1)
    return vectors[0]


def get_embedding_dim(model_path: str | Path) -> int:
    """Размерность эмбеддингов модели (определяется через прогон одной строки)."""
    vec = encode_query("dim probe", model_path=model_path)
    return len(vec)
