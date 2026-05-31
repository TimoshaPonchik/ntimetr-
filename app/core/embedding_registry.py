"""Реестр эмбеддинг-моделей.

Объединяет:
1. «встроенные» профили из ``app.config.EMBEDDING_PROFILES``
   (multilingual, user-bge — то, что было в проекте до правок);
2. модели, найденные в каталоге ``models/embeddings/<name>/``
   (динамически добавленные пользователем через веб-интерфейс).

Каждая модель:
* имеет уникальный ключ (используется в URL и как имя коллекции
  ChromaDB);
* указывает путь к папке с ``model.onnx`` + ``tokenizer.json``;
* при сохранении в Chroma всегда пишется в **отдельную коллекцию**,
  чтобы вектора с несовместимым семантическим пространством не
  смешивались. Старые коллекции при смене активного профиля
  сохраняются — переключение между ними мгновенное.

«Активный» профиль хранится:
* по умолчанию — в переменной окружения ``EMBEDDING_PROFILE`` (как
  раньше);
* при ручном переключении из UI — в JSON-файле
  ``data/runtime.json`` (раздел ``embedding_profile``). Файл
  перекрывает значение из окружения.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional


logger = logging.getLogger(__name__)


_KEY_RE = re.compile(r"^[a-z0-9_\-]+$")
_RUNTIME_FILE_NAME = "runtime.json"

_LOCK = threading.RLock()


@dataclass
class EmbeddingProfile:
    key: str
    label: str
    path: str
    collection: str
    builtin: bool = False
    available: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _normalise_key(name: str) -> str:
    """Привести имя папки/архива к допустимому ключу профиля."""
    name = (name or "").strip().lower()
    name = re.sub(r"\.zip$", "", name)
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    return name or "model"


def is_valid_model_dir(path: str | Path) -> bool:
    """Проверить, что в папке есть всё нужное для ONNX-эмбеддера.

    Минимум: один ``*.onnx`` весом ≥ 5 МБ и ``tokenizer.json``.
    Файлы ищутся как в корне папки, так и в подпапке ``onnx/``
    (так распакованы официальные релизы HuggingFace).
    """
    if not path:
        return False
    p = Path(path)
    if not p.exists() or not p.is_dir():
        return False
    if not _find_tokenizer(p):
        return False
    return _find_onnx(p) is not None


def _find_tokenizer(root: Path) -> Optional[Path]:
    for candidate in (root, root / "onnx"):
        f = candidate / "tokenizer.json"
        if f.exists():
            return f
    return None


def _find_onnx(root: Path) -> Optional[Path]:
    min_bytes = 5 * 1024 * 1024
    candidates: list[Path] = []
    for search_root in (root, root / "onnx"):
        if not search_root.exists():
            continue
        for f in sorted(search_root.glob("*.onnx")):
            if f.is_file() and f.stat().st_size >= min_bytes:
                candidates.append(f)
    return candidates[0] if candidates else None


def resolve_usable_path(path: str | Path) -> Path:
    """Если ONNX-файл лежит в подпапке onnx/ — вернуть её корень.

    Эмбеддер ожидает, что ``tokenizer.json`` и ``*.onnx`` лежат в
    одной папке (это стандартный layout для HF). Если внутри
    распакованного архива всё уехало в ``onnx/``, возвращаем
    именно её — иначе путь к корню.
    """
    p = Path(path)
    if (p / "onnx" / "tokenizer.json").exists() and (p / "onnx").exists():
        for f in (p / "onnx").glob("*.onnx"):
            if f.stat().st_size >= 5 * 1024 * 1024:
                return p / "onnx"
    return p


class EmbeddingRegistry:
    """Источник правды по доступным эмбеддинг-моделям."""

    def __init__(
        self,
        *,
        builtin: dict[str, dict[str, str]],
        external_root: str | Path,
        runtime_dir: str | Path,
        default_profile: str,
    ) -> None:
        self._builtin = dict(builtin)
        self._external_root = Path(external_root)
        self._runtime_dir = Path(runtime_dir)
        self._runtime_file = self._runtime_dir / _RUNTIME_FILE_NAME
        self._default = default_profile

    # ─── Хранение «активного» профиля ────────────────────────────
    def _read_runtime(self) -> dict:
        try:
            return json.loads(self._runtime_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def _write_runtime(self, data: dict) -> None:
        self._runtime_dir.mkdir(parents=True, exist_ok=True)
        self._runtime_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_active_key(self) -> str:
        """Активный профиль с учётом runtime-переключения из UI."""
        with _LOCK:
            data = self._read_runtime()
            key = (data.get("embedding_profile") or "").strip()
            if key and key in self.all_profiles_dict():
                return key
        return self._default

    def set_active_key(self, key: str) -> EmbeddingProfile:
        with _LOCK:
            profiles = self.all_profiles_dict()
            if key not in profiles:
                raise KeyError(f"Профиль не найден: {key}")
            profile = profiles[key]
            if not profile.available:
                raise ValueError(
                    f"Профиль «{key}» недоступен: "
                    f"нет model.onnx / tokenizer.json в {profile.path}"
                )
            data = self._read_runtime()
            data["embedding_profile"] = key
            self._write_runtime(data)
            logger.info("Активный профиль эмбеддингов переключён: %s", key)
            return profile

    # ─── Перечисление профилей ──────────────────────────────────
    def list_profiles(self) -> list[EmbeddingProfile]:
        profiles: list[EmbeddingProfile] = []
        for key, meta in self._builtin.items():
            profiles.append(self._build_profile(key, meta, builtin=True))

        if self._external_root.exists():
            for sub in sorted(self._external_root.iterdir()):
                if not sub.is_dir():
                    continue
                key = _normalise_key(sub.name)
                if key in self._builtin:
                    continue  # встроенный профиль с тем же именем приоритетнее
                meta = self._load_external_meta(sub, key)
                profiles.append(self._build_profile(key, meta, builtin=False))

        return profiles

    def all_profiles_dict(self) -> dict[str, EmbeddingProfile]:
        return {p.key: p for p in self.list_profiles()}

    def get(self, key: str) -> Optional[EmbeddingProfile]:
        return self.all_profiles_dict().get(key)

    def active(self) -> Optional[EmbeddingProfile]:
        return self.get(self.get_active_key())

    # ─── Установка новой модели из ZIP ───────────────────────────
    def install_zip(self, zip_path: str | Path, *, suggested_name: str = "") -> EmbeddingProfile:
        """Распаковать ZIP-архив с моделью в ``models/embeddings/<key>/``.

        Поддерживается layout с вложенной верхней папкой (как делает
        стандартный архиватор Windows): архив c одной верхней папкой
        ``my-model/`` распакуется в ``models/embeddings/my-model/``.
        """
        import shutil
        import zipfile

        zip_path = Path(zip_path)
        if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
            raise ValueError("Файл не является ZIP-архивом или не найден.")

        # Базовый ключ — из имени файла или подсказки.
        base_name = suggested_name or zip_path.stem
        key = _normalise_key(base_name)
        if not _KEY_RE.match(key):
            raise ValueError(f"Не удалось построить корректный ключ из «{base_name}».")
        if key in self._builtin:
            raise ValueError(
                f"Имя «{key}» зарезервировано для встроенного профиля. "
                "Переименуйте архив (например, добавьте суффикс)."
            )

        target = self._external_root / key
        if target.exists():
            raise ValueError(
                f"Модель с ключом «{key}» уже установлена ({target}). "
                "Удалите её или переименуйте архив."
            )

        self._external_root.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(target.name + "__staging")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)

        try:
            with zipfile.ZipFile(zip_path) as zf:
                _safe_extract(zf, staging)

            # Если внутри одна верхняя папка — «выпрямляем» её.
            root = staging
            entries = [e for e in staging.iterdir()]
            if len(entries) == 1 and entries[0].is_dir():
                root = entries[0]

            if not is_valid_model_dir(root):
                raise ValueError(
                    "В архиве не найдено пары «*.onnx (≥5 МБ) + tokenizer.json». "
                    "Проверьте содержимое: внутри должен быть model.onnx и "
                    "tokenizer.json (можно в подпапке onnx/)."
                )

            # Перемещаем итоговый каталог на финальное место.
            usable = resolve_usable_path(root)
            target.mkdir(parents=True, exist_ok=False)
            for child in root.iterdir():
                shutil.move(str(child), str(target / child.name))
        except Exception:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            raise
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

        meta = self._load_external_meta(target, key)
        profile = self._build_profile(key, meta, builtin=False)
        logger.info("Установлена новая модель эмбеддингов: %s → %s",
                    key, profile.path)
        return profile

    def remove_profile(self, key: str) -> None:
        """Удалить внешний профиль (только из ``models/embeddings``)."""
        with _LOCK:
            if key in self._builtin:
                raise ValueError(
                    "Встроенные профили нельзя удалить через интерфейс."
                )
            target = self._external_root / key
            if not target.exists():
                raise FileNotFoundError(f"Профиль «{key}» не найден.")
            import shutil
            shutil.rmtree(target)
            data = self._read_runtime()
            if data.get("embedding_profile") == key:
                data.pop("embedding_profile", None)
                self._write_runtime(data)
            logger.info("Профиль «%s» удалён", key)

    # ─── Вспомогательное ────────────────────────────────────────
    def _load_external_meta(self, path: Path, key: str) -> dict[str, str]:
        meta_file = path / "meta.json"
        label = key
        if meta_file.exists():
            try:
                payload = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    label = str(payload.get("label") or key)
            except (ValueError, OSError):
                pass
        return {
            "label": label,
            "path": str(resolve_usable_path(path)),
            "collection": f"documents_{key}",
        }

    def _build_profile(
        self, key: str, meta: dict[str, str], *, builtin: bool
    ) -> EmbeddingProfile:
        path = meta.get("path", "")
        return EmbeddingProfile(
            key=key,
            label=meta.get("label", key),
            path=path,
            collection=meta.get("collection", f"documents_{key}"),
            builtin=builtin,
            available=is_valid_model_dir(path),
        )


def _safe_extract(zf, target: Path) -> None:
    """Безопасная распаковка с защитой от path traversal."""
    target = target.resolve()
    for member in zf.namelist():
        member_path = (target / member).resolve()
        if not str(member_path).startswith(str(target)):
            raise ValueError(f"Подозрительный путь в архиве: {member}")
    zf.extractall(target)
