"""Клиент для языковой модели через Ollama (локальный сервер).

Согласно отчёту (раздел 1.2) языковая модель используется через API.
В адаптации под локальный офлайн-стек дипломной работы используется
**Ollama** — лёгкий runtime для LLM в формате GGUF. Модель `saiga`
(файнтюн Llama-3 для русского языка, 8B параметров) предварительно
загружена пользователем (``ollama create saiga -f saiga.modelfile``).

Клиент использует только стандартные библиотеки + ``requests`` —
никаких тяжёлых SDK не требуется.

Особенности реализации, важные для CPU-инференса:

* **Streaming.** Запросы идут через ``stream=true`` — клиент получает
  токены по мере генерации и обновляет таймер «последней активности».
  Это устраняет ложные таймауты на больших ответах: пока модель что-то
  пишет, таймаут не срабатывает.
* **keep_alive.** Параметр ``keep_alive`` сообщает Ollama, как долго
  держать модель в RAM после последнего запроса. По умолчанию — 30
  минут; убирает «холодный старт» (выгрузка/перезагрузка ~5 ГБ весов
  с диска).
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Iterable, List


logger = logging.getLogger(__name__)


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


class LLMError(RuntimeError):
    """Любая нештатная ситуация при обращении к LLM."""


class OllamaClient:
    """HTTP-клиент к локальному серверу Ollama (по умолчанию ``http://localhost:11434``).

    Параметры:
        host: базовый URL сервера Ollama;
        model: название модели (как её показывает ``ollama list``);
        timeout: общий таймаут запроса (для не-streaming) либо
            таймаут «между токенами» (для streaming);
        force_json: если ``True``, передавать ``format="json"`` —
            Ollama тогда самостоятельно гарантирует валидный JSON;
        stream: использовать ли потоковый ответ (рекомендуется для
            CPU-инференса, чтобы избежать ложных таймаутов);
        keep_alive: как долго Ollama должна держать модель в памяти
            после запроса. Формат — как в Ollama: ``"30m"``, ``"1h"``,
            ``"-1"`` (бесконечно), ``"0"`` (выгрузить сразу).
    """

    def __init__(
        self,
        *,
        host: str = "http://localhost:11434",
        model: str = "saiga:latest",
        timeout: float = 900.0,
        force_json: bool = True,
        stream: bool = True,
        keep_alive: str = "30m",
        num_ctx: int = 16384,
        num_predict: int = 8192,
    ) -> None:
        self._host = host.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._force_json = force_json
        self._stream = stream
        self._keep_alive = keep_alive
        self._num_ctx = int(num_ctx)
        self._num_predict = int(num_predict)

    @property
    def model(self) -> str:
        return self._model

    @property
    def host(self) -> str:
        return self._host

    def is_available(self) -> bool:
        """Проверка, что сервер Ollama жив и нужная модель присутствует."""
        try:
            import requests  # type: ignore
        except ImportError:
            return False
        try:
            resp = requests.get(f"{self._host}/api/tags", timeout=5.0)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return self._model in models
        except Exception:  # noqa: BLE001
            return False

    def list_models(self) -> List[str]:
        try:
            import requests  # type: ignore
            resp = requests.get(f"{self._host}/api/tags", timeout=5.0)
            resp.raise_for_status()
            return [m.get("name", "") for m in resp.json().get("models", [])]
        except Exception:  # noqa: BLE001
            return []

    def list_models_detailed(self) -> List[dict]:
        """Список моделей с метаданными (имя, размер, дата изменения)."""
        try:
            import requests  # type: ignore
            resp = requests.get(f"{self._host}/api/tags", timeout=5.0)
            resp.raise_for_status()
            items = resp.json().get("models", [])
            out: List[dict] = []
            for m in items:
                size = int(m.get("size") or 0)
                out.append({
                    "name": m.get("name", ""),
                    "size_bytes": size,
                    "modified_at": m.get("modified_at", ""),
                    "family": (m.get("details") or {}).get("family", ""),
                    "parameter_size": (m.get("details") or {}).get("parameter_size", ""),
                    "quantization_level": (m.get("details") or {}).get("quantization_level", ""),
                })
            return out
        except Exception:  # noqa: BLE001
            return []

    def pull(self, name: str, *, on_progress=None) -> dict:
        """Скачать модель из реестра Ollama (синхронно).

        ``on_progress(status_text, ratio)`` — опциональный колбэк,
        получает текущий статус и долю (0.0..1.0).
        Возвращает ``{"ok": bool, "error": str | None}``.
        """
        if not (name or "").strip():
            return {"ok": False, "error": "Пустое имя модели."}
        try:
            import requests  # type: ignore
        except ImportError:
            return {"ok": False, "error": "Пакет requests не установлен."}

        url = f"{self._host}/api/pull"
        try:
            with requests.post(
                url,
                json={"model": name.strip(), "stream": True},
                stream=True,
                timeout=None,  # pull может идти минутами — нет внутреннего таймаута
            ) as resp:
                if resp.status_code != 200:
                    return {"ok": False, "error": f"HTTP {resp.status_code}: {resp.text[:300]}"}
                for raw in resp.iter_lines(decode_unicode=True):
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("error"):
                        return {"ok": False, "error": obj["error"]}
                    status = obj.get("status") or ""
                    total = obj.get("total") or 0
                    completed = obj.get("completed") or 0
                    ratio = (completed / total) if total else 0.0
                    if on_progress:
                        try:
                            on_progress(status, float(ratio))
                        except Exception:  # noqa: BLE001
                            pass
                    if status == "success":
                        return {"ok": True, "error": None}
        except requests.exceptions.ConnectionError as exc:
            return {"ok": False, "error": (
                f"Не удалось подключиться к Ollama по адресу {self._host}. "
                "Убедитесь, что Ollama запущена."
            )}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

        return {"ok": True, "error": None}

    def create_from_gguf(
        self,
        name: str,
        gguf_path: str,
        *,
        template: str | None = None,
        parameters: dict | None = None,
        on_progress=None,
    ) -> dict:
        """Зарегистрировать локальный GGUF-файл как модель Ollama.

        Сама Ollama должна быть запущена на той же машине, что и Flask
        (иначе путь к файлу будет недоступен). Возвращает
        ``{"ok": bool, "error": str | None}``.
        """
        if not (name or "").strip():
            return {"ok": False, "error": "Пустое имя модели."}
        try:
            import requests  # type: ignore
        except ImportError:
            return {"ok": False, "error": "Пакет requests не установлен."}

        modelfile_lines = [f"FROM {gguf_path}"]
        if template:
            modelfile_lines.append(f'TEMPLATE """{template}"""')
        for k, v in (parameters or {}).items():
            modelfile_lines.append(f"PARAMETER {k} {v}")
        modelfile = "\n".join(modelfile_lines) + "\n"

        url = f"{self._host}/api/create"
        try:
            with requests.post(
                url,
                json={"model": name.strip(), "modelfile": modelfile, "stream": True},
                stream=True,
                timeout=None,
            ) as resp:
                if resp.status_code != 200:
                    return {"ok": False, "error": f"HTTP {resp.status_code}: {resp.text[:300]}"}
                for raw in resp.iter_lines(decode_unicode=True):
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("error"):
                        return {"ok": False, "error": obj["error"]}
                    status = obj.get("status") or ""
                    if on_progress:
                        try:
                            on_progress(status, 0.5)
                        except Exception:  # noqa: BLE001
                            pass
                    if status == "success":
                        return {"ok": True, "error": None}
        except requests.exceptions.ConnectionError:
            return {"ok": False, "error": (
                f"Не удалось подключиться к Ollama по адресу {self._host}. "
                "Запустите Ollama (`ollama serve` или приложение в трее)."
            )}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

        return {"ok": True, "error": None}

    def delete(self, name: str) -> dict:
        """Удалить модель из Ollama. Возвращает ``{"ok": bool, "error": ...}``."""
        if not (name or "").strip():
            return {"ok": False, "error": "Пустое имя модели."}
        try:
            import requests  # type: ignore
        except ImportError:
            return {"ok": False, "error": "Пакет requests не установлен."}
        try:
            resp = requests.delete(
                f"{self._host}/api/delete",
                json={"model": name.strip()},
                timeout=60.0,
            )
            if resp.status_code not in (200, 204):
                return {"ok": False, "error": f"HTTP {resp.status_code}: {resp.text[:300]}"}
            return {"ok": True, "error": None}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

    def warmup(self) -> bool:
        """Прогрев модели: посылает короткий запрос, чтобы Ollama загрузила
        веса в память. Используется при первом обращении, чтобы потом
        пользовательский запрос не ждал «холодного старта»."""
        try:
            self.chat(
                [ChatMessage(role="user", content="ping")],
                temperature=0.0,
                _warmup=True,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Warmup failed: %s", exc)
            return False

    def chat(
        self,
        messages: Iterable[ChatMessage],
        *,
        temperature: float = 0.2,
        _warmup: bool = False,
    ) -> str:
        """Отправить диалог в Ollama и вернуть ответ модели как строку."""
        try:
            import requests  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise LLMError("Пакет requests не установлен.") from exc

        messages_list = [{"role": m.role, "content": m.content} for m in messages]
        options: dict = {
            "temperature": float(temperature),
            "num_ctx": self._num_ctx,
            "num_predict": self._num_predict,
        }
        if _warmup:
            options["num_predict"] = 8  # warmup отвечает несколькими токенами
        payload: dict = {
            "model": self._model,
            "messages": messages_list,
            "stream": bool(self._stream),
            "keep_alive": self._keep_alive,
            "options": options,
        }
        if self._force_json and not _warmup:
            payload["format"] = "json"

        url = f"{self._host}/api/chat"
        prompt_chars = sum(len(m["content"]) for m in messages_list)
        logger.info(
            "Ollama chat → model=%s, stream=%s, prompt_chars=%d, temperature=%.2f",
            self._model, self._stream, prompt_chars, temperature,
        )
        started = time.monotonic()

        try:
            if self._stream:
                content = self._chat_streaming(requests, url, payload, started)
            else:
                content = self._chat_blocking(requests, url, payload, started)
        except requests.exceptions.ConnectionError as exc:
            raise LLMError(
                f"Не удалось подключиться к Ollama по адресу {self._host}. "
                "Убедитесь, что Ollama запущена (приложение Ollama в трее "
                "или `ollama serve` в отдельной консоли)."
            ) from exc
        except requests.exceptions.Timeout as exc:
            elapsed = time.monotonic() - started
            raise LLMError(
                f"Ollama не отвечала более {self._timeout:.0f} с подряд "
                f"(прошло {elapsed:.0f} с). Возможно, модель грузится с диска "
                "или генерирует слишком длинный ответ. "
                "Попробуйте уменьшить число вопросов или увеличить OLLAMA_TIMEOUT."
            ) from exc

        elapsed = time.monotonic() - started
        rate = len(content) / elapsed if elapsed > 0 else 0.0
        logger.info(
            "Ollama chat ← %d chars за %.1f с (%.0f симв/с)",
            len(content), elapsed, rate,
        )
        return content

    def _chat_blocking(self, requests, url: str, payload: dict, started: float) -> str:
        resp = requests.post(url, json=payload, timeout=self._timeout)
        self._check_response(resp)
        try:
            data = resp.json()
        except json.JSONDecodeError as exc:
            raise LLMError(f"Ollama вернула невалидный JSON: {resp.text[:300]}") from exc
        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise LLMError(f"Неожиданный формат ответа Ollama: {data!r}")
        return content

    def _chat_streaming(self, requests, url: str, payload: dict, started: float) -> str:
        with requests.post(url, json=payload, stream=True, timeout=self._timeout) as resp:
            self._check_response(resp)

            chunks: list[str] = []
            last_log = started
            done_reason: str | None = None
            eval_count: int | None = None
            prompt_eval_count: int | None = None

            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    obj = json.loads(raw_line)
                except json.JSONDecodeError:
                    logger.debug("Ollama stream: пропускаем невалидную строку %r", raw_line[:200])
                    continue

                if obj.get("error"):
                    raise LLMError(f"Ollama: {obj['error']}")

                msg = obj.get("message") or {}
                piece = msg.get("content")
                if isinstance(piece, str) and piece:
                    chunks.append(piece)

                now = time.monotonic()
                if now - last_log > 10.0:
                    logger.info(
                        "Ollama streaming... %d chars, %.0f с",
                        sum(len(c) for c in chunks), now - started,
                    )
                    last_log = now

                if obj.get("done"):
                    done_reason = obj.get("done_reason")
                    eval_count = obj.get("eval_count")
                    prompt_eval_count = obj.get("prompt_eval_count")
                    break

            if done_reason and done_reason != "stop":
                logger.warning(
                    "Ollama завершила генерацию по причине '%s' "
                    "(prompt_tokens=%s, response_tokens=%s, num_ctx=%d, num_predict=%d). "
                    "Ответ может быть обрезан.",
                    done_reason, prompt_eval_count, eval_count,
                    self._num_ctx, self._num_predict,
                )
            elif eval_count is not None:
                logger.info(
                    "Ollama: prompt_tokens=%s, response_tokens=%s, done_reason=%s",
                    prompt_eval_count, eval_count, done_reason,
                )
            return "".join(chunks)

    def _check_response(self, resp) -> None:
        if resp.status_code == 404:
            raise LLMError(
                f"Модель '{self._model}' не найдена в Ollama. "
                f"Проверьте `ollama list`. Доступные: {', '.join(self.list_models()) or '—'}."
            )
        if not resp.ok:
            text = resp.text[:300] if hasattr(resp, "text") else "<no body>"
            raise LLMError(f"Ollama вернула HTTP {resp.status_code}: {text}")
