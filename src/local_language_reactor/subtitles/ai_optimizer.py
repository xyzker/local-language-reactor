"""LLM proofreading/optimization of locally generated Whisper subtitles.

Whisper produces the initial timed transcript locally.  Afterwards the app can
optionally ask an OpenAI-compatible chat endpoint to correct misheard words,
homophones, names, punctuation and other ASR errors using the media title,
metadata (artist/album) and neighboring lines as context.

Only OpenCode Go is supported for now, with ``deepseek-v4.1-flash`` as the
default model.  The HTTP request follows the same shape as dual-sub-replay's
OpenAI chat client: ``POST <baseUrl>/chat/completions`` with a Bearer key,
the app's User-Agent, and a stable ``x-opencode-session`` header (OpenCode Go
refuses chat requests without it).
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse

import httpx

from local_language_reactor import __version__
from local_language_reactor.subtitles.models import SubtitleCue

OPENCODE_GO_PROVIDER = "opencode_go"
OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_OPENCODE_GO_MODEL = "deepseek-v4.1-flash"
OPENCODE_GO_MODEL_CHOICES: tuple[str, ...] = (
    "deepseek-v4.1-flash",
    "kimi-k3.1-pro",
    "glm-5.3",
)
OPENCODE_SESSION_HEADER = "x-opencode-session"
AI_USER_AGENT = f"LocalLanguageReactor/{__version__}"
DEFAULT_HTTP_TIMEOUT = httpx.Timeout(connect=10.0, read=90.0, write=15.0, pool=10.0)
MAX_AI_ERROR_DETAIL_CHARS = 300

# Batching matches the reference subtitle translation limits: each request carries
# at most ~60 lines or ~5,000 characters, with a few neighboring lines as context.
MAX_BATCH_CUES = 60
MAX_BATCH_CHARS = 5000
CONTEXT_LINES = 5

_LANGUAGE_NAMES = {"ja": "Japanese", "en": "English"}
_MARKUP_RE = re.compile(r"</?[A-Za-z][^<>]*>")
_FENCE_RE = re.compile(r"^```[A-Za-z0-9_-]*\s*", re.IGNORECASE)


class AiSubtitleOptimizationError(RuntimeError):
    """Raised when the LLM subtitle optimization request or reply is unusable."""


class AiSubtitleOptimizationCancelled(AiSubtitleOptimizationError):
    """Raised when the user cancels the generation while AI optimization runs."""


@dataclass(slots=True)
class AiOptimizationConfig:
    """Settings needed to request OpenCode Go subtitle optimization."""

    enabled: bool = True
    provider: str = OPENCODE_GO_PROVIDER
    api_key: str = ""
    model: str = DEFAULT_OPENCODE_GO_MODEL
    base_url: str = OPENCODE_GO_BASE_URL

    @property
    def ready(self) -> bool:
        """True when optimization is enabled and an API key is configured."""
        return bool(self.enabled and str(self.api_key or "").strip())

    def resolved_provider(self) -> str:
        return str(self.provider or OPENCODE_GO_PROVIDER).strip().lower() or OPENCODE_GO_PROVIDER

    def resolved_model(self) -> str:
        return str(self.model or "").strip() or DEFAULT_OPENCODE_GO_MODEL


@dataclass(slots=True)
class AiOptimizationResult:
    """Cues returned from optimization, plus coverage and any non-fatal problem."""

    cues: list[SubtitleCue]
    total_batches: int = 0
    optimized_batches: int = 0
    changed_count: int = 0
    # 0-based cue indices the model marked as likely hallucinated/garbled and needing audio recheck.
    problem_indices: list[int] = field(default_factory=list)
    error: str = ""


def _language_label(code: str) -> str:
    value = str(code or "").strip().lower()
    name = _LANGUAGE_NAMES.get(value)
    if name:
        return f"{name} ({value})"
    return value or "the original language"


def ai_optimization_system_prompt(language: str = "") -> str:
    """Instructions sent as the system message for every optimization request."""
    return (
        "You are a professional subtitle editor and proofreader. "
        "You receive a JSON object with: "
        '"title" (the video or song title), "metadata" (artist/album and similar media info), '
        '"language" (spoken language code), "content" (lines from the initial automatic speech '
        'recognition transcript of one part of the video), and "context" (neighboring lines '
        "before and after this part, for reference only).\n"
        'Polish the subtitle lines in "content": fix misheard words, wrong homophones/kanji/kana, '
        "names, terminology, grammar, capitalization and punctuation, using the title, metadata "
        "and surrounding context to resolve ambiguities. For songs, use the title/artist/album "
        "and context to correct misheard lyrics only when confident.\n"
        "Rules:\n"
        "- Write in the SAME language and writing system as the input; never translate, summarize, "
        "explain or add new content.\n"
        "- Keep each line's meaning, tone and order; do not merge, split, omit or reorder lines.\n"
        "- If a line is already correct or you are unsure about a change, return it unchanged.\n"
        '- Return every input "id" exactly once, in the same order.\n'
        "- If a line looks like an automatic speech recognition hallucination (nonsense, "
        "repetitive stock phrase, disconnected from the title/context, or impossible to trust "
        'from text alone), also include its id in "recheck"; the app will re-transcribe '
        "that audio segment. Only mark lines that genuinely need listening again, not lines "
        "you can confidently correct from context.\n"
        "- Do not include timestamps; the original timings are kept by the app.\n"
        "- Answer with JSON only, with no code fences or commentary, exactly: "
        '{"lines":[{"id":1,"text":"corrected subtitle line"}],"recheck":[]}\n'
        '"recheck" is a list of input ids that need audio re-recognition, or [] when none.\n'
        f"Spoken language: {_language_label(language)}."
    )


def _format_srt_time(ms: int) -> str:
    total = max(0, int(ms))
    hours, rem = divmod(total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def ai_optimization_user_message(
    *,
    title: str,
    metadata: Mapping[str, str] | None,
    language: str,
    content: Sequence[tuple[int, SubtitleCue]],
    context_before: Sequence[tuple[int, SubtitleCue]] = (),
    context_after: Sequence[tuple[int, SubtitleCue]] = (),
) -> str:
    """Build the compact JSON user message for one batch of subtitle cues."""
    clean_metadata = {
        str(key): str(value).strip()
        for key, value in (metadata or {}).items()
        if str(value or "").strip()
    }
    payload: dict[str, Any] = {
        "title": str(title or "").strip(),
        "metadata": clean_metadata,
        "language": str(language or "").strip(),
        "content": [
            {
                "id": int(cue_id),
                "start": _format_srt_time(cue.start_ms),
                "end": _format_srt_time(cue.end_ms),
                "text": cue.text,
            }
            for cue_id, cue in content
        ],
        "context": {
            "before": [{"id": int(cue_id), "text": cue.text} for cue_id, cue in context_before],
            "after": [{"id": int(cue_id), "text": cue.text} for cue_id, cue in context_after],
        },
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def opencode_go_chat_url(base_url: str = OPENCODE_GO_BASE_URL) -> str:
    """Return the chat/completions URL for an HTTPS base address."""
    raw = str(base_url or OPENCODE_GO_BASE_URL).strip()
    parsed = urlparse(raw)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise AiSubtitleOptimizationError("AI 接口地址无效：仅支持不含参数与凭据的 https:// 地址")
    cleaned = raw.rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return cleaned + "/chat/completions"


def _escape_stray_quotes(text: str) -> str:
    """Escape quotes that appear inside JSON strings but cannot end a string.

    Ports dual-sub-replay's ``withStrayQuotesEscaped``: ``[""Green" means…"]``
    becomes valid JSON while valid JSON comes back unchanged.
    """
    out: list[str] = []
    in_string = False
    escaped = False
    length = len(text)
    for index, char in enumerate(text):
        if escaped:
            escaped = False
            out.append(char)
            continue
        if in_string and char == "\\":
            escaped = True
            out.append(char)
            continue
        if in_string and char == '"':
            next_char = None
            for probe in range(index + 1, length):
                if not text[probe].isspace():
                    next_char = text[probe]
                    break
            if next_char is None or next_char in ",:]}":
                in_string = False
                out.append(char)
            else:
                out.append('\\"')
            continue
        if char == '"':
            in_string = True
        out.append(char)
    return "".join(out)


def _strip_json_fence(text: str) -> str:
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        stripped = _FENCE_RE.sub("", stripped)
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3].rstrip()
    return stripped


def _load_reply_json(reply: str) -> Any:
    stripped = _strip_json_fence(reply)
    candidates = [stripped]
    starts = [pos for pos in (stripped.find("{"), stripped.find("[")) if pos >= 0]
    if starts:
        start = min(starts)
        end = max(stripped.rfind("}"), stripped.rfind("]"))
        if end > start:
            candidates.append(stripped[start : end + 1])
    last_error: Exception | None = None
    for candidate in candidates:
        for attempt in (candidate, _escape_stray_quotes(candidate)):
            try:
                return json.loads(attempt)
            except Exception as exc:  # noqa: BLE001 - try the next shape/fix
                last_error = exc
    raise AiSubtitleOptimizationError("AI 返回内容不是有效的 JSON") from last_error


def _clean_optimized_text(raw: str) -> str:
    text = str(raw or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _MARKUP_RE.sub("", text)
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def _parse_recheck_ids(data: Any, raw_lines: Any) -> list[int]:
    raw_ids: Any = None
    if isinstance(data, dict):
        for key in ("recheck", "recheck_ids", "recheckIds", "problem_ids", "problemIds"):
            if isinstance(data.get(key), list):
                raw_ids = data[key]
                break
            if data.get(key) is False:
                raw_ids = []
                break
    collected: list[int] = []
    if isinstance(raw_ids, list):
        for entry in raw_ids:
            if isinstance(entry, dict):
                entry = entry.get("id")
            try:
                collected.append(int(entry))
            except (TypeError, ValueError):
                continue
    if isinstance(raw_lines, list):
        for item in raw_lines:
            if not isinstance(item, dict):
                continue
            flagged = item.get("recheck")
            if flagged is None:
                flagged = item.get("needs_recheck")
            if not flagged:
                continue
            try:
                collected.append(int(item.get("id")))
            except (TypeError, ValueError):
                continue
    return sorted(set(collected))


def parse_ai_optimization_answer(reply: str) -> tuple[dict[int, str], list[int]]:
    """Read the reply into ``(updates_by_id, recheck_ids)``."""
    data = _load_reply_json(reply)
    if isinstance(data, dict):
        raw_lines: Any = None
        for key in ("lines", "subtitles", "cues", "items", "results"):
            if isinstance(data.get(key), list):
                raw_lines = data[key]
                break
        if raw_lines is None:
            raw_lines = []
    elif isinstance(data, list):
        raw_lines = data
    else:
        raise AiSubtitleOptimizationError("AI 返回的 JSON 格式不正确")

    updates: dict[int, str] = {}
    for item in raw_lines:
        if not isinstance(item, dict):
            continue
        try:
            cue_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        raw_text = item.get("text")
        if raw_text is None:
            for alt_key in ("line", "corrected", "content", "subtitle"):
                if item.get(alt_key) is not None:
                    raw_text = item.get(alt_key)
                    break
        if raw_text is None:
            continue
        text = _clean_optimized_text(str(raw_text))
        if text:
            updates[cue_id] = text
    recheck_ids = _parse_recheck_ids(data, raw_lines)
    if not updates and not recheck_ids:
        raise AiSubtitleOptimizationError("AI 返回的 JSON 中没有可用的字幕行")
    return updates, recheck_ids


def parse_ai_optimization_reply(reply: str) -> dict[int, str]:
    """Read ``{"lines":[{"id":…,"text":…}]}`` (or a bare list) into ``{id: text}``."""
    updates, _recheck = parse_ai_optimization_answer(reply)
    return updates


def _provider_error_message(body_text: str) -> str:
    try:
        parsed = json.loads(body_text)
    except Exception:
        return ""
    root = parsed[0] if isinstance(parsed, list) and parsed else parsed
    if not isinstance(root, dict):
        return ""
    error = root.get("error")
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
        return str(error).strip()
    if isinstance(error, str) and error.strip():
        return error.strip()
    message = root.get("message")
    return message.strip() if isinstance(message, str) else ""


def _redact_api_key(text: str, api_key: str) -> str:
    redacted = str(text or "")
    key = str(api_key or "")
    if len(key) >= 4:
        redacted = redacted.replace(key, "•••")
    if len(redacted) > MAX_AI_ERROR_DETAIL_CHARS:
        redacted = redacted[:MAX_AI_ERROR_DETAIL_CHARS] + "…"
    return redacted


def _status_error_message(status: int, detail: str, api_key: str) -> str:
    lower = (detail or "").lower()
    if status == 401:
        base = "OpenCode Go API Key 无效或已过期"
    elif status == 402:
        base = "OpenCode Go 账户额度不足"
    elif status == 403 and (
        not detail
        or any(
            word in lower
            for word in ("key", "auth", "credential", "permission", "unregistered", "forbidden")
        )
    ):
        base = "OpenCode Go API Key 被拒绝"
    elif status == 403:
        base = "OpenCode Go 拒绝了请求"
    elif status == 404:
        base = "OpenCode Go 找不到模型或接口"
    elif status == 429 and any(word in lower for word in ("quota", "credit", "billing")):
        base = "OpenCode Go 额度已用尽"
    elif status == 429:
        base = "OpenCode Go 请求过于频繁"
    elif status == 400 and "api key" in lower:
        base = "OpenCode Go API Key 无效"
    elif status == 400 and "model" in lower:
        base = "OpenCode Go 模型不可用"
    elif status == 400:
        base = "OpenCode Go 拒绝了请求"
    elif status >= 500:
        base = f"OpenCode Go 服务暂时不可用（HTTP {status}）"
    else:
        base = f"OpenCode Go 请求失败（HTTP {status}）"
    safe_detail = _redact_api_key(detail, api_key)
    return f"{base}：{safe_detail}" if safe_detail else base


def _extract_reply_text(root: Any) -> str:
    if not isinstance(root, dict):
        raise AiSubtitleOptimizationError("AI 返回内容格式异常：不是 JSON 对象")
    choices = root.get("choices")
    if not isinstance(choices, list) or not choices:
        error = _provider_error_message(json.dumps(root, ensure_ascii=False))
        if error:
            raise AiSubtitleOptimizationError(f"OpenCode Go 返回错误：{error}")
        raise AiSubtitleOptimizationError("AI 返回内容格式异常：缺少 choices")
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = message.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        content = "".join(parts)
    text = str(content or "").strip()
    if not text:
        raise AiSubtitleOptimizationError("AI 没有返回字幕文本（回复为空）")
    return text


class OpenCodeGoClient:
    """Small OpenAI-compatible chat client for OpenCode Go."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_OPENCODE_GO_MODEL,
        base_url: str = OPENCODE_GO_BASE_URL,
        session_id: str | None = None,
        provider: str = OPENCODE_GO_PROVIDER,
        http_client: httpx.Client | None = None,
        timeout: httpx.Timeout | None = None,
    ) -> None:
        self.provider = str(provider or OPENCODE_GO_PROVIDER).strip().lower()
        if self.provider != OPENCODE_GO_PROVIDER:
            raise AiSubtitleOptimizationError(
                f"暂不支持的 AI 服务：{provider}（当前仅支持 OpenCode Go）"
            )
        self.api_key = str(api_key or "").strip()
        if not self.api_key:
            raise AiSubtitleOptimizationError("未配置 OpenCode Go API Key")
        self.model = str(model or "").strip() or DEFAULT_OPENCODE_GO_MODEL
        self.base_url = str(base_url or OPENCODE_GO_BASE_URL).strip()
        self.url = opencode_go_chat_url(self.base_url)
        self.session_id = str(session_id or uuid.uuid4())
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=timeout or DEFAULT_HTTP_TIMEOUT,
            follow_redirects=False,
        )

    def close(self) -> None:
        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass

    def __enter__(self) -> "OpenCodeGoClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json",
            "User-Agent": AI_USER_AGENT,
        }
        if self.provider == OPENCODE_GO_PROVIDER:
            headers[OPENCODE_SESSION_HEADER] = self.session_id
        return headers

    def request_body(self, system: str, user: str) -> dict[str, Any]:
        # No sampling options or response_format: some models behind OpenCode
        # reject them (same choice as dual-sub-replay's OpenCode requests).
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }

    def refine_text(self, system: str, user: str) -> str:
        try:
            response = self._client.post(
                self.url,
                json=self.request_body(system, user),
                headers=self.headers(),
            )
        except httpx.TimeoutException as exc:
            raise AiSubtitleOptimizationError(
                f"请求 OpenCode Go 超时（{exc.__class__.__name__}）"
            ) from exc
        except httpx.HTTPError as exc:
            raise AiSubtitleOptimizationError(
                f"无法连接 OpenCode Go：{exc.__class__.__name__}: {exc}"
            ) from exc

        status = int(getattr(response, "status_code", 0) or 0)
        body = str(getattr(response, "text", "") or "")
        if status < 200 or status >= 300:
            detail = _provider_error_message(body)
            raise AiSubtitleOptimizationError(_status_error_message(status, detail, self.api_key))
        try:
            root = response.json()
        except Exception as exc:  # noqa: BLE001 - malformed body from service
            raise AiSubtitleOptimizationError("OpenCode Go 返回了无法解析的响应") from exc
        return _extract_reply_text(root)


def _batches(cues: Sequence[SubtitleCue]) -> list[list[int]]:
    batches: list[list[int]] = []
    current: list[int] = []
    chars = 0
    for index, cue in enumerate(cues):
        length = len(cue.text or "")
        if current and (len(current) >= MAX_BATCH_CUES or chars + length > MAX_BATCH_CHARS):
            batches.append(current)
            current = []
            chars = 0
        current.append(index)
        chars += length
    if current:
        batches.append(current)
    return batches


def _append_error(existing: str, message: str) -> str:
    if not message:
        return existing
    return f"{existing}；{message}" if existing else message


def optimize_subtitles(
    cues: Sequence[SubtitleCue],
    *,
    config: AiOptimizationConfig,
    language: str = "",
    title: str = "",
    metadata: Mapping[str, str] | None = None,
    status_callback: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    client: OpenCodeGoClient | None = None,
    session_id: str | None = None,
) -> AiOptimizationResult:
    """Ask the LLM to proofread generated cues, keeping every cue's timing intact.

    Cues are sent in batches with the media title/metadata and neighboring lines as
    context.  A failed batch leaves its original lines in place; results from earlier
    batches stay.  When no batch succeeds the original cue list is returned unchanged.
    """
    original = list(cues or [])
    result = AiOptimizationResult(cues=original)
    if not original:
        return result
    if not config.enabled:
        return result
    if not config.api_key.strip():
        result.error = "未配置 OpenCode Go API Key，已跳过 AI 优化"
        return result

    model = config.resolved_model()
    batches = _batches(original)
    result.total_batches = len(batches)
    total = len(batches)
    working = list(original)

    owned = client is None
    if client is None:
        client = OpenCodeGoClient(
            config.api_key,
            model=model,
            base_url=config.base_url,
            session_id=session_id,
            provider=config.resolved_provider(),
        )
    try:
        system = ai_optimization_system_prompt(language)
        for batch_index, indices in enumerate(batches):
            if cancel_event is not None and cancel_event.is_set():
                raise AiSubtitleOptimizationCancelled("已取消字幕生成")
            if status_callback:
                status_callback(
                    f"正在请求 AI 优化字幕（第 {batch_index + 1}/{total} 批，模型：{model}）..."
                )
            first_idx, last_idx = indices[0], indices[-1]
            before = [
                (idx + 1, working[idx])
                for idx in range(max(0, first_idx - CONTEXT_LINES), first_idx)
            ]
            after = [
                (idx + 1, working[idx])
                for idx in range(
                    last_idx + 1,
                    min(len(working), last_idx + 1 + CONTEXT_LINES),
                )
            ]
            content = [(idx + 1, working[idx]) for idx in indices]
            user = ai_optimization_user_message(
                title=title,
                metadata=metadata,
                language=language,
                content=content,
                context_before=before,
                context_after=after,
            )
            try:
                reply = client.refine_text(system, user)
            except AiSubtitleOptimizationError as exc:
                # Stop asking further batches after a service/auth/network failure,
                # but keep any earlier batches that already succeeded.
                result.error = _append_error(result.error, str(exc))
                break
            if cancel_event is not None and cancel_event.is_set():
                raise AiSubtitleOptimizationCancelled("已取消字幕生成")
            try:
                updates, recheck_ids = parse_ai_optimization_answer(reply)
            except AiSubtitleOptimizationError as exc:
                result.error = _append_error(
                    result.error,
                    f"第 {batch_index + 1} 批 AI 回复无法解析：{exc}",
                )
                continue
            result.optimized_batches += 1
            batch_indices = set(indices)
            for cue_id in recheck_ids:
                cue_index = cue_id - 1
                if cue_index in batch_indices and cue_index not in result.problem_indices:
                    result.problem_indices.append(cue_index)
            for idx in indices:
                new_text = updates.get(idx + 1)
                if not new_text:
                    continue
                old = working[idx]
                if new_text == old.text:
                    continue
                working[idx] = SubtitleCue(
                    start_ms=old.start_ms,
                    end_ms=old.end_ms,
                    text=new_text,
                    secondary_text=old.secondary_text,
                )
                result.changed_count += 1
    finally:
        if owned:
            client.close()

    result.cues = working
    return result


__all__ = [
    "AI_USER_AGENT",
    "CONTEXT_LINES",
    "DEFAULT_OPENCODE_GO_MODEL",
    "MAX_BATCH_CHARS",
    "MAX_BATCH_CUES",
    "OPENCODE_GO_BASE_URL",
    "OPENCODE_GO_MODEL_CHOICES",
    "OPENCODE_GO_PROVIDER",
    "OPENCODE_SESSION_HEADER",
    "AiOptimizationConfig",
    "AiOptimizationResult",
    "AiSubtitleOptimizationCancelled",
    "AiSubtitleOptimizationError",
    "OpenCodeGoClient",
    "ai_optimization_system_prompt",
    "ai_optimization_user_message",
    "opencode_go_chat_url",
    "optimize_subtitles",
    "parse_ai_optimization_answer",
    "parse_ai_optimization_reply",
]
