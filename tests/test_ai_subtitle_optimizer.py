"""Tests for LLM subtitle optimization (OpenCode Go) and its Whisper integration."""

from __future__ import annotations

import json
import time

import httpx
import pytest

from local_language_reactor.config import AppSettings, LocalStore
from local_language_reactor.subtitles import ai_optimizer as ai
from local_language_reactor.subtitles import generator as gen
from local_language_reactor.subtitles.ai_optimizer import (
    AiOptimizationConfig,
    AiOptimizationResult,
    AiSubtitleOptimizationCancelled,
    AiSubtitleOptimizationError,
    OpenCodeGoClient,
    optimize_subtitles,
    parse_ai_optimization_reply,
)
from local_language_reactor.subtitles.generator import (
    SubtitleGenerationCancelled,
    generate_subtitles_for_video,
)
from local_language_reactor.subtitles.models import SubtitleCue


def _chat_reply(lines: list[dict]) -> httpx.Response:
    content = json.dumps({"lines": lines}, ensure_ascii=False)
    return httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": content}}]},
    )


def test_opencode_go_request_shape_headers_and_context():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        body = json.loads(request.content)
        user = json.loads(body["messages"][1]["content"])
        assert user["title"] == "夏の歌"
        assert user["metadata"] == {"artist": "歌手", "album": "专辑"}
        assert user["language"] == "ja"
        assert user["content"][0]["id"] == 1
        assert user["content"][0]["text"] == "こんばんわ"
        assert user["content"][0]["start"] == "00:00:01,000"
        assert user["content"][0]["end"] == "00:00:02,500"
        assert user["context"] == {"before": [], "after": []}
        return _chat_reply([{"id": 1, "text": "こんばんは"}])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    api_client = OpenCodeGoClient(
        "oc_sk-test-key-0123456789",
        session_id="session-1",
        http_client=client,
    )
    cues = [SubtitleCue(start_ms=1000, end_ms=2500, text="こんばんわ", secondary_text="")]
    result = optimize_subtitles(
        cues,
        config=AiOptimizationConfig(api_key="oc_sk-test-key-0123456789"),
        language="ja",
        title="夏の歌",
        metadata={"artist": "歌手", "album": "专辑"},
        client=api_client,
    )

    assert len(captured) == 1
    req = captured[0]
    assert str(req.url) == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    assert req.method == "POST"
    assert req.headers["authorization"] == "Bearer oc_sk-test-key-0123456789"
    assert req.headers["user-agent"] == ai.AI_USER_AGENT
    assert req.headers["x-opencode-session"] == "session-1"
    assert req.headers["accept"] == "application/json"
    body = json.loads(req.content)
    assert body["model"] == "deepseek-v4.1-flash"
    assert set(body) == {"model", "messages"}
    assert body["messages"][0]["role"] == "system"
    assert "never translate" in body["messages"][0]["content"].lower()
    assert body["messages"][1]["role"] == "user"

    assert result.optimized_batches == 1
    assert result.changed_count == 1
    assert result.error == ""
    assert [(c.start_ms, c.end_ms, c.text) for c in result.cues] == [
        (1000, 2500, "こんばんは")
    ]


def test_optimizer_batches_with_neighbor_context_and_stable_session():
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(
            {
                "headers": dict(request.headers),
                "body": json.loads(request.content),
            }
        )
        user = json.loads(requests[-1]["body"]["messages"][1]["content"])
        return _chat_reply(
            [{"id": item["id"], "text": item["text"] + "!"} for item in user["content"]]
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    api_client = OpenCodeGoClient(
        "oc-key-123456",
        session_id="same-session",
        http_client=client,
    )
    cues = [
        SubtitleCue(start_ms=index * 1000, end_ms=index * 1000 + 900, text=f"line {index + 1}")
        for index in range(70)
    ]
    config = AiOptimizationConfig(api_key="oc-key-123456")
    result = optimize_subtitles(
        cues,
        config=config,
        language="en",
        title="Test Video",
        client=api_client,
    )

    assert len(requests) == 2
    assert all(r["headers"]["x-opencode-session"] == "same-session" for r in requests)
    assert all(r["body"]["model"] == "deepseek-v4.1-flash" for r in requests)

    first_user = json.loads(requests[0]["body"]["messages"][1]["content"])
    assert [item["id"] for item in first_user["content"]] == list(range(1, 61))
    assert first_user["context"]["before"] == []
    assert [item["id"] for item in first_user["context"]["after"]] == [61, 62, 63, 64, 65]

    second_user = json.loads(requests[1]["body"]["messages"][1]["content"])
    assert [item["id"] for item in second_user["content"]] == list(range(61, 71))
    assert [item["id"] for item in second_user["context"]["before"]] == [56, 57, 58, 59, 60]
    # Context before uses already-optimized text from the first batch.
    assert all(item["text"].endswith("!") for item in second_user["context"]["before"])
    assert second_user["context"]["after"] == []

    assert result.optimized_batches == 2
    assert result.changed_count == 70
    assert len(result.cues) == 70
    assert result.cues[0].text == "line 1!"
    assert result.cues[-1].text == "line 70!"
    assert result.cues[0].start_ms == 0 and result.cues[0].end_ms == 900


def test_parse_ai_reply_handles_code_fence_stray_quotes_and_missing_ids():
    parsed = parse_ai_optimization_reply(
        '```json\n{"lines":[{"id":1,"text":"He said "hi" to me"},'
        '{"id":2,"text":"  second   line  "},{"id":3,"text":""}]}\n```'
    )
    assert parsed == {1: 'He said "hi" to me', 2: "second line"}
    assert parse_ai_optimization_reply('[{"id": 4, "text": "bare list"}]') == {
        4: "bare list"
    }

    cues = [
        SubtitleCue(start_ms=0, end_ms=1000, text="original 1", secondary_text="译文"),
        SubtitleCue(start_ms=1000, end_ms=2000, text="original 2"),
    ]

    def handler(_request: httpx.Request) -> httpx.Response:
        return _chat_reply([{"id": 1, "text": "corrected"}])

    api_client = OpenCodeGoClient(
        "oc-key-123456",
        session_id="s",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = optimize_subtitles(
        cues,
        config=AiOptimizationConfig(api_key="oc-key-123456"),
        language="en",
        title="T",
        client=api_client,
    )
    assert result.changed_count == 1
    assert result.cues[0].text == "corrected"
    assert result.cues[0].secondary_text == "译文"
    assert result.cues[1].text == "original 2"
    assert result.cues[1].start_ms == 1000


def test_opencode_go_error_is_readable_and_redacts_key():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": "Incorrect API key provided: oc-secret-key-123456",
                }
            },
        )

    api_client = OpenCodeGoClient(
        "oc-secret-key-123456",
        session_id="s",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cues = [SubtitleCue(start_ms=0, end_ms=1000, text="hello")]
    result = optimize_subtitles(
        cues,
        config=AiOptimizationConfig(api_key="oc-secret-key-123456"),
        language="en",
        title="T",
        client=api_client,
    )
    assert result.optimized_batches == 0
    assert result.changed_count == 0
    assert result.cues[0].text == "hello"
    assert "API Key" in result.error
    assert "oc-secret-key-123456" not in result.error
    assert "•••" in result.error

    no_key = optimize_subtitles(
        cues,
        config=AiOptimizationConfig(enabled=True, api_key=""),
    )
    assert no_key.optimized_batches == 0
    assert "未配置" in no_key.error


def test_optimization_requires_https_and_supported_provider():
    with pytest.raises(AiSubtitleOptimizationError, match="https"):
        ai.opencode_go_chat_url("http://opencode.ai/inference/go/openai/v1")
    with pytest.raises(AiSubtitleOptimizationError, match="OpenCode Go"):
        OpenCodeGoClient("oc-key-123456", provider="other")


class _FakeSeg:
    def __init__(self, start: float, end: float, text: str) -> None:
        self.start = start
        self.end = end
        self.text = text


class _FakeInfo:
    def __init__(self, language: str, duration: float) -> None:
        self.language = language
        self.duration = duration


class _FakeModel:
    def __init__(self, segments, info) -> None:
        self._segments = segments
        self._info = info

    def transcribe(self, path: str, **kwargs):
        return iter(self._segments), self._info


def test_generation_applies_ai_optimization_and_saves_final_srt(tmp_path, monkeypatch):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"0")
    fake_model = _FakeModel(
        [_FakeSeg(0.0, 1.0, "こんにちは"), _FakeSeg(1.0, 2.0, "さようなら")],
        _FakeInfo("ja", 2.0),
    )
    captured: dict = {}

    def fake_optimize(cues, **kwargs):
        captured["cues"] = list(cues)
        captured.update(kwargs)
        return AiOptimizationResult(
            cues=[
                SubtitleCue(start_ms=cues[0].start_ms, end_ms=cues[0].end_ms, text="こんにちは。"),
                SubtitleCue(start_ms=cues[1].start_ms, end_ms=cues[1].end_ms, text="さようなら。"),
            ],
            total_batches=1,
            optimized_batches=1,
            changed_count=2,
        )

    monkeypatch.setattr(gen, "optimize_subtitles", fake_optimize)
    config = AiOptimizationConfig(api_key="oc-key-123456")
    result = generate_subtitles_for_video(
        video,
        language="ja",
        model_size="tiny",
        model=fake_model,
        optimize_config=config,
        media_title="日本語レッスン",
        media_metadata={"artist": "先生", "album": "Lesson 1"},
    )

    assert result.ai_optimized is True
    assert result.ai_changed_count == 2
    assert result.ai_error == ""
    assert [c.text for c in result.cues] == ["こんにちは。", "さようなら。"]
    assert result.output_path == tmp_path / "demo.whisper.ja.srt"
    saved = result.output_path.read_text(encoding="utf-8")
    assert "こんにちは。" in saved and "さようなら。" in saved
    assert captured["title"] == "日本語レッスン"
    assert captured["language"] == "ja"
    assert captured["metadata"] == {"artist": "先生", "album": "Lesson 1"}


def test_generation_keeps_initial_srt_when_ai_fails(tmp_path, monkeypatch):
    video = tmp_path / "demo2.mp4"
    video.write_bytes(b"0")
    fake_model = _FakeModel([_FakeSeg(0.0, 1.0, "Hello")], _FakeInfo("en", 1.0))
    statuses: list[str] = []

    def failing_optimize(*_args, **_kwargs):
        raise AiSubtitleOptimizationError("网络失败")

    monkeypatch.setattr(gen, "optimize_subtitles", failing_optimize)
    result = generate_subtitles_for_video(
        video,
        language="en",
        model_size="tiny",
        model=fake_model,
        status_callback=statuses.append,
        optimize_config=AiOptimizationConfig(api_key="oc-key-123456"),
        media_title="Demo",
    )
    assert result.ai_optimized is False
    assert result.ai_changed_count == 0
    assert "网络失败" in result.ai_error
    assert [c.text for c in result.cues] == ["Hello"]
    assert "Hello" in result.output_path.read_text(encoding="utf-8")
    assert any("AI 优化" in s for s in statuses)


def test_generation_cancelled_during_ai_keeps_initial_srt(tmp_path, monkeypatch):
    video = tmp_path / "demo3.mp4"
    video.write_bytes(b"0")
    fake_model = _FakeModel([_FakeSeg(0.0, 1.0, "Hello")], _FakeInfo("en", 1.0))

    def cancelled_optimize(*_args, **_kwargs):
        raise AiSubtitleOptimizationCancelled("已取消")

    monkeypatch.setattr(gen, "optimize_subtitles", cancelled_optimize)
    with pytest.raises(SubtitleGenerationCancelled):
        generate_subtitles_for_video(
            video,
            language="en",
            model_size="tiny",
            model=fake_model,
            optimize_config=AiOptimizationConfig(api_key="oc-key-123456"),
        )
    out = tmp_path / "demo3.whisper.en.srt"
    assert out.is_file() and "Hello" in out.read_text(encoding="utf-8")


def test_ai_settings_roundtrip_and_normalization(tmp_path):
    store = LocalStore(data_dir=tmp_path)
    settings = AppSettings(
        ai_optimize_enabled=False,
        ai_optimize_provider="opencode_go",
        ai_optimize_api_key="oc-key-123456",
        ai_optimize_model="deepseek-v4.1-flash",
    )
    store.save_settings(settings)
    loaded = store.load_settings()
    assert loaded.ai_optimize_enabled is False
    assert loaded.ai_optimize_provider == "opencode_go"
    assert loaded.ai_optimize_api_key == "oc-key-123456"
    assert loaded.ai_optimize_model == "deepseek-v4.1-flash"

    normalized = AppSettings.from_dict(
        {
            "ai_optimize_provider": "unknown",
            "ai_optimize_model": "  ",
            "ai_optimize_api_key": "  oc-key  ",
        }
    )
    assert normalized.ai_optimize_provider == "opencode_go"
    assert normalized.ai_optimize_model == "deepseek-v4.1-flash"
    assert normalized.ai_optimize_api_key == "oc-key"


def test_gui_ai_settings_tab_and_generation_checkbox(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    from PySide6.QtWidgets import QApplication
    from local_language_reactor.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.show()
    app.processEvents()
    try:
        win.open_subtitle_studio(3)
        dlg = win._sub_dialog
        assert dlg is not None
        assert dlg._gen_ai_optimize_chk.isChecked() is True
        assert "API Key" in dlg._gen_ai_hint.text()
        dlg._gen_ai_optimize_chk.setChecked(False)
        app.processEvents()
        assert win.settings.ai_optimize_enabled is False
        assert win.store.load_settings().ai_optimize_enabled is False

        win.open_settings_dialog(3)
        sd = win._settings_dialog
        assert sd is not None
        assert sd._tabs.currentIndex() == 3
        assert sd._combo_ai_provider.currentData() == "opencode_go"
        assert sd._combo_ai_model.findText("deepseek-v4.1-flash") >= 0
        sd._edit_ai_key.setText("oc-key-1234567890")
        sd._chk_ai_optimize.setChecked(True)
        sd._emit_settings()
        app.processEvents()
        assert win.settings.ai_optimize_api_key == "oc-key-1234567890"
        assert win.settings.ai_optimize_enabled is True
        assert dlg._gen_ai_optimize_chk.isChecked() is True
        sd.close()
        dlg.close()
    finally:
        win.close()
        app.processEvents()


def test_ai_recheck_ids_are_parsed_and_mapped_to_cues():
    updates, recheck = ai.parse_ai_optimization_answer(
        json.dumps(
            {
                "lines": [{"id": 1, "text": "corrected"}, {"id": 2, "text": "kept"}],
                "recheck": [2, 99],
            },
            ensure_ascii=False,
        )
    )
    assert updates == {1: "corrected", 2: "kept"}
    assert recheck == [2, 99]

    # Per-line flags are accepted too, and out-of-batch ids are ignored.
    def handler(_request: httpx.Request) -> httpx.Response:
        return _chat_reply_with_recheck(
            [
                {"id": 1, "text": "one", "recheck": True},
                {"id": 2, "text": "two"},
            ],
            [2, 999],
        )

    cues = [
        SubtitleCue(start_ms=0, end_ms=1000, text="one"),
        SubtitleCue(start_ms=1000, end_ms=2000, text="two"),
    ]
    api_client = OpenCodeGoClient(
        "oc-key-123456",
        session_id="s",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = optimize_subtitles(
        cues,
        config=AiOptimizationConfig(api_key="oc-key-123456"),
        language="en",
        title="T",
        client=api_client,
    )
    assert result.problem_indices == [0, 1]
    assert result.optimized_batches == 1


def _chat_reply_with_recheck(lines: list[dict], recheck: list[int]) -> httpx.Response:
    content = json.dumps({"lines": lines, "recheck": recheck}, ensure_ascii=False)
    return httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": content}}]},
    )


def test_generation_rechecks_ai_flagged_audio_segments(tmp_path, monkeypatch):
    video = tmp_path / "concert.mkv"
    video.write_bytes(b"0")

    class RetryModel:
        def __init__(self) -> None:
            self.sources: list[object] = []

        def transcribe(self, source, **kwargs):
            self.sources.append(source)
            if isinstance(source, str):
                return iter(
                    [_FakeSeg(5.0, 35.0, "作詞・作曲・編曲 初音ミク")]
                ), _FakeInfo("ja", 50.0)
            return iter([_FakeSeg(0.0, 13.3, "いつだって一緒だった")]), _FakeInfo("ja", 30.0)

    def fake_optimize(cues, **kwargs):
        # The LLM flags line 1 as a hallucination and leaves the text unchanged.
        return AiOptimizationResult(
            cues=list(cues),
            total_batches=1,
            optimized_batches=1,
            changed_count=0,
            problem_indices=[0],
        )

    monkeypatch.setattr(gen, "optimize_subtitles", fake_optimize)
    monkeypatch.setattr(gen, "_decode_audio_for_retry", lambda _vp: [0.0] * (50 * 16000))
    model = RetryModel()
    result = generate_subtitles_for_video(
        video,
        language="ja",
        model_size="tiny",
        model=model,
        optimize_config=AiOptimizationConfig(api_key="oc-key-123456"),
        media_title="ライブ",
    )

    assert any(not isinstance(src, str) for src in model.sources)
    assert result.ai_optimized is True
    assert result.ai_rechecked_count == 1
    texts = [c.text for c in result.cues]
    assert "作詞・作曲・編曲 初音ミク" not in texts
    assert "いつだって一緒だった" in texts
    saved = result.output_path.read_text(encoding="utf-8")
    assert "いつだって一緒だった" in saved
    assert "作詞・作曲・編曲 初音ミク" not in saved


def test_generation_ai_failure_runs_heuristic_recheck_after_return(tmp_path, monkeypatch):
    video = tmp_path / "fallback.mkv"
    video.write_bytes(b"0")

    class RetryModel:
        def transcribe(self, source, **kwargs):
            if isinstance(source, str):
                return iter(
                    [_FakeSeg(5.0, 35.0, "作詞・作曲・編曲 初音ミク")]
                ), _FakeInfo("ja", 50.0)
            return iter([_FakeSeg(0.0, 13.3, "本当の歌詞")]), _FakeInfo("ja", 30.0)

    def failing_optimize(*_args, **_kwargs):
        raise AiSubtitleOptimizationError("服务不可用")

    monkeypatch.setattr(gen, "optimize_subtitles", failing_optimize)
    monkeypatch.setattr(gen, "_decode_audio_for_retry", lambda _vp: [0.0] * (50 * 16000))
    result = generate_subtitles_for_video(
        video,
        language="ja",
        model_size="tiny",
        model=RetryModel(),
        optimize_config=AiOptimizationConfig(api_key="oc-key-123456"),
    )
    assert result.ai_optimized is False
    assert "服务不可用" in result.ai_error
    assert result.ai_rechecked_count == 1
    assert [c.text for c in result.cues] == ["本当の歌詞"]
    assert "本当の歌詞" in result.output_path.read_text(encoding="utf-8")
