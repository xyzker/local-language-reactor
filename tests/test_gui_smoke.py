"""GUI smoke tests verifying MainWindow, dialogs, overlay, tooltip, vocab, and calibration."""

from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from local_language_reactor.ui.main_window import MainWindow


def test_main_window_and_dialogs_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication([])

    srt = tmp_path / "demo.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nA little bit of opera goes a long way. Right, Bruce?\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\nSecond interactive line with enough words to stay horizontal without vertical column wrapping.\n",
        encoding="utf-8",
    )

    win = MainWindow()
    win.resize(1280, 720)
    win.show()
    QApplication.processEvents()
    win.load_external_subtitle(srt)
    assert len(win._cues) == 2

    # Simulate subtitle display & verify horizontal 1-2 line geometry (never narrow vertical stack)
    win._on_video_position(1500)
    assert win._active_cue_idx == 0
    assert win._overlay.isVisible()
    assert win._overlay.width() > 350
    assert win._overlay.height() < 120
    assert win._overlay.width() > win._overlay.height() * 3

    # Verify long cue wraps cleanly into ~2 lines instead of vertical column
    win._on_video_position(4500)
    assert win._active_cue_idx == 1
    assert win._overlay.width() > 500
    assert win._overlay.height() < 150

    win._on_video_position(1500)

    # Verify A/S/D cue jumping routes to seek_ms cleanly
    sought: list[int] = []
    monkeypatch.setattr(win._video_widget, "seek_ms", lambda ms, exact=True: sought.append(ms))
    monkeypatch.setattr(win._video_widget, "get_position_ms", lambda: 1500)
    win._video_path = str(tmp_path / "demo.mp4")

    win.jump_cue("d")
    assert sought[-1] == 4010
    win.jump_cue("s")
    assert sought[-1] == 1010

    # Disable remote network inside smoke test
    monkeypatch.setattr(win.dict_service, "_fetch_json", lambda _url: None)
    anchor = QRect(win.mapToGlobal(QPoint(200, 560)), win._overlay.size())
    win._on_word_clicked("worse", "Worse", "A little bit of opera goes a long way. Right, Bruce?", anchor)
    assert win._tooltip_visible
    assert win._tooltip_pinned

    # Verify tooltip expands cleanly to full content height instead of collapsing to 2 lines
    from local_language_reactor.dictionary.service import ExampleSentence, MeaningGroup, WordEntry

    rich_entry = WordEntry(
        word="worse",
        lemma="bad",
        phonetic="/wɜːrs/",
        phonetic_us="/wɜːrs/",
        phonetic_uk="/wɜːs/",
        chinese_meanings=[
            MeaningGroup("adj.", ["更糟的，更坏的，更差的", "（病得）更厉害的"]),
            MeaningGroup("adv.", ["更坏，更差，更糟", "更糟的是，更倒霉的是"]),
            MeaningGroup("n.", ["更糟的事，更恶劣的情况"]),
        ],
        chinese_summary="adj. 更糟的 | adv. 更坏",
        examples=[
            ExampleSentence("It could have been far worse.", "It could have been far <b>worse</b>.", "情况本来可能会糟得多。"),
            ExampleSentence("The weather got worse during the day.", "The weather got <b>worse</b> during the day.", "日间天气变得更恶劣了。"),
        ],
        source="online",
    )
    win._lookup_seq += 1
    win._tooltip_anchor_rect = anchor
    win._on_dict_lookup_done(win._lookup_seq, "worse", "Worse", rich_entry)
    assert win._tooltip.height() >= 300

    # Verify R saves word and Esc closes tooltip
    win.activateWindow()
    QApplication.processEvents()
    r_evt = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_R, Qt.KeyboardModifier.NoModifier)
    win.eventFilter(win, r_evt)
    assert "worse" in win.saved_words
    assert any(v["word"] == "worse" for v in win.vocab_list)

    esc_evt = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    win.eventFilter(win, esc_evt)
    assert not win._tooltip_visible

    # Test quick calibration shift
    win._quick_shift_cues(500)
    assert win._cues[0].start_ms == 1500

    # Open both dialogs to ensure zero runtime construction issues
    win.open_subtitle_studio(2)
    assert win._sub_dialog is not None
    win._sub_dialog.close()

    win.open_settings_dialog(1)
    assert win._settings_dialog is not None
    win._settings_dialog.close()

    QTimer.singleShot(150, app.quit)
    app.exec()
    win.close()
