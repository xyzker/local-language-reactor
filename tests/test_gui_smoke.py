"""GUI smoke tests verifying MainWindow, dialogs, overlay, tooltip, vocab, and calibration."""

import time

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt, QTimer
from PySide6.QtGui import QEnterEvent, QKeyEvent
from PySide6.QtWidgets import QApplication, QWidget

from local_language_reactor.ui.main_window import MainWindow
from local_language_reactor.ui.overlay import SubtitleOverlay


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


def test_app_opens_maximized(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    import local_language_reactor.app as app_mod
    from local_language_reactor.config import APP_ICON_PATH

    assert APP_ICON_PATH.is_file()

    created: list[MainWindow] = []
    orig_cls = app_mod.MainWindow
    state: dict[str, object] = {}

    def _check_and_quit():
        try:
            QApplication.processEvents()
            if created:
                win = created[0]
                state["maximized"] = win.isMaximized()
                state["normal_size"] = (win.normalGeometry().width(), win.normalGeometry().height())
                state["win_icon_valid"] = not win.windowIcon().isNull()
                inst = QApplication.instance()
                state["app_icon_valid"] = inst is not None and not inst.windowIcon().isNull()
                state["icon_sizes"] = {(s.width(), s.height()) for s in win.windowIcon().availableSizes()}
                win.close()
        finally:
            inst = QApplication.instance()
            if inst is not None:
                inst.quit()

    def _capture_window(*args, **kwargs):
        win = orig_cls(*args, **kwargs)
        created.append(win)
        QTimer.singleShot(50, _check_and_quit)
        return win

    monkeypatch.setattr(app_mod, "MainWindow", _capture_window)

    rc = app_mod.main(["local-language-reactor"])
    assert rc == 0
    assert state.get("maximized") is True
    assert state.get("normal_size") == (1320, 780)
    assert state.get("win_icon_valid") is True
    assert state.get("app_icon_valid") is True
    assert {(16, 16), (32, 32), (256, 256)}.issubset(state.get("icon_sizes", set()))


def test_sidebar_toggle_button_and_shortcut(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication([])

    win = MainWindow()
    win.show()
    win.activateWindow()
    QApplication.processEvents()

    assert win._sidebar.isVisible()
    assert win.settings.show_sidebar is True
    assert win._btn_sidebar.text() == "◫ 侧边栏: 开"
    assert win._btn_sidebar.property("active") == "true"

    # Sidebar header close button hides sidebar
    win._sidebar._btn_close.click()
    QApplication.processEvents()
    assert not win._sidebar.isVisible()
    assert win.settings.show_sidebar is False
    assert win._btn_sidebar.text() == "◫ 侧边栏: 关"
    assert win._btn_sidebar.property("active") == "false"

    # Control bar button reopens sidebar
    win._btn_sidebar.click()
    QApplication.processEvents()
    assert win._sidebar.isVisible()
    assert win.settings.show_sidebar is True
    assert win._btn_sidebar.text() == "◫ 侧边栏: 开"

    # Shortcut T toggles sidebar closed and open when focus is not in text input
    t_evt = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier)
    assert win.eventFilter(win, t_evt) is True
    QApplication.processEvents()
    assert not win._sidebar.isVisible()
    assert win.settings.show_sidebar is False

    # Settings dialog syncs when opened after toggling
    win.open_settings_dialog(0)
    assert win._settings_dialog._chk_sb.isChecked() is False
    assert win._settings_dialog._combo_tx.count() == 4
    win._settings_dialog.close()
    win.activateWindow()
    QApplication.processEvents()

    t_evt2 = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier)
    assert win.eventFilter(win, t_evt2) is True
    QApplication.processEvents()
    assert win._sidebar.isVisible()
    assert win.settings.show_sidebar is True

    # Re-opening settings dialog reflects synced state
    win.open_settings_dialog(0)
    assert win._settings_dialog._chk_sb.isChecked() is True
    win._settings_dialog.close()
    win.activateWindow()
    QApplication.processEvents()

    # Shortcut T does not hijack typing while sidebar search input has focus
    win._sidebar._search_edit.setFocus()
    QApplication.processEvents()
    t_in_search = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier)
    win.eventFilter(win._sidebar._search_edit, t_in_search)
    QApplication.processEvents()
    assert win._sidebar.isVisible()

    # Fullscreen hides sidebar initially, allows T toggle inside fullscreen, and restores preference on exit
    win._btn_fs.setFocus()
    QApplication.processEvents()
    win.toggle_fullscreen()
    QApplication.processEvents()
    assert win._is_fullscreen is True
    assert not win._sidebar.isVisible()
    assert win._btn_sidebar.text() == "◫ 侧边栏: 关"

    # Fullscreen top bar shows the wall clock just left of the minimize button
    win._show_fullscreen_top_bar()
    QApplication.processEvents()
    assert win._fs_top_bar.isVisible()
    clock_text = win._fs_top_clock.text()
    assert len(clock_text) == 5 and clock_text[2] == ":" and clock_text.replace(":", "").isdigit()
    assert win._fs_clock_timer.isActive()
    top_lay = win._fs_top_bar.layout()
    assert top_lay.indexOf(win._fs_top_clock) < top_lay.indexOf(win._fs_top_minimize)

    t_fs = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier)
    assert win.eventFilter(win, t_fs) is True
    QApplication.processEvents()
    assert win._sidebar.isVisible()
    assert win._btn_sidebar.text() == "◫ 侧边栏: 开"
    assert win.settings.show_sidebar is True

    win.toggle_fullscreen()
    QApplication.processEvents()
    assert win._is_fullscreen is False
    assert win._sidebar.isVisible()
    assert not win._fs_clock_timer.isActive()

    QTimer.singleShot(50, app.quit)
    app.exec()
    win.close()


def test_saving_word_keeps_subtitle_geometry_stable(tmp_path, monkeypatch):
    """Saving a vocab word must not grow the token height (underline space is always reserved)."""
    monkeypatch.setenv("APPDATA", str(tmp_path))
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication([])

    srt = tmp_path / "demo.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nA little bit of opera goes a long way.\n\n",
        encoding="utf-8",
    )

    win = MainWindow()
    win.resize(1280, 720)
    win.show()
    QApplication.processEvents()
    win.load_external_subtitle(srt)
    win._on_video_position(1500)
    QApplication.processEvents()

    overlay = win._overlay
    assert overlay.isVisible()
    token = next(w for w in overlay._word_widgets if w.word == "opera")
    stage = overlay.parentWidget()

    def card_rect() -> QRect:
        return QRect(overlay._box.mapTo(stage, QPoint(0, 0)), overlay._box.size())

    before_rect = card_rect()
    before_hint = token.sizeHint()

    win._toggle_save_word("opera")
    QApplication.processEvents()
    assert "opera" in win.saved_words
    assert token.sizeHint() == before_hint
    assert card_rect() == before_rect

    overlay.reposition()
    QApplication.processEvents()
    assert card_rect() == before_rect

    win._toggle_save_word("opera")
    QApplication.processEvents()
    assert "opera" not in win.saved_words
    assert token.sizeHint() == before_hint
    assert card_rect() == before_rect

    QTimer.singleShot(50, app.quit)
    app.exec()
    win.close()


def test_hover_toolbar_never_moves_subtitle_card():
    """Entering/leaving the overlay shows the mini toolbar without shifting the subtitle card."""
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication([])

    parent = QWidget()
    parent.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    parent.resize(1280, 720)
    parent.show()

    overlay = SubtitleOverlay(parent)
    overlay.apply_settings("Segoe UI", 26, True, True, True, [0.5, 0.9])
    overlay.set_subtitle("I think this is a really interesting question about language learning.", "翻译")
    QApplication.processEvents()

    overlay._toolbar.hide()
    overlay.reposition()
    QApplication.processEvents()
    idle_rect = QRect(overlay._box.mapTo(parent, QPoint(0, 0)), overlay._box.size())
    idle_height = overlay.height()

    overlay.enterEvent(QEnterEvent(QPointF(5, 5), QPointF(5, 5), QPointF(5, 5)))
    QApplication.processEvents()
    overlay.reposition()
    QApplication.processEvents()
    assert QRect(overlay._box.mapTo(parent, QPoint(0, 0)), overlay._box.size()) == idle_rect
    assert overlay.height() > idle_height  # toolbar strip grows upwards, card stays put

    overlay.leaveEvent(QEvent(QEvent.Type.Leave))
    QApplication.processEvents()
    overlay.reposition()
    QApplication.processEvents()
    assert QRect(overlay._box.mapTo(parent, QPoint(0, 0)), overlay._box.size()) == idle_rect
    assert overlay.height() == idle_height

    overlay.deleteLater()
    parent.close()


def test_pending_translation_hides_cn_line():
    """While a line translation is in flight no placeholder text is shown (no subtitle jumping)."""
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication([])

    parent = QWidget()
    parent.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    parent.resize(1280, 720)
    parent.show()

    overlay = SubtitleOverlay(parent)
    overlay.apply_settings("Segoe UI", 26, True, True, True, None)
    overlay.set_subtitle("This line has no translation yet.", "")
    QApplication.processEvents()

    assert overlay.isVisible() is True
    assert overlay._cn_lbl.isVisible() is False
    assert overlay._cn_lbl.text() == ""
    assert "翻译中" not in overlay._cn_lbl.text()

    en_only_h = overlay._box.height()

    # Once the translation arrives the Chinese line appears below the English one.
    overlay.set_subtitle("This line has no translation yet.", "这句还没有翻译。")
    QApplication.processEvents()
    assert overlay._cn_lbl.isVisible() is True
    assert overlay._cn_lbl.text() == "这句还没有翻译。"
    assert overlay._box.height() > en_only_h

    # Leaving the cue hides the card again and clears the Chinese line state.
    overlay.set_subtitle("", "")
    QApplication.processEvents()
    assert overlay.isVisible() is False

    overlay.deleteLater()
    parent.close()


def test_line_translation_prefetches_upcoming_cues_in_one_batch(tmp_path, monkeypatch):
    """当前句和后面几句必须合并成一次批量翻译请求，而不是逐句发网络请求。"""
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])

    srt = tmp_path / "batch.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nFirst line.\n\n"
        "2\n00:00:03,000 --> 00:00:05,000\nSecond line.\n\n"
        "3\n00:00:05,000 --> 00:00:07,000\nThird line.\n\n"
        "4\n00:00:07,000 --> 00:00:09,000\nFourth line.\n",
        encoding="utf-8",
    )

    win = MainWindow()
    try:
        win.load_external_subtitle(srt)
        batches: list[list[str]] = []

        def fake_translate(lines):
            batches.append(list(lines))
            return {line: f"第{idx}句译文" for idx, line in enumerate(lines)}

        monkeypatch.setattr(win.dict_service, "translate_lines", fake_translate)
        win._toggle_setting("show_line_translation")
        win._on_video_position(1500)

        deadline = time.time() + 3
        while win._pending_line_tx and time.time() < deadline:
            app.processEvents()
            time.sleep(0.01)

        assert batches, "no translation batch was scheduled"
        assert len(batches[0]) >= 2, "current cue and the next one should share one request"
        assert win._line_translations.get("First line.") == "第0句译文"
        assert win._sidebar._model._line_translations.get("First line.") == "第0句译文"
    finally:
        win.close()


def test_brightness_slider_shortcuts_and_persistence(tmp_path, monkeypatch):
    """亮度滑块、Shift+↑/↓ 快捷键与设置持久化必须协同工作，且不影响音量快捷键。"""
    monkeypatch.setenv("APPDATA", str(tmp_path))
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication([])

    win = MainWindow()
    try:
        win.show()
        win.activateWindow()
        QApplication.processEvents()

        assert win._brightness_slider.value() == 0
        assert win.settings.brightness == 0

        # Dragging the slider updates settings and the mpv video equalizer immediately
        win._brightness_slider.setValue(35)
        assert win.settings.brightness == 35
        assert win._video_widget.get_brightness() == 35
        assert "+35" in win._brightness_slider.toolTip()

        # Shift+↑ / Shift+↓ adjust brightness by 5 and leave volume untouched
        vol_before = win._vol_slider.value()
        shift_up = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
        assert win.eventFilter(win, shift_up) is True
        assert win._brightness_slider.value() == 40
        assert win._vol_slider.value() == vol_before

        shift_down = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
        assert win.eventFilter(win, shift_down) is True
        assert win._brightness_slider.value() == 35
        assert win._vol_slider.value() == vol_before

        # Plain ↑ / ↓ still control volume only
        plain_up = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
        assert win.eventFilter(win, plain_up) is True
        assert win._vol_slider.value() == min(130, vol_before + 5)
        assert win._brightness_slider.value() == 35

        # Restore neutral brightness through the Play menu action
        reset_actions = [a for a in win.menuBar().actions() if a.text() == "播放(&P)"][0].menu().actions()
        reset = [a for a in reset_actions if a.text().startswith("恢复默认画面亮度")][0]
        reset.trigger()
        assert win._brightness_slider.value() == 0
        assert win.settings.brightness == 0
        assert win._video_widget.get_brightness() == 0

        win._brightness_slider.setValue(-20)
        assert win.settings.brightness == -20
        assert win._video_widget.get_brightness() == -20
    finally:
        win.close()

    # A fresh window restores the persisted brightness value
    win2 = MainWindow()
    try:
        assert win2.settings.brightness == -20
        assert win2._brightness_slider.value() == -20
    finally:
        win2.close()
