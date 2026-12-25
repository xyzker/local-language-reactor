"""GUI smoke tests verifying MainWindow, dialogs, overlay, tooltip, vocab, and calibration."""

import time

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QEnterEvent, QKeyEvent, QMouseEvent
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
    # Never touch the real HKCU file-association registry during tests.
    monkeypatch.setattr(app_mod, "ensure_file_associations_async", lambda: None)
    monkeypatch.setattr(app_mod, "ensure_taskbar_shortcut_async", lambda: None)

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


def test_multi_word_phrase_selection_lookup_and_sidebar(tmp_path, monkeypatch):
    """Dragging across several words should look up and pronounce a phrase, not just one word."""
    monkeypatch.setenv("APPDATA", str(tmp_path))
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication([])

    srt = tmp_path / "phrase.srt"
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

    from local_language_reactor.dictionary.service import MeaningGroup, WordEntry

    phrase_entry = WordEntry(
        word="A little bit",
        chinese_meanings=[MeaningGroup("释义", ["一点点"])],
        chinese_summary="释义 一点点",
        source="phrase",
        is_phrase=True,
        word_count=3,
    )
    monkeypatch.setattr(win.dict_service, "lookup_phrase", lambda _text, accent="us": phrase_entry)
    spoken: list[str] = []
    monkeypatch.setattr(win, "_pronounce_text", lambda text, audio_url="": spoken.append(text))

    overlay = win._overlay
    words = overlay._word_widgets
    assert len(words) >= 3
    overlay._on_word_pressed(words[0])
    overlay._on_word_dragged(words[0], words[2].mapToGlobal(words[2].rect().center()))
    overlay._on_word_released(words[0])

    for _ in range(40):
        QApplication.processEvents()
        if win._tooltip.current_entry() is not None:
            break
        time.sleep(0.01)

    assert spoken == ["A little bit"]
    assert win._tooltip_visible is True
    assert win._tooltip_pinned is False
    assert win._tooltip.current_word() == "A little bit"
    assert win._tooltip.current_entry() is phrase_entry
    assert win._tooltip._is_phrase is True
    assert win._tooltip._lemma_lbl.text() == "短语 · 3 词"
    assert win._tooltip.height() >= 100

    win._toggle_save_word(win._tooltip.current_word())
    assert "a little bit" in win.saved_words
    assert any(v["word"] == "a little bit" for v in win.vocab_list)

    # Saving a phrase must underline every word it covers, exactly like a saved word.
    phrase_labels = overlay._word_widgets[:3]
    assert [lbl.display_word for lbl in phrase_labels] == ["A", "little", "bit"]
    assert all(lbl._saved for lbl in phrase_labels)
    assert overlay._word_widgets[3]._saved is False  # "of" is outside the phrase

    # ...and the underline is one connected run spanning the whole phrase.
    container = overlay._en_container
    first_pos = phrase_labels[0].mapTo(container, QPoint(0, 0))
    last_pos = phrase_labels[-1].mapTo(container, QPoint(0, 0))
    assert any(
        x1 <= first_pos.x() and x2 >= last_pos.x() + phrase_labels[-1].width()
        for x1, x2, _y in overlay._underline_layer._segments
    )

    # A phrase card dismisses like a hovered word card: once the pointer leaves the
    # selected words the hover-hide timer closes the card and clears the highlight.
    win._on_word_left()
    end = time.monotonic() + 0.4
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert win._tooltip_visible is False
    assert not overlay._phrase_selected_widgets

    # Sidebar drag selection produces the same phrase signal and tooltip path.
    view = win._sidebar._list_view
    idx = view.model().index(0, 0)
    assert idx.isValid()
    row_rect = view.visualRect(idx)
    layout = view._delegate.get_layout_for_index(idx, max(220, row_rect.width()))
    assert layout is not None
    word_indices = [i for i, wb in enumerate(layout.word_boxes) if wb.is_word]
    assert len(word_indices) >= 3

    # The transcript delegate joins the saved phrase into one continuous underline run.
    segments = view._delegate.saved_underline_segments(layout)
    phrase_boxes = [layout.word_boxes[i] for i in word_indices[:3]]
    assert any(
        x1 <= phrase_boxes[0].rect.left()
        and x2 >= phrase_boxes[-1].rect.right()
        and y == phrase_boxes[0].rect.bottom() - 1
        for x1, x2, y in segments
    )

    captured: list[str] = []
    view.phrase_selected.connect(lambda phrase, _context, _rect: captured.append(phrase))
    view._selecting = True
    view._sel_row = 0
    view._sel_anchor_idx = word_indices[0]
    view._sel_current_idx = word_indices[2]
    view._delegate.set_selected_range(0, word_indices[0], word_indices[2])
    view._finish_word_selection()
    QApplication.processEvents()

    assert captured == ["A little bit"]
    assert win._tooltip_visible is True
    assert win._tooltip_pinned is False
    assert win._tooltip.current_word() == "A little bit"

    def global_box_rect(box_pos: int) -> QRect:
        wb = layout.word_boxes[word_indices[box_pos]]
        return QRect(
            view.viewport().mapToGlobal(row_rect.topLeft() + wb.rect.topLeft()),
            wb.rect.size(),
        )

    # Hovering one of the selected words (the pointer rests there after the release)
    # keeps the phrase card instead of flipping it to a single-word lookup.
    inside = layout.word_boxes[word_indices[1]]
    win._on_word_hovered(inside.normalized, inside.text, win._tooltip.current_word(), global_box_rect(1))
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert win._tooltip_visible is True
    assert win._tooltip.current_is_phrase() is True

    # A hover on a word outside the phrase takes over, just like with single words.
    monkeypatch.setattr(
        win.dict_service,
        "lookup_word",
        lambda text, accent="us": WordEntry(word=text, chinese_summary="单词释义", source="local"),
    )
    outside = layout.word_boxes[word_indices[4]]
    win._on_word_hovered(outside.normalized, outside.text, win._tooltip.current_word(), global_box_rect(4))
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert win._tooltip_visible is True
    assert win._tooltip.current_is_phrase() is False
    assert win._tooltip.current_word() == outside.normalized

    # The card dismisses once the pointer leaves, exactly like a hovered word card.
    win._on_word_left()
    end = time.monotonic() + 0.4
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert win._tooltip_visible is False
    assert view._delegate._selection_range is None

    win.close()


def test_phrase_drag_survives_hover_hide_timer_and_word_gaps(tmp_path, monkeypatch):
    """A normal-speed multi-word drag must not be cancelled by the hover-hide timer.

    Regression: pressing a word armed the 220 ms tooltip-hide timer, which then fired in
    the middle of the drag, cleared `_phrase_selected_widgets` and resumed playback. Any
    drag longer than ~0.2 s collapsed to a single-word lookup, so phrases were practically
    unselectable. The drag must also survive the current cue changing.
    """
    monkeypatch.setenv("APPDATA", str(tmp_path))
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication([])

    srt = tmp_path / "drag.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nA little bit of opera goes a long way.\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\nNext cue keeps the player moving.\n\n",
        encoding="utf-8",
    )

    win = MainWindow()
    win.resize(1280, 720)
    win.show()
    QApplication.processEvents()
    win.settings.enabled = True
    win.settings.show_line_translation = False
    win.settings.auto_pause_on_hover = True
    win.load_external_subtitle(srt)
    win._on_video_position(1500)
    QApplication.processEvents()

    from local_language_reactor.dictionary.service import MeaningGroup, WordEntry

    phrase_entry = WordEntry(
        word="A little bit",
        chinese_meanings=[MeaningGroup("释义", ["一点点"])],
        chinese_summary="释义 一点点",
        source="phrase",
        is_phrase=True,
        word_count=3,
    )
    monkeypatch.setattr(win.dict_service, "lookup_phrase", lambda _text, accent="us": phrase_entry)
    spoken: list[str] = []
    monkeypatch.setattr(win, "_pronounce_text", lambda text, audio_url="": spoken.append(text))

    overlay = win._overlay
    words = overlay._word_widgets
    assert len(words) >= 3

    # Hover starts the lookup intent timer; pressing for a drag must cancel it and the
    # hide timer must stay disarmed while the pointer button is held.
    overlay._on_word_hovered(words[0])
    assert win._hover_intent_timer.isActive()
    overlay._on_word_pressed(words[0])
    assert overlay.is_phrase_selecting() is True
    assert win._hover_intent_timer.isActive() is False
    assert win._hide_tooltip_timer.isActive() is False

    # Slow drags are normal; the old 220 ms hide timer used to wipe the selection here.
    end = time.monotonic() + 0.35
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert overlay.is_phrase_selecting() is True
    assert win._hide_tooltip_timer.isActive() is False

    # A cue change mid-drag must not rebuild the tokens under the pointer.
    win._on_video_position(4300)
    QApplication.processEvents()
    assert overlay.is_phrase_selecting() is True
    assert [w.display_word for w in overlay._word_widgets][:3] == ["A", "little", "bit"]

    # The pointer is a few pixels below the third word instead of exactly on it; the
    # nearest-word fallback keeps extending the selection instead of stalling.
    target = words[2]
    probe = target.mapToGlobal(QPoint(target.width() // 2, target.height() + 6))
    overlay._on_word_dragged(words[0], probe)
    assert [w.display_word for w in overlay._phrase_selected_widgets] == ["A", "little", "bit"]

    overlay._on_word_released(words[0])
    for _ in range(40):
        QApplication.processEvents()
        if win._tooltip.current_entry() is not None:
            break
        time.sleep(0.01)

    assert spoken == ["A little bit"]
    assert win._tooltip.current_word() == "A little bit"
    assert win._tooltip._is_phrase is True
    QApplication.processEvents()
    # The deferred cue is applied once the drag finishes.
    assert "Next cue" in overlay._current_en_text

    # The transcript drag protects its selection from the same hover-hide timer.
    view = win._sidebar._list_view
    view._selecting = True
    win._hide_tooltip_timer.stop()
    win._on_word_left()
    assert win._hide_tooltip_timer.isActive() is False
    view._selecting = False

    # Transcript word boxes also resolve across small gaps / vertical drift.
    idx = view.model().index(0, 0)
    row_rect = view.visualRect(idx)
    layout = view._delegate.get_layout_for_index(idx, max(220, row_rect.width()))
    word_indices = [i for i, wb in enumerate(layout.word_boxes) if wb.is_word]
    assert len(word_indices) >= 3
    first = layout.word_boxes[word_indices[0]]
    probe = QPoint(first.rect.center().x(), first.rect.bottom() + 8)
    assert view._nearest_word_box_index(layout, probe) == word_indices[0]

    win.close()


def test_phrase_drag_can_start_from_gap_or_punctuation(tmp_path, monkeypatch):
    """Selecting text should work when the press lands between words or on punctuation.

    Users select like in a browser: they press in the whitespace/punctuation around a
    word and drag. Those presses used to start dragging the whole subtitle card, so no
    letters ever highlighted.
    """
    monkeypatch.setenv("APPDATA", str(tmp_path))
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication([])

    srt = tmp_path / "gap.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nA little bit of opera goes a long way.\n\n",
        encoding="utf-8",
    )

    win = MainWindow()
    win.resize(1280, 720)
    win.show()
    QApplication.processEvents()
    win.settings.enabled = True
    win.settings.show_line_translation = False
    win.load_external_subtitle(srt)
    win._on_video_position(1500)
    QApplication.processEvents()

    from local_language_reactor.dictionary.service import MeaningGroup, WordEntry

    spoken: list[str] = []
    monkeypatch.setattr(win, "_pronounce_text", lambda text, audio_url="": spoken.append(text))
    monkeypatch.setattr(
        win.dict_service,
        "lookup_phrase",
        lambda text, accent="us": WordEntry(
            word=text,
            chinese_meanings=[MeaningGroup("释义", ["测试短语"])],
            chinese_summary="释义 测试短语",
            source="phrase",
            is_phrase=True,
            word_count=len(text.split()),
        ),
    )

    overlay = win._overlay
    words = overlay._word_widgets
    assert len(words) >= 5
    container = overlay._en_container

    def send(kind: QEvent.Type, global_pos: QPoint, button, buttons) -> None:
        event = QMouseEvent(
            kind,
            QPointF(container.rect().center()),
            QPointF(global_pos),
            button,
            buttons,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(container, event)
        QApplication.processEvents()

    r1 = QRect(words[1].mapToGlobal(QPoint(0, 0)), words[1].size())
    r2 = QRect(words[2].mapToGlobal(QPoint(0, 0)), words[2].size())
    gap = QPoint((r1.right() + r2.left()) // 2, r1.center().y())

    # Press in the small gap between "little" and "bit" — not on a word label.
    send(QEvent.Type.MouseButtonPress, gap, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
    assert overlay.is_phrase_selecting() is True
    anchor = overlay._phrase_anchor_idx
    assert anchor in (1, 2)
    assert overlay.is_dragging() is False

    # Drag to "of" and release.
    target = words[3].mapToGlobal(words[3].rect().center())
    send(QEvent.Type.MouseMove, target, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton)
    expected = " ".join(w.display_word for w in words[anchor:4])
    assert [w.display_word for w in overlay._phrase_selected_widgets] == expected.split()
    send(QEvent.Type.MouseButtonRelease, target, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)

    for _ in range(40):
        QApplication.processEvents()
        if win._tooltip.current_entry() is not None:
            break
        time.sleep(0.01)
    assert spoken == [expected]
    assert win._tooltip.current_word() == expected
    assert win._tooltip.current_is_phrase() is True

    # A pinned phrase card must not be replaced by hovering the word under the cursor.
    win._on_word_hovered("of", "of", "A little bit of opera", QRect(gap, QSize(20, 20)))
    end = time.monotonic() + 0.25
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert win._tooltip_visible is True
    assert win._tooltip.current_word() == expected
    assert win._tooltip.current_is_phrase() is True

    # Punctuation is part of the text line: labels are transparent to the mouse and the
    # word groups hosting them participate in drag selection.
    assert overlay._punct_widgets
    assert all(w.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents) for w in overlay._punct_widgets)
    assert len(overlay._selection_hosts) >= 2

    # The transcript must also accept a press in the spaces between painted words.
    win._hide_tooltip(resume=False)
    QApplication.processEvents()
    view = win._sidebar._list_view
    idx = view.model().index(0, 0)
    assert idx.isValid()
    row_rect = view.visualRect(idx)
    layout = view._delegate.get_layout_for_index(idx, max(220, row_rect.width()))
    word_boxes = [(i, wb) for i, wb in enumerate(layout.word_boxes) if wb.is_word]
    assert len(word_boxes) >= 3
    wb0 = layout.word_boxes[word_boxes[0][0]]
    wb1 = layout.word_boxes[word_boxes[1][0]]
    gap_local = QPoint((wb0.rect.right() + wb1.rect.left()) // 2, wb0.rect.center().y())
    press_pos = row_rect.topLeft() + gap_local
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(press_pos),
        QPointF(view.viewport().mapToGlobal(press_pos)),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    view.mousePressEvent(press)
    assert view.is_word_selecting() is True
    anchor = view._sel_anchor_idx
    assert anchor in (word_boxes[0][0], word_boxes[1][0])

    end_idx = word_boxes[2][0]
    expected_sidebar = " ".join(
        wb.text
        for i, wb in enumerate(layout.word_boxes)
        if wb.is_word and min(anchor, end_idx) <= i <= max(anchor, end_idx)
    )
    captured: list[str] = []
    view.phrase_selected.connect(lambda phrase, _context, _rect: captured.append(phrase))
    target_box = layout.word_boxes[end_idx]
    target_pos = row_rect.topLeft() + target_box.rect.center()
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(target_pos),
        QPointF(view.viewport().mapToGlobal(target_pos)),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    view.mouseMoveEvent(move)
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(target_pos),
        QPointF(view.viewport().mapToGlobal(target_pos)),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    view.mouseReleaseEvent(release)
    QApplication.processEvents()
    assert captured == [expected_sidebar]

    win.close()
