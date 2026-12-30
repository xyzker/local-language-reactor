# Local Language Reactor (本地英语 / 日语学习播放器)

基于 **PySide6 + libmpv** 打造的本地视频 / 音乐学习播放器，完整复刻 [youtube-language-reactor](file:///D:/project/youtube-language-reactor) 的交互式英语 / 日语学习体验，并内置**在线字幕与歌词搜索下载、本地/内嵌加载、专辑封面展示、时间轴校准、Whisper 本地语音识别生成字幕**全套工具，支持 MP4 / MKV / AVI / MOV / WebM / HEVC 等几乎全部本地视频格式，以及 MP3 / FLAC / WAV / M4A 等音乐格式。

## 核心功能

1. **全格式硬件解码播放 (`libmpv`)**
   - 直接拖入任意本地视频文件（MP4 / MKV / AVI / MOV / WebM / FLV / TS 等）或关联字幕即可播放。
   - **文件夹连播**：控制栏「⏮ 上一视频」/「⏭ 下一视频」按文件名自然顺序播放同文件夹的上一个 / 下一个视频（首个再往前回到最后一个，最后一个之后回到第一个）；当前视频播放结束时也会自动播放下一个（视频与音乐各自只在同类文件中连播）。
   - 相比浏览器原生 `<video>`，完整支持 MKV、HEVC (H.265)、AC3/DTS 多音轨与内嵌字幕轨道。
   - **多音轨切换**：控制栏「音轨 ▾」按钮或菜单「播放 → 音轨」可切换 MKV 内的多语言配音 / 评论音轨，并按视频自动记住上次选择。
   - **画面亮度调节**：控制栏「☀」按钮弹出亮度调节面板，可实时调整视频亮度（-100 ~ +100，0 为原始画面），面板「复位」或菜单「播放 → 恢复默认画面亮度」一键还原，亮度设置自动保存并沿用。
   - **进度条悬停时间提示**：鼠标悬停在进度条上即时显示光标位置对应的精确时间，轻量气泡跟随鼠标并自动限制在屏幕边缘，不影响播放。
2. **音乐播放、专辑封面与同步歌词 (LRC)**
   - **全格式音乐播放**：支持 MP3 / FLAC / WAV / M4A / AAC / OGG / OPUS / WMA / APE / AIFF / MKA / WV 等音频文件（可拖入、文件对话框、最近播放或关联打开）；音乐模式展示曲名 / 艺术家舞台并自动隐藏视频亮度控件。
   - **专辑封面展示与下载**：播放音乐时自动读取内嵌封面（MP3 ID3 APIC / FLAC PICTURE / M4A covr 等）或同目录 `cover.jpg` / `folder.png` / 同名图片 / 专辑名图片，在音乐舞台中央以圆角卡片显示并随窗口自适应缩放；没有封面时显示 ♪ 音乐背景和「⬇ 下载专辑封面」按钮（也可用菜单「播放 → 下载当前歌曲专辑封面...」），从**网易云音乐** / **iTunes** 按歌名、艺术家、专辑匹配搜索并保存到歌曲目录（以专辑名命名，如 `ため息.jpg`，同文件夹内所有曲目共用；无专辑信息时回退为歌曲同名图片），下载后立即展示并在下次自动加载。
   - **正确的元数据读取**：修复 Windows 下 WAV RIFF INFO 常见 GBK / Shift-JIS 标签被 libmpv 误判为 Big5/Latin-1 导致的乱码（例如 `柴田淳 / 夢 / ため息`），自动根据路径与文件名上下文选择正确编码。
   - **本地歌词当字幕**：自动发现同目录及 `Lyrics/` 下同名 `.lrc`（也支持 `<歌名>.netease.lrc` / `<歌名>.lrclib.lrc`），解析多时间戳、`[offset]`、增强逐字标签和双语翻译行，直接转换为可查词、可拖选、可 A/S/D 跳转、可校准的交互字幕；中英 / 中日双语歌词会自动开启中文翻译行。
   - **在线下载歌词**：菜单「字幕 → 🎵 搜索并下载歌词（LRC）...」、控制栏「🎵 歌词」或 `Ctrl+Shift+L` 打开字幕中心「🎵 歌词搜索与下载」页，聚合**网易云音乐公开接口**（通常含中文翻译）与 **LRCLIB**（开放同步歌词库，免 Key），根据歌名 / 艺术家 / 文件名自动预填搜索词；下载后保存为 `.lrc`（默认保存到歌曲同目录，不覆盖已有同名手写歌词）并立即加载为字幕轨。
3. **Language Reactor 同款交互英文字幕 / 日语字幕**
   - **学习语言自动检测 / 手动切换**：在设置中可选择「自动检测 / 英语 / 日语」（默认自动检测字幕文本）。日语字幕使用 MeCab+UniDic（`fugashi`）分词，并把 `食べました`、`使っています`、`帰らなければ` 等活用词尾重新合并后还原为词典形（`原形: 食べる`），查词显示假名读音（`たべる`）、词性中文释义与双语例句；助词/助动词（は・を・です・した・ない…）使用内置语法词条，避免误查同音汉字名词。
   - **悬停 / 点击查词**：鼠标悬停 (~135ms) 或点击字幕/侧边栏任意英文或日文单词，立即弹出释义卡片（英语：美/英 IPA 音标、词形还原、词性中文释义、双语例句、缩写还原；日语：假名读音、原形、词性中文释义、双语例句）。
   - **拖选多词查短语并朗读**：在字幕卡或右侧字幕栏中按住鼠标拖过多个单词，松开后自动查询**短语中文释义**、显示双语例句并**朗读整个短语**（日语按词边界拖选，自动无空格拼接）；鼠标移开后卡片自动关闭（与悬停单词一致），按 `R` 可将短语加入生词本。
   - **悬停自动暂停与恢复**：鼠标停留在单词上自动暂停，移开自动恢复；点击单词可固定卡片保持暂停。
   - **真人词典发音 + 本地 TTS 降级**：英语优先播放词典语音（自动本地缓存零延迟），日语优先使用有道日语发音（`le=jap`）并以 `ja-JP` 语音降级；离线自动降级为系统 TTS，支持美式/英式口音与语速调节。
   - **自由拖动字幕位置与字体样式**：鼠标按住字幕卡片边缘空白或顶部「⋮⋮ 拖动」可移动字幕（双击恢复默认）；在英文或日文行任意位置按住拖动即可选词查短语；支持字号/字体切换（含 Yu Gothic UI / Meiryo 日文字体）、双语中文整句翻译开关。
   - **整句中文翻译多源降级**：英语 `en→zh-CN`、日语 `ja→zh-CN` 均优先调用微软 Edge 免密钥网页翻译接口（一次请求可批量翻译多句、国内网络可直连），失败后自动降级到 Google（`translate.googleapis.com` → `clients5.google.com` 双通道）与 MyMemory；每个源独立冷却与失败退避，设置中可选择优先翻译源，并配有「测试翻译源」按钮实时显示各端点延迟与可用性。
4. **右侧同步时间轴字幕栏**
   - 虚拟化高性能渲染，长电影数千句台词秒开；支持全文搜索、点击时间戳跳转播放、当前句高亮自动跟随、生词与已收藏短语的金色连续下划线标记。
5. **生词本与 CSV 导出**
   - 查词时按 `R` 或点击 `★` 收藏，在生词本管理中搜索、朗读、删除并导出带 UTF-8 BOM 的 CSV（Excel / Anki 直接导入）。
6. **搜索 / 下载 / 加载 / 校准字幕中心 (`Ctrl+F` / `Ctrl+K`)**
   - **在线搜索与下载**：并发支持 **迅雷指纹库 (CID)**、**射手指纹库 (Shooter Hash)**、**ASSRT (伪射手)** 搜索，并支持在设置中可选填写 OpenSubtitles / ASSRT Token / SubDL Key。自动解压 `.zip` 字幕并可保存到视频同目录。
   - **中英双语专搜（内容校验）**：搜索栏选择「中英双语 (已验证)」后，会使用 OpenSubtitles `zhe` 双语标签、ASSRT `langdou` 双语标记与双语关键词筛选，并**下载排名前 10 的候选逐句校验**，只保留同一句同时含英文与中文的字幕（标注 ✅ 通过率），自动排除纯中文 / 纯英文。加载后自动开启「显示双语整句中文翻译」，直接显示字幕自带的中文行，无需再调用翻译接口。
   - **日语字幕搜索**：搜索栏新增「日语 (JA)」语言筛选，聚合 OpenSubtitles / 迅雷 / 射手 / YTS-Subs / ASSRT / SubDL 的日语字幕；解析器支持 `日语原文 + 中文译文` 双语行分离并自动开启中文译文。
   - **本地与内嵌字幕加载**：自动发现同目录及 `Subs/` 字幕文件，内置纯 Python Matroska EBML 解析器直接提取 `.mkv` 内嵌 SRT/ASS 文本轨道（无需额外安装 ffmpeg），自动识别英语/日语及双语字幕。
   - **时间轴校准**：
     - 侧边栏快捷微调 (`-0.5s` / `-0.1s` / `对齐当前` / `+0.1s` / `+0.5s`，快捷键 `[` / `]`)；
     - 字幕校准窗口支持**整体毫秒平移**、**单点一键对齐当前播放时间**、**双点线性拉伸校准（解决 23.976 ↔ 25fps 越往后越不同步）**、以及**导出校准后 `.srt`**。
7. **本地视频 AI 字幕生成（Whisper，英语 / 日语）**
   - 菜单「字幕 → 🎙 生成字幕（Whisper：英语 / 日语）...」或 `Ctrl+G` 打开「字幕中心 → 🎙 生成字幕 (Whisper)」。
   - 基于开源项目 [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)（CTranslate2 + Whisper，内置 PyAV 解码视频，无需另装 ffmpeg），**完全本地推理**，视频音频不上传；支持**日语、英语或自动检测**，自动检测到其他语言会明确提示。
   - 可选择模型 `tiny / base / small / medium / large-v3 / large-v3-turbo`（默认 `small`；日语推荐 `medium`、`large-v3` 或 `large-v3-turbo`）和计算设备「自动（优先 GPU）/ GPU (CUDA) / CPU」。首次使用某模型会自动从 Hugging Face 下载（`small` 约 460MB，`large-v3` 约 3GB），之后离线可用。
   - **GPU (CUDA) 加速**：无需管理员权限或单独安装 CUDA Toolkit，可选装 pip 自带运行库：
     ```powershell
     uv pip install --python .venv\Scripts\python.exe nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12
     ```
     （即 `uv sync --extra gpu` 对应的可选依赖，约 2GB）。程序启动识别时会自动把 `.venv\Lib\site-packages\nvidia\*\bin` 加入 DLL 搜索路径；缺少这些 DLL 或 GPU 不可用时会自动回退到 CPU，不影响使用。
   - 实时进度条与识别文本预览，可随时取消；完成后保存为同目录 `视频名.whisper.<ja|en>.srt`（或应用数据目录）并**自动加载为当前字幕轨**，随后可直接使用日语/英语查词、拖选短语、整句中文翻译与时间轴校准。
   - **AI 字幕优化（OpenCode Go · 默认 `deepseek-v4.1-flash`）**：初版 Whisper 字幕保存后，如果已在「设置 → 🤖 AI 字幕优化」中填写 OpenCode Go API Key 并开启优化，会按批把**视频标题、媒体信息（歌手 / 专辑）、初版字幕内容以及前后文 context** 发送给大模型，校正听写错词、同音字、专有名词、标点等问题；所有原始时间轴保持不变，模型只返回修正后的文本行。模型还会在回复的 `recheck` 中标记疑似幻觉、乱码或无法从文本判断的对白；这些音频片段随后会用原有偏移窗口重新识别逻辑（`faster-whisper`）重新识别并写回字幕，因此原来的启发式重新识别现在在大模型返回之后执行（AI 请求整体失败时仍会自动回退到原有启发式重新识别，兜底保留初版）。请求格式参考 `dual-sub-replay`：`POST https://opencode.ai/inference/go/openai/v1/chat/completions`，携带 `Authorization: Bearer <API Key>`、`User-Agent` 和 OpenCode Go 要求的 `x-opencode-session`（同一轮优化复用同一会话 ID）；接口失败、额度不足或取消时自动保留并加载 Whisper 初版字幕，不影响本地生成。可在生成页取消勾选「启用 AI 字幕优化」只使用本地 Whisper，或点击「AI 设置...」直接打开配置。

## 快捷键一览

| 按键 | 功能 |
|---|---|
| `A` | 上一句字幕（精确跳转到上一条英文字幕开头） |
| `S` | 重播当前句（从头播放当前英文字幕） |
| `D` | 下一句字幕（精确跳转到下一条英文字幕开头） |
| `Space` / 空白处左键 | 播放 / 暂停 |
| `←` / `→` | 快退 5 秒 / 快进 5 秒 |
| `↑` / `↓` | 音量 +5% / -5% |
| `Shift + ↑` / `Shift + ↓` | 画面亮度 +5 / -5（点击控制栏 ☀ 打开亮度面板） |
| `R` | 打开释义卡片时加入 / 移出生词本（单词或拖选短语） |
| `Esc` | 关闭查词卡片（因查词暂停则自动恢复） / 退出全屏 |
| `F` / 双击画面 | 进入 / 退出全屏 |
| `T` | 打开 / 关闭右侧字幕侧边栏 |
| `[` / `]` | 字幕提前 0.1 秒 / 延后 0.1 秒 |
| `Ctrl+F` | 搜索并下载在线字幕（支持英/日/中/中英双语） |
| `Ctrl+K` | 打开时间轴校准工具 |
| `Ctrl+G` | 打开 Whisper 本地字幕生成（日语 / 英语） |
| `Ctrl+Shift+L` | 搜索并下载同步歌词（LRC）并加载为字幕 |
| `Ctrl+Alt+A` | 重新初始化音频输出（长时间暂停后恢复播放无声音时） |

## 启动方式

双击根目录下的 `启动播放器.lnk`（无终端窗口，推荐；也可将视频或音乐文件直接拖到该快捷方式或 `启动播放器.bat` 上打开），或在终端中运行：

```powershell
cd D:\project\local-language-reactor
.venv\Scripts\python.exe -m local_language_reactor
```

## 设为默认播放器 / 从文件夹直接打开

首次启动时，程序会在后台自动注册为视频文件的候选打开方式（仅写入当前用户 `HKCU`，无需管理员权限）：

- **右键菜单**：在资源管理器中右键视频 →「用 Local Language Reactor 打开」（Windows 11 位于「显示更多选项」中）；
- **打开方式**：在「打开方式 / 选择其他应用」列表和 Windows「设置 → 应用 → 默认应用」中显示 `Local Language Reactor`；
- 注册的视频格式：`.mp4` `.mkv` `.avi` `.mov` `.webm` `.flv` `.wmv` `.m4v` `.ts` `.mts` `.m2ts` `.mpg` `.mpeg` `.vob` `.rmvb` `.rm` `.ogv` `.ogm` `.3gp` `.3g2` `.asf` `.divx` `.f4v` `.wtv`。
- 注册的音频格式：`.mp3` `.flac` `.wav` `.m4a` `.m4b` `.aac` `.ogg` `.oga` `.opus` `.wma` `.ape` `.aiff` `.aif` `.mka` `.wv`。

应用内入口：菜单 **「文件 → 设为默认播放器（文件关联）...」**。

### 关于 Windows 11 的默认播放器限制

Windows 10/11 禁止程序静默修改默认应用（`UserChoice` 受系统保护），因此本程序**不会也无法**在后台偷偷把默认播放器改掉。点击上述菜单后：

1. 程序会完成文件关联注册，并显示当前有多少种视频 / 音频格式已由本播放器默认打开；
2. 点击对话框中的「打开默认应用设置」，会直接进入「设置 → 应用 → 默认应用」里 `Local Language Reactor` 的页面（`ms-settings:defaultapps?registeredAppUser=Local%20Language%20Reactor`）；
3. 在页面中点击「设为默认」；若没有该按钮，请逐个点击视频 / 音频格式 → 选择 `Local Language Reactor` →「设为默认」；
4. 完成后即可在文件夹里直接双击视频或音乐文件播放。

如果不想修改默认播放器，也可以直接在文件夹里通过右键菜单打开：

- 右键视频 →「用 Local Language Reactor 打开」（Windows 11 先点「显示更多选项」）；
- 或右键视频 →「打开方式」→「选择其他应用」→ `Local Language Reactor` →「始终」。

命令行管理文件关联：

```powershell
cd D:\project\local-language-reactor
.venv\Scripts\python.exe -m local_language_reactor.file_association --force             # 注册 / 更新
.venv\Scripts\python.exe -m local_language_reactor.file_association --open-settings   # 注册并打开默认应用设置
.venv\Scripts\python.exe -m local_language_reactor.file_association --status          # 查看各格式是否已是默认
.venv\Scripts\python.exe -m local_language_reactor.file_association --unregister      # 移除关联与右键菜单
```

移动项目目录或重建 `.venv` 后，请用新路径运行一次 `--force` 更新注册的启动命令。

## 固定到任务栏

本程序由 `pythonw.exe -m local_language_reactor` 启动，Windows 默认会把运行中的窗口固定成一个**没有启动参数的 `pythonw.exe`**，点击它只会闪一下 Python 而不会打开播放器。

为此程序首次启动时会在开始菜单注册同名快捷方式 `Local Language Reactor`，并为它和运行进程设置相同的 `AppUserModelID`，Windows 固定到任务栏时就会使用该快捷方式（完整启动参数 + 应用图标）：

1. 启动播放器；
2. 右键任务栏上的播放器按钮 →「固定到任务栏」；
3. 若之前固定过失效的 Python 图标，请先右键它 →「从任务栏取消固定」，再重新固定。

也可以：

- 在应用内选择「文件 → 固定到任务栏...」，查看快捷方式位置或修复注册；
- 在开始菜单搜索 `Local Language Reactor`，右键 →「固定到任务栏」；
- 手动重建注册（例如项目目录被移动或解释器更换后）：

```powershell
cd D:\project\local-language-reactor
.venv\Scripts\python.exe -m local_language_reactor.taskbar --force
```

程序每次启动都会在后台自检该快捷方式，路径/图标/解释器变化时自动重建。
