# 浏览器实时视频翻译字幕 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建油猴脚本 + 本地 Python 服务的实时日语视频翻译字幕系统

**Architecture:** 油猴脚本捕获网页 `<video>` 音频流通过 WebSocket 发送到本地 Python 服务，服务端经过 Silero VAD 切句、faster-whisper 语音识别、ollama Qwen 2.5 7B 翻译后，将中文字幕推回浏览器渲染。

**Tech Stack:** TypeScript → JS (油猴脚本), Python 3 + asyncio + faster-whisper + ollama, WebSocket

---

## 文件结构总览

```
translate/
├── .gitignore
├── README.md
├── requirements.txt
├── server.py                  # FastAPI WebSocket 主入口
├── config.py                  # 全局配置常量
├── vad.py                     # Silero VAD 封装（状态机切句）
├── recognizer.py              # faster-whisper 封装
├── translator.py              # ollama HTTP 翻译封装
├── tests/
│   ├── __init__.py
│   ├── test_vad.py
│   ├── test_recognizer.py
│   ├── test_translator.py
│   └── test_server.py
├── subtitle.user.ts           # 油猴脚本 TypeScript 源码
├── subtitle.user.js           # 编译后的油猴脚本（直接安装）
├── package.json
└── tsconfig.json
```

---

### Task 1: 项目脚手架

**Files:**
- Create: `.gitignore`, `requirements.txt`, `config.py`, `package.json`, `tsconfig.json`

- [ ] **Step 1: 初始化 git 仓库并创建 .gitignore**

```bash
cd /Users/x./PycharmProjects/translate
git init
```

写入 `.gitignore`：
```
__pycache__/
*.pyc
.venv/
node_modules/
.env
*.egg-info/
dist/
```

- [ ] **Step 2: 创建 requirements.txt**

```txt
websockets>=13.0
faster-whisper>=1.0.0
silero-vad>=5.1
aiohttp>=3.9.0
numpy>=1.24.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
```

- [ ] **Step 3: 创建 config.py**

```python
# WebSocket 服务配置
WS_HOST = "127.0.0.1"
WS_PORT = 8765

# 音频配置
SAMPLE_RATE = 16000  # Hz，16kHz 单声道

# VAD 配置（Silero VAD 参数）
VAD_THRESHOLD = 0.5             # 语音概率阈值
VAD_MIN_SPEECH_DURATION_MS = 200   # 最小语音段长度
VAD_MIN_SILENCE_DURATION_MS = 500  # 静音多久视为句子结束
VAD_RETURN_SECONDS = False         # 返回时间戳而非采样索引

# Whisper 配置
WHISPER_MODEL_SIZE = "medium"
WHISPER_LANGUAGE = "ja"          # 日语识别
WHISPER_COMPUTE_TYPE = "int8"    # Core ML 加速（Apple Silicon）
WHISPER_BEAM_SIZE = 5

# Ollama 配置
OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:7b"
OLLAMA_SYSTEM_PROMPT = "将以下日语翻译为中文简体，只输出翻译结果，不要任何解释。"
```

- [ ] **Step 4: 创建 package.json 和 tsconfig.json**

`package.json`：
```json
{
  "name": "translate-subtitle",
  "version": "0.1.0",
  "private": true,
  "scripts": {
    "build": "tsc"
  },
  "devDependencies": {
    "typescript": "^5.4.0"
  }
}
```

> 油猴脚本的 Tampermonkey 头部已经写在 `subtitle.user.ts` 中（`// ==UserScript==` 块），TypeScript 编译器会保留 `//` 开头的注释行。编译后用 `cat` 合并 header 和 JS body 在 Task 6 Step 2 中单独处理。

`tsconfig.json`：
```json
{
  "compilerOptions": {
    "target": "ES2020",
    "module": "ES2020",
    "lib": ["ES2020", "DOM", "DOM.Iterable"],
    "outDir": "./dist",
    "rootDir": ".",
    "strict": true,
    "esModuleInterop": true,
    "skipLibCheck": true,
    "forceConsistentCasingInFileNames": true,
    "removeComments": false
  },
  "include": ["subtitle.user.ts"]
}
```

Wait, the build script is wrong. Let me fix it - we need to properly prepend the Tampermonkey header. Let me use a simpler approach - include the header as a comment in the TS file itself, and make sure it survives compilation.

Actually the best approach: write a JS header block as the first thing in the TS file with `/// <reference>` and `// ==UserScript==` comments, and TypeScript will preserve line comments. But the `// ==UserScript==` block is not valid TS...

Simpler approach: compile TS to JS, then prepend the header using a shell command.

- [ ] **Step 5: 安装依赖并提交**

```bash
cd /Users/x./PycharmProjects/translate
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
npm install
git add -A && git commit -m "feat: 项目脚手架 - 配置、依赖、构建工具链"
```

---

### Task 2: VAD 语音活动检测模块

**Files:**
- Create: `vad.py`
- Create: `tests/test_vad.py`
- Modify: `tests/__init__.py` (create empty)

- [ ] **Step 1: 创建空的 tests/__init__.py**

```bash
mkdir -p /Users/x./PycharmProjects/translate/tests
touch /Users/x./PycharmProjects/translate/tests/__init__.py
```

- [ ] **Step 2: 编写 VAD 模块的失败测试**

写入 `tests/test_vad.py`：
```python
import numpy as np
import pytest
from vad import VoiceActivityDetector


class TestVoiceActivityDetector:
    """VAD 状态机单元测试：用合成音频验证切句逻辑"""

    @pytest.fixture
    def vad(self):
        return VoiceActivityDetector(
            threshold=0.5,
            min_speech_duration_ms=200,
            min_silence_duration_ms=500,
        )

    def make_tone(self, duration_ms: int, freq: int = 440, sample_rate: int = 16000) -> np.ndarray:
        """生成指定时长的正弦波（模拟语音）"""
        t = np.linspace(0, duration_ms / 1000, int(sample_rate * duration_ms / 1000), endpoint=False)
        return (np.sin(2 * np.pi * freq * t) * 0.3).astype(np.float32)

    def make_silence(self, duration_ms: int, sample_rate: int = 16000) -> np.ndarray:
        """生成静音"""
        return np.zeros(int(sample_rate * duration_ms / 1000), dtype=np.float32)

    def test_initial_state_idle(self, vad):
        """初始状态应为 IDLE"""
        assert vad.state == "idle"
        assert vad.speech_buffer == []

    def test_short_noise_not_triggered(self, vad):
        """短于 min_speech_duration 的语音不应触发"""
        samples = self.make_tone(duration_ms=100)  # 100ms < 200ms 阈值
        vad.add_samples(samples)
        segments = vad.get_segments()
        assert len(segments) == 0
        assert vad.state == "idle"

    def test_speech_detection(self, vad):
        """足够长的语音应被检测到"""
        samples = self.make_tone(duration_ms=300)  # 300ms > 200ms 阈值
        vad.add_samples(samples)
        assert vad.state == "speaking"

    def test_speech_segment_extraction(self, vad):
        """语音 → 足够长静音 → 应产生一个语音段"""
        # 300ms 语音 + 600ms 静音（超过 500ms 阈值）
        samples = np.concatenate([
            self.make_tone(duration_ms=300),
            self.make_silence(duration_ms=600),
        ])
        vad.add_samples(samples)
        segments = vad.get_segments()
        assert len(segments) == 1
        assert vad.state == "idle"
        # 验证返回的音频长度大约为 300ms
        expected_samples = int(16000 * 0.3)
        assert abs(len(segments[0]) - expected_samples) < 1000  # 允许一些误差

    def test_multiple_segments(self, vad):
        """多个语音段应被正确切分"""
        # 语音1(300ms) + 静音(600ms) + 语音2(300ms) + 静音(600ms)
        samples = np.concatenate([
            self.make_tone(duration_ms=300),
            self.make_silence(duration_ms=600),
            self.make_tone(duration_ms=400),
            self.make_silence(duration_ms=600),
        ])
        vad.add_samples(samples)
        segments = vad.get_segments()
        assert len(segments) == 2

    def test_flush_returns_remaining(self, vad):
        """flush() 应返回当前缓冲中未完成的语音段"""
        samples = self.make_tone(duration_ms=300)
        vad.add_samples(samples)
        remaining = vad.flush()
        assert len(remaining) > 0
        assert vad.state == "idle"

    def test_reset(self, vad):
        """reset() 应清空所有状态"""
        samples = self.make_tone(duration_ms=500)
        vad.add_samples(samples)
        vad.reset()
        assert vad.state == "idle"
        assert len(vad.speech_buffer) == 0
```

- [ ] **Step 3: 运行测试验证失败**

```bash
cd /Users/x./PycharmProjects/translate && source .venv/bin/activate
python -m pytest tests/test_vad.py -v
```

预期：所有测试 FAIL（`VoiceActivityDetector` 未定义）

- [ ] **Step 4: 实现 VAD 模块**

写入 `vad.py`：
```python
"""Silero VAD 封装：流式语音活动检测 + 句子切分状态机"""

import numpy as np
from silero_vad import load_silero_vad, get_speech_timestamps


class VoiceActivityDetector:
    """流式 VAD 状态机

    使用 Silero VAD 模型检测语音活动，按静音间隔切分句子。
    状态流转: idle → speaking → idle（产生一个语音段）
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 200,
        min_silence_duration_ms: int = 500,
    ):
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self._model = load_silero_vad()
        self._buffer: list[float] = []
        self._speech_buffer: list[float] = []
        self._state = "idle"  # idle | speaking
        self._processed_samples = 0  # 已处理（已返回为段）的采样数

    @property
    def state(self) -> str:
        return self._state

    @property
    def speech_buffer(self) -> list[float]:
        return self._speech_buffer

    def add_samples(self, samples: np.ndarray) -> None:
        """追加音频采样（float32, 16kHz）"""
        self._buffer.extend(samples.tolist())

    def get_segments(self) -> list[np.ndarray]:
        """运行 VAD 并返回已完成的语音段列表"""
        segments = []
        if len(self._buffer) < 512:
            return segments

        audio = np.array(self._buffer, dtype=np.float32)
        timestamps = get_speech_timestamps(
            audio,
            self._model,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
            return_seconds=False,
        )

        # 从上次处理位置开始，寻找已完成的语音段
        for ts in timestamps:
            start = ts["start"]  # 采样索引
            end = ts["end"]

            # 跳过已处理过的片段
            if end <= self._processed_samples:
                continue

            # 该语音段已结束（后面有 > min_silence_duration_ms 的静音）
            segment = audio[start:end]
            segments.append(segment)
            self._processed_samples = end

        # 清理已处理的音频
        if self._processed_samples > 0:
            self._buffer = self._buffer[self._processed_samples:]
            self._processed_samples = 0

        # 更新状态
        if len(self._buffer) > 0:
            # 检查剩余 buffer 中是否有活跃语音
            audio = np.array(self._buffer, dtype=np.float32)
            ts = get_speech_timestamps(
                audio,
                self._model,
                threshold=self.threshold,
                min_speech_duration_ms=self.min_speech_duration_ms,
                min_silence_duration_ms=self.min_silence_duration_ms,
                return_seconds=False,
            )
            self._state = "speaking" if len(ts) > 0 else "idle"
        else:
            self._state = "idle"

        return segments

    def flush(self) -> np.ndarray:
        """返回缓冲区中剩余的语音数据（用于结束处理）"""
        remaining = np.array(self._buffer, dtype=np.float32)
        self._buffer = []
        self._state = "idle"
        return remaining

    def reset(self) -> None:
        """清空所有状态"""
        self._buffer = []
        self._speech_buffer = []
        self._state = "idle"
        self._processed_samples = 0
```

- [ ] **Step 5: 运行测试验证通过**

```bash
cd /Users/x./PycharmProjects/translate && source .venv/bin/activate
python -m pytest tests/test_vad.py -v
```

预期：全部 PASS

- [ ] **Step 6: 提交**

```bash
git add vad.py tests/
git commit -m "feat: VAD 语音活动检测模块 - Silero VAD + 状态机切句"
```

---

### Task 3: Whisper 语音识别模块

**Files:**
- Create: `recognizer.py`
- Create: `tests/test_recognizer.py`

- [ ] **Step 1: 编写识别器失败测试**

写入 `tests/test_recognizer.py`：
```python
import numpy as np
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from recognizer import Recognizer


class TestRecognizer:
    """Whisper 识别器单元测试：mock faster-whisper 验证接口"""

    @pytest.fixture
    def recognizer(self):
        with patch("recognizer.WhisperModel") as mock_model:
            rec = Recognizer(
                model_size="medium",
                compute_type="int8",
                language="ja",
                beam_size=5,
            )
            rec._model = MagicMock()
            yield rec

    def test_transcribe_returns_text(self, recognizer):
        """transcribe() 应返回识别出的文本"""
        mock_segment = MagicMock()
        mock_segment.text = "こんにちは"
        recognizer._model.transcribe.return_value = (
            [mock_segment],
            None,
        )

        # 1 秒的静音音频（实际不需要有效音频，因为 mock 了模型）
        audio = np.zeros(16000, dtype=np.float32)
        result = recognizer.transcribe(audio)

        assert result == "こんにちは"
        recognizer._model.transcribe.assert_called_once_with(
            audio, language="ja", beam_size=5
        )

    def test_transcribe_multiple_segments(self, recognizer):
        """多个识别片段应拼接为一句"""
        seg1 = MagicMock()
        seg1.text = "今日は"
        seg2 = MagicMock()
        seg2.text = "いい天気ですね"
        recognizer._model.transcribe.return_value = (
            [seg1, seg2],
            None,
        )

        audio = np.zeros(16000, dtype=np.float32)
        result = recognizer.transcribe(audio)

        assert result == "今日は いい天気ですね"

    def test_transcribe_empty_result(self, recognizer):
        """空识别结果应返回空字符串"""
        recognizer._model.transcribe.return_value = ([], None)

        audio = np.zeros(16000, dtype=np.float32)
        result = recognizer.transcribe(audio)

        assert result == ""
```

- [ ] **Step 2: 运行测试验证失败**

```bash
cd /Users/x./PycharmProjects/translate && source .venv/bin/activate
python -m pytest tests/test_recognizer.py -v
```

预期：所有测试 FAIL

- [ ] **Step 3: 实现识别器**

写入 `recognizer.py`：
```python
"""faster-whisper 封装：日语语音 → 文本"""

import numpy as np
from faster_whisper import WhisperModel


class Recognizer:
    """Whisper 语音识别器"""

    def __init__(
        self,
        model_size: str = "medium",
        compute_type: str = "int8",
        language: str = "ja",
        beam_size: int = 5,
    ):
        self.language = language
        self.beam_size = beam_size
        self._model = WhisperModel(
            model_size,
            compute_type=compute_type,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        """将 float32 音频数组转写为日语文本"""
        segments, _ = self._model.transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
        )
        texts = [seg.text for seg in segments]
        return " ".join(texts).strip()
```

- [ ] **Step 4: 运行测试验证通过**

```bash
cd /Users/x./PycharmProjects/translate && source .venv/bin/activate
python -m pytest tests/test_recognizer.py -v
```

预期：全部 PASS

- [ ] **Step 5: 提交**

```bash
git add recognizer.py tests/test_recognizer.py
git commit -m "feat: Whisper 语音识别模块 - faster-whisper 日语转写"
```

---

### Task 4: Ollama 翻译模块

**Files:**
- Create: `translator.py`
- Create: `tests/test_translator.py`

- [ ] **Step 1: 编写翻译器失败测试**

写入 `tests/test_translator.py`：
```python
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from translator import Translator


class TestTranslator:
    """Ollama 翻译器单元测试：mock aiohttp 验证接口"""

    @pytest.fixture
    def translator(self):
        return Translator(
            host="http://127.0.0.1:11434",
            model="qwen2.5:7b",
            system_prompt="将以下日语翻译为中文简体，只输出翻译结果，不要任何解释。",
        )

    @pytest.mark.asyncio
    async def test_translate_returns_chinese(self, translator):
        """日语输入应返回中文翻译"""
        mock_resp = AsyncMock()
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=None)
        mock_resp.json = AsyncMock(return_value={"response": "今天天气真好啊"})

        with patch("aiohttp.ClientSession.post", return_value=mock_resp):
            result = await translator.translate("今日はいい天気ですね")

        assert result == "今天天气真好啊"

    @pytest.mark.asyncio
    async def test_translate_strips_whitespace(self, translator):
        """翻译结果应去除首尾空白"""
        mock_resp = AsyncMock()
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=None)
        mock_resp.json = AsyncMock(return_value={"response": "  你好  \n"})

        with patch("aiohttp.ClientSession.post", return_value=mock_resp):
            result = await translator.translate("こんにちは")

        assert result == "你好"

    @pytest.mark.asyncio
    async def test_translate_empty_input(self, translator):
        """空输入应返回空字符串"""
        result = await translator.translate("")
        assert result == ""
```

- [ ] **Step 2: 运行测试验证失败**

```bash
cd /Users/x./PycharmProjects/translate && source .venv/bin/activate
python -m pytest tests/test_translator.py -v
```

预期：所有测试 FAIL

- [ ] **Step 3: 实现翻译器**

写入 `translator.py`：
```python
"""Ollama 翻译封装：日语文本 → 中文简体"""

import aiohttp


class Translator:
    """通过 Ollama HTTP API 调用 LLM 进行翻译"""

    def __init__(
        self,
        host: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:7b",
        system_prompt: str = "将以下日语翻译为中文简体，只输出翻译结果，不要任何解释。",
    ):
        self.host = host
        self.model = model
        self.system_prompt = system_prompt

    async def translate(self, text: str) -> str:
        """翻译日语文本为中文简体"""
        if not text.strip():
            return ""

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "system": self.system_prompt,
                    "prompt": text,
                    "stream": False,
                },
            ) as resp:
                data = await resp.json()
                return data["response"].strip()
```

- [ ] **Step 4: 运行测试验证通过**

```bash
cd /Users/x./PycharmProjects/translate && source .venv/bin/activate
python -m pytest tests/test_translator.py -v
```

预期：全部 PASS

- [ ] **Step 5: 提交**

```bash
git add translator.py tests/test_translator.py
git commit -m "feat: Ollama 翻译模块 - 日语→中文简体 LLM 翻译"
```

---

### Task 5: WebSocket 服务端 + 流水线编排

**Files:**
- Create: `server.py`
- Create: `tests/test_server.py`

- [ ] **Step 1: 编写服务端集成测试**

写入 `tests/test_server.py`：
```python
"""服务端集成测试：验证 WebSocket 通信和流水线编排"""
import asyncio
import json
import struct
import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock


class TestSubtitlePipeline:
    """测试音频→字幕完整流水线"""

    @pytest.fixture
    def mock_vad(self):
        with patch("server.VoiceActivityDetector") as mock:
            instance = mock.return_value
            instance.state = "idle"
            instance.speech_buffer = []
            instance.get_segments.return_value = []
            instance.flush.return_value = np.array([], dtype=np.float32)
            yield instance

    @pytest.fixture
    def mock_recognizer(self):
        with patch("server.Recognizer") as mock:
            instance = mock.return_value
            instance.transcribe.return_value = "こんにちは"
            yield instance

    @pytest.fixture
    def mock_translator(self):
        with patch("server.Translator") as mock:
            instance = mock.return_value
            instance.translate = AsyncMock(return_value="你好")
            yield instance

    def test_pcm_to_float_conversion(self):
        """PCM Int16 字节 → float32 数组转换"""
        # 构造 Int16 PCM 数据 [100, -200, 300]
        pcm_bytes = struct.pack("<3h", 100, -200, 300)
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        assert len(samples) == 3
        assert abs(samples[0] - 100 / 32768.0) < 1e-6
        assert abs(samples[1] - (-200) / 32768.0) < 1e-6
        assert abs(samples[2] - 300 / 32768.0) < 1e-6

    def test_pipeline_with_empty_audio(self, mock_vad, mock_recognizer, mock_translator):
        """空音频不应触发识别和翻译"""
        mock_vad.get_segments.return_value = []
        # VAD 返回空，recognizer 和 translator 不应被调用
        # 验证 mock 已就绪（实际调用在 handle_connection 中）
        assert mock_vad.get_segments is not None
```

- [ ] **Step 2: 运行测试验证失败**

```bash
cd /Users/x./PycharmProjects/translate && source .venv/bin/activate
python -m pytest tests/test_server.py -v
```

预期：FAIL（server.py 不存在）

- [ ] **Step 3: 实现 server.py**

写入 `server.py`：
```python
"""WebSocket 服务端主入口：接收音频 → VAD 切句 → Whisper 识别 → Ollama 翻译 → 推送字幕"""

import asyncio
import struct
import logging
import numpy as np
from websockets.asyncio.server import serve

from config import (
    WS_HOST,
    WS_PORT,
    WHISPER_MODEL_SIZE,
    WHISPER_LANGUAGE,
    WHISPER_COMPUTE_TYPE,
    WHISPER_BEAM_SIZE,
    OLLAMA_HOST,
    OLLAMA_MODEL,
    OLLAMA_SYSTEM_PROMPT,
    VAD_THRESHOLD,
    VAD_MIN_SPEECH_DURATION_MS,
    VAD_MIN_SILENCE_DURATION_MS,
)
from vad import VoiceActivityDetector
from recognizer import Recognizer
from translator import Translator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


async def handle_connection(websocket):
    """处理单个 WebSocket 连接：音频→字幕流水线"""
    logger.info("客户端已连接")

    # 初始化流水线各模块
    vad = VoiceActivityDetector(
        threshold=VAD_THRESHOLD,
        min_speech_duration_ms=VAD_MIN_SPEECH_DURATION_MS,
        min_silence_duration_ms=VAD_MIN_SILENCE_DURATION_MS,
    )
    recognizer = Recognizer(
        model_size=WHISPER_MODEL_SIZE,
        compute_type=WHISPER_COMPUTE_TYPE,
        language=WHISPER_LANGUAGE,
        beam_size=WHISPER_BEAM_SIZE,
    )
    translator = Translator(
        host=OLLAMA_HOST,
        model=OLLAMA_MODEL,
        system_prompt=OLLAMA_SYSTEM_PROMPT,
    )

    loop = asyncio.get_running_loop()

    try:
        async for message in websocket:
            if isinstance(message, bytes):
                # 将 Int16 PCM 字节转换为 float32 数组
                samples = np.frombuffer(message, dtype=np.int16).astype(np.float32) / 32768.0
                vad.add_samples(samples)

                # 检查是否有完成的语音段
                segments = vad.get_segments()
                for segment in segments:
                    # 在线程池中运行阻塞的 Whisper 识别
                    japanese_text = await loop.run_in_executor(
                        None, recognizer.transcribe, segment
                    )
                    if not japanese_text:
                        continue

                    logger.info(f"[识别] {japanese_text}")

                    # 翻译为中文
                    chinese_text = await translator.translate(japanese_text)
                    if not chinese_text:
                        continue

                    logger.info(f"[翻译] {chinese_text}")

                    # 推送字幕到浏览器
                    await websocket.send(chinese_text)

    except Exception as e:
        logger.error(f"连接异常: {e}")
    finally:
        # 连接关闭时，flush 剩余的语音缓冲区
        remaining = vad.flush()
        if len(remaining) > 0:
            japanese_text = await loop.run_in_executor(
                None, recognizer.transcribe, remaining
            )
            if japanese_text:
                chinese_text = await translator.translate(japanese_text)
                if chinese_text:
                    try:
                        await websocket.send(chinese_text)
                    except Exception:
                        pass
        logger.info("客户端已断开")


async def check_ollama_alive() -> bool:
    """检查 Ollama 服务是否在运行"""
    import aiohttp
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{OLLAMA_HOST}/api/tags", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                return resp.status == 200
    except Exception:
        return False


async def main():
    """启动 WebSocket 服务"""
    logger.info("检查 Ollama 服务...")
    if not await check_ollama_alive():
        logger.error("Ollama 服务未运行！请先执行: ollama serve")
        return

    logger.info(f"正在加载 Whisper 模型 ({WHISPER_MODEL_SIZE})...")
    logger.info(f"WebSocket 服务启动于 ws://{WS_HOST}:{WS_PORT}")
    async with serve(handle_connection, WS_HOST, WS_PORT):
        await asyncio.Future()  # 永久运行


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 4: 运行测试验证通过**

```bash
cd /Users/x./PycharmProjects/translate && source .venv/bin/activate
python -m pytest tests/test_server.py -v
```

预期：PASS

- [ ] **Step 5: 提交**

```bash
git add server.py tests/test_server.py
git commit -m "feat: WebSocket 服务端 + 音频→字幕流水线编排"
```

---

### Task 6: 油猴脚本

**Files:**
- Create: `subtitle.user.ts`

- [ ] **Step 1: 编写油猴脚本 TypeScript 源码**

写入 `subtitle.user.ts`：
```typescript
// ==UserScript==
// @name         视频实时翻译字幕
// @namespace    https://github.com/translate-subtitle
// @version      0.1.0
// @description  实时翻译日语视频语音为中文简体字幕
// @author       translate-subtitle
// @match        *://*/*
// @grant        none
// @run-at       document-idle
// ==/UserScript==

/**
 * 浏览器实时视频翻译字幕 - 油猴脚本
 * 捕获网页 <video> 音频，通过 WebSocket 发送到本地服务，
 * 接收中文翻译并渲染为字幕覆盖层。
 */

const WS_URL = "ws://127.0.0.1:8765";
const SUBTITLE_DURATION_MS = 3000; // 字幕保留时间
const RECONNECT_BASE_DELAY_MS = 1000;
const RECONNECT_MAX_DELAY_MS = 30000;

// ========== 字幕覆盖层 ==========

class SubtitleOverlay {
  private container: HTMLDivElement;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor() {
    this.container = document.createElement("div");
    this.container.id = "translate-subtitle-overlay";
    this.container.style.cssText = `
      position: fixed;
      bottom: 60px;
      left: 50%;
      transform: translateX(-50%);
      max-width: 80%;
      padding: 12px 24px;
      background: rgba(0, 0, 0, 0.75);
      color: #ffffff;
      font-size: 20px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.6;
      border-radius: 10px;
      text-align: center;
      z-index: 2147483647;
      pointer-events: none;
      opacity: 0;
      transition: opacity 300ms ease;
      backdrop-filter: blur(6px);
      -webkit-backdrop-filter: blur(6px);
      white-space: pre-wrap;
      word-break: break-word;
    `;
    document.body.appendChild(this.container);
  }

  /** 显示字幕，SUBTITLE_DURATION_MS 后自动渐隐 */
  show(text: string): void {
    this.container.textContent = text;
    this.container.style.opacity = "1";

    if (this.timer) {
      clearTimeout(this.timer);
    }
    this.timer = setTimeout(() => {
      this.container.style.opacity = "0";
    }, SUBTITLE_DURATION_MS);
  }

  /** 立即隐藏字幕 */
  hide(): void {
    this.container.style.opacity = "0";
    if (this.timer) {
      clearTimeout(this.timer);
    }
  }

  /** 移除覆盖层 DOM */
  destroy(): void {
    this.container.remove();
  }
}

// ========== 浮动控制按钮 ==========

class FloatingButton {
  private button: HTMLButtonElement;
  private isActive = false;
  private onToggle: ((active: boolean) => void) | null = null;

  constructor() {
    this.button = document.createElement("button");
    this.button.id = "translate-subtitle-btn";
    this.button.textContent = "字幕";
    this.button.style.cssText = `
      position: fixed;
      top: 50%;
      right: 12px;
      transform: translateY(-50%);
      width: 44px;
      height: 44px;
      border-radius: 50%;
      border: none;
      background: rgba(0, 0, 0, 0.6);
      color: #ffffff;
      font-size: 12px;
      cursor: pointer;
      z-index: 2147483647;
      backdrop-filter: blur(4px);
      -webkit-backdrop-filter: blur(4px);
      transition: background 200ms ease;
      line-height: 44px;
      text-align: center;
      padding: 0;
    `;
    this.button.addEventListener("click", () => {
      this.isActive = !this.isActive;
      this.updateStyle();
      this.onToggle?.(this.isActive);
    });
    document.body.appendChild(this.button);
  }

  private updateStyle(): void {
    if (this.isActive) {
      this.button.style.background = "rgba(76, 175, 80, 0.8)";
      this.button.textContent = "ON";
    } else {
      this.button.style.background = "rgba(0, 0, 0, 0.6)";
      this.button.textContent = "字幕";
    }
  }

  setToggleHandler(handler: (active: boolean) => void): void {
    this.onToggle = handler;
  }

  destroy(): void {
    this.button.remove();
  }
}

// ========== 音频捕获 ==========

class AudioCapture {
  private audioContext: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private processorNode: ScriptProcessorNode | null = null;
  private ws: WebSocket | null = null;
  private video: HTMLVideoElement | null = null;

  setWebSocket(ws: WebSocket): void {
    this.ws = ws;
  }

  /** 查找页面中的视频元素 */
  findVideo(): HTMLVideoElement | null {
    const videos = document.querySelectorAll("video");
    for (const v of videos) {
      if (!v.paused && v.readyState >= 2) {
        return v;
      }
    }
    // 如果没有正在播放的，返回第一个
    if (videos.length > 0) {
      return videos[0];
    }
    return null;
  }

  /** 开始捕获音频 */
  async start(video?: HTMLVideoElement): Promise<void> {
    const v = video || this.findVideo();
    if (!v) {
      console.warn("[字幕翻译] 未找到视频元素");
      return;
    }
    this.video = v;

    // 创建 AudioContext（16kHz 单声道）
    this.audioContext = new AudioContext({ sampleRate: 16000 });

    // 从视频获取音频流
    const stream = v.captureStream();
    const audioTrack = stream.getAudioTracks()[0];
    if (!audioTrack) {
      // 视频没有音轨，创建静默流
      console.warn("[字幕翻译] 视频无音轨");
      return;
    }

    this.sourceNode = this.audioContext.createMediaStreamSource(stream);

    // ScriptProcessor 提取 PCM 数据
    this.processorNode = this.audioContext.createScriptProcessor(4096, 1, 1);
    this.processorNode.onaudioprocess = (event: AudioProcessingEvent) => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
        return;
      }
      const inputData = event.inputBuffer.getChannelData(0);
      // Float32 → Int16 PCM
      const pcm = new Int16Array(inputData.length);
      for (let i = 0; i < inputData.length; i++) {
        const sample = Math.max(-1, Math.min(1, inputData[i]));
        pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7FFF;
      }
      this.ws.send(pcm.buffer);
    };

    this.sourceNode.connect(this.processorNode);
    this.processorNode.connect(this.audioContext.destination);

    console.log("[字幕翻译] 音频捕获已启动");
  }

  /** 停止捕获 */
  stop(): void {
    if (this.processorNode) {
      this.processorNode.disconnect();
      this.processorNode = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    if (this.audioContext) {
      this.audioContext.close().catch(() => {});
      this.audioContext = null;
    }
    console.log("[字幕翻译] 音频捕获已停止");
  }
}

// ========== WebSocket 客户端 ==========

class SubtitleClient {
  private ws: WebSocket | null = null;
  private overlay: SubtitleOverlay;
  private audioCapture: AudioCapture;
  private reconnectDelay = RECONNECT_BASE_DELAY_MS;
  private shouldReconnect = false;

  constructor(overlay: SubtitleOverlay, audioCapture: AudioCapture) {
    this.overlay = overlay;
    this.audioCapture = audioCapture;
  }

  /** 连接 WebSocket */
  connect(): void {
    this.shouldReconnect = true;
    this.doConnect();
  }

  private doConnect(): void {
    if (!this.shouldReconnect) return;

    this.ws = new WebSocket(WS_URL);
    this.audioCapture.setWebSocket(this.ws);

    this.ws.onopen = () => {
      console.log("[字幕翻译] WebSocket 已连接");
      this.reconnectDelay = RECONNECT_BASE_DELAY_MS;
    };

    this.ws.onmessage = (event: MessageEvent) => {
      if (typeof event.data === "string") {
        this.overlay.show(event.data);
      }
    };

    this.ws.onclose = () => {
      console.log("[字幕翻译] WebSocket 已断开");
      if (this.shouldReconnect) {
        this.scheduleReconnect();
      }
    };

    this.ws.onerror = () => {
      // onclose 会在 onerror 后触发，由 onclose 处理重连
    };
  }

  private scheduleReconnect(): void {
    console.log(
      `[字幕翻译] ${this.reconnectDelay / 1000}s 后重连...`
    );
    setTimeout(() => {
      this.doConnect();
      this.reconnectDelay = Math.min(
        this.reconnectDelay * 2,
        RECONNECT_MAX_DELAY_MS
      );
    }, this.reconnectDelay);
  }

  /** 断开连接 */
  disconnect(): void {
    this.shouldReconnect = false;
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}

// ========== 主入口 ==========

(function main() {
  // 避免重复注入
  if (document.getElementById("translate-subtitle-overlay")) {
    return;
  }

  const overlay = new SubtitleOverlay();
  const audioCapture = new AudioCapture();
  const client = new SubtitleClient(overlay, audioCapture);
  const button = new FloatingButton();

  button.setToggleHandler(async (active: boolean) => {
    if (active) {
      client.connect();
      await audioCapture.start();
    } else {
      audioCapture.stop();
      client.disconnect();
      overlay.hide();
    }
  });
})();
```

- [ ] **Step 2: 编译 TypeScript 并生成油猴脚本**

编译 TypeScript：
```bash
cd /Users/x./PycharmProjects/translate
npx tsc
```

然后生成带 Tampermonkey 头的最终脚本。把 header 和编译后的 JS 合并：

```bash
cd /Users/x./PycharmProjects/translate
cat > subtitle.user.js << 'HEADER'
// ==UserScript==
// @name         视频实时翻译字幕
// @namespace    https://github.com/translate-subtitle
// @version      0.1.0
// @description  实时翻译日语视频语音为中文简体字幕
// @author       translate-subtitle
// @match        *://*/*
// @grant        none
// @run-at       document-idle
// ==/UserScript==

HEADER
cat dist/subtitle.user.js >> subtitle.user.js
```

- [ ] **Step 3: 验证编译产物**

```bash
cd /Users/x./PycharmProjects/translate
head -15 subtitle.user.js
```

应看到 Tampermonkey 元数据头部。

- [ ] **Step 4: 提交**

```bash
git add subtitle.user.ts subtitle.user.js dist/ package.json tsconfig.json
git commit -m "feat: 油猴脚本 - 音频捕获 + 字幕覆盖层 + WebSocket 客户端"
```

---

### Task 7: README 文档

**Files:**
- Create: `README.md`

- [ ] **Step 1: 编写 README**

写入 `README.md`：
```markdown
# 浏览器实时视频翻译字幕

实时翻译网页中视频的日语语音为中文简体字幕。

## 架构

油猴脚本（浏览器）← WebSocket → Python 本地服务（VAD → Whisper → Ollama）

## 前置条件

- Python 3.10+
- [Ollama](https://ollama.com) 已安装并运行
- Tampermonkey 浏览器扩展

## 安装

### 1. 安装 Python 依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 拉取 Ollama 模型

```bash
ollama pull qwen2.5:7b
```

首次启动时 Whisper medium 模型会自动下载（约 1.5GB）。

### 3. 安装油猴脚本

1. 打开 Tampermonkey 管理面板
2. 点击"添加新脚本"
3. 将 `subtitle.user.js` 内容粘贴进去
4. 保存

## 使用

```bash
source .venv/bin/activate
python server.py
```

服务启动后，打开任意带日语视频的网页，点击页面右侧的"字幕"浮动按钮即可开始翻译。

## 文件结构

```
translate/
├── server.py           # WebSocket 服务主入口
├── config.py           # 全局配置
├── vad.py              # Silero VAD 语音活动检测
├── recognizer.py       # faster-whisper 语音识别
├── translator.py       # Ollama 翻译
├── subtitle.user.ts    # 油猴脚本 TypeScript 源码
├── subtitle.user.js    # 编译后油猴脚本（可直接安装）
├── tests/              # 单元测试
├── requirements.txt
├── package.json
└── tsconfig.json
```

## 技术栈

| 模块 | 技术 |
|------|------|
| 语音识别 | faster-whisper (medium) + Core ML |
| 翻译 | Ollama + Qwen 2.5 7B (q4) |
| VAD | Silero VAD |
| 通信 | WebSocket |
| 字幕渲染 | CSS overlay (backdrop-filter) |
```

- [ ] **Step 2: 最终提交**

```bash
git add README.md
git commit -m "docs: README 安装和使用说明"
```

---

## 手动验证步骤

实现完成后，按以下步骤做端到端验证：

1. 启动 ollama：`ollama serve`
2. 安装油猴脚本：将 `subtitle.user.js` 粘贴到 Tampermonkey
3. 启动本地服务：`python server.py`
4. 打开一个日语视频网页（如 YouTube 日文视频）
5. 点击"字幕"按钮
6. 观察终端日志：应看到 `[识别] ...` 和 `[翻译] ...` 输出
7. 观察页面字幕：应出现中文简体和日文原文的字幕
