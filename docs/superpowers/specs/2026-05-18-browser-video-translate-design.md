# 浏览器实时视频翻译字幕 设计文档

**日期**: 2026-05-18
**状态**: 已确认

## 概述

在浏览器任意网页中实时翻译视频语言，将日语语音转写并翻译为中文简体字幕显示。以油猴脚本 + 本地 Python 服务的形式实现。

## 技术栈

| 模块 | 技术 | 原因 |
|------|------|------|
| 油猴脚本 | TypeScript 编译为 JS 单文件 | 类型安全，工程化 |
| 音频捕获 | HTMLMediaElement.captureStream() + AudioContext hook | 通用兼容 |
| 通信 | WebSocket (ws://127.0.0.1:8765) | 双向低延迟 |
| 本地服务 | Python 3 + asyncio | Whisper/ollama 生态成熟 |
| VAD | Silero VAD | 轻量，CPU 友好 |
| 语音识别 | faster-whisper + Core ML (medium 模型) | Apple Silicon 优化 |
| 翻译 | ollama + Qwen 2.5 7B (q4 量化) | 日→中翻译质量好 |

## 架构

```
任意网页
  ├── <video> 音频流
  └── 油猴脚本 (字幕覆盖层 + 音频捕获)
        │ WebSocket
本地 Python 服务
  ├── WebSocket Server (收发音频/字幕)
  ├── AudioBuffer (环形缓冲区)
  ├── Silero VAD (静音切句)
  ├── faster-whisper (语音→日语文本)
  └── ollama HTTP (日语→中文翻译)
```

## 模块详情

### 1. 油猴脚本 (subtitle.user.ts)

**字幕渲染：**
- 页面底部居中显示，距播放器底部 60px
- 半透明黑底白字，backdrop-filter 背景模糊
- 一次显示 1-2 行，过长自动换行
- 淡入淡出动画 (300ms transition)
- 每条字幕保留 3 秒后渐隐

**激活方式：**
- 页面侧边浮动按钮，点击开启/关闭翻译

**音频捕获策略：**
1. 查找页面所有 `<video>` 元素，通过 `captureStream()` 获取音频轨
2. 备用：hook `AudioContext.createMediaElementSource()` 劫持音频路由
3. 音频以 PCM 16kHz mono 格式通过 WebSocket 实时发送

### 2. Python 本地服务 (server.py)

**启动方式：** `python server.py`，控制台保留日志输出。

**处理流程：**
1. 油猴脚本连接 WebSocket，持续推送 PCM 音频块
2. AudioBuffer 累积音频，每 0.5 秒发送给 VAD
3. VAD 检测到语音段结束时，将该段音频切片
4. 切片送 Whisper 识别为日语文本
5. 日语文本送 ollama 翻译为中文
6. 翻译结果通过 WebSocket 推回油猴脚本

### 3. 延迟预估

| 环节 | 延迟 |
|------|------|
| 音频缓冲（凑成句子） | 2-3s |
| faster-whisper medium | 0.5-1s |
| Qwen 7B 翻译 | 1-2s |
| **端到端** | **3-6s** |

### 4. 文件结构

```
translate/
├── README.md
├── requirements.txt
├── server.py                  # 主入口
├── config.py                  # 模型路径、端口等配置
├── vad.py                     # Silero VAD 封装
├── recognizer.py              # faster-whisper 封装
├── translator.py              # ollama 翻译封装
├── subtitle.user.ts           # 油猴脚本 TS 源码
├── subtitle.user.js           # 编译后油猴脚本
├── package.json
└── tsconfig.json
```

每个模块文件不超过 150 行，职责单一。

## 补充说明

**VAD 切句标准：** 静音持续超过 500ms 视为语音段结束，开始>200ms 视为语音段开始。这个阈值在 config.py 中可调。

**翻译 Prompt：** ollama 使用 system prompt 约束输出格式：`将以下日语翻译为中文简体，只输出翻译结果，不要任何解释。` 模型接收单句日语文本，返回单句中文翻译。

**多视频处理：** 页面存在多个 `<video>` 元素时，默认捕获第一个有声音播放的视频。用户可在浮动面板中切换目标视频。

## 错误处理

- WebSocket 断连：油猴脚本自动重连（指数退避，最大 30s）
- VAD 无语音检测：跳过空片段
- Ollama 不可用：启动时检查，若未运行则提示用户 `ollama serve`
- Whisper 模型未下载：首次启动自动下载

## 测试策略

- Python 各模块有独立单元测试
- 手动测试：打开含日语视频的网页，安装油猴脚本，验证端到端流程
