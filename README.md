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
