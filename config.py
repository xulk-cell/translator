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
