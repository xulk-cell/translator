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

# 配置日志格式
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

    # 获取当前事件循环，用于在线程池中执行阻塞的 Whisper 识别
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
