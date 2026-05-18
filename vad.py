"""Silero VAD 封装：流式语音活动检测 + 句子切分状态机"""

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad


class VoiceActivityDetector:
    """流式 VAD 状态机

    使用 Silero VAD 模型检测语音活动，按静音间隔切分句子。
    状态流转: idle → speaking → idle（产生一个语音段）

    设计要点：
    - 内部缓冲只保留"尚未完结"的音频
    - 已完结的语音段在 get_segments() 中返回并从缓冲中移除
    - 最后一个语音段若无足够尾随静音，则留在缓冲中等待更多数据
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
        self._buffer: list[float] = []  # 原始音频缓冲（尚未完结的音频）
        self._speech_buffer: list[float] = []  # 用于外部访问的语音缓冲引用
        self._state = "idle"  # idle | speaking

    # ---- 属性 ----

    @property
    def state(self) -> str:
        return self._state

    @property
    def speech_buffer(self) -> list[float]:
        return self._speech_buffer

    # ---- 公开方法 ----

    def add_samples(self, samples: np.ndarray) -> None:
        """追加音频采样（float32, 16kHz 单声道）"""
        self._buffer.extend(samples.tolist())
        self._speech_buffer.extend(samples.tolist())

    def get_segments(self) -> list[np.ndarray]:
        """运行 VAD 并返回已完成的语音段列表

        只有后面跟随了足够静音（>= min_silence_duration_ms）的语音段
        才会被返回。仍在进行中的语音段保留在内部缓冲中。
        """
        segments: list[np.ndarray] = []

        # 缓冲不足一个 VAD 窗口时不处理
        if len(self._buffer) < 512:
            return segments

        # 转换为 torch.Tensor 供 Silero VAD 使用
        audio = torch.from_numpy(np.array(self._buffer, dtype=np.float32))
        timestamps = get_speech_timestamps(
            audio,
            self._model,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
            return_seconds=False,
        )

        min_silence_samples = int(self.min_silence_duration_ms * 16000 / 1000)
        completed_end = 0  # 已完结段的最远结束位置

        for i, ts in enumerate(timestamps):
            start = ts["start"]
            end = ts["end"]
            is_last = i == len(timestamps) - 1

            if not is_last:
                # 非最后一段：段间有足够静音（VAD 保证），可直接提取
                segment = audio[start:end]
                segments.append(segment.numpy())
                completed_end = max(completed_end, end)
            else:
                # 最后一段：检查后面是否有足够静音
                trailing = len(self._buffer) - end
                if trailing >= min_silence_samples:
                    segment = audio[start:end]
                    segments.append(segment.numpy())
                    completed_end = max(completed_end, end)
                # 否则留在缓冲中（语音可能还在继续）

        # 裁剪已提取的音频
        if completed_end > 0:
            self._buffer = self._buffer[completed_end:]
            self._speech_buffer = self._speech_buffer[completed_end:]

        # 更新状态：检查剩余缓冲中是否有活跃语音
        self._update_state()

        return segments

    def flush(self) -> np.ndarray:
        """返回缓冲区中剩余的语音数据（用于流结束时清空）"""
        remaining = np.array(self._buffer, dtype=np.float32)
        self._buffer = []
        self._speech_buffer = []
        self._state = "idle"
        return remaining

    def reset(self) -> None:
        """清空所有内部状态"""
        self._buffer = []
        self._speech_buffer = []
        self._state = "idle"

    # ---- 内部方法 ----

    def _update_state(self) -> None:
        """根据当前缓冲中的音频更新语音活动状态"""
        if len(self._buffer) < 512:
            self._state = "idle"
            return

        audio = torch.from_numpy(np.array(self._buffer, dtype=np.float32))
        ts = get_speech_timestamps(
            audio,
            self._model,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
            return_seconds=False,
        )
        self._state = "speaking" if len(ts) > 0 else "idle"
