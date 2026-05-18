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
        if audio.dtype != np.float32:
            raise TypeError(f"音频数据类型应为 float32，当前为 {audio.dtype}")
        if audio.ndim != 1:
            raise ValueError(f"音频数据应为一维数组，当前为 {audio.ndim} 维")

        segments, _ = self._model.transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
        )
        texts = [seg.text for seg in segments]
        return " ".join(texts).strip()
