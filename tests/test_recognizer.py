"""Whisper 识别器单元测试：mock faster-whisper 验证接口"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from recognizer import Recognizer


class TestRecognizer:
    """Whisper 识别器单元测试：mock faster-whisper 验证接口"""

    @pytest.fixture
    def recognizer(self):
        """创建使用 mock 模型的 Recognizer 实例"""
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
