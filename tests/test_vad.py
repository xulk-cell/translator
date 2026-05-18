"""VAD 语音活动检测模块的单元测试

使用 mock 控制 Silero VAD 输出，验证状态机切句逻辑。
"""
from unittest.mock import patch

import numpy as np
import pytest

from vad import VoiceActivityDetector


class TestVoiceActivityDetector:
    """VAD 状态机单元测试：mock VAD 输出，验证切句逻辑"""

    @pytest.fixture
    def vad(self):
        """创建默认参数的 VAD 实例"""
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

    # ---- mock 辅助 ----

    @staticmethod
    def _mock_ts(*segments):
        """构造 mock 的 get_speech_timestamps 返回值

        每个 segment 为 (start_sample, end_sample) 元组。
        """
        return [{"start": s, "end": e} for s, e in segments]

    # ---- 测试用例 ----

    def test_initial_state_idle(self, vad):
        """初始状态应为 IDLE"""
        assert vad.state == "idle"
        assert vad.speech_buffer == []

    def test_short_noise_not_triggered(self, vad):
        """短于 min_speech_duration 的语音不应触发

        VAD 返回空列表 → 无语音段 → 状态保持 idle。
        """
        samples = self.make_tone(duration_ms=100)
        vad.add_samples(samples)
        with patch("vad.get_speech_timestamps", return_value=[]):
            segments = vad.get_segments()
        assert len(segments) == 0
        assert vad.state == "idle"

    def test_speech_detection(self, vad):
        """足够长的语音应被检测到，状态切换为 speaking

        VAD 返回一个语音段 → 当前仍在说话中（无后续静音关闭）。
        """
        samples = self.make_tone(duration_ms=300)  # 4800 采样
        vad.add_samples(samples)
        # mock：两次调用都返回同一语音段（无尾随静音，段未完结）
        # get_segments 内会调用两次 get_speech_timestamps：
        #   第一次用于提取已完成段，第二次用于 _update_state
        with patch("vad.get_speech_timestamps", return_value=self._mock_ts((0, 4800))):
            segments = vad.get_segments()
        # 没有静音跟随，段未结束，暂不返回
        # 但状态应更新为 speaking（还有未完结的语音在缓冲中）
        assert vad.state == "speaking"
        # 尾部的未完结语音不会被立即返回为段
        assert len(segments) == 0

    def test_speech_segment_extraction(self, vad):
        """语音 + 足够长静音 → 应产生一个完整的语音段"""
        # 300ms 语音 + 600ms 静音 = 14400 采样
        samples = np.concatenate([
            self.make_tone(duration_ms=300),
            self.make_silence(duration_ms=600),
        ])
        vad.add_samples(samples)
        # mock：两次 VAD 调用返回不同结果
        #   第一次（提取段）：返回语音段 [0, 4800)，后面有 >500ms 静音 → 完结
        #   第二次（_update_state）：剩余缓冲为纯静音 → 无语音
        call_count = [0]

        def mock_ts(audio, model, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return self._mock_ts((0, 4800))
            else:
                return []  # 第二调用：剩余静音无语音

        with patch("vad.get_speech_timestamps", side_effect=mock_ts):
            segments = vad.get_segments()
        assert len(segments) == 1
        assert vad.state == "idle"
        # 验证返回的音频长度大约为 300ms
        expected_samples = int(16000 * 0.3)
        assert abs(len(segments[0]) - expected_samples) < 1000

    def test_multiple_segments(self, vad):
        """多个语音段应被正确切分"""
        # 语音1(300ms) + 静音(600ms) + 语音2(400ms) + 静音(600ms)
        # 总采样：4800 + 9600 + 6400 + 9600 = 30400
        samples = np.concatenate([
            self.make_tone(duration_ms=300),
            self.make_silence(duration_ms=600),
            self.make_tone(duration_ms=400),
            self.make_silence(duration_ms=600),
        ])
        vad.add_samples(samples)
        # mock：第一次调用返回两个完整语音段，第二次（_update_state）返回空
        call_count = [0]

        def mock_ts(audio, model, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return self._mock_ts((0, 4800), (14400, 20800))
            else:
                return []

        with patch("vad.get_speech_timestamps", side_effect=mock_ts):
            segments = vad.get_segments()
        assert len(segments) == 2

    def test_flush_returns_remaining(self, vad):
        """flush() 应返回当前缓冲中未处理的语音数据"""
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


class TestVADIntegration:
    """使用真实 Silero VAD 模型进行的集成测试

    验证模块能正确加载模型并处理音频。
    """

    def test_model_loads(self):
        """验证 Silero VAD 模型能够成功加载"""
        vad = VoiceActivityDetector()
        assert vad.state == "idle"
        # 模型应该在初始化时就加载好了
        assert vad._model is not None

    def test_process_empty_returns_nothing(self):
        """空缓冲不应产生任何段"""
        vad = VoiceActivityDetector()
        segments = vad.get_segments()
        assert segments == []

    def test_process_silence_returns_nothing(self):
        """纯静音不应产生语音段"""
        vad = VoiceActivityDetector()
        silence = np.zeros(16000, dtype=np.float32)  # 1 秒静音
        vad.add_samples(silence)
        segments = vad.get_segments()
        assert len(segments) == 0
        assert vad.state == "idle"
