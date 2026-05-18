"""服务端集成测试：验证 WebSocket 通信和流水线编排"""
import struct
import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestSubtitlePipeline:
    """测试音频→字幕完整流水线"""

    def test_pcm_to_float_conversion(self):
        """PCM Int16 字节 → float32 数组转换"""
        pcm_bytes = struct.pack("<3h", 100, -200, 300)
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        assert len(samples) == 3
        assert abs(samples[0] - 100 / 32768.0) < 1e-6
        assert abs(samples[1] - (-200) / 32768.0) < 1e-6
        assert abs(samples[2] - 300 / 32768.0) < 1e-6

    def test_pcm_to_float_edge_cases(self):
        """PCM 转换边界情况"""
        # 空数据
        empty = np.frombuffer(b"", dtype=np.int16).astype(np.float32) / 32768.0
        assert len(empty) == 0

        # 最大值和最小值
        pcm_bytes = struct.pack("<2h", 32767, -32768)
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        assert abs(samples[0] - 32767 / 32768.0) < 1e-6
        assert abs(samples[1] - (-32768) / 32768.0) < 1e-6

    @pytest.mark.asyncio
    async def test_pipeline_with_speech_segment(self):
        """语音段应触发识别→翻译→推送字幕的完整流水线"""
        import server as server_module

        # 创建 mock recognizer 和 translator
        mock_rec = MagicMock()
        mock_rec.transcribe.return_value = "こんにちは"

        mock_trans = MagicMock()
        mock_trans.translate = AsyncMock(return_value="你好")

        # 通过工厂函数构建 handle_connection
        handle = server_module._build_handle_connection(mock_rec, mock_trans)

        # 模拟 WebSocket
        mock_ws = MagicMock()
        mock_ws.send = AsyncMock()

        # mock VAD 返回一个语音段
        mock_vad_instance = MagicMock()
        mock_vad_instance.state = "speaking"
        mock_vad_instance.get_segments.return_value = [np.zeros(16000, dtype=np.float32)]
        mock_vad_instance.flush.return_value = np.array([], dtype=np.float32)

        with patch("server.VoiceActivityDetector", return_value=mock_vad_instance):
            # 模拟接收一条二进制 PCM 消息后连接关闭
            mock_ws.__aiter__.return_value = [b"\x00" * 32000]
            try:
                await handle(mock_ws)
            except StopIteration:
                pass

        # 验证识别和翻译被调用
        mock_rec.transcribe.assert_called()
        mock_trans.translate.assert_called_once_with("こんにちは")
        mock_ws.send.assert_called_with("你好")

    @pytest.mark.asyncio
    async def test_pipeline_empty_segments_no_translation(self):
        """VAD 无语音段时不触发识别和翻译"""
        import server as server_module

        mock_rec = MagicMock()
        mock_trans = MagicMock()
        mock_trans.translate = AsyncMock()

        handle = server_module._build_handle_connection(mock_rec, mock_trans)

        mock_ws = MagicMock()
        mock_ws.send = AsyncMock()

        mock_vad_instance = MagicMock()
        mock_vad_instance.state = "idle"
        mock_vad_instance.get_segments.return_value = []
        mock_vad_instance.flush.return_value = np.array([], dtype=np.float32)

        with patch("server.VoiceActivityDetector", return_value=mock_vad_instance):
            mock_ws.__aiter__.return_value = [b"\x00" * 32000]
            try:
                await handle(mock_ws)
            except StopIteration:
                pass

        # 空段不应触发识别和翻译
        mock_rec.transcribe.assert_not_called()
        mock_trans.translate.assert_not_called()

    @pytest.mark.asyncio
    async def test_finally_flush_on_disconnect(self):
        """连接断开时 finally 块应 flush 剩余音频"""
        import server as server_module

        mock_rec = MagicMock()
        mock_rec.transcribe.return_value = "残りの音声"

        mock_trans = MagicMock()
        mock_trans.translate = AsyncMock(return_value="剩余的音频")

        handle = server_module._build_handle_connection(mock_rec, mock_trans)

        mock_ws = MagicMock()
        mock_ws.send = AsyncMock()

        mock_vad_instance = MagicMock()
        mock_vad_instance.state = "speaking"
        mock_vad_instance.get_segments.return_value = []
        # flush 返回未完成的语音
        mock_vad_instance.flush.return_value = np.ones(16000, dtype=np.float32)

        with patch("server.VoiceActivityDetector", return_value=mock_vad_instance):
            mock_ws.__aiter__.return_value = [b"\x00" * 32000]
            try:
                await handle(mock_ws)
            except StopIteration:
                pass

        # finally 块应调用 flush 并处理剩余音频
        mock_vad_instance.flush.assert_called_once()
        mock_rec.transcribe.assert_called()
        mock_trans.translate.assert_called_with("残りの音声")
        mock_ws.send.assert_called_with("剩余的音频")

    def test_vad_module_importable(self):
        """验证 VAD 模块可以导入"""
        from vad import VoiceActivityDetector
        vad = VoiceActivityDetector(
            threshold=0.5,
            min_speech_duration_ms=200,
            min_silence_duration_ms=500,
        )
        assert vad.state == "idle"
        assert len(vad.speech_buffer) == 0

    def test_recognizer_module_importable(self):
        """验证 Recognizer 模块可以导入（不加载实际模型）"""
        with patch("recognizer.WhisperModel"):
            from recognizer import Recognizer
            rec = Recognizer(
                model_size="tiny",
                compute_type="int8",
                language="ja",
                beam_size=5,
            )
            assert rec.language == "ja"
            assert rec.beam_size == 5

    def test_translator_module_importable(self):
        """验证 Translator 模块可以导入"""
        from translator import Translator
        translator = Translator(
            host="http://127.0.0.1:11434",
            model="qwen2.5:7b",
            system_prompt="测试提示词",
        )
        assert translator.host == "http://127.0.0.1:11434"
        assert translator.model == "qwen2.5:7b"

    def test_server_module_structure(self):
        """验证 server 模块包含必要的函数"""
        import server as server_module
        assert hasattr(server_module, "_build_handle_connection")
        assert hasattr(server_module, "check_ollama_alive")
        assert hasattr(server_module, "main")

    @pytest.mark.asyncio
    async def test_check_ollama_not_alive(self):
        """当 Ollama 不可用时 check_ollama_alive 应返回 False"""
        import server as server_module
        with patch("server.aiohttp.ClientSession", side_effect=Exception("连接被拒绝")):
            result = await server_module.check_ollama_alive()
            assert result is False
