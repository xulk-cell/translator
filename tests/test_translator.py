"""Ollama 翻译器单元测试：mock aiohttp 验证接口"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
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

    def _make_mock_response(self, response_data: dict):
        """创建模拟的 aiohttp 响应对象"""
        mock_resp = AsyncMock()
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=None)
        mock_resp.raise_for_status = MagicMock()  # 正常情况不抛异常
        mock_resp.json = AsyncMock(return_value=response_data)
        return mock_resp

    @pytest.mark.asyncio
    async def test_translate_returns_chinese(self, translator):
        """日语输入应返回中文翻译"""
        mock_resp = self._make_mock_response({"response": "今天天气真好啊"})

        with patch("aiohttp.ClientSession.post", return_value=mock_resp):
            result = await translator.translate("今日はいい天気ですね")

        assert result == "今天天气真好啊"

    @pytest.mark.asyncio
    async def test_translate_strips_whitespace(self, translator):
        """翻译结果应去除首尾空白"""
        mock_resp = self._make_mock_response({"response": "  你好  \n"})

        with patch("aiohttp.ClientSession.post", return_value=mock_resp):
            result = await translator.translate("こんにちは")

        assert result == "你好"

    @pytest.mark.asyncio
    async def test_translate_empty_input(self, translator):
        """空输入应返回空字符串"""
        result = await translator.translate("")
        assert result == ""

    @pytest.mark.asyncio
    async def test_translate_connection_error(self, translator):
        """Ollama 连接失败应返回空字符串而非抛异常"""
        import aiohttp

        with patch("aiohttp.ClientSession.post", side_effect=aiohttp.ClientConnectorError(
            connection_key=MagicMock(), os_error=OSError("Connection refused")
        )):
            result = await translator.translate("こんにちは")

        assert result == ""
