"""Ollama 翻译封装：日语文本 → 中文简体"""

import aiohttp


class Translator:
    """通过 Ollama HTTP API 调用 LLM 进行翻译"""

    def __init__(
        self,
        host: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:7b",
        system_prompt: str = "将以下日语翻译为中文简体，只输出翻译结果，不要任何解释。",
    ):
        self.host = host
        self.model = model
        self.system_prompt = system_prompt

    async def translate(self, text: str) -> str:
        """翻译日语文本为中文简体"""
        # 空输入直接返回空字符串，不调用 API
        if not text.strip():
            return ""

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "system": self.system_prompt,
                    "prompt": text,
                    "stream": False,
                },
            ) as resp:
                data = await resp.json()
                # 去除翻译结果首尾空白
                return data["response"].strip()
