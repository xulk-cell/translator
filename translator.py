"""Ollama 翻译封装：日语文本 → 中文简体"""

import logging
import aiohttp

logger = logging.getLogger(__name__)


class TranslationError(Exception):
    """翻译失败异常"""
    pass


class Translator:
    """通过 Ollama HTTP API 调用 LLM 进行翻译"""

    def __init__(
        self,
        host: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:7b",
        system_prompt: str = "将以下日语翻译为中文简体，只输出翻译结果，不要任何解释。",
        timeout: float = 10.0,
    ):
        self.host = host
        self.model = model
        self.system_prompt = system_prompt
        self.timeout = aiohttp.ClientTimeout(total=timeout)

    async def translate(self, text: str) -> str:
        """翻译日语文本为中文简体，失败时返回空字符串"""
        if not text.strip():
            return ""

        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.post(
                    f"{self.host}/api/generate",
                    json={
                        "model": self.model,
                        "system": self.system_prompt,
                        "prompt": text,
                        "stream": False,
                    },
                ) as resp:
                    resp.raise_for_status()
                    data = await resp.json()
                    return data["response"].strip()
        except KeyError:
            logger.warning("Ollama 返回数据缺少 'response' 字段")
            return ""
        except aiohttp.ClientError as e:
            logger.warning(f"Ollama 请求失败: {e}")
            return ""
        except Exception as e:
            logger.warning(f"翻译异常: {e}")
            return ""
