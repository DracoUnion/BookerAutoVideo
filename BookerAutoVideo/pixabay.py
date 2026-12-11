import logging
import requests
from typing import *

logger = logging.getLogger(__name__)

# Pixabay 图片检索接口（GET，返回 JSON）
PSE_API = 'https://pixabay.com/api/'


class PixabayClient:
    """封装 Pixabay 图片检索 API，配置保存在实例上。

    与 OpenAIClient.call_tti_retry 保持同一调用约定：
    传入文本提示词，检索最匹配的一张图片并下载其字节；
    model_name / size / ref_img 在 Pixabay 场景下不使用（它不是生成模型），
    仅为接口兼容而保留。
    """

    def __init__(
        self,
        api_key=None,
        base_url=PSE_API,
        user_agent='claude-cli/2.1.41 (external, cli)',
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.user_agent = user_agent

    @classmethod
    def from_args(cls, args):
        """从命令行参数对象构造 PixabayClient（读 -pk/--pixabay-key）。"""
        return cls(
            api_key=getattr(args, 'pixabay_key', None),
        )

    def _headers(self):
        return {'User-Agent': self.user_agent}

    def call_tti(
        self, text, model_name,
        size='1024x1024',
        ref_img: Optional[bytes]=None,
    ):
        """根据文本检索 Pixabay 最匹配的一张图片，下载并返回图片字节。

        model_name / size / ref_img 仅为与 OpenAIClient 接口对齐，实际不使用。
        """
        if not self.api_key:
            raise ValueError(
                'Pixabay API Key 未配置（-pk/--pixabay-key 或环境变量 PIXABAY_API_KEY）')
        logger.debug(f'pixabay: {text}')
        # Pixabay 的 per_page 合法范围是 3~200（不能为 1），取最小值即可；
        # 命中结果按相关度排序，取 hits[0] 即最匹配的一张
        params = {
            'key': self.api_key,
            'q': text,
            'per_page': 3,
            'image_type': 'photo',
        }
        r = requests.get(self.base_url, params=params,
                         headers=self._headers(), timeout=15)
        r.raise_for_status()
        hits = (r.json() or {}).get('hits') or []
        if not hits:
            raise ValueError(f'Pixabay 未检索到图片：{text!r}')
        # 优先取大图（imageURL），退化到 webformatURL / previewURL
        url = (
            hits[0].get('imageURL')
            or hits[0].get('webformatURL')
            or hits[0].get('previewURL')
        )
        if not url:
            raise ValueError('Pixabay 返回的图片无可用 URL')
        img = requests.get(url, headers=self._headers(), timeout=30).content
        if not img:
            raise ValueError('Pixabay 图片下载为空')
        return img

    def call_tti_retry(
        self, text, model_name,
        size='1024x1024',
        ref_img: Optional[bytes]=None,
        retry=10, nothrow=True,
    ):
        for i in range(retry):
            try:
                return self.call_tti(text, model_name, size, ref_img)
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                logger.debug(f'Pixabay retry {i+1}: {str(ex)}')
                if i == retry - 1 and not nothrow: raise ex
