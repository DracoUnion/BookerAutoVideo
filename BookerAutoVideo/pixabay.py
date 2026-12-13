import logging
import requests
import random
from typing import *

logger = logging.getLogger(__name__)

# Pixabay 图片检索接口（GET，返回 JSON）
PSE_API = 'https://pixabay.com/api/'
# Pixabay 视频检索接口（GET，返回 JSON）
PSE_VIDEO_API = 'https://pixabay.com/api/videos/'
# 视频清晰度档位偏好：优先体积适中的 1080p，依次退化到其它可用档位
_TTV_QUALITY_ORDER = ['small', 'tiny', 'medium', 'large', 'huge']


class PixabayClient:
    """封装 Pixabay 图片 / 视频检索 API，配置保存在实例上。

    与 OpenAIClient.call_tti_retry / call_ttv_retry 保持同一调用约定：
    传入文本提示词，检索最匹配的一条素材（图片字节 / 视频字节）并下载返回；
    model_name / size 在 Pixabay 场景下不使用（它不是生成模型），
    仅为接口兼容而保留。
    """

    def __init__(
        self,
        api_key=None,
        base_url=PSE_API,
        video_base_url=PSE_VIDEO_API,
        user_agent='claude-cli/2.1.41 (external, cli)',
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.video_base_url = video_base_url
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
        self, text, *args, **kw,
    ):
        """根据文本检索 Pixabay 最匹配的一张图片，下载并返回图片字节。

        model_name / size 仅为与 OpenAIClient 接口对齐，实际不使用。
        """
        if not self.api_key:
            raise ValueError(
                'Pixabay API Key 未配置（-pk/--pixabay-key 或环境变量 PIXABAY_API_KEY）')
        logger.info(f'pixabay: {text}')
        # Pixabay 的 per_page 合法范围是 3~200（不能为 1），取最小值即可；
        # 命中结果按相关度排序，随机取一条
        params = {
            'key': self.api_key,
            'q': text,
            'per_page': 20,
            'image_type': 'photo',
        }
        r = requests.get(self.base_url, params=params,
                         headers=self._headers(), timeout=15)
        r.raise_for_status()
        hits = (r.json() or {}).get('hits') or []
        if not hits:
            raise ValueError(f'Pixabay 未检索到图片：{text!r}')
        # 优先取大图（imageURL），退化到 webformatURL / previewURL
        hit = random.choice(hits)
        url = (
            hit.get('imageURL')
            or hit.get('webformatURL')
            or hit.get('previewURL')
        )
        if not url:
            raise ValueError('Pixabay 返回的图片无可用 URL')
        img = requests.get(url, headers=self._headers(), timeout=30).content
        if not img:
            raise ValueError('Pixabay 图片下载为空')
        return img

    def call_tti_retry(
        self, text,
        retry=10, nothrow=True,
        *args, **kw,
    ):
        for i in range(retry):
            try:
                return self.call_tti(text, model_name, size)
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                logger.debug(f'Pixabay retry {i+1}: {str(ex)}')
                if i == retry - 1 and not nothrow: raise ex

    def call_ttv(
        self, text, quality='small', *args, **kw,
    ):
        """根据文本检索 Pixabay 最匹配的一条视频，下载并返回视频字节。

        model_name / size 仅为与 OpenAIClient 接口对齐，实际不使用；
        quality 用于选择视频清晰度档位（tiny/small/medium/large/huge），
        该档位缺失时按 _TTV_QUALITY_ORDER 退化到其它可用档位。
        """
        if not self.api_key:
            raise ValueError(
                'Pixabay API Key 未配置（-pk/--pixabay-key 或环境变量 PIXABAY_API_KEY）')
        logger.info(f'pixabay video: {text}')
        # per_page 取 20，命中结果按相关度排序，随机取一条
        params = {
            'key': self.api_key,
            'q': text,
            'per_page': 20,
        }
        r = requests.get(self.video_base_url, params=params,
                         headers=self._headers(), timeout=15)
        r.raise_for_status()
        hits = (r.json() or {}).get('hits') or []
        if not hits:
            raise ValueError(f'Pixabay 未检索到视频：{text!r}')
        hit = random.choice(hits)
        vids = hit.get('videos') or {}
        # 以请求的档位为首选，再按偏好顺序退化到可用档位；均无则取任意一档
        order = ([quality] + [q for q in _TTV_QUALITY_ORDER if q != quality]
                 if quality in vids else _TTV_QUALITY_ORDER)
        url = None
        for q in order:
            tier = vids.get(q)
            if tier and tier.get('url'):
                url = tier['url']
                break
        if url is None:
            for tier in vids.values():
                if tier and tier.get('url'):
                    url = tier['url']
                    break
        if not url:
            raise ValueError('Pixabay 返回的视频无可用 URL')
        data = requests.get(url, headers=self._headers(), timeout=120).content
        if not data:
            raise ValueError('Pixabay 视频下载为空')
        return data

    def call_ttv_retry(
        self, text,
        retry=10, nothrow=True,
        *args, **kw,
    ):
        """call_ttv 的重试包装，约定同 call_tti_retry：无异常时返回视频字节，
        达到 retry 次仍失败则返回 None（nothrow=True）或抛出最后一个异常。"""
        for i in range(retry):
            try:
                return self.call_ttv(text, **kw)
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                logger.debug(f'Pixabay video retry {i+1}: {str(ex)}')
                if i == retry - 1 and not nothrow:
                    raise ex
