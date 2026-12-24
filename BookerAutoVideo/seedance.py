"""Seedance API 客户端（基于 requests 直连火山方舟 Ark，不依赖 seedance-sdk）。

对应任务书第 7.4 / 7.7 节。封装文生图任务、图生视频任务、轮询、取 URL、下载。

直接调用火山方舟（Ark）REST 接口：

- 文生图（同步）：POST {base}/images/generations
  一次请求即返回图片结果，data[0].url 为下载地址，无需轮询。
  为保持既有 create_image_task / wait_image_task 的“提交—等待”语义，
  本模块在 create 阶段完成同步生成并缓存结果，wait 阶段直接返回；
  跨进程续跑时缓存为空，wait 会抛错，由上层编排器回退到重新生成。

- 图生视频（异步）：POST {base}/contents/generations/tasks 得到任务 id，
  再 GET {base}/contents/generations/tasks/{id} 轮询直到 status 为终态，
  成功后取 content.video_url。任务 id 为方舟真实 id，可落盘跨进程续查。

鉴权：请求头 Authorization: Bearer <ARK_API_KEY>。
图片 URL 支持公网 URL、asset:// 或 data:<mime>;base64,<...>；本地图片文件
在此模块内自动转为 data URI，避免其它模块散落 base64 处理。
"""
import os
import re
import time
import base64
import random
import mimetypes
import logging
import uuid
from typing import List, Optional, Tuple
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = 'https://ark.cn-beijing.volces.com/api/v3'

# 创建任务遇 429（并发上限/限流，网关提示 "please retry later"）的指数退避等待预算（秒）。
# 并发上限随在途任务完成而释放，等待期间按指数退避 + 抖动重试；累计超过此预算则
# 放弃重试，交由 _check 正常抛出该 429。
_RATE_WAIT_BUDGET = 600

# 便捷别名 → 方舟真实模型 ID。未命中则原样透传（视为已是真实模型 ID / 接入点 ID）。
_MODEL_ALIASES = {
    # 视频（Seedance）
    'seedance-2.0': 'doubao-seedance-2-0-260128',
    'seedance-2.0-fast': 'doubao-seedance-2-0-fast-260128',
    'seedance-2.0-mini': 'doubao-seedance-2-0-mini-260128',
    'seedance-1.5': 'doubao-seedance-1-5-pro-251215',
    # 图片（Seedream）
    'seedance-image': 'doubao-seedream-5-0-lite-260128',
    'seedream': 'doubao-seedream-5-0-lite-260128',
    'seedream-5.0': 'doubao-seedream-5-0-lite-260128',
    'seedream-4.0': 'doubao-seedream-4-0-250828',
}

# 图片像素档位表：方舟 Seedream 图像模型要求总像素落在 [3,686,400, 16,777,216]
# （4.5 / 5.0-lite 最低 2K 档）；4K 档对应更高像素。默认（480p/720p/1080p/2k）
# 落到 2K 档以保证对常用 Seedream 模型均合法；4k 落到 4K 档。
_IMAGE_SIZE_TABLE = {
    '1080p': {
        '1:1': '1024x1024', '16:9': '1376x768', '9:16': '768x1376',
        '4:3': '1184x896', '3:4': '896x1184', '3:2': '1248x832',
        '2:3': '832x1248', '21:9': '1568x672', '3:1': '1728x576', '1:3': '576x1728',
    },
    '2k': {
        '1:1': '2048x2048', '16:9': '2720x1536', '9:16': '1536x2720',
        '4:3': '2368x1760', '3:4': '1760x2368', '3:2': '2496x1664',
        '2:3': '1664x2496', '21:9': '3136x1344', '3:1': '3552x1184', '1:3': '1184x3552',
    },
    '4k': {
        '1:1': '4096x4096', '16:9': '5472x3072', '9:16': '3072x5472',
        '4:3': '4736x3552', '3:4': '3552x4736', '3:2': '4992x3328',
        '2:3': '3328x4992', '21:9': '6272x2688', '3:1': '7104x2368', '1:3': '2368x7104',
    },
}


class SeedanceError(Exception):
    """Seedance API 错误基类。"""
    pass


class SeedanceAuthError(SeedanceError):
    """鉴权失败（401/403）。"""
    pass


class SeedanceTimeoutError(SeedanceError):
    """轮询超时。"""
    pass


def _resolve_model(name: Optional[str], default: str) -> str:
    """把便捷别名解析为方舟真实模型 ID，未命中则原样返回（视为真实 ID）。"""
    name = name or default
    return _MODEL_ALIASES.get(name, name)


def _norm_tier(resolution: str) -> str:
    """分辨率档位归一：'4k'→4k；'1080p'→1080p；其余（480p/720p/2k/空）→2k。"""
    r = (resolution or '').lower()
    if r in ('4k', '4k-ultra'):
        return '4k'
    if r == '1080p':
        return '1080p'
    return '2k'


def _image_size(ratio: str, resolution: str = '1080p') -> str:
    """由画幅与分辨率档位推出图像像素尺寸（宽x高），保证对 Seedream 合法。"""
    tier = _norm_tier(resolution)
    table = _IMAGE_SIZE_TABLE[tier]
    return table.get(ratio, table['16:9'])


def _ratio_res_to_size(ratio: str, resolution: str = '1080p') -> str:
    """(宽高比, 分辨率档位) → 'WxH'。未知宽高比/档位时回退到 16:9 该档。"""
    return _image_size(ratio, resolution)


_RATIO_ORDER = ['1:1', '16:9', '9:16', '4:3', '3:4', '3:2', '2:3', '21:9', '3:1', '1:3']


def _ratio_aspect(ratio: str) -> float:
    a, b = ratio.split(':')
    return float(a) / float(b)


def _size_parts(size) -> Optional[Tuple[int, int]]:
    m = re.match(r'\s*(\d+)\s*[x×]\s*(\d+)', str(size or '').lower())
    return (int(m.group(1)), int(m.group(2))) if m else None


def _size_to_ratio_res(size, default_res: str = '2k') -> Tuple[str, str]:
    """把 'WxH' 像素串转成 (宽高比, 分辨率档位)。

    宽高比按 aspect 就近匹配；档位在同宽高比下按像素量就近匹配。
    解析失败时回退 ('16:9', norm(default_res))。
    """
    wh = _size_parts(size)
    if not wh:
        return '16:9', _norm_tier(default_res)
    W, H = wh
    target_aspect = W / H if H else 1.0
    target_px = W * H
    ratio = min(_RATIO_ORDER, key=lambda r: abs(_ratio_aspect(r) - target_aspect))
    tier = _norm_tier(default_res)
    best_d = None
    for t in _IMAGE_SIZE_TABLE:
        cw, ch = _size_parts(_IMAGE_SIZE_TABLE[t][ratio])
        d = abs(cw * ch - target_px)
        if best_d is None or d < best_d:
            tier, best_d = t, d
    return ratio, tier


def _to_image_ref(path_or_url: str) -> str:
    """把图片入参规范为方舟可接受的引用：URL / asset:// / data URI。

    公网 URL、asset:// 或 data: 开头原样返回；本地存在的图片文件读入并
    base64 编码为 data URI（mime 小写，符合方舟要求）。
    """
    s = (path_or_url or '').strip()
    if s.startswith(('http://', 'https://', 'data:', 'asset://')):
        return s
    p = Path(s)
    if p.exists() and p.is_file():
        mime = (mimetypes.guess_type(str(p))[0] or 'image/jpeg').lower()
        b64 = base64.b64encode(p.read_bytes()).decode('ascii')
        logger.info(f'本地图片转 data URI：{p.name} -> {mime} ({len(b64)} 字符 base64)')
        return f'data:{mime};base64,{b64}'
    # 兜底：当作（远端）URL 原样返回，由服务端校验
    return s


def _to_audio_ref(path_or_url: str) -> str:
    """把音频入参规范为方舟可接受的引用：URL / asset:// / data URI。

    公网 URL、asset:// 或 data: 开头原样返回；本地存在的音频文件读入并
    base64 编码为 data URI（mime 小写，符合方舟要求）。
    """
    s = (path_or_url or '').strip()
    if s.startswith(('http://', 'https://', 'data:', 'asset://')):
        return s
    p = Path(s)
    if p.exists() and p.is_file():
        mime = (mimetypes.guess_type(str(p))[0] or 'audio/mp3').lower()
        b64 = base64.b64encode(p.read_bytes()).decode('ascii')
        logger.info(f'本地音频转 data URI：{p.name} -> {mime} ({len(b64)} 字符 base64)')
        return f'data:{mime};base64,{b64}'
    # 兜底：当作（远端）URL 原样返回，由服务端校验
    return s


# 素材引用合法 scheme：网关可拉取的 URL / data URI / 账号文件引用。
# 本地文件不存在时 _to_*_ref 会把路径原样返回（当作远端 URL），提交前须用此表校验。
_MATERIAL_SCHEMES = ('http://', 'https://', 'data:', 'asset://', 'mm_file://')


def _validate_materials(items: List[Tuple[str, Optional[str], Optional[str]]]) -> None:
    """提交前素材预检：(名称, 原始入参, 规范化引用) 中引用非合法 scheme 即文件缺失，
    直接抛可读错误（否则路径会被当 URL 发出，网关报 Unsupported material URL）。"""
    for what, raw, ref in items:
        if ref and not str(ref).startswith(_MATERIAL_SCHEMES):
            raise SeedanceError(
                f'{what}素材文件缺失：{raw}（本地文件未找到，路径原样提交会被网关拒绝）。'
                f'请确认路径正确，或重跑前序步骤 / --force 重新生成')


class SeedanceClient:
    """Seedance API 客户端（requests 同步封装）。"""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = 'seedance-2.0',
        timeout: int = 600,
        poll_interval: int = 3,
    ):
        """
        Args:
            api_key: 方舟 API Key（ARK_API_KEY）
            base_url: API 基础 URL（默认北京区 /api/v3）
            model: 默认视频模型（便捷别名或真实模型 ID）
            timeout: 轮询总超时（秒）
            poll_interval: 轮询间隔（秒）
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.poll_interval = poll_interval

        # 单次 HTTP 调用的超时，独立于轮询总预算
        self._request_timeout = 60.0

        self._http = requests.Session()
        self._http.headers.update({
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
        })

        # 同步文生图的本地结果缓存：task_id -> image_url
        self._image_results: dict = {}

    # ── 通用：从方舟错误响应里提取可读信息 ─────────────────────────

    def _ark_error(self, resp: requests.Response, ctx: str) -> str:
        """从 4xx/5xx 响应里尽量提取方舟 error.message 作为可读原因。"""
        try:
            data = resp.json()
            err = data.get('error') or {}
            msg = err.get('message') or data.get('message') or str(data)
            code = err.get('code') or data.get('code')
            return f'{code}: {msg}' if code else msg
        except Exception:
            return resp.text[:500]

    def _check(self, resp: requests.Response, ctx: str):
        """401/403 抛鉴权错误；其它 4xx/5xx 抛普通错误。"""
        if resp.status_code in (401, 403):
            raise SeedanceAuthError(
                f'Seedance 鉴权失败（{resp.status_code}）：请检查 API Key 与 Base URL。'
                f'详情：{self._ark_error(resp, ctx)}')
        if resp.status_code >= 400:
            raise SeedanceError(f'{ctx}（HTTP {resp.status_code}）：{self._ark_error(resp, ctx)}')

    def _post_backoff(self, url: str, payload: dict, ctx: str) -> requests.Response:
        """POST；遇 429（并发上限/限流，网关提示 please retry later）做指数退避 + 抖动
        重试，直到拿到非 429 响应或累计等待达 _RATE_WAIT_BUDGET。网络异常原样抛出。

        并发上限随在途任务完成而逐步释放，故 429 是可等待的瞬时限流，值得退避重试；
        其它状态码（含 401/402/403）直接返回，交由 _check 决定语义。
        """
        waited, attempt = 0.0, 0
        while True:
            resp = self._http.post(url, json=payload, timeout=self._request_timeout)
            if resp.status_code != 429:
                return resp
            if waited >= _RATE_WAIT_BUDGET:
                logger.warning(f'{ctx}：429 退避已达 {int(_RATE_WAIT_BUDGET)}s 预算，放弃重试')
                return resp
            sleep_s = min(30.0, 5.0 * (2 ** attempt)) + random.uniform(0.0, 2.0)
            logger.warning(f'{ctx}：429 并发/限流（请重试）→ {sleep_s:.1f}s 后重试'
                           f'（累计 {waited + sleep_s:.0f}s / 预算 {int(_RATE_WAIT_BUDGET)}s）')
            time.sleep(sleep_s)
            waited += sleep_s
            attempt += 1

    @staticmethod
    def _extract_task_id(data) -> Optional[str]:
        """从建任务响应里提取任务 id，兼容多种网关结构。

        - 火山方舟 Ark：顶层 `{"id": "..."}`
        - 部分网关（如 aigc.flowgen.tv）：返回任务列表
          `{"total": N, "data"/"items": [{"task_id": "...", ...}, ...]}`，
          刚创建的任务即列表首项（按 gmt_create 倒序）。
        """
        if not isinstance(data, dict):
            return None
        # 1) 顶层 id / task_id
        for key in ('id', 'task_id'):
            v = data.get(key)
            if isinstance(v, str) and v:
                return v
        # 2) 嵌套在 data / items 列表里（取首项）
        for lst_key in ('data', 'items'):
            lst = data.get(lst_key)
            if isinstance(lst, list) and lst and isinstance(lst[0], dict):
                for key in ('task_id', 'id'):
                    v = lst[0].get(key)
                    if isinstance(v, str) and v:
                        return v
        return None

    # ── 文生图（S4）：方舟 images/generations 为同步接口，create 阶段完成生成 ──

    def create_image_task(
        self,
        prompt: str,
        ratio: str = '16:9',
        resolution: str = '1080p',
        model: Optional[str] = None,
        ref_images: Optional[List[str]] = None,
    ) -> str:
        """创建文生图任务（同步生成，返回本地任务句柄 id）。

        方舟图像接口为同步接口，本方法立即完成生成并把图片 URL 缓存起来；
        返回的 task_id 为本地句柄（uuid），供 wait_image_task 取回结果。
        ref_images 非空时为参考图生图（图生图）：本地/URL/data URI 经 _to_image_ref
        规范化后放入方舟 image 字段（Seedream 参考图/图像编辑的原生入参）。
        """
        model_id = _resolve_model(model, self.model)
        size = _image_size(ratio, resolution)
        payload = {
            'model': model_id,
            'prompt': prompt,
            'size': size,
            'response_format': 'url',
            'watermark': False,
        }
        refs = [_to_image_ref(r) for r in (ref_images or []) if (r or '').strip()]
        if refs:
            payload['image'] = refs

        logger.info(f'创建 Seedance 文生图任务：model={model_id}, size={size} '
                    f'(ratio={ratio}, resolution={resolution})'
                    + (f', 参考图 {len(refs)} 张' if refs else ''))
        logger.debug(f'提示词：{prompt[:200]}...')

        try:
            resp = self._http.post(
                f'{self.base_url}/images/generations',
                json=payload,
                timeout=self._request_timeout,
            )
        except Exception as e:
            raise SeedanceError(f'创建文生图任务失败：{e}') from e

        self._check(resp, '创建文生图任务失败')

        data = resp.json()
        items = data.get('data') or []
        url = items[0].get('url') if items else None
        if not url:
            raise SeedanceError(f'文生图响应中无图片 URL：{str(data)[:500]}')

        task_id = uuid.uuid4().hex
        self._image_results[task_id] = url
        logger.info(f'文生图任务完成：task_id={task_id}, image_url={url}')
        return task_id

    def wait_image_task(self, task_id: str, timeout: Optional[int] = None,
                        poll_interval: Optional[int] = None) -> str:
        """取回文生图结果。

        同步接口在 create 阶段已完成生成，这里直接返回缓存的图片 URL。
        若 task_id 未在本实例缓存中（如跨进程续跑读到的旧句柄），抛错由上层
        回退到重新创建，保证流程仍可推进。

        Returns:
            image_url: 生成图片的下载 URL
        """
        image_url = self._image_results.get(task_id)
        if image_url:
            logger.info(f'文生图任务完成：task_id={task_id}, image_url={image_url}')
            return image_url
        raise SeedanceError(
            f'文生图任务句柄无效（同步接口未保留历史结果，task_id={task_id}），请重新创建')

    def download_image(self, url: str, dest_path: str) -> str:
        """下载生成的图片文件（已存在且非空则跳过）。"""
        return self._download_file(url, dest_path, what='图片', max_retries=1)

    def call_tti(self, text: str, model_name: Optional[str] = None,
                 ratio: str = '16:9', resolution: str = '1080p') -> bytes:
        """文生图（同步）一次：提交 → 取图片 URL → 下载为 bytes。失败抛 SeedanceError。

        参数命名与 openai.py 的 call_tti 保持一致（首参为提示词、次参为模型名）；
        Seedance 无独立 WxH size，尺寸由 ratio + resolution 档位推出。
        """
        task_id = self.create_image_task(text, ratio=ratio, resolution=resolution, model=model_name)
        url = self.wait_image_task(task_id)
        resp = self._http.get(url, timeout=self._request_timeout, allow_redirects=True)
        resp.raise_for_status()
        return resp.content

    def call_tti_retry(self, text: str, model_name: Optional[str] = None,
                       ratio: str = '16:9', resolution: str = '1080p',
                       retry: int = 10, nothrow: bool = True) -> Optional[bytes]:
        """文生图带重试：成功返回 bytes；失败按 nothrow 决定返回 None 或抛出。

        语义同 openai.py 的 call_tti_retry：retry 次内任一成功即返回；
        全失败且 nothrow 时返回 None，否则抛出最后一次异常。
        """
        for i in range(retry):
            try:
                return self.call_tti(text, model_name, ratio, resolution)
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                logger.debug(f'Seedance 文生图重试 {i + 1}/{retry}: {ex}')
                if i == retry - 1 and not nothrow:
                    raise
        return None

    def call_iti(self, text: str, model_name: Optional[str] = None,
                 ref_imgs: Optional[List[str]] = None,
                 ratio: str = '16:9', resolution: str = '1080p') -> bytes:
        """参考图生图（图生图，同步）一次：以 ref_imgs 为参考图 + 提示词 → 出图 bytes。失败抛 SeedanceError。

        参考图（本地路径 / URL / data URI）经 _to_image_ref 规范化后走方舟
        images/generations 的 image 字段（Seedream 参考图/图像编辑入参）；
        ref_imgs 为空则退化为纯文生图。参数命名与 openai.py 的 call_iti 对齐。
        """
        refs = [r for r in (ref_imgs or []) if (r or '').strip()]
        task_id = self.create_image_task(text, ratio=ratio, resolution=resolution,
                                         model=model_name, ref_images=refs or None)
        url = self.wait_image_task(task_id)
        resp = self._http.get(url, timeout=self._request_timeout, allow_redirects=True)
        resp.raise_for_status()
        return resp.content

    def call_iti_retry(self, text: str, model_name: Optional[str] = None,
                       ref_imgs: Optional[List[str]] = None,
                       ratio: str = '16:9', resolution: str = '1080p',
                       retry: int = 10, nothrow: bool = True) -> Optional[bytes]:
        """参考图生图带重试：成功返回 bytes；失败按 nothrow 决定返回 None 或抛出。

        语义同 openai.py 的 call_iti_retry（首参提示词、次参模型名、ref_imgs 参考图列表）。
        """
        for i in range(retry):
            try:
                return self.call_iti(text, model_name, ref_imgs, ratio, resolution)
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                logger.debug(f'Seedance 参考图生图重试 {i + 1}/{retry}: {ex}')
                if i == retry - 1 and not nothrow:
                    raise
        return None

    # ── 图生视频（S7）：方舟 contents/generations/tasks 异步任务 ──────────

    def create_video_task(
        self,
        prompt: str,
        *,
        duration: int = 8,
        resolution: str = '1080p',
        ratio: str = '16:9',
        audio: bool = True,
        model: Optional[str] = None,
        first_frame: Optional[str] = None,
        last_frame: Optional[str] = None,
        audio_ref: Optional[str] = None,
        ref_images: Optional[List[str]] = None,
        max_ref_images: int = 9,
    ) -> str:
        """创建图生视频任务，返回方舟真实任务 id。

        Args:
            prompt: 视频提示词（改写文案）
            first_frame: 可选首帧图（URL / 本地路径 / data URI），role=first_frame
            last_frame: 可选末帧图（URL / 本地路径 / data URI），role=last_frame。与
                first_frame 搭配做首末帧插值（视频在 duration 内从首帧过渡到末帧）。
                首末帧可同传，但二者都**不能**再混 reference_image——Seedance 不允许
                首末帧与参考图同请求（会报 "first/last frame content cannot be mixed
                with reference media content"）。
            ref_images: 参考图列表（URL / 本地路径 / data URI），每项 role=reference_image。
                通常传入所有重绘关键帧。数量超过 max_ref_images（默认 9，Seedance 2.0
                参考图上限）时截断并告警。
            audio_ref: 可选音频参考（URL / 本地路径 / data URI），role=reference_audio。
                传入后驱动数字人按该音频口型/发声，同时置 generate_audio=True。
                本地文件路径在此自动转 data URI（音频 mime），隔离在各模块外。
        本地文件路径在此自动转 data URI，隔离在各模块外。
        缺失的本地素材文件提交前即报可读错误（防路径被当 URL 发成
        Unsupported material URL）；400 参数冲突（首末帧要求 ratio=adaptive、
        音频素材不支持 data URI）自动纠正并重试一次。
        """
        model_id = _resolve_model(model, self.model)

        # ── 素材引用：先转换再预检（防缺失本地文件把路径原样当 URL 发出） ──
        ff_ref = _to_image_ref(first_frame) if first_frame else None
        lf_ref = _to_image_ref(last_frame) if last_frame else None
        au_ref = _to_audio_ref(audio_ref) if audio_ref else None
        refs = list(ref_images or [])
        if len(refs) > max_ref_images:
            logger.warning(f'参考图数量 {len(refs)} 超过上限 {max_ref_images}，截断')
            refs = refs[:max_ref_images]
        ri_refs = [_to_image_ref(r) for r in refs]
        _validate_materials([
            ('首帧', first_frame, ff_ref),
            ('末帧', last_frame, lf_ref),
            ('音频参考', audio_ref, au_ref),
            *[(f'参考图 #{i}', raw, ref) for i, (raw, ref) in enumerate(zip(refs, ri_refs))],
        ])

        content: List[dict] = [{'type': 'text', 'text': prompt}]
        if ff_ref:
            content.append({
                'type': 'image_url',
                'image_url': {'url': ff_ref},
                'role': 'first_frame',
            })
        if lf_ref:
            content.append({
                'type': 'image_url',
                'image_url': {'url': lf_ref},
                'role': 'last_frame',
            })
        if au_ref:
            content.append({
                'type': 'audio_url',
                'audio_url': {'url': au_ref},
                'role': 'reference_audio',
            })
        for ref in ri_refs:
            content.append({
                'type': 'image_url',
                'image_url': {'url': ref},
                'role': 'reference_image',
            })

        payload = {
            'model': model_id,
            'content': content,
            'ratio': ratio,
            'duration': duration,
            'resolution': resolution,
            'watermark': False,
        }
        # generate_audio 只对支持该参数的模型显式设置（seedance-* / happywan 等），
        # 取值语义与旧版一致（bool(audio_ref) or audio）；
        # MiniMax-H3 经 metaso Ark 兼容层传该参数会 400（unsupported_parameter:
        # model_parameters）；H3 默认原生音画同步输出，省略即等效开启。
        if model_id != 'MiniMax-H3':
            payload['generate_audio'] = bool(audio_ref) or audio

        logger.info(f'创建 Seedance 图生视频任务：model={model_id}, duration={duration}s, '
                    f'ratio={ratio}, 参考图 {len(refs)} 张, 音频参考 {"是" if audio_ref else "否"}, '
                    f'首帧 {"是" if first_frame else "否"}, 末帧 {"是" if last_frame else "否"}')
        logger.debug(f'提示词：{prompt[:200]}...')

        url = f'{self.base_url}/contents/generations/tasks'
        try:
            resp = self._post_backoff(url, payload, '创建图生视频任务')
        except Exception as e:
            raise SeedanceError(f'创建图生视频任务失败：{e}') from e

        # ── 400 自动纠正阶梯：两类已知网关参数冲突，各最多重试一次 ─────────────
        # metaso Ark 端点：① 图生视频（首/末帧）要求 ratio=adaptive；
        # ② 音频素材不接受 data URI（图片 data URI 可用）→ 去掉音频参考重试。
        # 未命中规则的网关（如火山方舟原生）行为不变。
        while resp.status_code == 400:
            err = self._ark_error(resp, '创建图生视频任务').lower()
            param = ''
            try:
                param = str(((resp.json().get('error') or {}).get('param')) or '').lower()
            except Exception:
                pass
            has_audio = any(c.get('type') == 'audio_url' for c in payload['content'])
            fixed = False
            if 'adaptive' in err and (first_frame or last_frame) and payload['ratio'] != 'adaptive':
                payload['ratio'] = 'adaptive'
                logger.warning(f'创建图生视频任务 400：{self._ark_error(resp, "创建图生视频任务")} '
                               f'→ 首末帧模式要求 ratio=adaptive，自动重试')
                fixed = True
            elif 'material url' in err and 'audio_url' in param and has_audio:
                payload['content'] = [c for c in payload['content'] if c.get('type') != 'audio_url']
                # 仅当该 key 本就在 payload 里（非 H3 模型）才改写，避免给 H3 塞入它不接受的参数
                if 'generate_audio' in payload:
                    payload['generate_audio'] = audio
                logger.warning(f'创建图生视频任务 400：网关不接受该音频参考（{param}），'
                               f'→ 去掉音频参考重试（TTS 口型参考失效，不影响后续 ffmpeg 混音）')
                fixed = True
            if not fixed:
                break
            try:
                resp = self._post_backoff(url, payload, '创建图生视频任务（400纠正重试）')
            except Exception as e:
                raise SeedanceError(f'创建图生视频任务失败（重试）：{e}') from e

        self._check(resp, '创建图生视频任务失败')

        task_id = self._extract_task_id(resp.json())
        if not task_id:
            raise SeedanceError(f'图生视频响应中无任务 id：{resp.text[:500]}')

        logger.info(f'图生视频任务创建成功：task_id={task_id}')
        return task_id

    def _query_video_task(self, task_id: str, use_list: bool):
        """查询一次任务。返回 (task_dict_or_None, 本次查询后是否改用列表式)。

        路径式 `GET .../tasks/{id}`（方舟/网关原生，cgt- id 可查）；404 时切换为
        列表式 `GET .../tasks?filter.task_ids={id}`（部分网关未实现路径式端点）。
        空体 / 非 JSON 响应（任务刚创建尚未可查）视为未就绪，返回 None 继续轮询。
        """
        path_url = f'{self.base_url}/contents/generations/tasks/{task_id}'
        list_url = f'{self.base_url}/contents/generations/tasks'
        try:
            if use_list:
                resp = self._http.get(list_url, params={'filter.task_ids': task_id},
                                      timeout=self._request_timeout)
            else:
                resp = self._http.get(path_url, timeout=self._request_timeout)
        except Exception as e:
            logger.warning(f'查询图生视频任务失败：{e}，继续轮询')
            return None, use_list

        if resp.status_code in (401, 403):
            raise SeedanceAuthError(
                f'Seedance 鉴权失败（{resp.status_code}）：请检查 API Key 与 Base URL')
        if not use_list and resp.status_code == 404:
            logger.info('网关不支持路径式任务查询（404），改用列表式查询（filter.task_ids=）')
            return None, True
        if resp.status_code >= 400:
            # 偶发网络/服务错误，继续轮询；鉴权错误上面已抛出
            logger.warning(f'查询图生视频任务失败（HTTP {resp.status_code}）：'
                          f'{self._ark_error(resp, "查询任务")}，继续轮询')
            return None, use_list

        # 空体 / 非 JSON（任务刚创建、网关尚未登记）→ 视为未就绪，继续轮询
        try:
            body = resp.json()
        except ValueError:
            logger.debug(f'任务查询返回空体/非 JSON（{len(resp.content)} 字节），继续轮询')
            return None, use_list
        if not body:
            return None, use_list

        if use_list:
            items = (body or {}).get('items') or []
            return (items[0] if items else None), True
        return body, False

    def wait_video_task(self, task_id: str, timeout: Optional[int] = None,
                        poll_interval: Optional[int] = None) -> str:
        """轮询图生视频任务直到终态，返回生成视频的 URL。

        任务 id 为方舟真实 id，可跨进程续查（配合上层编排器的续跑逻辑）。
        查询方式自动适配：路径式端点 404（如 flowgen 网关）时降级为列表式 ?id= 查询。
        """
        timeout = timeout or self.timeout
        poll_interval = poll_interval or self.poll_interval
        use_list = False
        start = time.time()
        logger.info(f'开始轮询图生视频任务：task_id={task_id}, timeout={timeout}s, '
                    f'interval={poll_interval}s')

        while time.time() - start < timeout:
            data, use_list = self._query_video_task(task_id, use_list)
            if data is None:
                time.sleep(poll_interval)
                continue

            status = (data.get('status') or '').lower()
            logger.debug(f'图生视频任务状态：{status}')

            if status == 'succeeded':
                video_url = ((data.get('content') or {}).get('video_url')
                             if isinstance(data.get('content'), dict) else None) \
                    or (data.get('video_url')) \
                    or ((data.get('data') or {}).get('video_url')
                        if isinstance(data.get('data'), dict) else None)
                if not video_url:
                    raise SeedanceError(f'图生视频任务成功但无 video_url：{str(data)[:500]}')
                logger.info(f'图生视频任务完成：video_url={video_url}')
                return video_url

            if status in ('failed', 'cancelled', 'expired'):
                err = data.get('error') or {}
                reason = err.get('message') if isinstance(err, dict) else str(err) or 'Unknown error'
                raise SeedanceError(f'图生视频任务 {status}：{reason}（task_id={task_id}）')

            time.sleep(poll_interval)

        raise SeedanceTimeoutError(
            f'图生视频轮询超时（{timeout}s），task_id={task_id} 可能仍在运行，可手动续跑')

    def download_video(self, url: str, dest_path: str, max_retries: int = 3) -> str:
        """下载视频文件（已存在且非空则跳过，失败带指数退避重试）。"""
        return self._download_file(url, dest_path, what='视频', max_retries=max_retries)

    # ── 内部：流式下载（幂等 + 可选重试）────────────────────────────

    def _download_file(self, url: str, dest_path: str, what: str,
                       max_retries: int = 1) -> str:
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if dest.exists() and dest.stat().st_size > 0:
            logger.info(f'{what}已存在，跳过下载：{dest}')
            return str(dest)

        logger.info(f'下载{what}：{url} -> {dest}')
        last_exc = None
        for attempt in range(max_retries):
            try:
                with self._http.get(url, stream=True, timeout=(30, 120),
                                    allow_redirects=True) as resp:
                    resp.raise_for_status()
                    with open(dest, 'wb') as f:
                        for chunk in resp.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                if dest.stat().st_size == 0:
                    raise SeedanceError(f'下载{what}为空')
                logger.info(f'{what}下载完成：{dest} ({dest.stat().st_size} bytes)')
                return str(dest)
            except Exception as e:
                last_exc = e
                logger.warning(f'下载{what}失败（尝试 {attempt + 1}/{max_retries}）：{e}')
                if attempt == max_retries - 1:
                    break
                time.sleep(2 ** attempt)
        raise SeedanceError(f'下载{what}失败（重试 {max_retries} 次后）：{last_exc}')

    def call_ttv(self, text: str, model_name: Optional[str] = None, *,
                 duration: int = 8, resolution: str = '1080p', ratio: str = '16:9',
                 audio: bool = True, first_frame: Optional[str] = None,
                 last_frame: Optional[str] = None, audio_ref: Optional[str] = None,
                 ref_images: Optional[List[str]] = None,
                 dest_path: Optional[str] = None,
                 timeout: Optional[int] = None, poll_interval: Optional[int] = None,
                 ) -> Optional[str]:
        """图生视频一次：提交 → 轮询 →（下载）。dest_path 给出时返回本地视频路径，
        否则返回视频 URL。失败抛 SeedanceError。

        参数命名与 MinimaxClient.call_ttv 对齐（-vp 统一分发时调用方签名不变）。
        """
        task_id = self.create_video_task(
            text, duration=duration, resolution=resolution, ratio=ratio,
            audio=audio, model=model_name, first_frame=first_frame,
            last_frame=last_frame, audio_ref=audio_ref, ref_images=ref_images)
        url = self.wait_video_task(task_id, timeout=timeout, poll_interval=poll_interval)
        if dest_path:
            return self.download_video(url, dest_path)
        return url

    def call_ttv_retry(self, text: str, model_name: Optional[str] = None, *,
                       duration: int = 8, resolution: str = '1080p', ratio: str = '16:9',
                       audio: bool = True, first_frame: Optional[str] = None,
                       last_frame: Optional[str] = None, audio_ref: Optional[str] = None,
                       ref_images: Optional[List[str]] = None,
                       dest_path: Optional[str] = None,
                       timeout: Optional[int] = None, poll_interval: Optional[int] = None,
                       retry: int = 3, nothrow: bool = True,
                       ) -> Optional[str]:
        """图生视频带重试：成功返回本地路径（dest_path）或视频 URL；
        失败按 nothrow 决定返回 None 或抛出最后一次异常。

        语义同 call_tti_retry / MinimaxClient.call_ttv_retry。注意：任务一旦
        提交成功，重试会留下仍在跑（且计费）的孤儿任务，视频类重试次数宜小。
        """
        for i in range(retry):
            try:
                return self.call_ttv(
                    text, model_name, duration=duration, resolution=resolution,
                    ratio=ratio, audio=audio, first_frame=first_frame,
                    last_frame=last_frame, audio_ref=audio_ref, ref_images=ref_images,
                    dest_path=dest_path, timeout=timeout, poll_interval=poll_interval)
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                logger.debug(f'Seedance 图生视频重试 {i + 1}/{retry}: {ex}')
                if i == retry - 1 and not nothrow:
                    raise
        return None

    def close(self):
        """关闭底层 HTTP 会话。"""
        try:
            self._http.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def create_client_from_args(args) -> SeedanceClient:
    """从命令行参数创建 SeedanceClient。

    优先级：CLI > 环境变量 > 默认值
    """
    api_key = getattr(args, 'ttv_key', None) or os.environ.get('SEEDANCE_API_KEY')
    base_url = getattr(args, 'ttv_host', None) \
        or os.environ.get('SEEDANCE_BASE_URL', DEFAULT_BASE_URL)
    model = getattr(args, 'ttv_model', None) \
        or os.environ.get('SEEDANCE_MODEL', 'seedance-2.0')
    poll_timeout = getattr(args, 'poll_timeout', 600)

    if not api_key:
        raise SeedanceAuthError('未配置 TTV API Key（-vk/--ttv-key 或 SEEDANCE_API_KEY）')

    return SeedanceClient(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout=poll_timeout,
    )
