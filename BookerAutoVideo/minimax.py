"""Minimax-H3 生图客户端（基于 requests 直连秘塔 MiniMax H3 网关，不依赖 SDK）。

封装 MiniMax-H3-Image 文生图 / 参考图生图（图生图，最多 3 张参考图）。

API（规范见 https://metaso.cn/minimax-h3/api-docs；base_url 即 API 根，
客户端直接在其后拼接各端点）：

- 创建：POST {base}/image_generation（异步任务）
  提交文生图或参考图生图任务，响应返回 task_id（网关真实任务 ID，可落盘，
  跨进程可续查）。
- 查询：GET {base}/query/image_generation/{task_id}
  轮询直到 task.status 终态（queued/running → succeeded/failed），成功后取
  task.content.url（带时效签名的下载链接，过期后重新查询即可刷新）。

鉴权：请求头 Authorization: Bearer <API_KEY>。
参考图放入 images[].image_url 字段，支持公网 HTTP(S) URL、Base64 Data URI、
mm_file://<file_id>；bytes / 本地文件在此模块内自动转 data URI，隔离 base64 处理。

size 入参为 'WxH' 像素串（网关要求总像素 655,360–20,000,000、宽高比 1:3–3:1，
本模块内自动钳制到合法范围；不传时默认 2560x1440），与 OpenAIClient 的 size 直传风格一致。
"""
import re
import math
import time
import base64
import logging
from typing import List, Optional, Tuple, Union
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = 'https://metaso.cn/api/minimax/v2'
DEFAULT_MODEL = 'MiniMax-H3-Image'
DEFAULT_SIZE = '2560x1440'

# H3-Image 尺寸约束：总像素 655,360–20,000,000，宽高比 1:3–3:1
_SIZE_MIN_PX = 655_360
_SIZE_MAX_PX = 20_000_000

# 网关参考图数量上限
MAX_REF_IMAGES = 3


class MinimaxError(Exception):
    """Minimax API 错误基类。"""
    pass


class MinimaxAuthError(MinimaxError):
    """鉴权失败（401/403）。"""
    pass


class MinimaxTimeoutError(MinimaxError):
    """轮询超时。"""
    pass


def _size_parts(size) -> Optional[Tuple[int, int]]:
    m = re.match(r'\s*(\d+)\s*[x×]\s*(\d+)', str(size or '').lower())
    return (int(m.group(1)), int(m.group(2))) if m else None


def _norm_size(size, default: str = DEFAULT_SIZE) -> str:
    """把 size(WxH) 钳制到网关合法范围：宽高比 1:3–3:1，总像素 655,360–20,000,000。

    无法解析时回退 default。像素量越界时按最近边界等比缩放（宽高比不变）；
    宽高比越界时先钳制宽高比再算像素量。
    """
    wh = _size_parts(size)
    if not wh or not wh[1]:
        return default
    w, h = wh
    aspect = w / h
    if aspect > 3:
        h = w / 3
    elif aspect < 1 / 3:
        h = w * 3
    px = w * h
    if px < _SIZE_MIN_PX or px > _SIZE_MAX_PX:
        target = _SIZE_MIN_PX if px < _SIZE_MIN_PX else _SIZE_MAX_PX
        k = math.sqrt(target / px)
        w, h = int(w * k), int(h * k)
    return f'{w}x{h}'


def _guess_image_mime(data: bytes) -> str:
    """按魔数猜测图片 mime（用于参考图 data URI）。"""
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return 'image/png'
    if data[:3] == b'\xff\xd8\xff':
        return 'image/jpeg'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return 'image/webp'
    if data[:4] == b'GIF8':
        return 'image/gif'
    if data[:2] == b'BM':
        return 'image/bmp'
    return 'image/jpeg'


def _to_image_ref(ref: Union[bytes, str]) -> str:
    """把参考图入参规范为网关可接受的引用：URL / mm_file:// / data URI。

    - bytes：base64 编码为 data URI（mime 按魔数猜测，小写 mime 符合网关要求）。
    - str：http(s)/data:/mm_file:// 开头原样返回；本地存在的图片文件读入转
      data URI。
    """
    if isinstance(ref, (bytes, bytearray)):
        data = bytes(ref)
        mime = _guess_image_mime(data)
        logger.info(f'参考图 bytes -> data URI：{mime} ({len(data)} bytes)')
        return f'data:{mime};base64,{base64.b64encode(data).decode("ascii")}'
    s = (ref or '').strip()
    if s.startswith(('http://', 'https://', 'data:', 'mm_file://')):
        return s
    p = Path(s)
    if p.exists() and p.is_file():
        data = p.read_bytes()
        mime = _guess_image_mime(data)
        logger.info(f'本地参考图 -> data URI：{p.name} -> {mime} ({len(data)} bytes)')
        return f'data:{mime};base64,{base64.b64encode(data).decode("ascii")}'
    # 兜底：当作（远端）引用原样返回，由网关校验
    return s


def _clean_refs(refs: Optional[List[Union[bytes, str]]]) -> List[Union[bytes, str]]:
    """过滤掉空字符串/None 的参考图（bytes 视为有效）。"""
    return [r for r in (refs or [])
            if r is not None and not (isinstance(r, str) and not r.strip())]


class MinimaxClient:
    """MiniMax H3-Image 生图客户端（requests 同步封装：提交—轮询—下载）。"""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: int = 600,
        poll_interval: int = 3,
    ):
        """
        Args:
            api_key: 网关 API Key（Bearer 鉴权）
            base_url: API 根（默认 https://metaso.cn/api/minimax/v2；客户端在其后
                直接拼接 /image_generation、/query/image_generation/{id} 端点，
                与 SeedanceClient「base 已含协议版本前缀」的约定一致）
            model: 生图模型名（MiniMax-H3-Image；网关要求该字段只能为此值）
            timeout: 轮询总超时（秒）
            poll_interval: 轮询间隔（秒）
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.model = model or DEFAULT_MODEL
        self.timeout = timeout
        self.poll_interval = poll_interval

        # 单次 HTTP 调用的超时，独立于轮询总预算
        self._request_timeout = 60.0

        self._http = requests.Session()
        self._http.headers.update({
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
        })

    # ── 通用：从网关错误响应里提取可读信息 ─────────────────────────

    def _err_msg(self, resp: requests.Response) -> str:
        """从 4xx/5xx 响应里尽量提取 error/message 字段作为可读原因。"""
        try:
            data = resp.json()
            for key in ('error', 'message', 'msg'):
                v = data.get(key)
                if v:
                    return str(v)[:300]
            return str(data)[:300]
        except Exception:
            return resp.text[:300]

    def _check(self, resp: requests.Response, ctx: str):
        """401/403 抛鉴权错误；其它 4xx/5xx（含 402 额度耗尽/429 并发满）抛普通错误。"""
        if resp.status_code in (401, 403):
            raise MinimaxAuthError(
                f'Minimax 鉴权失败（{resp.status_code}）：请检查 API Key。'
                f'详情：{self._err_msg(resp)}')
        if resp.status_code >= 400:
            raise MinimaxError(f'{ctx}（HTTP {resp.status_code}）：{self._err_msg(resp)}')

    # ── 文生图 / 参考图生图（异步任务）────────────────────────────

    def create_image_task(
        self,
        prompt: str,
        size: str = DEFAULT_SIZE,
        model: Optional[str] = None,
        ref_images: Optional[List[Union[bytes, str]]] = None,
    ) -> str:
        """创建文生图/参考图生图任务（异步），返回网关真实任务 id。

        prompt 1–2000 字符；ref_images 非空时为参考图生图（最多 3 张，超出
        截断并告警），每项可为 bytes / 本地路径 / URL / data URI / mm_file://
        （经 _to_image_ref 规范化）。
        """
        model_id = model or self.model
        size_n = _norm_size(size)
        refs = _clean_refs(ref_images)
        if len(refs) > MAX_REF_IMAGES:
            logger.warning(f'参考图数量 {len(refs)} 超过上限 {MAX_REF_IMAGES}，截断')
            refs = refs[:MAX_REF_IMAGES]
        payload = {
            'model': model_id,
            'prompt': prompt,
            'size': size_n,
        }
        if refs:
            payload['images'] = [{'image_url': _to_image_ref(r)} for r in refs]

        logger.info(f'创建 Minimax 生图任务：model={model_id}, size={size_n}'
                    + (f', 参考图 {len(refs)} 张' if refs else ''))
        logger.debug(f'提示词：{prompt[:200]}...')

        try:
            resp = self._http.post(
                f'{self.base_url}/image_generation',
                json=payload,
                timeout=self._request_timeout,
            )
        except Exception as e:
            raise MinimaxError(f'创建生图任务失败：{e}') from e

        self._check(resp, '创建生图任务失败')
        task_id = str((resp.json() or {}).get('task_id') or '')
        if not task_id:
            raise MinimaxError(f'生图响应中无 task_id：{resp.text[:500]}')
        logger.info(f'生图任务创建成功：task_id={task_id}')
        return task_id

    def wait_image_task(self, task_id: str, timeout: Optional[int] = None,
                        poll_interval: Optional[int] = None) -> str:
        """轮询生图任务直到终态，成功时返回带签名的图片下载链接（task.content.url）。

        任务 id 为网关真实 id，可落盘跨进程续查（下载链接有时效，过期重新
        查询即可刷新）；task 404（不存在/已过期）时抛错由上层回退重新创建。
        """
        timeout = timeout or self.timeout
        poll_interval = poll_interval or self.poll_interval
        query_url = f'{self.base_url}/query/image_generation/{task_id}'
        start = time.time()
        logger.info(f'开始轮询 Minimax 生图任务：task_id={task_id}, timeout={timeout}s, '
                    f'interval={poll_interval}s')

        while time.time() - start < timeout:
            try:
                resp = self._http.get(query_url, timeout=self._request_timeout)
            except Exception as e:
                logger.warning(f'查询生图任务失败：{e}，继续轮询')
                time.sleep(poll_interval)
                continue

            if resp.status_code in (401, 403):
                raise MinimaxAuthError(
                    f'Minimax 鉴权失败（{resp.status_code}）：请检查 API Key。'
                    f'详情：{self._err_msg(resp)}')
            if resp.status_code == 404:
                raise MinimaxError(f'生图任务不存在或已过期（task_id={task_id}），请重新创建')
            if resp.status_code >= 400:
                # 偶发网关错误，继续轮询；鉴权错误上面已抛出
                logger.warning(f'查询生图任务失败（HTTP {resp.status_code}）：'
                               f'{self._err_msg(resp)}，继续轮询')
                time.sleep(poll_interval)
                continue

            try:
                task = (resp.json() or {}).get('task') or {}
            except ValueError:
                logger.warning('生图任务查询返回非 JSON，继续轮询')
                time.sleep(poll_interval)
                continue

            status = (task.get('status') or '').lower()
            logger.debug(f'Minimax 生图任务状态：{status}')

            if status == 'succeeded':
                url = ((task.get('content') or {}).get('url') or '')
                if not url:
                    raise MinimaxError(f'生图任务成功但无图片 URL：{str(task)[:500]}')
                logger.info(f'生图任务完成：task_id={task_id}, image_url={url}')
                return url

            if status in ('failed', 'cancelled', 'error'):
                err = task.get('error_message') or '未知错误'
                raise MinimaxError(f'生图任务 {status}：{err}（task_id={task_id}）')

            time.sleep(poll_interval)

        raise MinimaxTimeoutError(
            f'生图轮询超时（{timeout}s），task_id={task_id} 可能仍在运行，可手动续跑')

    def download_image(self, url: str, dest_path: str, max_retries: int = 1) -> str:
        """下载生成的图片文件（已存在且非空则跳过）。"""
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if dest.exists() and dest.stat().st_size > 0:
            logger.info(f'图片已存在，跳过下载：{dest}')
            return str(dest)

        logger.info(f'下载图片：{url} -> {dest}')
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
                    raise MinimaxError('下载图片为空')
                logger.info(f'图片下载完成：{dest} ({dest.stat().st_size} bytes)')
                return str(dest)
            except Exception as e:
                last_exc = e
                logger.warning(f'下载图片失败（尝试 {attempt + 1}/{max_retries}）：{e}')
                if attempt == max_retries - 1:
                    break
                time.sleep(2 ** attempt)
        raise MinimaxError(f'下载图片失败（重试 {max_retries} 次后）：{last_exc}')

    # ── 一步式调用（与 openai.py / seedance.py 的 call_tti(_retry)/call_iti(_retry) 对齐） ──

    def call_tti(self, text: str, model_name: Optional[str] = None,
                 size: str = DEFAULT_SIZE) -> bytes:
        """文生图一次：提交 → 轮询 → 下载为 bytes。失败抛 MinimaxError。

        参数命名与 openai.py 的 call_tti 一致（首参为提示词、次参为模型名，
        size 为 'WxH' 像素串，直传网关）。
        """
        task_id = self.create_image_task(text, size=size, model=model_name)
        url = self.wait_image_task(task_id)
        resp = self._http.get(url, timeout=self._request_timeout, allow_redirects=True)
        resp.raise_for_status()
        return resp.content

    def call_tti_retry(self, text: str, model_name: Optional[str] = None,
                       size: str = DEFAULT_SIZE,
                       retry: int = 10, nothrow: bool = True) -> Optional[bytes]:
        """文生图带重试：成功返回 bytes；失败按 nothrow 决定返回 None 或抛出。

        语义同 openai.py 的 call_tti_retry：retry 次内任一成功即返回；
        全失败且 nothrow 时返回 None，否则抛出最后一次异常。
        """
        for i in range(retry):
            try:
                return self.call_tti(text, model_name, size)
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                logger.debug(f'Minimax 文生图重试 {i + 1}/{retry}: {ex}')
                if i == retry - 1 and not nothrow:
                    raise
        return None

    def call_iti(self, text: str, model_name: Optional[str] = None,
                 ref_imgs: Optional[List[Union[bytes, str]]] = None,
                 size: str = DEFAULT_SIZE) -> bytes:
        """参考图生图（图生图）一次：以 ref_imgs 为参考图 + 提示词 → 出图 bytes。失败抛 MinimaxError。

        参考图（bytes / 本地路径 / URL / data URI / mm_file://）经 _to_image_ref
        规范化后走网关 images 字段（最多 3 张）；ref_imgs 为空则退化为纯文生图。
        参数命名与 openai.py 的 call_iti 对齐（ref_imgs 常为 bytes 列表）。
        """
        refs = _clean_refs(ref_imgs)
        task_id = self.create_image_task(text, size=size, model=model_name,
                                         ref_images=refs or None)
        url = self.wait_image_task(task_id)
        resp = self._http.get(url, timeout=self._request_timeout, allow_redirects=True)
        resp.raise_for_status()
        return resp.content

    def call_iti_retry(self, text: str, model_name: Optional[str] = None,
                       ref_imgs: Optional[List[Union[bytes, str]]] = None,
                       size: str = DEFAULT_SIZE,
                       retry: int = 10, nothrow: bool = True) -> Optional[bytes]:
        """参考图生图带重试：成功返回 bytes；失败按 nothrow 决定返回 None 或抛出。

        语义同 openai.py 的 call_iti_retry（首参提示词、次参模型名、ref_imgs 参考图列表）。
        """
        for i in range(retry):
            try:
                return self.call_iti(text, model_name, ref_imgs, size)
            except KeyboardInterrupt:
                raise
            except Exception as ex:
                logger.debug(f'Minimax 参考图生图重试 {i + 1}/{retry}: {ex}')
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
