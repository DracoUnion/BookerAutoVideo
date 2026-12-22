"""copy 子命令：封装 LLM / VLM / 文生图 / TTS 调用，逐步缓存。

LLM / VLM 步骤（对应 copy.py 的 C2 / C3）：
  1. gen_script —— C2 参考帧网格 + 换装要求 → 逐镜复刻脚本（COPY_SCRIPT_PMT，call_vlm_retry）
  2. gen_image  —— C3 文生图 / 图生图（call_tti_retry / call_iti_retry，产出字节）
  3. gen_voice  —— C3 旁白 TTS（edgetts_cli，产出字节；不可用返回 None 由编排器兜底静音）
确定性步骤（C1 参考取证 / C4 合成）不经过本模块，由编排器直接用 ffmpeg 完成。
"""
import os
import shutil
import argparse
import json_repair
from os import path
from typing import List, Optional

from pydantic import parse_obj_as

from .util import read_yaml_model, write_yaml_model, edgetts_cli
from .openai import OpenAIClient
from .seedance import create_client_from_args
from .copy_pmt import (
    COPY_SCRIPT_PMT, render_prompt, ext_code_block, gen_objs_md5, json_dump_plan,
)
from .copy_models import NEG_PROMPT, CopyShot


class CopyAgent:
    """按 copy 工作流调用大模型 / 文生图 / TTS，逐步缓存。LLM 失败抛出，由编排器兜底。"""

    def __init__(self, args, out_dir: str):
        self.args = args
        self.model = getattr(args, 'model', '') or ''
        # 看参考帧网格需要"看图"的模型：优先视觉模型，退化为普通模型
        self.vlm_model = getattr(args, 'vmodel', '') or self.model
        self.tt_model = getattr(args, 'tti_model', '') or ''
        self.img_size = getattr(args, 'size', '1024x1792')
        self.img_retry = int(getattr(args, 'img_retry', 3) or 3)
        self.out_dir = out_dir
        self.cache_dir = path.join(out_dir, 'cache')
        os.makedirs(self.cache_dir, exist_ok=True)
        self.oa = OpenAIClient.from_args(args)
        self.tt_client = OpenAIClient(
            api_key=getattr(args, 'tti_key', None),
            base_url=getattr(args, 'tti_host', None),
        )
        # 限制 LLM 重试次数（ask_chatgpt_retry / call_vlm_retry 都读 args.retry）
        self._retry = min(int(getattr(args, 'retry', 5) or 5), 5)
        self._bargs = argparse.Namespace(**{**vars(args), 'retry': self._retry})

    def _cache(self, prefix: str, key: str) -> str:
        return path.join(self.cache_dir, f'{prefix}_{key}.yaml')

    # ── C2：复刻脚本（VLM 看参考帧网格）────────────────────────

    def gen_script(self, grid: bytes, ref_meta: str, shots_text: str, swap: str,
                   force: bool = False) -> List[CopyShot]:
        """看参考帧网格 + 换装要求，产出逐镜复刻脚本列表。"""
        key = gen_objs_md5(ref_meta, shots_text, swap, self.vlm_model, 'script')
        cache = self._cache('script', key)
        if not force:
            r = read_yaml_model(cache, List[CopyShot])
            if r:
                return r
        ques = render_prompt(
            COPY_SCRIPT_PMT,
            swap=swap or '（无，整体保持一致，仅做低质量元素占位）',
            ref_meta=ref_meta, shots=shots_text, neg=NEG_PROMPT,
        )
        parse_output = lambda s: parse_obj_as(List[CopyShot], json_repair.loads(ext_code_block(s)))
        res = self.oa.call_vlm_retry(
            grid or b'', ques, self.vlm_model, self._bargs, parse_output=parse_output,
        )
        if not res:
            raise ValueError('C2 复刻脚本 LLM 输出为空或无法解析')
        write_yaml_model(cache, res)
        return res

    # ── C3：文生图 / 图生图（产出字节）────────────────────────

    def gen_image(self, shot: CopyShot, ref_imgs: Optional[List[bytes]] = None) -> Optional[bytes]:
        """以 shot.tti_prompt 生成该镜画面；无文生图模型时返回 None（编排器用占位图）。"""
        if not self.tt_model:
            return None
        prompt = shot.tti_prompt or shot.visual
        if not prompt:
            return None
        if ref_imgs:
            data = self.tt_client.call_iti_retry(
                prompt, self.tt_model, ref_imgs, size=self.img_size, retry=self.img_retry,
            )
            if data:
                return data
        return self.tt_client.call_tti_retry(
            prompt, self.tt_model, size=self.img_size, retry=self.img_retry,
        )

    # ── C3：图生视频（Seedance；TTI 图作首帧）─────────────────

    def _seedance(self):
        """惰性创建 SeedanceClient（读 -sk/-sh/-sm 或 SEEDANCE_* 环境变量）。"""
        if getattr(self, '_seedance_client', None) is None:
            self._seedance_client = create_client_from_args(self.args)
        return self._seedance_client

    def gen_shot_video(self, motion_prompt: str, first_frame: str, dest: str,
                       duration: int = 8, ratio: str = '9:16',
                       resolution: str = '720p') -> str:
        """以 first_frame（TTI 图）为首帧做图生视频，下载到 dest。失败抛 SeedanceError。"""
        client = self._seedance()
        task_id = client.create_video_task(
            motion_prompt, duration=duration, ratio=ratio, resolution=resolution,
            audio=False, first_frame=first_frame,
        )
        url = client.wait_video_task(task_id)
        return client.download_video(url, dest)

    # ── C3：旁白 TTS（产出字节；不可用返回 None → 静音兜底）────

    def gen_voice(self, narration: str) -> Optional[bytes]:
        if not narration:
            return None
        if shutil.which('edge-tts') is None:
            return None
        try:
            return edgetts_cli(
                narration,
                voice=getattr(self.args, 'edgetts_voice', 'zh-CN-XiaoyiNeural'),
                rate=getattr(self.args, 'edgetts_rate', '+0%'),
                volume=getattr(self.args, 'edgetts_volume', '+0%'),
                fmt='mp3',
            )
        except Exception:
            return None
