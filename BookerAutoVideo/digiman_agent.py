"""digiman 子命令：封装所有 LLM 调用，每个方法对应一个独立提示词，逐步缓存。

两个 LLM 步骤：
  1. gen_koubo       —— 文案 + 额外要求 → 口播稿（KOUBO_PMT）
  2. gen_video_prompt—— 口播稿 + 数字人描述 → Seedance 图生视频提示词（DIGIMAN_VIDEO_PMT）
"""
import os
from os import path
from typing import List, Optional

import json_repair
from pydantic import parse_obj_as

from .util import read_yaml_model, write_yaml_model
from .openai import OpenAIClient
from .digiman_pmt import (
    KOUBO_PMT, DIGIMAN_VIDEO_PMT, SENTENCE_VIDEO_PMT, MICRO_POSE_PMT,
    render_prompt, ext_cont_block, ext_code_block, gen_objs_md5,
)
from .digiman_models import KouboResult, VideoPromptResult

# LLM 无有效输出时兜底用的通用微姿态（在原肖像基础上做细微调整）
_FALLBACK_MICRO_POSES = [
    '在原肖像基础上，头部微微向左偏约 5 度，嘴巴自然微张，像是在说话',
    '在原肖像基础上，头部微微向右偏约 5 度，嘴巴微张，神态自然',
    '在原肖像基础上，轻轻点头，嘴巴张得稍大，像在强调一个词',
    '在原肖像基础上，下巴略微抬起，嘴巴微张，视线看向镜头',
    '在原肖像基础上，一次自然的眨眼，嘴巴微张，保持说话姿态',
    '在原肖像基础上，身体轻微前倾，嘴巴自然微张，表情放松',
]


class DigimanAgent:
    """按 digiman 工作流调用大模型，逐步缓存。"""

    def __init__(self, args):
        self.args = args
        self.model = getattr(args, 'model', None)
        # 图生图（微姿态肖像 --micro-pose）：复用全局 -ik/-ih/-im（tti_*）
        self.tti_model = getattr(args, 'tti_model', '') or ''
        self.img_retry = int(getattr(args, 'img_retry', 3) or 3)
        self.tti_client = OpenAIClient(
            api_key=getattr(args, 'tti_key', None),
            base_url=getattr(args, 'tti_host', None),
        )
        self.pj_dir = path.abspath(getattr(args, 'out', '.'))
        self.asset_dir = path.join(self.pj_dir, 'asset')
        os.makedirs(self.asset_dir, exist_ok=True)
        self.oa = OpenAIClient.from_args(args)

    def _cache(self, prefix: str, key: str, ext: str = '.yaml') -> str:
        return path.join(self.asset_dir, f'{prefix}_{key}{ext}')

    # ── 步骤 1：口播稿 ─────────────────────────────────────

    def gen_koubo(self, copy_text: str, extra: str) -> KouboResult:
        """根据文案 + 额外要求（-ec）生成口播稿。LLM 未给出内容时退化为原文。"""
        key = gen_objs_md5(copy_text, extra, 'koubo')
        cache = self._cache('koubo', key)
        r = read_yaml_model(cache, KouboResult)
        if r:
            return r
        ques = render_prompt(KOUBO_PMT, extra=extra, text=copy_text)
        koubo = self.oa.ask_chatgpt_retry(
            ques, self.model, self.args, parse_output=ext_cont_block).strip()
        if koubo:
            res = KouboResult(koubo=koubo, char_count=len(koubo), source='llm')
        else:
            # 兜底：LLM 无有效输出时直接用原文作口播稿，保证流程可推进
            res = KouboResult(koubo=copy_text, char_count=len(copy_text), source='fallback')
        write_yaml_model(cache, res)
        return res

    # ── 步骤 2：数字人视频提示词 ───────────────────────────

    def gen_video_prompt(self, koubo: KouboResult, speaker: str) -> VideoPromptResult:
        """把口播稿 + 数字人描述组织成提交给 Seedance 的图生视频提示词。"""
        key = gen_objs_md5(koubo.koubo, speaker, 'video_prompt')
        cache = self._cache('video_prompt', key)
        r = read_yaml_model(cache, VideoPromptResult)
        if r:
            return r
        ques = render_prompt(DIGIMAN_VIDEO_PMT, speaker=speaker, koubo=koubo.koubo)
        prompt = self.oa.ask_chatgpt_retry(
            ques, self.model, self.args, parse_output=ext_cont_block).strip()
        if not prompt:
            # 兜底：LLM 无有效输出时用固定指令 + 口播稿
            prompt = (f'参考肖像图中的人物对着镜头自然口播，口型表情自然，'
                      f'形象保持不变。口播内容：{koubo.koubo}')
        res = VideoPromptResult(prompt=prompt, koubo=koubo.koubo)
        write_yaml_model(cache, res)
        return res

    # ── 步骤 3：单句视频提示词（分段并发生成用） ───────────────────

    def gen_sentence_prompt(self, sentence: str, speaker: str) -> VideoPromptResult:
        """把单句口播内容组织成提交给 Seedance 的图生视频提示词。"""
        key = gen_objs_md5(sentence, speaker, 'sentence_prompt')
        cache = self._cache('sentence_prompt', key)
        r = read_yaml_model(cache, VideoPromptResult)
        if r:
            return r
        ques = render_prompt(SENTENCE_VIDEO_PMT, speaker=speaker, sentence=sentence)
        prompt = self.oa.ask_chatgpt_retry(
            ques, self.model, self.args, parse_output=ext_cont_block).strip()
        if not prompt:
            prompt = (f'参考肖像图中的人物对着镜头自然口播这一句话，口型表情自然，'
                      f'形象保持不变。口播内容：{sentence}')
        res = VideoPromptResult(prompt=prompt, koubo=sentence)
        write_yaml_model(cache, res)
        return res

    # ── 步骤 4：微姿态肖像（--micro-pose：同一人不同微姿态，做分段共享接缝） ──

    def gen_micro_pose_prompts(self, count: int, speaker: str) -> List[str]:
        """生成 count 条不同的微姿态 I2I 提示词（LLM，缓存）。失败时退化为内置通用微姿态。"""
        if count <= 0:
            return []
        key = gen_objs_md5(count, speaker, 'micro_poses')
        cache = self._cache('micro_poses', key)
        r = read_yaml_model(cache, List[str])
        if r:
            return r
        ques = render_prompt(MICRO_POSE_PMT, count=count, speaker=speaker)
        parse_output = lambda s: parse_obj_as(List[str], json_repair.loads(ext_code_block(s)))
        res = self.oa.ask_chatgpt_retry(ques, self.model, self.args, parse_output=parse_output)
        res = [x.strip() for x in (res or []) if x and str(x).strip()][:count]
        if not res:
            res = _FALLBACK_MICRO_POSES[:count]
        write_yaml_model(cache, res)
        return res

    def gen_micro_pose_image(self, prompt: str, ref_path: str, size: str = '1024x1024') -> Optional[bytes]:
        """以原肖像为参考图做图生图，产出微姿态肖像字节。未配置文生图模型或失败时返回 None。"""
        if not self.tti_model:
            return None
        ref_bytes = open(ref_path, 'rb').read()
        return self.tti_client.call_iti_retry(
            prompt, self.tti_model, [ref_bytes], size=size, retry=self.img_retry)
