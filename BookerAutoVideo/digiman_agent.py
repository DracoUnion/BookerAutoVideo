"""digiman 子命令：封装所有 LLM 调用，每个方法对应一个独立提示词，逐步缓存。

两个 LLM 步骤：
  1. gen_koubo       —— 文案 + 额外要求 → 口播稿（KOUBO_PMT）
  2. gen_video_prompt—— 口播稿 + 数字人描述 → Seedance 图生视频提示词（DIGIMAN_VIDEO_PMT）
"""
import os
from os import path

from .util import read_yaml_model, write_yaml_model
from .openai import OpenAIClient
from .digiman_pmt import (
    KOUBO_PMT, DIGIMAN_VIDEO_PMT, SENTENCE_VIDEO_PMT,
    render_prompt, ext_cont_block, gen_objs_md5,
)
from .digiman_models import KouboResult, VideoPromptResult


class DigimanAgent:
    """按 digiman 工作流调用大模型，逐步缓存。"""

    def __init__(self, args):
        self.args = args
        self.model = getattr(args, 'model', None)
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
