"""tuiwen 子命令：封装所有 LLM 与文生图 / 图生图调用，每个方法对应一个独立提示词，逐步缓存。

LLM 步骤：
  1. gen_scenes            —— S1 小说 → 场景文案列表（TW_SCENE_PMT）
  2. gen_characters        —— S3 小说 → 人物立绘设定列表（TW_CHAR_PMT）
  3. gen_scene_img_prompts—— S4 场景 + 人物设定 → 场景图提示词列表（TW_SCENEIMG_PMT）
图像生成（编排器落盘，agent 只产出字节）：
  4. gen_portrait_bytes    —— S3 用 call_tti_retry 生成人物全身立绘
  5. gen_scene_image_bytes —— S4 用 call_iti_retry（立绘作参考图）生成场景图
"""
import os
import json_repair
from os import path
from typing import List, Optional

from pydantic import parse_obj_as

from .util import read_yaml_model, write_yaml_model
from .openai import OpenAIClient
from .tuiwen_pmt import (
    TW_SCENE_PMT, TW_CHAR_PMT, TW_SCENEIMG_PMT,
    render_prompt, ext_code_block, gen_objs_md5, json_dump_plan,
)
from .tuiwen_models import TwScene, TwCharacter, TwSceneImg


class TuiwenAgent:
    """按 tuiwen 工作流调用大模型与文生图，逐步缓存。"""

    def __init__(self, args):
        self.args = args
        self.model = getattr(args, 'model', None)
        self.tt_model = getattr(args, 'tti_model', '') or ''
        self.img_size = getattr(args, 'size', '1024x1792')
        # 图像生成用较小的独立重试次数（LLM 的 -r 默认 1M，图像端点 404 等永久性错误不宜反复重试）
        self.img_retry = getattr(args, 'img_retry', 3)
        self.pj_dir = path.abspath(getattr(args, 'out', '.'))
        self.asset_dir = path.join(self.pj_dir, 'asset')
        os.makedirs(self.asset_dir, exist_ok=True)
        self.oa = OpenAIClient.from_args(args)
        self.tt_client = OpenAIClient(
            api_key=getattr(args, 'tti_key', None),
            base_url=getattr(args, 'tti_host', None),
        )

    def _cache(self, prefix: str, key: str, ext: str = '.yaml') -> str:
        return path.join(self.asset_dir, f'{prefix}_{key}{ext}')

    # ── S1：场景文案 ─────────────────────────────────────────

    def gen_scenes(self, novel: str, extra: str = '（无）') -> List[TwScene]:
        """S1：把小说改写为场景文案列表（前置悬念、短句化、删描写、结尾留钩子）。"""
        key = gen_objs_md5(novel, extra, 'scenes')
        cache = self._cache('scenes', key)
        r = read_yaml_model(cache, List[TwScene])
        if r:
            return r
        ques = render_prompt(TW_SCENE_PMT, novel=novel, extra=extra)
        parse_output = lambda s: parse_obj_as(List[TwScene], json_repair.loads(ext_code_block(s)))
        res = self.oa.ask_chatgpt_retry(ques, self.model, self.args, parse_output=parse_output)
        if not res:
            raise ValueError('S1 场景文案 LLM 输出为空或无法解析')
        # 规整 scene_id 为 1..N 连续
        for i, sc in enumerate(res, 1):
            sc.scene_id = i
        write_yaml_model(cache, res)
        return res

    # ── S3：人物立绘设定 + 文生图 ─────────────────────────────

    def gen_characters(self, novel: str) -> List[TwCharacter]:
        """S3：提取人物名单并输出每个角色的全身立绘设定（不重复、不遗漏）。"""
        key = gen_objs_md5(novel, 'characters')
        cache = self._cache('characters', key)
        r = read_yaml_model(cache, List[TwCharacter])
        if r:
            return r
        ques = render_prompt(TW_CHAR_PMT, novel=novel)
        parse_output = lambda s: parse_obj_as(List[TwCharacter], json_repair.loads(ext_code_block(s)))
        res = self.oa.ask_chatgpt_retry(ques, self.model, self.args, parse_output=parse_output)
        if not res:
            raise ValueError('S3 人物立绘 LLM 输出为空或无法解析')
        write_yaml_model(cache, res)
        return res

    def gen_portrait_bytes(self, char: TwCharacter) -> Optional[bytes]:
        """S3：call_tti_retry 生成单个角色的全身立绘。无文生图模型时返回 None。"""
        if not self.tt_model:
            return None
        return self.tt_client.call_tti_retry(
            char.prompt, self.tt_model,
            size=self.img_size, retry=self.img_retry,
        )

    # ── S4：场景图提示词 + 图生图 ─────────────────────────────

    def gen_scene_img_prompts(self, scenes: List[TwScene], characters: List[TwCharacter]) -> List[TwSceneImg]:
        """S4：把每个场景与人物设定转成场景文生图提示词。"""
        key = gen_objs_md5(scenes, characters, 'scene_img')
        cache = self._cache('scene_img', key)
        r = read_yaml_model(cache, List[TwSceneImg])
        if r:
            return r
        ques = render_prompt(
            TW_SCENEIMG_PMT,
            characters=json_dump_plan(characters),
            scenes=json_dump_plan(scenes),
        )
        parse_output = lambda s: parse_obj_as(List[TwSceneImg], json_repair.loads(ext_code_block(s)))
        res = self.oa.ask_chatgpt_retry(ques, self.model, self.args, parse_output=parse_output)
        if not res:
            raise ValueError('S4 场景图 LLM 输出为空或无法解析')
        write_yaml_model(cache, res)
        return res

    def gen_scene_image_bytes(self, prompt: str, ref_imgs: List[bytes]) -> Optional[bytes]:
        """S4：call_iti_retry（立绘作参考图）生成场景图；端点不支持 / 失败时退化为纯文生图。"""
        if not self.tt_model:
            return None
        if ref_imgs:
            d = self.tt_client.call_iti_retry(
                prompt, self.tt_model, ref_imgs,
                size=self.img_size, retry=self.img_retry,
            )
            if d:
                return d
        # 无参考图，或 ITI 不可用（如端点无 /images/edits）时，兜底为纯文生图
        return self.tt_client.call_tti_retry(
            prompt, self.tt_model, size=self.img_size, retry=self.img_retry,
        )
