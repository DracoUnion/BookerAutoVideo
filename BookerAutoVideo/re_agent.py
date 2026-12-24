"""re 子命令：封装所有 LLM / VLM 调用，每个方法对应一个独立提示词，逐步缓存。

LLM 步骤（对应 re.py 的 S4 / S6 / S7）：
  1. judge_all    —— S4 逐镜制作方式判定（RE_SHOT_PMT，call_vlm_retry 看画面 + 取证）
  2. plan_remake  —— S6 复刻方案（RE_REMAKE_PMT，把可批量镜头合并成生成单元）
  3. write_report —— S7 拆解报告（RE_REPORT_PMT，Markdown，用 [content] 包裹）
确定性步骤（S1/S2/S3/S5）不经过本模块，由编排器直接用 ffmpeg 完成。
"""
import os
import argparse
import json_repair
from os import path
from typing import List, Dict, Optional

from pydantic import parse_obj_as

from .util import read_yaml_model, write_yaml_model
from .openai import OpenAIClient
from .re_pmt import (
    RE_SHOT_PMT, RE_REMAKE_PMT, RE_REPORT_PMT, LABELS,
    render_prompt, ext_code_block, ext_cont_block, gen_objs_md5, json_dump_plan,
)
from .re_models import (
    ReProbe, ReShot, ReShotJudgment, RemakeUnit,
)


class ReAgent:
    """按 re 工作流调用大模型（VLM 判镜 / LLM 规划与报告），逐步缓存。

    LLM 失败（端点返回空内容、模型不可用等）时抛出异常，由编排器捕获后走兜底，
    避免整条流程因单个 LLM 步骤失败而中断。LLM 重试次数被限制在 5 次以内，
    防止端点持续返回空内容时按 -r（默认 100 万）空转。
    """

    def __init__(self, args, out_dir: str):
        self.args = args
        self.model = getattr(args, 'oai_model', '') or ''
        # 判镜需要能"看图"的模型：优先视觉模型，退化为普通模型（端点若支持多模态即可用）
        self.vlm_model = getattr(args, 'oai_vmodel', '') or self.model
        self.out_dir = out_dir
        self.cache_dir = path.join(out_dir, 'cache')
        os.makedirs(self.cache_dir, exist_ok=True)
        self.oa = OpenAIClient.from_args(args)
        # 限制 LLM 重试次数（ask_chatgpt_retry / call_vlm_retry 都读 args.retry）
        self._retry = min(int(getattr(args, 'retry', 5) or 5), 5)
        self._bargs = argparse.Namespace(**{**vars(args), 'retry': self._retry})

    def _cache(self, prefix: str, key: str) -> str:
        return path.join(self.cache_dir, f'{prefix}_{key}.yaml')

    # ── S4：逐镜制作方式判定（VLM）────────────────────────────

    def _parse_judgment(self, s: str) -> ReShotJudgment:
        data = json_repair.loads(ext_code_block(s))
        if isinstance(data, list):
            data = data[0] if data else {}
        return parse_obj_as(ReShotJudgment, data or {})

    def judge_shot(self, shot: ReShot, probe: ReProbe, evidence: str,
                   frame: Optional[bytes]) -> ReShotJudgment:
        """单个镜头：看代表帧 + 取证，判定制作方式。"""
        ques = render_prompt(
            RE_SHOT_PMT,
            index=shot.index, start=f'{shot.start:.2f}', end=f'{shot.end:.2f}',
            duration=f'{shot.duration:.2f}',
            width=probe.width, height=probe.height, fps=probe.fps,
            container=probe.container, labels=LABELS, evidence=evidence,
        )
        res = self.oa.call_vlm_retry(
            frame or b'', ques, self.vlm_model, self._bargs, parse_output=self._parse_judgment,
        )
        res.index = shot.index
        return res

    def judge_all(self, shots: List[ReShot], probe: ReProbe,
                  evidence: Dict[int, str], frames: Dict[int, Optional[bytes]],
                  force: bool = False) -> List[ReShotJudgment]:
        """整片逐镜判定：带缓存；命中缓存直接返回，否则逐镜调用 VLM。"""
        key = gen_objs_md5([s.model_dump() for s in shots], self.vlm_model, 'judgments')
        cache = self._cache('judgments', key)
        if not force:
            r = read_yaml_model(cache, List[ReShotJudgment])
            if r:
                return r
        res: List[ReShotJudgment] = []
        for s in shots:
            j = self.judge_shot(s, probe, evidence.get(s.index, ''), frames.get(s.index))
            res.append(j)
        write_yaml_model(cache, res)
        return res

    # ── S6：复刻方案（LLM 文本）──────────────────────────────

    def plan_remake(self, judgments: List[ReShotJudgment], probe: ReProbe,
                    engine: str, force: bool = False) -> List[RemakeUnit]:
        key = gen_objs_md5(judgments, probe.model_dump(), engine, 'remake')
        cache = self._cache('remake', key)
        if not force:
            r = read_yaml_model(cache, List[RemakeUnit])
            if r:
                return r
        ques = render_prompt(
            RE_REMAKE_PMT,
            probe=json_dump_plan(probe),
            shots=json_dump_plan(judgments),
            engine=engine,
        )
        parse_output = lambda s: parse_obj_as(List[RemakeUnit], json_repair.loads(ext_code_block(s)))
        res = self.oa.ask_chatgpt_retry(ques, self.model, self._bargs, parse_output=parse_output)
        if not res:
            raise ValueError('S6 复刻方案 LLM 输出为空或无法解析')
        write_yaml_model(cache, res)
        return res

    # ── S7：拆解报告（LLM 文本，Markdown）────────────────────

    def write_report(self, breakdown_json: str, lang: str, force: bool = False) -> str:
        key = gen_objs_md5(breakdown_json, lang, 'report')
        cache = self._cache('report', key)
        if not force and path.isfile(cache) and path.getsize(cache):
            return open(cache, encoding='utf8').read()
        ques = render_prompt(RE_REPORT_PMT, breakdown=breakdown_json, lang=lang)
        parse_output = lambda s: ext_cont_block(s)
        res = self.oa.ask_chatgpt_retry(ques, self.model, self._bargs, parse_output=parse_output)
        if not res:
            raise ValueError('S7 拆解报告 LLM 输出为空')
        open(cache, 'w', encoding='utf8').write(res)
        return res
