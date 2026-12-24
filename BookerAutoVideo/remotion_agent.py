"""remotion 子命令：封装所有 LLM 调用，每个方法对应一个独立提示词。"""
import os
import json
from os import path
from typing import List

import json_repair
from pydantic import BaseModel, parse_obj_as

from .util import write_yaml_model, read_yaml_model
from .openai import OpenAIClient
from .remotion_pmt import (
    REMOTION_PLAN_PMT, REMOTION_ROOT_PMT, REMOTION_SCENE_PMT,
    REMOTION_FIX_PMT, REMOTION_RENDER_FIX_PMT,
    render_prompt, ext_code_block, gen_objs_md5,
    json_dump_plan, _extract_files, _extract_file_tag, _split_code_blocks,
)
from .remotion_models import RemotionPlan, RemotionScene, RemotionFile


class RemotionAgent:
    """按 remotion-skills 工作流调用大模型，逐文件缓存。"""

    def __init__(self, args):
        self.args = args
        self.model = getattr(args, 'oai_model', None)
        self.pj_dir = path.abspath(args.dir)
        self.asset_dir = path.join(self.pj_dir, 'asset')
        os.makedirs(self.asset_dir, exist_ok=True)
        self.oa = OpenAIClient.from_args(args)

    def _cache(self, prefix: str, key: str, ext: str = '.yaml') -> str:
        return path.join(self.asset_dir, f'{prefix}_{key}{ext}')

    # ── 步骤 1：分场景大纲 ────────────────────────────────────

    def plan(self, topic: str, width: int, height: int, fps: int, duration: int) -> RemotionPlan:
        key = gen_objs_md5(topic, width, height, fps, duration)
        cache = self._cache('plan', key)
        r = read_yaml_model(cache, RemotionPlan)
        if r:
            return r
        ques = render_prompt(
            REMOTION_PLAN_PMT,
            topic=topic, width=str(width), height=str(height),
            fps=str(fps), duration=str(duration),
        )
        parse_output = lambda s: RemotionPlan(
            **json_repair.loads(ext_code_block(s))
        )
        res: RemotionPlan = self.oa.ask_chatgpt_retry(ques, self.model, self.args, parse_output=parse_output)
        # 规格兜底
        res.fps = res.fps or fps
        res.width = res.width or width
        res.height = res.height or height
        write_yaml_model(cache, res)
        return res

    # ── 步骤 2：根组件（Root.tsx + index.ts）──────────────────

    def gen_root(self, plan: RemotionPlan, composition: str) -> List[RemotionFile]:
        key = gen_objs_md5(plan, composition)
        cache = self._cache('root', key, ext='.json')
        r = read_yaml_model(cache, List[RemotionFile])
        if r:
            return r
        ques = render_prompt(
            REMOTION_ROOT_PMT,
            plan=json_dump_plan(plan), composition=composition,
        )
        out = self.oa.ask_chatgpt_retry(
            ques, self.model, self.args,
            parse_output=ext_code_block,
        )
        files = _extract_files(out)
        if not files:
            # 兜底：模型未按 `// file:` 标注，按代码块切分
            files = _split_code_blocks(out)
        write_yaml_model(cache, files)
        return files

    # ── 步骤 3：单个场景组件 ───────────────────────────────────

    def gen_scene(self, plan: RemotionPlan, scene: RemotionScene) -> RemotionFile:
        key = gen_objs_md5(plan, scene, 'scene')
        cache = self._cache('scene', key, ext='.json')
        r = read_yaml_model(cache, RemotionFile)
        if r:
            return r
        ques = render_prompt(
            REMOTION_SCENE_PMT,
            plan=json_dump_plan(plan), scene=json_dump_plan(scene),
            width=str(plan.width), height=str(plan.height),
        )
        out = self.oa.ask_chatgpt_retry(ques, self.model, self.args, parse_output=ext_code_block)
        fname = _extract_file_tag(out) or f'src/Scene{scene.name}.tsx'
        files = _extract_files(out)
        code = files[0].code if files and files[0].code.strip() else out
        res = RemotionFile(fname=fname, code=code)
        write_yaml_model(cache, res)
        return res

    # ── 步骤 4：修复编译错误 ───────────────────────────────────

    def fix_file(self, fname: str, code: str, err: str, plan: RemotionPlan) -> RemotionFile:
        key = gen_objs_md5(fname, code, err, 'fix')
        cache = self._cache('fix', key, ext='.json')
        r = read_yaml_model(cache, RemotionFile)
        if r:
            return r
        ques = render_prompt(
            REMOTION_FIX_PMT,
            plan=json_dump_plan(plan), fname=fname, code=code, err=err,
        )
        out = self.oa.ask_chatgpt_retry(ques, self.model, self.args, parse_output=ext_code_block)
        res = RemotionFile(fname=fname, code=out)
        write_yaml_model(cache, res)
        return res

    # ── 步骤 5：修复渲染错误 ───────────────────────────────────

    def fix_render(
        self, plan: RemotionPlan, composition: str,
        err: str, files: List[RemotionFile],
    ) -> RemotionFile:
        """把 Remotion 渲染报错 + 当前源文件喂给 LLM，返回需要修改的文件。"""
        # 把各文件渲染成「// file: ... ```tsx 代码 ```」拼成一段供 LLM 参考
        files_block = '\n\n'.join(
            f'// file: {f.fname}\n```tsx\n{f.code}\n```' for f in files
        )
        key = gen_objs_md5(plan, composition, err, files, 'render_fix')
        cache = self._cache('render_fix', key, ext='.json')
        r = read_yaml_model(cache, RemotionFile)
        if r:
            return r
        ques = render_prompt(
            REMOTION_RENDER_FIX_PMT,
            plan=json_dump_plan(plan), composition=composition,
            err=err, files=files_block,
        )
        out = self.oa.ask_chatgpt_retry(ques, self.model, self.args, parse_output=ext_code_block)
        # LLM 只输出单个要改的文件；用 _extract_files 解析 // file: 标注
        parsed = _extract_files(out)
        if parsed and parsed[0].code.strip():
            res = parsed[0]
        else:
            # 兜底：无法解析出文件名时，按代码块猜路径，默认改 Root.tsx
            res = RemotionFile(
                fname=_extract_file_tag(out) or 'src/Root.tsx', code=out,
            )
        write_yaml_model(cache, res)
        return res
