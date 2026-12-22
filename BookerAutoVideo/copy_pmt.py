"""copy 子命令：复刻一条参考视频（hypit 改编）提示词模板。

工作流（固定工作流模式，对应 copy.py 的 C1~C4）：
  C1 参考取证   确定性（ffmpeg：探测 + 场景切镜 + 逐镜抽帧 + 拼接参考帧网格）
  C2 复刻脚本   VLM/LLM（COPY_SCRIPT_PMT：看参考帧网格 + 换装要求 → 逐镜复刻脚本）
  C3 素材生成   LLM+TTS+TTI（逐镜文生图 / 占位图 + 旁白 TTS / 静音 + 字幕）
  C4 合成成片   确定性（ffmpeg：图定帧 + 混音 + 烧字幕 + 拼接 → copy.mp4）

提示词为全局多行字符串常量，带 {…} 占位符，尽可能减少拼接；
LLM 输出结构化 JSON 时用三个反引号包裹（ext_code_block 解析）。
"""
import re
import hashlib
from .util import json_dump_model


def render_prompt(pmt: str, **kw) -> str:
    """将提示词模板中的 {key} 占位符替换为 kw[key]（值统一转 str；未提供则保留占位符）。"""
    def _g(g):
        v = kw.get(g.group(1), g.group(0))
        return v if isinstance(v, str) else str(v)
    return re.sub(r"{(\w+)}", _g, pmt)


def ext_code_block(s: str) -> str:
    """提取首个 ``` 代码块的内容；未包裹时回退为整段文本。"""
    m = re.search(r'```[\w]*\n?([\s\S]+?)\n?```', s)
    return m.group(1).strip() if m else s.strip()


def gen_objs_md5(*args) -> str:
    """把参数（字符串 / pydantic 模型 / 列表）逐项 MD5 后拼接，作为缓存键。"""
    args = [a if isinstance(a, str) else json_dump_model(a) for a in args]
    return '_'.join(hashlib.md5(a.encode('utf8')).hexdigest() for a in args)


def json_dump_plan(obj) -> str:
    """把 pydantic 模型 / 列表 / 普通对象转成 JSON 文本喂给提示词。"""
    return json_dump_model(obj)


# 文生图统一负面提示词
NEG_PROMPT = '文字，水印，字幕，畸形手指，多余人物，低清晰度，面部崩坏'


# ── C2：复刻脚本（参考视频 → 逐镜复刻脚本）────────────────────────

COPY_SCRIPT_PMT = '''
你是一位视频导演兼分镜师。给你一条参考视频的代表帧网格（按阅读顺序：从左到右、从上到下，第 N 格对应第 N 个镜头），以及每个镜头的时间码。请把这条参考视频"复刻"成一套可执行的逐镜脚本：保留原片的结构、节奏、景别与转场，只替换 {swap}。

【参考视频信息】
- 时长 {duration} 秒，{width}x{height}，{fps} fps
- 镜头数 {nshots}

【各镜头时间码（秒）】
{shots}

【复刻要求】
1. 逐镜输出，数量与镜头数一致，duration 沿用该镜头的时间码时长。
2. caption：该镜屏幕上的字幕 / 大字（原片文字原样保留或按换装要求改写；没有文字则留空）。
3. narration：该镜旁白 / 台词（用于配音；没有口播则留空）。
4. visual：该镜画面描述（主体、场景、动作、景别、构图），供文生图使用，不写对白文字和水印。
5. effect：特效 / B-roll / 转场 / 卡点等说明，可留空。
6. tti_prompt：该镜画面（静帧 / B-roll）的中文文生图提示词，包含 visual + 光线 + 竖屏构图，控制在 120 字内，不用英文双引号。
7. 只替换 {swap} 指定要换的元素，其余尽量与原片保持一致。

【字段说明】
- index：镜头序号（从 1 起，与时间码一致）
- duration：该镜头时长（秒，沿用时间码）
- caption / narration / visual / effect / tti_prompt：见上

【输出格式】
只输出一个 JSON 数组，用三个反引号包裹，元素与镜头数一一对应，每个元素结构为：
[{"index":1,"duration":1.4,"caption":"...","narration":"...","visual":"...","effect":"...","tti_prompt":"...","negative_prompt":"{neg}"}]
'''
