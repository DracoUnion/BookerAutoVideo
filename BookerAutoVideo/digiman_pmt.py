"""digiman 子命令：数字人口播视频提示词模板。

对应工作流：文案 + 额外要求 → 口播稿（KOUBO_PMT）→ 数字人视频提示词（DIGIMAN_VIDEO_PMT）。
提示词为全局多行字符串常量，带 {…} 占位符；LLM 文本输出统一用 [content]…[/content] 包裹，
便于 `ext_cont_block` 解析。
"""
import re
import hashlib
from .util import json_dump_model


def render_prompt(pmt: str, **kw) -> str:
    """将提示词模板中的 {key} 占位符替换为 kw[key]（值统一转字符串）。"""
    return re.sub(r"{(\w+)}", lambda g: str(kw.get(g.group(1), g.group(0))), pmt)


def ext_code_block(s: str) -> str:
    """提取首个 ``` 代码块的内容。"""
    m = re.search(r'```[\w]*\n?([\s\S]+?)\n?```', s)
    return m.group(1) if m else s.strip()


def ext_cont_block(s: str) -> str:
    """提取 [content]…[/content] 内容块，未包裹时回退为整段文本。"""
    m = re.search(r'\[content\]([\s\S]+)\[/content\]', s)
    return m.group(1).strip() if m else s.strip()


def gen_objs_md5(*args) -> str:
    """把参数（字符串 / pydantic 模型 / 列表）逐项 MD5 后拼接，作为缓存键。"""
    args = [
        a if isinstance(a, str) else json_dump_model(a)
        for a in args
    ]
    return '_'.join(hashlib.md5(a.encode('utf8')).hexdigest() for a in args)


def json_dump_plan(obj) -> str:
    """把 pydantic 模型 / 列表 / 普通对象转成 JSON 文本喂给提示词。"""
    return json_dump_model(obj)


# ── 口播稿（改编自 erchuang_pmt.py 的 KOUBO_PMT） ───────────────────
# 输入 {text}（文案）+ {extra}（额外要求 -ec），输出口播正文。

KOUBO_PMT = '''
你是一位资深电台主播兼新媒体编辑，擅长将书面化的公众号文章，改写成适合口语表达、节奏清晰、有感染力的口播稿。

# 任务

请将以下【原文】改写为一篇口播稿。

# 要求

1. **口语化**：把长句拆成短句，把书面词换成日常用词（如“此举”→“这个做法”，“其”→“他/她/它”）。适当加入“你知道吗？”“咱们先说……”等引导语。
2. **听觉友好**：避免复杂从句和生僻术语。用声音能自然停顿的标点（句号、逗号、破折号）。人名、数据、关键概念要“说清楚”，必要时加简单解释。
3. **结构清晰**：保留核心观点和逻辑，但用“第一/第二”“接下来”“最重要的是”这类听觉标记引导听众。开头要有吸引力（金句/设问/场景），结尾要有总结或行动呼吁。
4. **时长控制**：一般口播语速约 200-220 字/分钟。请根据目标时长调整字数，如果原文太长，请提炼精华。
5. **朗读提示**：可在需要强调、停顿或情感变化的地方，用【】或括号加注，如（语气渐缓）、（重点强调）、（此处停顿1秒）。

## 额外要求

{extra}

# 输出格式

只输出改写后的口播正文，用 [content] 与 [/content] 包裹，不要任何解释或标题。

# 原文

[content]
{text}
[/content]
'''


# ── 数字人视频提示词（提交给 Seedance 图生视频模型） ──────────────────
# 输入 {koubo}（口播稿）+ {speaker}（数字人形象描述），输出图生视频提示词。

DIGIMAN_VIDEO_PMT = '''
你是一位数字人视频提示词工程师。请根据下面的【口播稿】与【数字人】描述，写一段提交给 Seedance 图生视频模型的提示词，让参考肖像图中的人物（数字人）对着镜头自然口播这段内容。

要求：
1. 保持人物形象与参考肖像一致（脸型、发型、服饰、场景、光线、构图不变）；
2. 人物口型、表情、手势自然，面向镜头口播；
3. 镜头稳定（固定或轻微景别变化），画面不抖动；
4. 不要出现字幕、水印或任何文字；
5. 只输出提示词文本（中文为主），用 [content] 与 [/content] 包裹，不要任何解释。

【数字人】{speaker}
【口播稿】{koubo}
'''


# ── 单句视频提示词（分段并发生成时，为每一句生成独立提示词） ─────────
# 输入 {sentence}（单句口播内容）+ {speaker}（数字人形象描述）。

SENTENCE_VIDEO_PMT = '''
你是一位数字人视频提示词工程师。请根据下面的【单句口播内容】与【数字人】描述，写一段提交给 Seedance 图生视频模型的提示词，让参考肖像图中的人物（数字人）对着镜头自然口播这一句话。

要求：
1. 保持人物形象与参考肖像一致（脸型、发型、服饰、场景、光线、构图不变）；
2. 人物口型、表情、手势自然，面向镜头口播这一句话；
3. 镜头稳定（固定或轻微景别变化），画面不抖动；
4. 不要出现字幕、水印或任何文字；
5. 只输出提示词文本（中文为主），用 [content] 与 [/content] 包裹，不要任何解释。

【数字人】{speaker}
【单句口播内容】{sentence}
'''
