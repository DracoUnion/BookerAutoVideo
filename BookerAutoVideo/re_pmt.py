"""re 子命令：视频逐镜拆解（rea-video 改编）提示词模板。

工作流（固定工作流模式，对应 re.py 的 S1~S7）：
  S1 容器取证   确定性（ffmpeg -i 解析）
  S2 切镜       确定性（ffmpeg 场景检测）
  S3 抽帧       确定性（ffmpeg 逐镜抽代表帧）
  S4 逐镜判定   VLM（RE_SHOT_PMT，看画面 + 取证 → 制作方式 + 证据 + 复刻提示词）
  S5 音频分析   确定性（ffmpeg 音频流解析）
  S6 复刻方案   LLM（RE_REMAKE_PMT，把可批量生成的镜头合并成生成单元）
  S7 拆解报告   LLM（RE_REPORT_PMT，写给人看的 Markdown 报告，用 [content] 包裹）

提示词为全局多行字符串常量，带 {…} 占位符，尽可能减少拼接；
LLM 输出结构化 JSON 时用三个反引号包裹（ext_code_block 解析），纯文本报告用 [content]…[/content]（ext_cont_block 解析）。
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


def ext_cont_block(s: str) -> str:
    """提取 [content]…[/content] 内容块，未包裹时回退为整段文本。"""
    m = re.search(r'\[content\]([\s\S]+)\[/content\]', s)
    return m.group(1).strip() if m else s.strip()


def gen_objs_md5(*args) -> str:
    """把参数（字符串 / pydantic 模型 / 列表）逐项 MD5 后拼接，作为缓存键。"""
    args = [a if isinstance(a, str) else json_dump_model(a) for a in args]
    return '_'.join(hashlib.md5(a.encode('utf8')).hexdigest() for a in args)


def json_dump_plan(obj) -> str:
    """把 pydantic 模型 / 列表 / 普通对象转成 JSON 文本喂给提示词。"""
    return json_dump_model(obj)


# 逐镜判定可选的制作方式取值（与 rea-video 的 LABELS 对齐）
LABELS = 'live_action（实拍）/ ai_video（AI生成视频）/ avatar（数字人口播）/ cg_3d（3D或CG动画）/ ' \
         'code_render（代码或模板渲染，如MG/文字/UI/图表/PPT卡片）/ screen_capture（屏幕录制或截图）/ ' \
         'still_motion（静态图动效）/ static_hold（纯静态定格）/ anim_2d（2D动画）/ stop_motion（定格动画）'


# ── S4：逐镜制作方式判定（VLM 看画面 + 确定性取证）────────────────

RE_SHOT_PMT = '''
你是一位视频制作方式分析专家。给你某一镜头的一帧画面，以及该镜头的确定性取证信息，请判断这个镜头最可能是如何制作的，并给出依据。

【画面确定性取证】
{evidence}

【本镜头信息】
- 序号：{index}
- 时间：{start} ~ {end} 秒，时长 {duration} 秒
- 视频整体：{width} x {height}，{fps} fps，容器 {container}

【任务】
判断该镜头的制作方式 label，取值只能是：
{labels}

【输出要求】
- label：最可能的一种（填英文标识，如 live_action）
- confidence：0~1 的置信度，拿不准就压低
- evidence：支撑判断的 2~4 条依据（画面细节 + 取证指标）
- camera：镜头运动与景别描述（如 固定机位、手持、推近、俯拍），可留空
- lighting：光线描述（如 自然光、柔光、顶光），可留空
- gen_prompt：若判断为 AI/3D/代码/截图类，给出一段可用于复刻该镜头的提示词（文生视频、文生图或 Remotion 实现思路）；实拍/口播类可留空

【输出格式】
只输出一个 JSON 对象，用三个反引号包裹（index 填该镜头实际序号）：
`{"index":1,"label":"live_action","confidence":0.8,"evidence":["..."],"camera":"...","lighting":"...","gen_prompt":"..."}`
'''


# ── S6：复刻方案（LLM 文本）──────────────────────────────────────

RE_REMAKE_PMT = '''
你是一位视频复刻导演。基于下面的逐镜头制作方式判断与整体信息，规划如何"复刻"这条视频：把可以批量生成的相邻镜头合并成若干"生成单元"，并为每个镜头给出复刻方式。

【整体信息】
{probe}

【逐镜头判断】
{shots}

【目标生成引擎】
{engine}

【合并与规划原则】
1. 同机位、同场景、可连续生成的 AI 镜头尽量合并成一个生成单元（一次生成的视频片段覆盖多个镜头）。
2. 实拍镜头给出实拍脚本（机位、景别、动作、光线），方法填 live_shoot。
3. 数字人口播镜头方法填 avatar_gen，注明所需肖像与音频。
4. 代码/模板/图表/PPT 卡片类方法填 remotion_code，给 Remotion/HTML 实现思路。
5. 屏幕录制类方法填 screen_record，列出需要你重新录制的操作。
6. 3D/CG 类方法填 render_3d（或 ai_video_gen 以视频模型生成）。
7. 每个单元给出 engine、prompt、refs（需要的参考素材）、note（机位/时长/转场/卡点等注意事项）。

【字段说明】
- shot_indexes：该生成单元覆盖的镜头序号数组
- method：live_shoot / ai_video_gen / avatar_gen / remotion_code / render_3d / screen_record / keep_still 之一
- engine：使用的模型或工具（默认 {engine}）
- prompt：该单元/镜头的生成或实现提示词
- refs：需要的参考素材（参考帧、参考图、台词、音乐）
- note：注意事项

【输出格式】
只输出一个 JSON 数组，用三个反引号包裹，元素结构为：
[{"shot_indexes":[1,2],"method":"ai_video_gen","engine":"{engine}","prompt":"...","refs":["..."],"note":"..."}]
'''


# ── S7：拆解报告（LLM 文本，Markdown）────────────────────────────

RE_REPORT_PMT = '''
你是一位视频制作分析专家。基于下面的逐镜头拆解数据，写一份给人看的《视频拆解报告》（Markdown），说明这条视频是如何制作的、以及怎么复刻。

【拆解数据（JSON）】
{breakdown}

【要求】
1. 用{lang}语言撰写。
2. 结构依次为：
   - 总体结论（verdict 与置信度，一句话）
   - 视频基础信息（时长 / 分辨率 / 帧率 / 容器）
   - 逐镜头表格：序号 | 时间 | 制作方式 | 依据（简要） | 机位
   - 音频说明（人声 / 音乐 / 音效）
   - 复刻方案：按生成单元列出方法与提示词
   - 需要你自备的素材清单
3. 简洁、表格化，避免冗长叙述。

【输出格式】
报告正文用 [content]...[/content] 包裹，不要输出代码块以外的说明。
'''
