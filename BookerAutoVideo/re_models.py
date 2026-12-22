"""re 子命令：视频逐镜拆解（rea-video 改编）数据模型。

工作流（对应 re.py 的 S1~S7）：
  S1 容器取证 ReProbe → S2 切镜 ReShot → S3 抽帧 → S4 逐镜判定 ReShotJudgment
  → S5 音频 ReAudio → S6 复刻方案 RemakeUnit → S7 拆解报告。
所有模型支持 pydantic 序列化，作为落盘与 LLM 结构化输出的标准形态。
"""
from typing import List, Dict, Optional
from pydantic import BaseModel, Field


class ReProbe(BaseModel):
    """S1 产出：容器 / 来源线索（ffmpeg -i 解析）。"""
    filename: str = Field(default='', description='视频文件名')
    container: str = Field(default='', description='容器 / 封装格式（如 mov,mp4,...）')
    duration: float = Field(default=0.0, description='时长（秒）')
    width: int = Field(default=0, description='视频宽度（像素）')
    height: int = Field(default=0, description='视频高度（像素）')
    fps: float = Field(default=0.0, description='帧率')
    vcodec: str = Field(default='', description='视频编码（如 h264）')
    acodec: str = Field(default='', description='音频编码（如 aac），无音频为空')
    sample_rate: int = Field(default=0, description='音频采样率（Hz）')
    channels: int = Field(default=0, description='音频声道数')
    has_audio: bool = Field(default=False, description='是否含音频流')
    aigc_tag: bool = Field(default=False, description='元数据中是否出现 AIGC 标识')
    hints: List[str] = Field(default_factory=list, description='来源线索（元数据关键词等）')


class ReShot(BaseModel):
    """S2 产出：单个镜头的时间区间。"""
    index: int = Field(..., description='镜头序号，从 1 起')
    start: float = Field(default=0.0, description='起始时间（秒）')
    end: float = Field(default=0.0, description='结束时间（秒）')
    duration: float = Field(default=0.0, description='镜头时长（秒）')
    scene_score: float = Field(default=0.0, description='切点处的场景变化分数（越大切得越硬）')
    frame_path: str = Field(default='', description='S3 抽取的代表帧相对路径')


class ReShotJudgment(BaseModel):
    """S4 产出：单个镜头的制作方式判定（VLM）。"""
    index: int = Field(..., description='镜头序号')
    label: str = Field(default='uncertain', description='制作方式英文标识（live_action/ai_video/avatar/cg_3d/code_render/screen_capture/still_motion/static_hold/anim_2d/stop_motion/uncertain）')
    confidence: float = Field(default=0.0, description='置信度 0~1')
    evidence: List[str] = Field(default_factory=list, description='支撑判断的依据')
    camera: str = Field(default='', description='镜头运动 / 景别描述')
    lighting: str = Field(default='', description='光线描述')
    gen_prompt: str = Field(default='', description='可复刻该镜头的生成 / 实现提示词')


class ReAudio(BaseModel):
    """S5 产出：音频流信息。"""
    present: bool = Field(default=False, description='是否含音频')
    codec: str = Field(default='', description='音频编码')
    duration: float = Field(default=0.0, description='音频时长（秒）')
    sample_rate: int = Field(default=0, description='采样率（Hz）')
    channels: int = Field(default=0, description='声道数')
    bpm: Optional[int] = Field(default=None, description='估算的节拍（BPM），无法估算为 None')
    note: str = Field(default='', description='说明（人声 / 音乐 / 音效的初步判断）')


class RemakeUnit(BaseModel):
    """S6 产出：一个复刻生成单元（可批量覆盖多个镜头）。"""
    shot_indexes: List[int] = Field(default_factory=list, description='该单元覆盖的镜头序号数组')
    method: str = Field(default='', description='复刻方法（live_shoot/ai_video_gen/avatar_gen/remotion_code/render_3d/screen_record/keep_still）')
    engine: str = Field(default='', description='使用的模型或工具')
    prompt: str = Field(default='', description='该单元 / 镜头的生成或实现提示词')
    refs: List[str] = Field(default_factory=list, description='需要的参考素材')
    note: str = Field(default='', description='注意事项（机位 / 时长 / 转场 / 卡点）')


class ReSummary(BaseModel):
    """汇总：总体结论。"""
    verdict: str = Field(default='', description='总体结论（一句话，说明视频主要由哪些方式构成）')
    confidence: float = Field(default=0.0, description='总体置信度 0~1')
    counts: Dict[str, int] = Field(default_factory=dict, description='各制作方式对应的镜头数（label→数量）')


class ReBreakdown(BaseModel):
    """整片拆解结果（落盘 breakdown.json 的标准形态）。"""
    source: ReProbe = Field(..., description='容器取证')
    shots: List[ReShot] = Field(default_factory=list, description='镜头时间轴')
    judgments: List[ReShotJudgment] = Field(default_factory=list, description='逐镜判定')
    audio: ReAudio = Field(..., description='音频分析')
    remake: List[RemakeUnit] = Field(default_factory=list, description='复刻方案')
    summary: ReSummary = Field(..., description='汇总结论')
