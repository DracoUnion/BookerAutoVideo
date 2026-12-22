"""copy 子命令：复刻参考视频（hypit 改编）数据模型。

工作流（对应 copy.py 的 C1~C4）：
  C1 参考取证（确定性）→ C2 复刻脚本 CopyShot（VLM/LLM）→ C3 素材生成（图 / 音 / 字幕）
  → C4 合成成片（确定性 ffmpeg）。
所有模型支持 pydantic 序列化，作为落盘与 LLM 结构化输出的标准形态。
"""
from typing import List
from pydantic import BaseModel, Field

# 文生图统一负面提示词
NEG_PROMPT = '文字，水印，字幕，畸形手指，多余人物，低清晰度，面部崩坏'


class CopyShot(BaseModel):
    """C2 产出：复刻视频的单个镜头脚本（与参考镜头一一对应）。"""
    index: int = Field(..., description='镜头序号，从 1 起，与参考镜头一致')
    duration: float = Field(default=2.0, description='该镜头时长（秒），沿用参考镜头时间码')
    caption: str = Field(default='', description='该镜屏幕字幕 / 大字；没有文字则留空')
    narration: str = Field(default='', description='该镜旁白 / 台词（用于 TTS 配音）；没有口播则留空')
    visual: str = Field(default='', description='画面描述：主体、场景、动作、景别、构图，不写对白文字和水印')
    effect: str = Field(default='', description='特效 / B-roll / 转场 / 卡点等说明，可留空')
    tti_prompt: str = Field(default='', description='该镜画面（静帧 / B-roll）的中文文生图提示词')
    negative_prompt: str = Field(default=NEG_PROMPT, description='文生图负面提示词')


class CopyScript(BaseModel):
    """C2 产出：整条复刻视频的逐镜脚本（外加可选的整体说明）。"""
    shots: List[CopyShot] = Field(default_factory=list, description='逐镜复刻脚本')
    note: str = Field(default='', description='整体复刻说明（换装点、风格基调、需注意之处）')
