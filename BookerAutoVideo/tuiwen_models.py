"""tuiwen 子命令：推文视频数据模型。

工作流：
  S1 场景文案（TW_SCENE）→ S2 index-tts 配音 → S3 人物立绘设定 + 文生图
  → S4 场景文生图提示词 + 图生图 → S5 ffmpeg 合成有声视频。
所有模型支持 pydantic 序列化，作为落盘与 LLM 结构化输出的标准形态。
"""
from typing import List
from pydantic import BaseModel, Field

# 立绘 / 场景图统一负面提示词
NEG_PROMPT = '文字，水印，字幕，畸形手指，多余人物，低清晰度，面部崩坏'


class TwScene(BaseModel):
    """S1 产出：推文视频的单个场景文案。"""
    scene_id: int = Field(..., description='场景序号，从 1 起')
    narration: str = Field(..., description='该画面段的完整旁白，30-60 字短句，用标点分隔（首个场景不超过 20 字）')
    big_text: str = Field(..., description='该段页面大字，不超过 8 字')
    emotion: str = Field(default='', description='情绪标签，如 悬念/愤怒/压抑/爽感/打脸/暧昧')
    shot: str = Field(default='', description='该段场景图画面建议：人物、场景、动作、景别、构图，不写对白文字和水印')
    characters: List[str] = Field(default_factory=list, description='该段出场人物姓名数组，只写姓名不写外貌')


class TwCharacter(BaseModel):
    """S3 产出：人物立绘设定（文生图依据）。"""
    name: str = Field(..., description='角色姓名，必须与人物名单一致')
    gender: str = Field(default='', description='性别')
    age: str = Field(default='', description='年龄感')
    appearance: str = Field(default='', description='外貌，含发型、脸型、肤色、眼神')
    outfit: str = Field(default='', description='固定服装')
    signature: str = Field(default='', description='标志物，如痣、戒指、伤疤、配饰')
    style_note: str = Field(default='', description='整体画风')
    prompt: str = Field(default='', description='全身立绘文生图提示词（含视觉设定、全身、纯色背景、现代都市写实插画风）')
    negative_prompt: str = Field(default=NEG_PROMPT, description='立绘负面提示词')


class TwSceneImg(BaseModel):
    """S4 产出：场景文生图（图生图）提示词。"""
    scene_id: int = Field(..., description='画面段编号，必须与输入场景一致')
    prompt: str = Field(..., description='该段场景图中文提示词，含人物位置动作、场景、光线、景别、构图')
    negative_prompt: str = Field(default=NEG_PROMPT, description='场景图负面提示词')
    characters: List[str] = Field(default_factory=list, description='该段出场人物姓名数组，必须来自输入')
