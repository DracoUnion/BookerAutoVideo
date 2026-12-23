"""digiman 子命令：数字人口播视频数据模型。

工作流：文案 + 额外要求 → 口播稿（LLM）→ 音频轨（声音样本 / index-tts）
→ 数字人视频提示词（LLM）→ Seedance 图生视频（肖像作参考图/首帧）→ ffmpeg 混音。
"""
from typing import List, Optional
from pydantic import BaseModel, Field


class KouboResult(BaseModel):
    """口播稿生成结果（LLM 产出）。"""
    koubo: str = Field(..., description='口播稿正文')
    char_count: int = Field(default=0, description='口播稿字数')
    source: str = Field(default='llm', description='来源：llm / fallback')


class VideoPromptResult(BaseModel):
    """数字人视频提示词生成结果（LLM 产出，提交给 Seedance）。"""
    prompt: str = Field(..., description='Seedance 图生视频提示词')
    koubo: str = Field(default='', description='对应的口播稿正文')


class AudioInfo(BaseModel):
    """音频轨信息（声音样本或 index-tts 合成）。"""
    source: str = Field(..., description='来源：voice_sample / index_tts')
    path: str = Field(..., description='音频文件路径')
    fmt: str = Field(default='mp3', description='音频格式（mp3/wav/m4a 等）')
    voice: str = Field(default='', description='index-tts 模型名（voice_sample 时为空）')
    duration: float = Field(default=0.0, description='音频时长（秒，未知为 0）')


class DigimanVideoTask(BaseModel):
    """Seedance 图生视频任务记录（保留以兼容旧 state）。"""
    task_id: str = Field(..., description='方舟任务 ID')
    status: str = Field(..., description='任务状态：succeeded / failed')
    video_url: Optional[str] = Field(default=None, description='生成视频 URL（成功时）')
    error: Optional[str] = Field(default=None, description='错误信息（失败时）')
    created_at: float = Field(..., description='创建时间戳')
    updated_at: float = Field(..., description='更新时间戳')
    prompt: str = Field(..., description='提交的图生视频提示词')
    portrait: str = Field(..., description='肖像图片路径（参考图 / 首帧）')
    duration: int = Field(..., description='目标生成时长（秒）')
    resolution: str = Field(..., description='生成分辨率')
    ratio: str = Field(..., description='画幅比例')
    model: str = Field(..., description='生成模型名称')


class SentenceSegment(BaseModel):
    """单句视频片段记录（分段并行生成后拼接）。"""
    index: int = Field(..., description='句子索引（从 0 开始）')
    sentence: str = Field(..., description='句子正文')
    prompt: str = Field(default='', description='该句对应的图生视频提示词')
    task_id: str = Field(default='', description='Seedance 图生视频任务 ID')
    status: str = Field(default='pending', description='pending / running / succeeded / failed')
    video_url: Optional[str] = Field(default=None, description='片段视频 URL（成功时）')
    segment_path: Optional[str] = Field(default=None, description='片段本地文件路径')
    duration: int = Field(default=0, description='该片段目标生成时长（秒）')
    first_frame: Optional[str] = Field(default=None, description='该段首帧图路径（原肖像或微姿态肖像）')
    last_frame: Optional[str] = Field(default=None, description='该段末帧图路径（原肖像或微姿态肖像）')
    audio_path: Optional[str] = Field(default=None, description='该句 TTS 生成音频路径（edge-tts / index-tts），作该段音频参考')
    error: Optional[str] = Field(default=None, description='错误信息（失败时）')


class DigimanState(BaseModel):
    """全流程状态（断点续跑核心）。"""
    key: str = Field(..., description='输入特征 md5（缓存键）')
    stage: str = Field(
        default='init',
        description='已完成阶段：init / done_koubo / done_audio / done_prompt / done_segments / done_merged / done_mux')
    koubo: Optional[KouboResult] = Field(default=None, description='口播稿结果')
    video_prompt: Optional[VideoPromptResult] = Field(default=None, description='数字人视频提示词')
    audio: Optional[AudioInfo] = Field(default=None, description='音频轨信息')
    video_task: Optional[DigimanVideoTask] = Field(default=None, description='Seedance 图生视频任务记录（兼容旧 state）')
    segments: Optional[List[SentenceSegment]] = Field(default=None, description='分段视频任务列表')
    merged_video: Optional[str] = Field(default=None, description='拼接后的分段视频本地路径')
    output_path: Optional[str] = Field(default=None, description='最终数字人视频本地路径')
