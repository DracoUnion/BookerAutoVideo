"""digiman 子命令编排器：文案 → 口播稿 → 音频 → Seedance 数字人视频 → 混音。

工作流：
  [1] 口播稿      LLM（KOUBO_PMT）根据文案 + 额外要求（-ec）改写口播稿
  [2] 音频轨      传入声音样本则直接用；否则用 edge-tts 按给定说话人合成口播稿
  [3] 视频提示词  LLM 把口播稿组织成 Seedance 图生视频提示词
  [4] Seedance    肖像作参考图/首帧，生成数字人视频并下载
  [5] ffmpeg 混音  把音频轨叠加到视频上，得到最终数字人视频

支持断点续跑（state.yaml）、干跑模式（--dry-run 只到 [1]–[3]）、强制重跑（--force）。
"""
import os
import json
import time
import logging
import re
from os import path
from typing import Optional

from .util import (
    safe_mkdir, is_pic, is_audio, extname,
    edgetts_cli, read_text, write_text,
    read_yaml_model, write_yaml_model,
)
from .ffmpeg import merge_video_audio, audio_len
from .digiman_agent import DigimanAgent
from .digiman_models import KouboResult, VideoPromptResult, AudioInfo, DigimanVideoTask, DigimanState
from .digiman_pmt import gen_objs_md5
from .seedance import (
    SeedanceAuthError, SeedanceTimeoutError, SeedanceError,
    create_client_from_args,
)

logger = logging.getLogger(__name__)


# ── 退出码 ─────────────────────────────────────────────────────────

EXIT_OK = 0
EXIT_ERROR = 2            # 输入缺失 / 音频合成失败 / 生成失败
EXIT_AUTH = 4             # Seedance 鉴权失败（401/403）
EXIT_POLL_TIMEOUT = 5     # 轮询超时
EXIT_DOWNLOAD_FAIL = 6    # 下载失败


class DigimanOrchestrator:
    """协调数字人口播视频五阶段：口播稿 → 音频 → 视频提示词 → Seedance → 混音。"""

    def __init__(self, args):
        self.args = args
        self.agent = DigimanAgent(args)
        self.audio: Optional[AudioInfo] = None

    # ── 路径 / 状态辅助 ─────────────────────────────────────

    def _f(self, fname: str) -> str:
        return path.join(self.out_dir, fname)

    def _load_state(self) -> DigimanState:
        f = self._f('state.yaml')
        if not path.isfile(f):
            return DigimanState(key=self.key, stage='init')
        st = read_yaml_model(f, DigimanState)
        if st and st.key == self.key:
            return st
        return DigimanState(key=self.key, stage='init')

    def _save_state(self) -> None:
        write_yaml_model(self._f('state.yaml'), self.state)

    @staticmethod
    def _audio_duration(data: bytes) -> float:
        """best-effort 计算音频时长（秒），失败返回 0。"""
        try:
            return float(audio_len(data) or 0)
        except Exception as e:
            logger.warning(f'计算音频时长失败：{e}')
            return 0.0

    @staticmethod
    def _resolve_copy(raw: str) -> str:
        """文案可以是文件路径或直接文本；是已存在文件则读取，否则按文本用。"""
        if raw and path.isfile(raw):
            return read_text(raw)
        return raw or ''

    def _speaker_desc(self) -> str:
        d = getattr(self.args, 'speaker_desc', '') or ''
        return d.strip() if d.strip() else '参考肖像图中的人物，形象保持不变'

    def _input_key(self, copy_text: str) -> str:
        a = self.args
        return gen_objs_md5(
            os.path.abspath(a.portrait), copy_text, a.extra_command,
            os.path.abspath(a.voice_sample) if a.voice_sample else '',
            a.tts_voice, a.tts_rate, a.tts_volume,
            a.resolution, a.ratio, str(a.duration), str(a.max_duration),
            str(getattr(a, 'seedance_model', '')),
        )

    # ── [1] 口播稿 ─────────────────────────────────────────

    def step_koubo(self, copy_text: str) -> KouboResult:
        logger.info('[1] 生成口播稿')
        f = self._f('koubo.txt')
        if not self.force and path.isfile(f) and path.getsize(f):
            cached = read_text(f)
            self.state.koubo = KouboResult(koubo=cached, char_count=len(cached), source='cached')
            logger.info('[1] cache hit，复用 %s', f)
            return self.state.koubo
        res = self.agent.gen_koubo(copy_text, self.args.extra_command)
        write_text(f, res.koubo)
        self.state.koubo = res
        self.state.stage = 'done_koubo'
        logger.info(f'[1] 口播稿完成（{res.char_count} 字，来源 {res.source}）→ {f}')
        return res

    # ── [2] 音频轨 ─────────────────────────────────────────

    def step_audio(self, koubo: KouboResult) -> AudioInfo:
        logger.info('[2] 生成 / 采用音频轨')
        vs = self.args.voice_sample
        if vs:
            if not path.isfile(vs):
                logger.error(f'声音样本不存在：{vs}')
                raise SystemExit(EXIT_ERROR)
            if not is_audio(vs):
                logger.warning(f'声音样本扩展名非音频（{extname(vs)}），仍按音频处理')
            data = open(vs, 'rb').read()
            if not data:
                logger.error(f'声音样本为空：{vs}')
                raise SystemExit(EXIT_ERROR)
            fmt = extname(vs) or 'mp3'
            fpath = self._f(f'audio.{fmt}')
            open(fpath, 'wb').write(data)
            info = AudioInfo(source='voice_sample', path=fpath, fmt=fmt,
                             duration=self._audio_duration(data))
            logger.info(f'[2] 采用声音样本（{fmt}）→ {fpath}')
        else:
            voice = self.args.tts_voice
            logger.info(f'[2] 无声音样本，用 edge-tts 按说话人 {voice} 合成口播稿')
            koubo = koubo.koubo.replace('\n', '')
            koubo = re.sub(r'【.+?】', '', koubo)
            koubo = re.sub(r'（.+?）', '', koubo)
            data = edgetts_cli(
                koubo.koubo, voice=voice,
                rate=self.args.tts_rate, volume=self.args.tts_volume, fmt='mp3')
            if not data:
                logger.error('edge-tts 合成失败（请确认已安装 edge-tts CLI 且网络可用）')
                raise SystemExit(EXIT_ERROR)
            fpath = self._f('audio.mp3')
            open(fpath, 'wb').write(data)
            info = AudioInfo(source='edge_tts', path=fpath, fmt='mp3',
                             voice=voice, duration=self._audio_duration(data))
            logger.info(f'[2] edge-tts 合成完成（{voice}）→ {fpath}')
        self.audio = info
        self.state.audio = info
        self.state.stage = 'done_audio'
        return info

    # ── [3] 数字人视频提示词 ───────────────────────────────

    def step_video_prompt(self, koubo: KouboResult) -> VideoPromptResult:
        logger.info('[3] 生成数字人视频提示词')
        f = self._f('video_prompt.txt')
        if not self.force and path.isfile(f) and path.getsize(f):
            self.state.video_prompt = VideoPromptResult(prompt=read_text(f), koubo=koubo.koubo)
            logger.info('[3] cache hit，复用 %s', f)
            return self.state.video_prompt
        res = self.agent.gen_video_prompt(koubo, self._speaker_desc())
        write_text(f, res.prompt)
        self.state.video_prompt = res
        self.state.stage = 'done_prompt'
        logger.info(f'[3] 视频提示词完成（{len(res.prompt)} 字）→ {f}')
        return res

    # ── [4] Seedance 图生视频 ──────────────────────────────

    def _resolve_duration(self) -> int:
        """目标视频时长：--duration>0 用之；否则按音频长度自动（夹在 [4, max-duration]）。"""
        audio_dur = self.audio.duration if self.audio else 0.0
        explicit = int(getattr(self.args, 'duration', 0) or 0)
        cap = int(getattr(self.args, 'max_duration', 12) or 12)
        if explicit > 0:
            dur = explicit
        else:
            dur = round(audio_dur) if audio_dur > 0 else 8
            dur = max(4, min(dur, cap))
        if audio_dur > 0 and dur < audio_dur:
            logger.warning(f'[Seedance] 目标时长 {dur}s 短于音频 {audio_dur:.1f}s，'
                           f'混音后音频将按视频长度截断')
        return dur

    def step_seedance(self, prompt: VideoPromptResult) -> DigimanVideoTask:
        logger.info('[4] Seedance 生成数字人视频')
        duration = self._resolve_duration()
        model = self.args.seedance_model or 'seedance-2.0'
        client = create_client_from_args(self.args)
        raw = self._f('raw.mp4')

        prev = self.state.video_task
        task_id, video_url = None, None
        if prev and not self.force:
            if prev.video_url and path.isfile(raw) and path.getsize(raw):
                logger.info(f'[4] cache hit，复用已下载视频 {raw}')
                return prev
            if prev.task_id:
                logger.info(f'[4] 发现未完成任务 {prev.task_id}，续查状态')
                task_id = prev.task_id
                try:
                    video_url = client.wait_video_task(task_id, timeout=30)
                except Exception as ex:
                    logger.warning(f'[4] 续查任务失败，将重新创建：{ex}')
                    task_id, video_url = None, None

        if not task_id:
            try:
                logger.info(f'[4] 创建图生视频任务：duration={duration}s, '
                             f'ratio={self.args.ratio}, resolution={self.args.resolution}')
                task_id = client.create_video_task(
                    prompt.prompt,
                    duration=duration, resolution=self.args.resolution,
                    ratio=self.args.ratio, audio=False, model=model,
                    first_frame=self.args.portrait,
                    ref_images=[self.args.portrait])
                # 立即落盘 task_id（方舟真实 id），超时/中断后可跨进程续查
                partial = DigimanVideoTask(
                    task_id=task_id, status='running', video_url=None,
                    created_at=time.time(), updated_at=time.time(),
                    prompt=prompt.prompt, portrait=self.args.portrait,
                    duration=duration, resolution=self.args.resolution,
                    ratio=self.args.ratio, model=model)
                self.state.video_task = partial
                self.state.stage = 'done_video'
                self._save_state()
                write_text(self._f('video_task.json'),
                           json.dumps(partial.model_dump(), ensure_ascii=False, indent=2))
                video_url = client.wait_video_task(task_id)
            except SeedanceAuthError as ex:
                logger.error(f'[4] {ex}')
                raise SystemExit(EXIT_AUTH)
            except SeedanceTimeoutError as ex:
                logger.error(f'[4] {ex}（task_id={task_id} 已落盘，可续跑）')
                self._save_state()
                raise SystemExit(EXIT_POLL_TIMEOUT)
            except SeedanceError as ex:
                logger.error(f'[4] {ex}')
                raise SystemExit(EXIT_ERROR)

        task = DigimanVideoTask(
            task_id=task_id, status='succeeded', video_url=video_url,
            created_at=(prev.created_at if prev and prev.task_id == task_id else time.time()),
            updated_at=time.time(),
            prompt=prompt.prompt, portrait=self.args.portrait,
            duration=duration, resolution=self.args.resolution,
            ratio=self.args.ratio, model=model)
        self.state.video_task = task
        self.state.stage = 'done_video'
        self._save_state()
        write_text(self._f('video_task.json'),
                   json.dumps(task.model_dump(), ensure_ascii=False, indent=2))

        if not (path.isfile(raw) and path.getsize(raw)):
            try:
                client.download_video(video_url, raw, max_retries=3)
            except SeedanceError as ex:
                logger.error(f'[4] 下载失败：{ex}')
                raise SystemExit(EXIT_DOWNLOAD_FAIL)
        logger.info(f'[4] 数字人视频已下载：{raw}')
        return task

    # ── [5] ffmpeg 混音 ────────────────────────────────────

    def step_mux(self, task: DigimanVideoTask) -> str:
        raw = self._f('raw.mp4')
        if not (path.isfile(raw) and path.getsize(raw)):
            logger.error(f'[5] 未找到 Seedance 原始视频：{raw}')
            raise SystemExit(EXIT_ERROR)

        if self.args.no_mux:
            self.state.output_path = raw
            self.state.stage = 'done_mux'
            logger.info(f'[5] --no-mux，直接输出 Seedance 原始视频：{raw}')
            return raw

        if not self.audio:
            logger.warning('[5] 无音频轨，跳过混音，输出 Seedance 原始视频')
            self.state.output_path = raw
            self.state.stage = 'done_mux'
            return raw

        final = self._f(f'digiman_{self.key[:8]}.mp4')
        if not self.force and path.isfile(final) and path.getsize(final):
            self.state.output_path = final
            self.state.stage = 'done_mux'
            logger.info(f'[5] cache hit，最终视频已存在：{final}')
            return final

        raw_bytes = open(raw, 'rb').read()
        audio_bytes = open(self.audio.path, 'rb').read()
        try:
            merged = merge_video_audio(
                raw_bytes, audio_bytes, video_fmt='mp4', audio_fmt=self.audio.fmt)
        except Exception as ex:
            logger.error(f'[5] ffmpeg 混音失败：{ex}，改输出 Seedance 原始视频')
            merged = b''
        if not merged:
            self.state.output_path = raw
            self.state.stage = 'done_mux'
            logger.warning(f'[5] 混音结果为空，输出 Seedance 原始视频：{raw}')
            return raw

        open(final, 'wb').write(merged)
        self.state.output_path = final
        self.state.stage = 'done_mux'
        logger.info(f'[5] 混音完成：{final} ({len(merged)} bytes)')
        return final

    # ── 主流程 ─────────────────────────────────────────────

    def run(self):
        logger.info(self.args)
        # 输入校验
        if not path.isfile(self.args.portrait):
            logger.error(f'肖像图片不存在：{self.args.portrait}')
            raise SystemExit(EXIT_ERROR)
        if not is_pic(self.args.portrait):
            logger.warning(f'肖像图片扩展名非图片（{extname(self.args.portrait)}），仍尝试处理')
        copy_text = self._resolve_copy(self.args.copy)
        if not copy_text:
            logger.error('文案为空：请传入非空文案（或指向非空文件）')
            raise SystemExit(EXIT_ERROR)
        if not getattr(self.args, 'model', None):
            logger.error('未配置 LLM 模型（-m/--model），无法生成口播稿')
            raise SystemExit(EXIT_ERROR)

        self.out_dir = path.abspath(getattr(self.args, 'out', 'output/digiman'))
        self.key = self._input_key(copy_text)
        self.force = bool(getattr(self.args, 'force', False))
        safe_mkdir(self.out_dir)
        self.state = self._load_state()
        if self.force:
            self.state = DigimanState(key=self.key, stage='init')

        t0 = time.time()
        koubo = self.step_koubo(copy_text)
        audio = self.step_audio(koubo)
        prompt = self.step_video_prompt(koubo)
        self._save_state()

        if getattr(self.args, 'dry_run', False):
            logger.info('[dry-run] 口播稿 → %s\n%s', self._f('koubo.txt'), koubo.koubo)
            logger.info('[dry-run] 音频 → %s（%s，%s 字）', audio.path, audio.source, audio.voice or '—')
            logger.info('[dry-run] 视频提示词 → %s\n%s', self._f('video_prompt.txt'), prompt.prompt)
            logger.info(f'[*] dry-run 完成（未生成视频），总耗时 {time.time() - t0:.1f}s')
            return

        task = self.step_seedance(prompt)
        final = self.step_mux(task)
        self._save_state()
        logger.info(f'[*] 数字人视频已生成：{final}，总耗时 {time.time() - t0:.1f}s')


# ── 入口 ──────────────────────────────────────────────────────────

def digiman(args) -> None:
    """digiman 子命令入口：创建编排器并运行。"""
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    DigimanOrchestrator(args).run()


def reg_subparser(subparsers):
    """注册 digiman 子命令。"""
    parser = subparsers.add_parser(
        'digiman',
        help='数字人口播视频：文案 → 口播稿 → 音频（声音样本/edge-tts）→ Seedance 图生视频 → 混音',
    )
    parser.add_argument('portrait', help='肖像图片路径（数字人形象）')
    parser.add_argument('copy', help='文案（文件路径或直接文本）')
    parser.add_argument('-o', '--out', default='output/digiman', help='输出目录（默认 output/digiman）')
    parser.add_argument('-ec', '--extra-command', default='（无）', help='口播稿额外要求（-ec）')
    # 音频
    parser.add_argument('--voice-sample', default='',
                        help='声音样本音频路径（可选；传入则直接作为音频轨）')
    parser.add_argument('--tts-voice', default='zh-CN-XiaoyiNeural',
                        help='edge-tts 说话人（无声音样本时用，默认 zh-CN-XiaoyiNeural）')
    parser.add_argument('--tts-rate', default='-10%', help='edge-tts 语速（默认 -10%%）')
    parser.add_argument('--tts-volume', default='+0%', help='edge-tts 音量（默认 +0%%）')
    # Seedance
    parser.add_argument('--duration', type=int, default=0,
                        help='视频时长（秒，0=按音频长度自动，默认 0）')
    parser.add_argument('--max-duration', type=int, default=12,
                        help='自动时长上限（秒，默认 12）')
    parser.add_argument('--resolution', default='1080p',
                        choices=['480p', '720p', '1080p'], help='生成分辨率（默认 1080p）')
    parser.add_argument('--ratio', default='9:16',
                        choices=['16:9', '9:16', '1:1', '4:3', '3:4'], help='画幅（默认 9:16）')
    parser.add_argument('--speaker-desc', default='', help='数字人形象描述（补充给视频提示词）')
    parser.add_argument('--poll-timeout', type=int, default=600, help='Seedance 轮询超时秒（默认 600）')
    parser.add_argument('--no-mux', action='store_true', help='跳过 ffmpeg 混音，直接输出 Seedance 原始视频')
    # 通用
    parser.add_argument('--dry-run', action='store_true', help='只到口播稿/音频/视频提示词，不生成视频')
    parser.add_argument('--force', action='store_true', help='忽略缓存强制重跑')
    parser.set_defaults(func=digiman)
