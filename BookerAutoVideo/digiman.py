"""digiman 子命令编排器：文案 → 口播稿 → 音频 → 切句 → 并发 Seedance 分段视频 → 拼接 → 混音。

工作流：
  [1] 口播稿      LLM（KOUBO_PMT）根据文案 + 额外要求（-ec）改写口播稿
  [2] 音频轨      传入声音样本则直接用；否则用 index-tts 按给定模型合成口播稿
  [3] 视频提示词  LLM 把整段口播稿组织成 Seedance 图生视频提示词（干跑到此）
  [3.5] 切句      把口播稿切成多个 50~100 字的句子，逐句生成视频提示词
  [3.6] 逐句 TTS  按 --tts-model（edge-tts / index-tts）为每句生成音频，作该段音频参考
  [4] Seedance    并发为每句生成图生视频片段（肖像作参考图/首帧）并下载
  [4.5] 拼接      ffmpeg 按顺序把各分段片段拼接成完整视频
  [5] ffmpeg 混音  把音频轨叠加到拼接视频上，得到最终数字人视频

支持断点续跑（state.yaml）、干跑模式（--dry-run 只到 [3]）、强制重跑（--force）。
"""
import os
import time
import logging
import re
from os import path
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from .util import (
    safe_mkdir, is_pic, is_audio, is_video_or_audio, is_video, extname,
    indextts_tts, edgetts_cli, load_indextts,
    read_text, write_text,
    read_yaml_model, write_yaml_model,
    create_ttv_client,
)
from .ffmpeg import audio_len, cat, cut_audio, merge_video_audio, ext_video_audio
from .digiman_agent import DigimanAgent
from .digiman_models import (
    KouboResult, VideoPromptResult, AudioInfo,
    DigimanState, SentenceSegment,
)
from .digiman_pmt import gen_objs_md5
from .seedance import SeedanceAuthError, SeedanceTimeoutError, SeedanceError
from .minimax import MinimaxAuthError, MinimaxTimeoutError, MinimaxError

logger = logging.getLogger(__name__)


# ── 退出码 ─────────────────────────────────────────────────────────

EXIT_OK = 0
EXIT_ERROR = 2            # 输入缺失 / 音频合成失败 / 生成失败
EXIT_AUTH = 4             # TTV 鉴权失败（401/403）
EXIT_POLL_TIMEOUT = 5     # 轮询超时
EXIT_DOWNLOAD_FAIL = 6    # 下载失败


class DigimanOrchestrator:
    """协调数字人口播视频流程：口播稿 → 音频 → 切句 → 并发分段视频 → 拼接 → 混音。"""

    def __init__(self, args):
        self.args = args
        self.agent = DigimanAgent(args)
        self.audio: Optional[AudioInfo] = None
        self.voice_ref: Optional[str] = None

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
            a.resolution, a.ratio, str(a.duration), str(a.max_duration),
            str(getattr(a, 'ttv_model', '')),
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
        if not vs:
            vs = path.join(
                path.dirname(__file__), 
                'asset', 'sample.mp3',
            )
        if not path.isfile(vs):
            logger.error(f'声音样本不存在：{vs}')
            raise SystemExit(EXIT_ERROR)
        data = open(vs, 'rb').read()
        if not data:
            logger.error(f'声音样本为空：{vs}')
            raise SystemExit(EXIT_ERROR)
        if not is_video_or_audio(vs):
            logger.warning(f'声音样本扩展名非音频或视频（{extname(vs)}）')
            raise SystemExit(EXIT_ERROR)
        if not is_audio(vs):
            logger.warning(f'声音样本扩展名为视频（{extname(vs)}），转换为音频')
            data = ext_video_audio(
                data, extname(vs), 'mp3'
            )
            fmt = 'mp3'
        else:
            fmt = extname(vs)
        fpath = self._f(f'audio.{fmt}')
        open(fpath, 'wb').write(data)
        info = AudioInfo(source='voice_sample', path=fpath, fmt=fmt,
                            duration=self._audio_duration(data))
        logger.info(f'[2] 采用声音样本（{fmt}）→ {fpath}')
        self.audio = info
        self.state.audio = info
        self.state.stage = 'done_audio'
        return info

    def step_voice_ref(self) -> Optional[str]:
        """[2.5] 音色参考：把参考音频（self.audio.path）裁到前 15s 并缓存。

        H3 的 reference_audio 只规定"输出视频用什么音色"，不决定朗读内容（内容
        由 prompt 驱动）；且时长须落在 2–15s，越界即 400。源（声音样本）常远超
        15s，故统一裁 15s 落盘缓存，供所有图生视频请求共用。返回缓存路径；无音频轨
        或裁剪结果 <2s（源过短）返回 None（该次不带音色参考）。"""
        if not self.audio:
            return None
        fmt = self.audio.fmt or 'mp3'
        dst = self._f(f'voice_ref.{fmt}')
        if not self.force and path.isfile(dst) and path.getsize(dst):
            logger.info(f'[2.5] cache hit，复用音色参考：{dst}')
        else:
            cut_audio(self.audio.path, dst, 15)
            logger.info(f'[2.5] 音色参考裁 15s（源 {path.basename(self.audio.path)}）→ {dst}')
        dur = self._audio_duration(open(dst, 'rb').read())
        if dur and dur < 2.0:
            logger.warning(f'[2.5] 音色参考 {path.basename(dst)} 仅 {dur:.1f}s（<2s），'
                           f'网关不接受，本次不带音色参考')
            return None
        return dst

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

    # ── [3.5] 切句 + 逐句生成视频提示词 ───────────────────────────

    @staticmethod
    def _split_sentences(koubo: str, min_len: int = 50, max_len: int = 100) -> List[str]:
        """把口播稿切成多个 min_len~max_len 字的句子。

        先按中文句末标点与换行切成基础片段（保留标点），再贪心合并，
        使每句长度不超过 max_len；尽量不小于 min_len，最后一句可短于 min_len。
        """
        if not koubo:
            return []
        parts = [p.strip() for p in re.split(r'(?<=[。！？…；\n])', koubo) if p.strip()]
        sentences: List[str] = []
        buf = ''
        for p in parts:
            candidate = (buf + p) if buf else p
            if len(candidate) <= max_len:
                buf = candidate
                continue
            # candidate 超过上限：先把已达标的 buf 切出（buf 一直保持 <= max_len）
            if buf and len(buf) >= min_len:
                sentences.append(buf)
                buf = ''
            # 现在处理超长的 candidate：按 max_len 强行截断
            if len(candidate) > max_len:
                sentences.append(candidate[:max_len])
                buf = candidate[max_len:]
            else:
                buf = candidate
        if buf:
            sentences.append(buf)
        # 合并过短的尾巴到前一句（只在不超 max_len 时合并），尽量满足 min_len
        merged: List[str] = []
        for s in sentences:
            if merged and len(s) < min_len and len(merged[-1]) + len(s) <= max_len:
                merged[-1] += s
            else:
                merged.append(s)
        return [s for s in merged if s]

    def step_split_and_prompt(self, koubo: KouboResult) -> List[SentenceSegment]:
        """[3.5] 把口播稿切句，并为每句生成图生视频提示词（有缓存则复用）。"""
        min_len = int(getattr(self.args, 'seg_min_len', 50) or 50)
        max_len = int(getattr(self.args, 'seg_max_len', 100) or 100)
        sentences = self._split_sentences(koubo.koubo, min_len=min_len, max_len=max_len)
        if not sentences:
            logger.error('口播稿切句为空，无法生成分段视频')
            raise SystemExit(EXIT_ERROR)
        logger.info(f'[3.5] 口播稿切句共 {len(sentences)} 句（{min_len}~{max_len} 字/句）')
        segments: List[SentenceSegment] = []
        for i, sentence in enumerate(sentences):
            seg = SentenceSegment(index=i, sentence=sentence, status='pending')
            # 提示词有文件缓存，命中则直接复用，未命中则调 LLM（句数通常不多，串行足够）
            res = self.agent.gen_sentence_prompt(sentence, self._speaker_desc())
            seg.prompt = res.prompt
            segments.append(seg)
        self.state.segments = segments
        self.state.stage = 'done_segments'
        self._save_state()
        logger.info(f'[3.5] 分段提示词全部生成完毕，共 {len(segments)} 段')
        return segments

    # ── [3.6] 逐句 TTS（edge-tts / index-tts，按 --tts-model） ─────────────

    def step_gen_sentence_audio(self, segments: List[SentenceSegment]) -> List[SentenceSegment]:
        """[3.6] 为每句口播生成 TTS 音频（--tts 开启时逐句覆盖各段自带音轨）。

        按 --tts-model：edgetts 走 edgetts_cli；indextts 先 load_indextts 再合成
        （参考音频用 --indextts-ref-audio，缺省用内置 sample.mp3）。已生成且非
        --force 则复用；某句失败则留空 audio_path（该段保留视频自带音轨，不阻断）。
        """
        a = self.args
        tts_model = getattr(a, 'tts_model', 'edgetts')
        logger.info(f'[3.6] 逐句 TTS（--tts-model {tts_model}）')
        itts_model = None
        if tts_model == 'indextts':
            itts_model = load_indextts(a.indextts) if getattr(a, 'indextts', '') else None
            if not itts_model:
                logger.warning('[3.6] index-tts 未配置模型目录（-it/--indextts），逐句 TTS 跳过')
        fmt = 'mp3'
        for seg in segments:
            f = self._f(f'seg_{seg.index:03d}_audio.{fmt}')
            if not self.force and path.isfile(f) and path.getsize(f):
                seg.audio_path = f
                logger.info(f'[3.6] 段 {seg.index} 复用 TTS 音频 {f}')
                continue
            try:
                if tts_model == 'indextts' and itts_model:
                    audio = indextts_tts(
                        itts_model, seg.sentence,
                        ref_audio=getattr(a, 'indextts_ref_audio', ''),
                        fmt=fmt)
                else:
                    audio = edgetts_cli(
                        seg.sentence,
                        getattr(a, 'edgetts_voice', 'zh-CN-XiaoyiNeural'),
                        getattr(a, 'edgetts_rate', '+10%'),
                        getattr(a, 'edgetts_volume', '+0%'))
                if audio:
                    open(f, 'wb').write(audio)
                    seg.audio_path = f
                    logger.info(f'[3.6] 段 {seg.index} TTS 完成 → {f} ({len(audio)} bytes)')
                else:
                    logger.warning(f'[3.6] 段 {seg.index} TTS 失败，该段无音频参考')
            except Exception as ex:
                logger.warning(f'[3.6] 段 {seg.index} TTS 异常：{ex}，该段无音频参考')
        self.state.segments = segments
        self._save_state()
        return segments

    # ── [4] Seedance 并发图生视频 ─────────────────────────────────

    def _resolve_duration_per_seg(self, n_seg: int) -> int:
        """每段目标时长：按音频总时长均分，夹在 [4, max-duration]。"""
        audio_dur = self.audio.duration if self.audio else 0.0
        cap = int(getattr(self.args, 'max_duration', 12) or 12)
        if audio_dur > 0 and n_seg > 0:
            dur = max(4, min(round(audio_dur / n_seg), cap))
        else:
            dur = max(4, min(8, cap))
        return dur

    def _gen_one_segment(self, seg: SentenceSegment, duration: int,
                         model: str) -> SentenceSegment:
        """为单句生成视频：提交任务→轮询→下载。每个线程独立创建客户端。
        客户端按 -vp/--ttv-type 分发（minimax → MinimaxClient，否则 SeedanceClient），
        两客户端 create_video_task/wait_video_task/download_video 同签名，任务 id 可落盘续跑。
        音色参考用 self.voice_ref（step_voice_ref 缓存的 ≤15s 声音样本），所有段共用。
        """
        client = create_ttv_client(self.args)
        raw = self._f(f'seg_{seg.index:03d}.mp4')
        first_frame = seg.first_frame or self.args.portrait
        last_frame = seg.last_frame or self.args.portrait
        audio_ref = self.voice_ref
        logger.info(f'[4] 段 {seg.index} 提交图生视频任务：duration={duration}s, '
                    f'首帧={path.basename(first_frame)}, 末帧={path.basename(last_frame)}, '
                    f'音色参考={"是" if audio_ref else "否"}')
        try:
            task_id = client.create_video_task(
                seg.prompt,
                duration=duration, resolution=self.args.resolution,
                ratio=self.args.ratio, audio=False, model=model,
                first_frame=first_frame,
                last_frame=last_frame,
                audio_ref=audio_ref)
            seg.task_id = task_id
            seg.status = 'running'
            video_url = client.wait_video_task(task_id)
            seg.video_url = video_url
            seg.status = 'succeeded'
            if not (path.isfile(raw) and path.getsize(raw)):
                client.download_video(video_url, raw, max_retries=3)
            seg.segment_path = raw
            logger.info(f'[4] 段 {seg.index} 完成：{raw}')
        except (SeedanceAuthError, MinimaxAuthError) as ex:
            seg.status = 'failed'
            seg.error = str(ex)
            logger.error(f'[4] 段 {seg.index} 鉴权失败：{ex}')
            raise
        except (SeedanceTimeoutError, MinimaxTimeoutError) as ex:
            seg.status = 'failed'
            seg.error = str(ex)
            logger.error(f'[4] 段 {seg.index} 轮询超时：{ex}')
        except (SeedanceError, MinimaxError) as ex:
            seg.status = 'failed'
            seg.error = str(ex)
            logger.error(f'[4] 段 {seg.index} 失败：{ex}')
        return seg

    # ── [3.8] 微姿态肖像 / 帧分配（--micro-pose） ─────────────────────

    @staticmethod
    def _img_wh(path_) -> Optional[tuple]:
        """返回图片 (宽, 高)；读不出时返回 None。"""
        try:
            from PIL import Image
            with Image.open(path_) as im:
                return im.size
        except Exception:
            return None

    def _micro_pose_size(self, ref_path: str) -> str:
        """按参考图（原肖像）宽高挑一个文生图支持的、最贴近输入画幅的尺寸；读不出时退回方形。"""
        wh = self._img_wh(ref_path)
        if not wh:
            return '1024x1024'
        W, H = wh
        target = W / H if H else 1.0
        buckets = {
            '1024x1024': 1.0,
            '768x1344': 768 / 1344, '1344x768': 1344 / 768,
            '1024x1536': 1024 / 1536, '1536x1024': 1536 / 1024,
            '1024x1792': 1024 / 1792, '1792x1024': 1792 / 1024,
            '1152x2048': 1152 / 2048, '2048x1152': 2048 / 1152,
        }
        best = min(buckets, key=lambda s: abs(buckets[s] - target))
        logger.debug(f'[3.8] 参考图 {W}x{H}（画幅 {target:.3f}）→ I2I 尺寸 {best}')
        return best

    def _gen_micro_poses(self, count: int) -> List[str]:
        """生成 count 张微姿态肖像（I2I，磁盘缓存），返回文件路径列表；单项失败用原肖像兜底。"""
        portrait = self.args.portrait
        speaker = self._speaker_desc()
        poses = self.agent.gen_micro_pose_prompts(count, speaker)
        size = self._micro_pose_size(portrait)
        out: List[str] = []
        for i in range(count):
            f = self._f(f'micro_{i:03d}.png')
            if not self.force and path.isfile(f) and path.getsize(f):
                out.append(f)
                continue
            pmt = poses[i] if i < len(poses) else (poses[i % len(poses)] if poses else '')
            data = self.agent.gen_micro_pose_image(pmt, portrait, size=size)
            if data:
                open(f, 'wb').write(data)
                out.append(f)
                logger.info(f'[3.8] 微姿态 {i} 生成 → {f}')
            else:
                logger.warning(f'[3.8] 微姿态 {i} 生成失败，该接缝用原肖像兜底')
                out.append(portrait)
        return out

    def step_micro_poses(self, segments: List[SentenceSegment]) -> None:
        """[3.8] 为各段分配首/末帧。

        --micro-pose：生成「同一人不同微姿态」关键帧做共享接缝（段 i 末帧 = 段 i+1 首帧 = P_i，
        首段首帧 / 末段末帧用原肖像）→ 接缝 P_i→P_i 完全连续且姿态各异；
        否则（未开开关或未配置文生图模型）全部用原肖像做首末插值（Tier 1）。
        """
        portrait = self.args.portrait
        n = len(segments)
        mics: List[str] = []
        if getattr(self.args, 'micro_pose', False) and n > 1:
            if not self.agent.tti_model:
                logger.warning('[3.8] 未配置文生图模型（-im/--tti-model），--micro-pose 退化为全部用原肖像作首末帧')
            else:
                mics = self._gen_micro_poses(n - 1)
        if mics:
            segments[0].first_frame = portrait
            segments[0].last_frame = mics[0]
            for i in range(1, n - 1):
                segments[i].first_frame = mics[i - 1]
                segments[i].last_frame = mics[i]
            segments[n - 1].first_frame = mics[n - 2]
            segments[n - 1].last_frame = portrait
        else:
            for s in segments:
                s.first_frame = portrait
                s.last_frame = portrait
        self.state.segments = segments
        self._save_state()
        logger.info(f'[3.8] 帧分配完成：'
                    + (f'{len(mics)} 张微姿态共享接缝' if mics else '全部用原肖像做首末插值'))

    def step_seedance_segments(self, segments: List[SentenceSegment]) -> List[SentenceSegment]:
        """[4] 并发为每句提交图生视频任务，轮询并下载片段。"""
        duration = self._resolve_duration_per_seg(len(segments))
        model = self.args.ttv_model or 'seedance-2.0'
        # 断点续跑：已有本地片段的段跳过
        pending = [s for s in segments
                   if not (s.segment_path and path.isfile(s.segment_path) and path.getsize(s.segment_path))]
        if not pending:
            logger.info('[4] 所有片段已有本地文件，跳过生成')
            return segments
        logger.info(f'[4] 并发生成 {len(pending)} 段视频（每段 {duration}s，模型 {model}）')
        results = {s.index: s for s in segments}
        auth_failed = False
        with ThreadPoolExecutor(max_workers=min(len(pending), 8)) as pool:
            futures = {
                pool.submit(self._gen_one_segment, s, duration, model): s.index
                for s in pending
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    seg = fut.result()
                except (SeedanceAuthError, MinimaxAuthError):
                    auth_failed = True
                    continue
                results[idx] = seg
                # 仅主线程更新状态与落盘，保持线程安全
                self.state.segments = [results[i] for i in sorted(results)]
                self._save_state()
        if auth_failed:
            raise SystemExit(EXIT_AUTH)
        # 状态汇总
        ok = [s for s in segments if s.status == 'succeeded' and s.segment_path]
        fail = [s for s in segments if s.status == 'failed']
        logger.info(f'[4] 分段生成完毕：成功 {len(ok)} 段，失败 {len(fail)} 段')
        for s in fail:
            logger.warning(f'[4] 段 {s.index} 失败：{s.error}')
        if not ok:
            logger.error('[4] 没有任何片段生成成功')
            raise SystemExit(EXIT_ERROR)
        self.state.segments = segments
        self.state.stage = 'done_segments'
        self._save_state()
        return segments

    def step_attach_tts(self, segments: List[SentenceSegment]) -> List[SentenceSegment]:
        """[4.2] --tts：把每句 TTS（seg.audio_path）拼到对应段视频上，覆盖视频自带音轨。

        仅处理生成成功且有 TTS 的段：ffmpeg 抽掉视频自带音轨、换成该句 TTS，输出
        seg_NNN_tts.mp4 并让段指向它（缓存命中则复用）。无 TTS / 未生成 / 混音失败的段
        保留自带音轨，不影响后续拼接。"""
        for seg in segments:
            if seg.status != 'succeeded' or not seg.segment_path or not seg.audio_path:
                continue
            if not (path.isfile(seg.segment_path) and path.getsize(seg.segment_path)):
                continue
            out = self._f(f'seg_{seg.index:03d}_tts.mp4')
            if path.isfile(out) and path.getsize(out):
                seg.segment_path = out
                continue
            video = open(seg.segment_path, 'rb').read()
            tts = open(seg.audio_path, 'rb').read()
            try:
                mixed = merge_video_audio(video, tts, video_fmt='mp4', audio_fmt='mp3')
            except Exception as ex:
                logger.warning(f'[4.2] 段 {seg.index} TTS 混音失败：{ex}，保留视频自带音轨')
                continue
            if not mixed:
                logger.warning(f'[4.2] 段 {seg.index} TTS 混音结果为空，保留视频自带音轨')
                continue
            open(out, 'wb').write(mixed)
            seg.segment_path = out
            logger.info(f'[4.2] 段 {seg.index} TTS 已覆盖自带音轨 → {out}')
        self.state.segments = segments
        self._save_state()
        return segments

    def step_merge_segments(self, segments: List[SentenceSegment]) -> str:
        """[4.5] ffmpeg concat 按顺序把各分段片段拼接成完整视频。"""
        ok = [s for s in segments
              if s.status == 'succeeded' and s.segment_path
              and path.isfile(s.segment_path) and path.getsize(s.segment_path)]
        if not ok:
            logger.error('[4.5] 没有可拼接的片段')
            raise SystemExit(EXIT_ERROR)
        ok.sort(key=lambda s: s.index)
        videos = [open(s.segment_path, 'rb').read() for s in ok]
        merged = cat(videos, fmt='mp4')
        if not merged:
            logger.error('[4.5] ffmpeg 拼接失败')
            raise SystemExit(EXIT_ERROR)
        merged_path = self._f('merged_segments.mp4')
        open(merged_path, 'wb').write(merged)
        self.state.merged_video = merged_path
        self.state.stage = 'done_merged'
        self._save_state()
        logger.info(f'[4.5] 分段拼接完成：{merged_path} ({len(merged)} bytes, {len(ok)} 段)')
        return merged_path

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
        if not getattr(self.args, 'oai_model', None):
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
        self.voice_ref = self.step_voice_ref()
        prompt = self.step_video_prompt(koubo)
        self._save_state()

        if getattr(self.args, 'dry_run', False):
            logger.info('[dry-run] 口播稿 → %s\n%s', self._f('koubo.txt'), koubo.koubo)
            logger.info('[dry-run] 音频 → %s（%s，%s 字）', audio.path, audio.source, audio.voice or '—')
            logger.info('[dry-run] 视频提示词 → %s\n%s', self._f('video_prompt.txt'), prompt.prompt)
            logger.info(f'[*] dry-run 完成（未生成视频），总耗时 {time.time() - t0:.1f}s')
            return

        # [3.5] 切句 + 生成各句提示词（断点续跑：已有段则复用）
        segments = self.state.segments
        if not self.force and segments:
            logger.info(f'[3.5] cache hit，复用已有 {len(segments)} 个分段提示词')
        else:
            segments = self.step_split_and_prompt(koubo)

        # [3.8] 帧分配（--micro-pose 时用微姿态关键帧做共享接缝，否则全部肖像首末插值）
        self.step_micro_poses(segments)

        # [4] 并发生成各段视频
        segments = self.step_seedance_segments(segments)

        # [4.2] --tts：逐句 TTS 覆盖各段自带音轨（否则各段保留模型合成语音）
        if getattr(self.args, 'tts', False):
            segments = self.step_gen_sentence_audio(segments)
            self.step_attach_tts(segments)

        # [4.5] 拼接分段视频（各段已带音轨：--tts 时为逐句 TTS，否则为模型合成语音）
        final = self.step_merge_segments(segments)
        self.state.output_path = final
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
        help='数字人口播视频：文案 → 口播稿 → 音频（声音样本/index-tts）→ Seedance 分段图生视频 → 拼接 → 混音',
    )
    parser.add_argument('portrait', help='肖像图片路径（数字人形象）')
    parser.add_argument('copy', help='文案（文件路径或直接文本）')
    parser.add_argument('-o', '--out', default='output/digiman', help='输出目录（默认 output/digiman）')
    parser.add_argument('-ec', '--extra-command', default='（无）', help='口播稿额外要求（-ec）')
    # 音频
    parser.add_argument('--voice-sample', default='',
                        help='声音样本音频路径（可选；传入则直接作为音频轨）')
    parser.add_argument('--tts', action='store_true',
                        help='逐句 TTS 覆盖各段自带音轨：给每句文本生成 TTS（缺省 edge-tts）并拼到每段视频上，'
                             '替换视频自带的合成语音')
    # 分句
    parser.add_argument('--seg-min-len', type=int, default=50,
                        help='分句最小字数（默认 50）')
    parser.add_argument('--seg-max-len', type=int, default=100,
                        help='分句最大字数（默认 100）')
    # Seedance
    parser.add_argument('--duration', type=int, default=0,
                        help='视频时长（秒，0=按音频长度自动，默认 0）')
    parser.add_argument('--max-duration', type=int, default=12,
                        help='自动时长上限（秒，默认 12）')
    parser.add_argument('--resolution', default='1080p',
                        choices=['480p', '720p', '768p', '1080p'], help='生成分辨率（默认 768p）')
    parser.add_argument('--ratio', default='9:16',
                        choices=['16:9', '9:16', '1:1', '4:3', '3:4'], help='画幅（默认 9:16）')
    parser.add_argument('--speaker-desc', default='', help='数字人形象描述（补充给视频提示词）')
    parser.add_argument('--poll-timeout', type=int, default=600, help='Seedance 轮询超时秒（默认 600）')
    parser.add_argument('--micro-pose', action='store_true',
                        help='生成「同一人不同微姿态」肖像做共享接缝（段 i 末帧 = 段 i+1 首帧），'
                             '比纯肖像首末插值更自然；需配置 -im/--tti-model，缺省时退化为原肖像首末插值')
    # 通用
    parser.add_argument('--dry-run', action='store_true', help='只到口播稿/音频/视频提示词，不生成视频')
    parser.add_argument('--force', action='store_true', help='忽略缓存强制重跑')
    parser.set_defaults(func=digiman)
