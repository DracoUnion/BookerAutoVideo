"""copy 子命令编排器：复刻一条参考视频（hypit 改编，固定工作流模式）。

给定一条参考视频（+ 换装要求），复刻出一条结构 / 节奏一致、按需替换元素的新视频。
工作流 C1~C4：
  C1 参考取证  确定性（复用 re 的 ffmpeg 取证：探测 + 场景切镜 + 逐镜抽帧 + 拼参考帧网格）
  C2 复刻脚本  VLM/LLM（CopyAgent.gen_script，看参考帧网格 + 换装要求 → 逐镜脚本）
  C3 素材生成  逐镜文生图（占位兜底）+ 旁白 TTS（静音兜底）+ 字幕
  C4 合成成片  确定性（ffmpeg：图定帧 + 混音 + 烧字幕 + 拼接 → copy_*.mp4）

各阶段产物落盘（reference.json / script.json / frames/ / assets/ / copy_*.mp4），
支持断点续跑：确定性产物已存在则复用，LLM 产物走 agent 缓存，--force 强制重跑。
未配置 VLM / 文生图 / TTS 时优雅降级（脚本走兜底、图用占位、音用静音），保证成片可产出。
"""
import os
import json
import time
import uuid
import tempfile
import logging
import argparse
from os import path
from typing import List, Dict, Optional

import numpy as np
import cv2

from .util import safe_mkdir, is_video, write_text, resize_img, gen_mono_color, split_sentence
from .ffmpeg import (
    img_nsec_2video, cat, add_srt, merge_video_audio, audio_len,
    repeat_video_nsec,
)
from .re import _probe, _detect_shots, _capture_frame, _run, _ffmpeg
from .copy_agent import CopyAgent
from .copy_models import CopyShot, NEG_PROMPT


def _blank_mp3(nsec: float, sr: int = 22050) -> bytes:
    """用 ffmpeg lavfi 生成一段有效的静音 mp3（供 merge_video_audio 混音）。"""
    out = path.join(tempfile.gettempdir(), uuid.uuid4().hex + '.mp3')
    _run([_ffmpeg(), '-hide_banner', '-loglevel', 'error',
          '-f', 'lavfi', '-i', f'anullsrc=r={sr}:cl=mono',
          '-t', f'{nsec}', '-c:a', 'libmp3lame', '-b:a', '32k', out, '-y'])
    data = open(out, 'rb').read()
    os.remove(out)
    return data

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s][%(name)s][%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

EXIT_ERROR = 2


def srt_time_fmt(num: float) -> str:
    """秒 → SRT 时间戳 HH:MM:SS,mmm。"""
    sec = int(num) % 60
    min_ = int(num) // 60 % 60
    hr = int(num) // 3600
    msec = int(num * 1000) % 1000
    return f'{hr:02d}:{min_:02d}:{sec:02d},{msec:03d}'


def _make_grid(image_paths: List[str], out_png: str, cols: int = 4,
               cell_w: int = 320) -> Optional[str]:
    """把逐镜代表帧拼成一张带序号的参考帧网格（左上角读序 = 镜头序号）。"""
    imgs: List[np.ndarray] = []
    for p in image_paths:
        im = cv2.imread(p)
        if im is None:
            continue
        h, w = im.shape[:2]
        if w != cell_w:
            im = cv2.resize(im, (cell_w, int(h * cell_w / w)))
        imgs.append(im)
    if not imgs:
        return None
    mh = max(x.shape[0] for x in imgs)
    rows = []
    idx = 1
    for r in range(0, len(imgs), cols):
        cells = []
        for im in imgs[r:r + cols]:
            canvas = np.zeros((mh, cell_w, 3), np.uint8)
            canvas[:im.shape[0], :cell_w] = im
            cv2.putText(canvas, str(idx), (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
            cells.append(canvas)
            idx += 1
        while len(cells) < cols:  # 末行补白格保持宽度一致
            cells.append(np.zeros((mh, cell_w, 3), np.uint8))
        rows.append(np.hstack(cells))
    grid = np.vstack(rows)
    cv2.imwrite(out_png, grid)
    return out_png


class CopyOrchestrator:
    """协调复刻四阶段：C1 参考取证 → C2 复刻脚本 → C3 素材生成 → C4 合成成片。"""

    def __init__(self, args):
        self.args = args
        self.agent = CopyAgent(args, path.abspath(getattr(args, 'out', 'output/copy')))
        self.out_dir = self.agent.out_dir
        self.frames_dir = path.join(self.out_dir, 'frames')
        self.assets_dir = path.join(self.out_dir, 'assets')
        for d in (self.out_dir, self.frames_dir, self.assets_dir):
            safe_mkdir(d)
        self._ref: Optional[Dict] = None

    # ── C1：参考取证（确定性）─────────────────────────────────

    def step_reference(self, video: str) -> Dict:
        logger.info('[1] C1 参考取证（探测 + 切镜 + 抽帧 + 参考帧网格）')
        f = path.join(self.out_dir, 'reference.json')
        if not self.args.force and path.isfile(f) and path.getsize(f):
            ref = json.load(open(f, encoding='utf8'))
            logger.info(f'[1] 复用缓存 {f}（{len(ref["shots"])} 镜）')
            self._ref = ref
            return ref
        probe = _probe(video)
        threshold = float(getattr(self.args, 'scene_th', 0.3))
        shots = _detect_shots(video, probe.duration, threshold=threshold)
        # 逐镜抽代表帧
        frame_paths = []
        for s in shots:
            t = min((s.start + s.end) / 2, max(0.0, s.end - 0.05))
            rel = path.join(self.frames_dir, f'shot_{s.index:03d}.png')
            _capture_frame(video, t, rel)
            s.frame_path = rel
            frame_paths.append(rel)
        grid = path.join(self.out_dir, 'reference_grid.png')
        _make_grid(frame_paths, grid, cols=int(getattr(self.args, 'cols', 4)))
        ref = {
            'probe': probe.model_dump(),
            'shots': [s.model_dump() for s in shots],
            'grid': grid,
        }
        json.dump(ref, open(f, 'w', encoding='utf8'), ensure_ascii=False, indent=2)
        logger.info(f'[1] {probe.filename} {probe.width}x{probe.height} {probe.fps}fps '
                    f'{probe.duration}s，{len(shots)} 镜 → {f}')
        self._ref = ref
        return ref

    @staticmethod
    def _shots_text(ref: Dict) -> str:
        lines = [f'- 第{d["index"]}镜：{d["start"]:.2f}~{d["end"]:.2f}s（{d["duration"]:.2f}s）'
                 for d in ref['shots']]
        return '\n'.join(lines)

    @staticmethod
    def _ref_meta(ref: Dict) -> str:
        p = ref['probe']
        return (f'时长 {p["duration"]} 秒，{p["width"]}x{p["height"]}，{p["fps"]} fps，'
                f'容器 {p["container"] or "?"}，{"含" if p["has_audio"] else "不含"}音频')

    # ── C2：复刻脚本（VLM/LLM，带兜底）────────────────────────

    def _fallback_script(self, ref: Dict) -> List[CopyShot]:
        shots = [CopyShot(
            index=d['index'], duration=d['duration'],
            caption='', narration='',
            visual=f'（占位）参考视频第 {d["index"]} 镜画面：{d["start"]:.1f}~{d["end"]:.1f}s',
            effect='', tti_prompt='', negative_prompt=NEG_PROMPT,
        ) for d in ref['shots']]
        return shots

    def step_script(self, ref: Dict) -> List[CopyShot]:
        logger.info('[2] C2 复刻脚本生成')
        f = path.join(self.out_dir, 'script.json')
        if not self.args.force and path.isfile(f) and path.getsize(f):
            shots = [CopyShot(**s) for s in json.load(open(f, encoding='utf8'))]
            logger.info(f'[2] 复用缓存 {f}（{len(shots)} 镜）')
            return shots
        swap = getattr(self.args, 'swap', '') or ''
        grid_f = ref['grid']
        grid = open(grid_f, 'rb').read() if path.isfile(grid_f) else None
        if self.agent.vlm_model and grid:
            try:
                shots = self.agent.gen_script(
                    grid, self._ref_meta(ref), self._shots_text(ref), swap,
                    force=self.args.force,
                )
            except Exception as e:
                logger.warning(f'[2] 复刻脚本 LLM 失败（{e.__class__.__name__}: {str(e)[:120]}），走兜底')
                shots = self._fallback_script(ref)
        else:
            logger.warning('[2] 未配置 VLM/LLM（-vm 或 -m），复刻脚本走兜底（占位）')
            shots = self._fallback_script(ref)
        # 保证数量/序号与参考一致
        fb = self._fallback_script(ref)
        for i, s in enumerate(ref['shots'], 1):
            if i > len(shots):
                shots.append(fb[i - 1])
            else:
                s2 = shots[i - 1]
                s2.index = s['index']
                if not s2.duration:
                    s2.duration = s['duration']
        json.dump([s.model_dump() for s in shots], open(f, 'w', encoding='utf8'),
                  ensure_ascii=False, indent=2)
        logger.info(f'[2] 共 {len(shots)} 镜复刻脚本 → {f}')
        return shots

    # ── C3：素材生成（图 / 音 / 字幕）──────────────────────────

    @staticmethod
    def _ttv_prompt(s: CopyShot) -> str:
        """图生视频的运动提示词：画面描述 + 口播微动作 + 稳定机位。"""
        base = s.visual or s.tti_prompt or s.caption or '画面保持'
        return (f'{base}。人物自然口播微动作（眨眼、轻微头部与手势变化），'
                f'机位固定、轻微手持呼吸感，光影与背景保持稳定。')

    def step_assets(self, shots: List[CopyShot]) -> None:
        logger.info('[3] C3 素材生成（文生图 / 图生视频 / TTS / 字幕）')
        skip_tti = bool(getattr(self.args, 'no_tti', False))
        skip_tts = bool(getattr(self.args, 'no_tts', False))
        use_ttv = bool(getattr(self.args, 'ttv', False)) and not skip_tti
        w, h = int(self.args.width), int(self.args.height)
        for s in shots:
            # 图：文生图（占位兜底）
            full_img = path.join(self.assets_dir, f'img_{s.index:02d}.png')
            if not self.args.force and path.isfile(full_img) and path.getsize(full_img):
                logger.info(f'  镜 {s.index} 复用图 img_{s.index:02d}.png')
            else:
                data = None
                if not skip_tti:
                    data = self.agent.gen_image(s)
                if data:
                    open(full_img, 'wb').write(data)
                    logger.info(f'  镜 {s.index} 文生图 → img_{s.index:02d}.png')
                else:
                    open(full_img, 'wb').write(gen_mono_color(w, h, [90, 90, 90]))
                    logger.info(f'  镜 {s.index} 未文生图（占位）→ img_{s.index:02d}.png')
            # 视频：图生视频（可选，--ttv；TTI 图作首帧 → TTV 后端（-vp：seedance/minimax）；失败兜底静帧）
            if use_ttv:
                full_vid = path.join(self.assets_dir, f'vid_{s.index:02d}.mp4')
                if not self.args.force and path.isfile(full_vid) and path.getsize(full_vid):
                    logger.info(f'  镜 {s.index} 复用图生视频 vid_{s.index:02d}.mp4')
                elif path.isfile(full_img) and path.getsize(full_img):
                    try:
                        self.agent.gen_shot_video(
                            self._ttv_prompt(s), full_img, full_vid,
                            duration=int(getattr(self.args, 'ttv_duration', 8)),
                            ratio=getattr(self.args, 'ttv_ratio', '9:16'),
                        )
                        logger.info(f'  镜 {s.index} 图生视频 → vid_{s.index:02d}.mp4')
                    except Exception as e:
                        logger.warning(f'  镜 {s.index} 图生视频失败（{e.__class__.__name__}: '
                                       f'{str(e)[:120]}），兜底静帧')
            # 音：TTS（静音兜底）
            full_aud = path.join(self.assets_dir, f'aud_{s.index:02d}.mp3')
            if not self.args.force and path.isfile(full_aud) and path.getsize(full_aud):
                logger.info(f'  镜 {s.index} 复用音频 aud_{s.index:02d}.mp3')
            else:
                audio = None
                if not skip_tts:
                    audio = self.agent.gen_voice(s.narration)
                if audio:
                    open(full_aud, 'wb').write(audio)
                    logger.info(f'  镜 {s.index} 配音 → aud_{s.index:02d}.mp3')
                else:
                    open(full_aud, 'wb').write(_blank_mp3(s.duration or 2.0))
                    logger.info(f'  镜 {s.index} 无配音（静音 {s.duration:.1f}s）→ aud_{s.index:02d}.mp3')

    # ── C4：ffmpeg 合成成片 ────────────────────────────────────

    def _gen_srt(self, shots: List[CopyShot], durations: Dict[int, float]) -> str:
        """按各镜时长的时间轴生成 SRT（字幕用 caption/旁白，按句拆、按字数比例分配时长）。"""
        subs: List[dict] = []
        off = 0.0
        for s in shots:
            L = max(durations.get(s.index, s.duration or 0.0), 0.5)
            text = s.caption or s.narration
            parts = [p for p in split_sentence(text, self.args.subtitle_max_len) if p.strip()]
            total = sum(len(p) for p in parts) or 1
            cur = off
            for p in parts:
                seg = len(p) / total * L
                subs.append({'text': p, 'start': cur, 'len': seg})
                cur += seg
            off += L
        srts = []
        for i, x in enumerate(subs):
            st, ed = srt_time_fmt(x['start']), srt_time_fmt(x['start'] + x['len'])
            srts.append(f'{i + 1}\n{st} --> {ed}\n{x["text"]}\n')
        return '\n'.join(srts)

    def step_compose(self, shots: List[CopyShot]) -> Optional[str]:
        logger.info('[4] C4 合成成片')
        frames: List[dict] = []
        durations: Dict[int, float] = {}
        for s in shots:
            img_full = path.join(self.assets_dir, f'img_{s.index:02d}.png')
            img = open(img_full, 'rb').read() if path.isfile(img_full) and path.getsize(img_full) \
                else gen_mono_color(int(self.args.width), int(self.args.height), [90, 90, 90])
            aud_full = path.join(self.assets_dir, f'aud_{s.index:02d}.mp3')
            audio = open(aud_full, 'rb').read() if path.isfile(aud_full) and path.getsize(aud_full) else b''
            vid_full = path.join(self.assets_dir, f'vid_{s.index:02d}.mp4')
            video_src = vid_full if path.isfile(vid_full) and path.getsize(vid_full) else None
            L = s.duration or 2.0
            if audio:
                try:
                    L = max(L, float(audio_len(audio) or 0))
                except Exception:
                    pass
            durations[s.index] = L
            frames.append({'subtitle': s.caption or s.narration, 'image': img,
                           'audio': audio, 'len': L, 'video_src': video_src})
        # 逐镜：图生视频（拉伸/循环到镜头时长）或图定帧 → 混音
        for fr in frames:
            dur = fr['len'] if fr['len'] > 0 else 1.5
            if fr['video_src']:
                fr['video_noaud'] = repeat_video_nsec(
                    open(fr['video_src'], 'rb').read(), dur)
                logger.info(f'  视频 {path.basename(fr["video_src"])} 拉伸到 {dur:.1f}s')
            else:
                img_resized = resize_img(fr['image'], self.args.width, self.args.height, 'wrap')
                fr['video_noaud'] = img_nsec_2video(img_resized, dur, self.args.fps)
            if not fr['audio']:
                fr['audio'] = _blank_mp3(dur)
            fr['video'] = merge_video_audio(fr['video_noaud'], fr['audio'],
                                            video_fmt=self.args.format, audio_fmt='mp3')
        video = cat([fr['video'] for fr in frames], fmt=self.args.format)
        if not self.args.no_subtitle:
            srt = self._gen_srt(shots, durations)
            if srt.strip():
                srt_full = path.join(self.out_dir, 'copy.srt')
                open(srt_full, 'w', encoding='utf8').write(srt)
                logger.info(f'[4] 字幕已烧录 → {srt_full}')
                video = add_srt(video, srt, video_fmt=self.args.format,
                                font_size=self.args.subtitle_size)
            else:
                logger.info('[4] 无字幕文本，跳过烧录')
        key = self._key()
        final = path.join(self.out_dir, f'copy_{key}.mp4')
        open(final, 'wb').write(video)
        logger.info(f'[4] 成片已生成：{final}')
        return final

    def _key(self) -> str:
        from .copy_pmt import gen_objs_md5
        return gen_objs_md5(self.args.video, getattr(self.args, 'swap', ''),
                            self.args.size, self.args.width, self.args.height)[:8]

    # ── 主流程 ─────────────────────────────────────────────────

    def run(self):
        t0 = time.time()
        video = self.args.video
        if not is_video(video) or not path.isfile(video):
            logger.error(f'无效的参考视频文件：{video}')
            raise SystemExit(EXIT_ERROR)
        ref = self.step_reference(video)
        shots = self.step_script(ref)
        if not shots:
            logger.error('C2 未生成任何复刻脚本')
            raise SystemExit(EXIT_ERROR)
        self.step_assets(shots)
        final = self.step_compose(shots)
        res = {'out': self.out_dir, 'shots': len(shots), 'final': final}
        print(json.dumps(res, ensure_ascii=False, indent=2))
        logger.info(f'[*] copy 完成：{final}，总耗时 {time.time() - t0:.1f}s')


# ── 入口 ────────────────────────────────────────────────────────

def copy(args) -> None:
    """copy 子命令入口：创建编排器并运行。"""
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    CopyOrchestrator(args).run()


def reg_subparser(subparsers):
    """注册 copy 子命令。"""
    parser = subparsers.add_parser(
        'copy', help='copy：复刻一条参考视频（hypit 改编：参考取证→复刻脚本→素材生成→成片）')
    parser.add_argument('video', help='参考视频文件路径')
    parser.add_argument('-o', '--out', default='output/copy', help='输出目录（默认 output/copy）')
    parser.add_argument('--swap', default='',
                        help='换装要求：要替换/保留哪些元素（如"产品换成新手机，台词改英文"）')
    parser.add_argument('--scene-th', type=float, default=0.3, help='场景切镜阈值（默认 0.3）')
    parser.add_argument('--cols', type=int, default=4, help='参考帧网格每行列数（默认 4）')
    # 画布 / 图
    parser.add_argument('--size', default='1024x1792', help='文生图 / 图生图尺寸（默认 1024x1792 竖屏）')
    parser.add_argument('--img-retry', type=int, default=3, help='文生图重试次数（默认 3）')
    parser.add_argument('-W', '--width', type=int, default=720, help='成片画布宽度（像素，默认 720）')
    parser.add_argument('--height', type=int, default=1280, help='成片画布高度（像素，默认 1280）')
    parser.add_argument('--fps', type=int, default=30, help='成片帧率（默认 30）')
    parser.add_argument('--format', default='mp4', help='成片格式（默认 mp4）')
    # 素材 / 字幕
    parser.add_argument('--no-tti', action='store_true', help='不做文生图（全部占位图）')
    parser.add_argument('--no-tts', action='store_true', help='不做旁白配音（全静音）')
    # 图生视频（TTV，可选；用文生图结果作首帧，-sk/-sh/-sm 或 SEEDANCE_* 环境变量配置）
    parser.add_argument('--ttv', action='store_true',
                        help='逐镜图生视频：以该镜文生图结果为首帧生成视频片段（默认关闭，用静帧）')
    parser.add_argument('--ttv-duration', type=int, default=8,
                        help='TTV 单镜生成片段时长秒数（默认 8；C4 会拉伸/循环到镜头时长）')
    parser.add_argument('--ttv-ratio', default='9:16', help='TTV 片段画幅（默认 9:16 竖屏）')
    parser.add_argument('--poll-timeout', type=int, default=600,
                        help='TTV 图生视频轮询超时秒（默认 600）')
    parser.add_argument('--subtitle-max-len', type=int, default=15, help='单条字幕最大字数（默认 15）')
    parser.add_argument('--subtitle-size', type=int, default=36, help='字幕字号 FontSize（默认 36，比默认略小）')
    parser.add_argument('--no-subtitle', action='store_true', help='不烧录字幕')
    # 控制
    parser.add_argument('--force', action='store_true', help='忽略缓存强制重跑')
    parser.set_defaults(func=copy)
