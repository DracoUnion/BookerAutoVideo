"""tuiwen 子命令编排器：小说 → 推文场景视频（S1~S5）。

工作流（对应任务书）：
  S1  场景文案    LLM 把小说拆成场景并生成旁白/大字/情绪/画面/人物（TW_SCENE_PMT）
  S2  index-tts   按给定模型对每个场景旁白配音（每段一个 mp3）
  S3  人物立绘    LLM 提取人物设定（TW_CHAR_PMT），call_tti_retry 生全身立绘
  S4  场景图      LLM 生成场景文生图提示词（TW_SCENEIMG_PMT），call_iti_retry 以立绘为参考图生成场景图
  S5  合成视频    每场景「场景图 + TTS 音频」→ 有声片段，concat 拼成片，再按时间轴烧录字幕

各阶段产物落盘（scenes.json / audio / portraits / scenes / tuiwen.mp4），
支持断点续跑：产物已存在则复用，--force 强制重跑。
"""
import os
import json
import time
import logging
from os import path
from typing import List, Dict, Optional

from .util import safe_mkdir, read_text, resize_img, gen_mono_color, split_sentence, indextts_tts, edgetts_cli, load_indextts
from .ffmpeg import (
    img_nsec_2video, cat, add_srt,
    merge_video_audio, audio_len, gen_blank_audio,
)
from .tuiwen_agent import TuiwenAgent
from .tuiwen_models import TwScene, TwCharacter, TwSceneImg
from .tuiwen_pmt import gen_objs_md5

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s][%(name)s][%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

EXIT_ERROR = 2


def srt_time_fmt(num):
    """秒 → SRT 时间戳 HH:MM:SS,mmm。"""
    sec = int(num) % 60
    min_ = int(num) // 60 % 60
    hr = int(num) // 3600
    msec = int(num * 1000) % 1000
    return f'{hr:02d}:{min_:02d}:{sec:02d},{msec:03d}'


class TuiwenOrchestrator:
    """协调推文视频五阶段：S1 场景文案 → S2 配音 → S3 立绘 → S4 场景图 → S5 合成。"""

    def __init__(self, args):
        self.args = args
        self.agent = TuiwenAgent(args)
        self.out_dir = path.abspath(getattr(args, 'out', 'output/tuiwen'))
        self.audio_dir = path.join(self.out_dir, 'audio')
        self.portrait_dir = path.join(self.out_dir, 'portraits')
        self.scene_dir = path.join(self.out_dir, 'scenes')
        for d in (self.out_dir, self.audio_dir, self.portrait_dir, self.scene_dir):
            safe_mkdir(d)

    @staticmethod
    def _resolve_novel(raw: str) -> str:
        """小说可以是文件路径或直接文本；是已存在文件则读取，否则按文本用。"""
        if raw and path.isfile(raw):
            return read_text(raw)
        return raw or ''

    def _input_key(self, novel: str) -> str:
        a = self.args
        return gen_objs_md5(novel, a.extra, a.size, a.width, a.height, a.tts_model)

    # ── S1：场景文案 ─────────────────────────────────────────

    def step_scenes(self, novel: str) -> List[TwScene]:
        logger.info('[1] S1 场景文案改写')
        f = path.join(self.out_dir, 'scenes.json')
        if not self.args.force and path.isfile(f) and path.getsize(f):
            scenes = [TwScene(**s) for s in json.load(open(f, encoding='utf8'))]
            logger.info(f'[1] 复用缓存 {f}')
            return scenes
        scenes = self.agent.gen_scenes(novel, self.args.extra)
        json.dump([s.model_dump() for s in scenes],
                  open(f, 'w', encoding='utf8'), ensure_ascii=False, indent=2)
        logger.info(f'[1] 共 {len(scenes)} 个场景 → {f}')
        return scenes

    # ── S2：index-tts 配音 ─────────────────────────────────────

    def step_tts(self, scenes: List[TwScene]) -> Dict[int, float]:
        logger.info(f'[2] S2 配音（模型 {self.args.tts_model}）')
        itts_model = load_indextts(self.args.indextts) if self.args.tts_model == 'indextts' else None
        durations: Dict[int, float] = {}
        for sc in scenes:
            sid = sc.scene_id
            f = path.join(self.audio_dir, f'scene_{sid:02d}.mp3')
            if not self.args.force and path.isfile(f) and path.getsize(f):
                audio = open(f, 'rb').read()
                logger.info(f'  场景 {sid} 复用音频 {f}')
            else:
                if self.args.tts_model == 'indextts':
                    audio = indextts_tts(
                        itts_model,
                        sc.narration,
                        ref_audio=self.args.indextts_ref_audio,
                        fmt='mp3')
                else:
                    audio = edgetts_cli(
                        sc.narration,
                        self.args.edgetts_voice,
                        self.args.edgetts_rate,
                        self.args.edgetts_volume,
                    )
                if not audio:
                    logger.warning(f'  场景 {sid} 配音失败，用静音兜底')
                    audio = gen_blank_audio(1.5, fmt='mp3')
                open(f, 'wb').write(audio)
                logger.info(f'  场景 {sid} 配音完成 → {f}')
            try:
                durations[sid] = float(audio_len(audio) or 0)
            except Exception as e:
                logger.warning(f'  场景 {sid} 计算音频时长失败：{e}，默认 1.5s')
                durations[sid] = 1.5
        return durations

    # ── S3：人物立绘设定 + 文生图 ─────────────────────────────

    def step_characters(self, novel: str):
        logger.info('[3] S3 人物立绘')
        f = path.join(self.out_dir, 'characters.json')
        if not self.args.force and path.isfile(f) and path.getsize(f):
            chars = [TwCharacter(**c) for c in json.load(open(f, encoding='utf8'))]
            logger.info(f'[3] 复用缓存 {f}')
        else:
            chars = self.agent.gen_characters(novel)
            json.dump([c.model_dump() for c in chars],
                      open(f, 'w', encoding='utf8'), ensure_ascii=False, indent=2)
            logger.info(f'[3] 共 {len(chars)} 个人物设定 → {f}')
        char_portrait: Dict[str, str] = {}
        if not self.agent.tt_model:
            logger.warning('[3] 未配置文生图模型（-im/--tti-model），跳过立绘生成')
            return chars, char_portrait
        for i, c in enumerate(chars, 1):
            rel = f'char_{i:02d}.png'
            full = path.join(self.portrait_dir, rel)
            if not self.args.force and path.isfile(full) and path.getsize(full):
                logger.info(f'  立绘「{c.name}」复用 {rel}')
            else:
                data = self.agent.gen_portrait_bytes(c)
                if data:
                    open(full, 'wb').write(data)
                    logger.info(f'  立绘「{c.name}」生成 → {rel}')
                else:
                    logger.warning(f'  立绘「{c.name}」文生图失败，跳过')
            if path.isfile(full) and path.getsize(full):
                char_portrait[c.name] = full
        return chars, char_portrait

    # ── S4：场景文生图提示词 + 图生图 ─────────────────────────

    def step_scene_images(self, scenes: List[TwScene], chars: List[TwCharacter],
                          char_portrait: Dict[str, str]) -> None:
        logger.info('[4] S4 场景图生成')
        f = path.join(self.out_dir, 'scene_img.json')
        if not self.args.force and path.isfile(f) and path.getsize(f):
            prompts = [TwSceneImg(**p) for p in json.load(open(f, encoding='utf8'))]
            logger.info(f'[4] 复用缓存 {f}')
        else:
            prompts = self.agent.gen_scene_img_prompts(scenes, chars)
            json.dump([p.model_dump() for p in prompts],
                      open(f, 'w', encoding='utf8'), ensure_ascii=False, indent=2)
            logger.info(f'[4] 共 {len(prompts)} 个场景提示词 → {f}')
        prompt_map = {p.scene_id: p for p in prompts}
        if not self.agent.tt_model:
            logger.warning('[4] 未配置文生图模型，跳过场景图生成（S5 用占位图）')
            return
        for sc in scenes:
            sid = sc.scene_id
            p = prompt_map.get(sid)
            rel = f'scene_{sid:02d}.png'
            full = path.join(self.scene_dir, rel)
            if not self.args.force and path.isfile(full) and path.getsize(full):
                logger.info(f'  场景图 {sid} 复用 {rel}')
                continue
            if not p:
                logger.warning(f'  场景图 {sid} 缺少提示词，跳过')
                continue
            # 参考图 = 该场景出场人物的立绘
            refs: List[bytes] = []
            for nm in (p.characters or sc.characters):
                fp = char_portrait.get(nm)
                if fp and path.isfile(fp) and path.getsize(fp):
                    refs.append(open(fp, 'rb').read())
            data = self.agent.gen_scene_image_bytes(p.prompt, refs)
            if data:
                open(full, 'wb').write(data)
                logger.info(f'  场景图 {sid} 生成（{len(refs)} 参考图）→ {rel}')
            else:
                logger.warning(f'  场景图 {sid} 生成失败，S5 将用占位图')

    # ── S5：ffmpeg 合成 ───────────────────────────────────────

    def _gen_srt(self, frames: List[dict]) -> str:
        """按各场景音频时长的时间轴生成 SRT（字幕用旁白，按句拆、按长度分配时长）。"""
        subs: List[dict] = []
        for fr in frames:
            text = fr.get('subtitle', '')
            L = fr.get('len', 0) or 0
            if not text or L <= 0:
                continue
            parts = [p for p in split_sentence(text, self.args.subtitle_max_len) if p.strip()]
            total = sum(len(p) for p in parts) or 1
            for p in parts:
                subs.append({'text': p, 'len': len(p) / total * L})
        offset = 0.0
        for s in subs:
            s['start'] = offset
            offset += s['len']
        srts = []
        for i, s in enumerate(subs):
            st, ed = srt_time_fmt(s['start']), srt_time_fmt(s['start'] + s['len'])
            srts.append(f'{i + 1}\n{st} --> {ed}\n{s["text"]}\n')
        return '\n'.join(srts)

    def step_video(self, scenes: List[TwScene], durations: Dict[int, float]) -> Optional[str]:
        logger.info('[5] S5 合成视频')
        frames: List[dict] = []
        for sc in scenes:
            sid = sc.scene_id
            # 图片：场景图缺失时用纯色占位
            img_full = path.join(self.scene_dir, f'scene_{sid:02d}.png')
            if path.isfile(img_full) and path.getsize(img_full):
                img = open(img_full, 'rb').read()
            else:
                img = gen_mono_color(self.args.width, self.args.height, [70, 70, 70])
            # 音频：配音缺失时用静音兜底
            aud_full = path.join(self.audio_dir, f'scene_{sid:02d}.mp3')
            audio = open(aud_full, 'rb').read() if path.isfile(aud_full) and path.getsize(aud_full) else b''
            frames.append({
                'subtitle': sc.narration,
                'image': img,
                'audio': audio,
                'len': durations.get(sid, 0.0) or 0.0,
            })
        # 逐场景：缩放到画布 → 定帧视频 → 混音
        for fr in frames:
            dur = fr['len'] if fr['len'] > 0 else 1.5
            img_resized = resize_img(fr['image'], self.args.width, self.args.height, 'wrap')
            fr['video_noaud'] = img_nsec_2video(img_resized, dur, self.args.fps)
            if not fr['audio']:
                fr['audio'] = gen_blank_audio(dur, fmt='mp3')
            fr['video'] = merge_video_audio(fr['video_noaud'], fr['audio'],
                                                   video_fmt='mp4', audio_fmt='mp3')
        # 拼接成片
        video = cat([fr['video'] for fr in frames])
        # 烧录字幕
        if not self.args.no_subtitle:
            srt = self._gen_srt(frames)
            srt_full = path.join(self.out_dir, 'tuiwen.srt')
            open(srt_full, 'w', encoding='utf8').write(srt)
            logger.info(f'[5] 字幕已烧录 → {srt_full}')
            video = add_srt(video, srt)
        final = path.join(self.out_dir, f'tuiwen_{self.key[:8]}.mp4')
        open(final, 'wb').write(video)
        logger.info(f'[5] 成片已生成：{final}')
        return final

    # ── 主流程 ────────────────────────────────────────────────

    def run(self):
        logger.info(self.args)
        novel = self._resolve_novel(self.args.novel)
        if not novel.strip():
            logger.error('小说文本为空：请传入非空文本（或指向非空文件）')
            raise SystemExit(EXIT_ERROR)
        if not getattr(self.args, 'oai_model', None):
            logger.warning('未配置 LLM 模型（-m/--model），S1/S3/S4 的 LLM 步骤将失败')
        self.key = self._input_key(novel)
        t0 = self._start_time()
        scenes = self.step_scenes(novel)
        if not scenes:
            logger.error('S1 未生成任何场景')
            raise SystemExit(EXIT_ERROR)
        durations = self.step_tts(scenes)
        chars, char_portrait = self.step_characters(novel)
        self.step_scene_images(scenes, chars, char_portrait)
        final = self.step_video(scenes, durations)
        logger.info(f'[*] 推文视频完成：{final}，总耗时 {self._elapsed(t0):.1f}s')

    @staticmethod
    def _start_time() -> float:
        import time
        return time.time()

    @staticmethod
    def _elapsed(t0: float) -> float:
        import time
        return time.time() - t0


# ── 入口 ──────────────────────────────────────────────────────────

def tuiwen(args) -> None:
    """tuiwen 子命令入口：创建编排器并运行。"""
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    TuiwenOrchestrator(args).run()


def reg_subparser(subparsers):
    """注册 tuiwen 子命令。"""
    parser = subparsers.add_parser(
        'tuiwen',
        help='推文视频：小说 → 场景文案 → 配音 → 人物立绘 → 场景图 → 成片')
    parser.add_argument('novel', help='小说文本（文件路径或直接文本）')
    parser.add_argument('-o', '--out', default='output/tuiwen', help='输出目录（默认 output/tuiwen）')
    parser.add_argument('--extra', default='（无）', help='S1 场景文案的额外改写要求')
    # S2 配音
    # 图像 / 画布
    parser.add_argument('--size', default='1792x1024',
                        help='文生图 / 图生图尺寸（默认 1792x1024 横屏 16:9）')
    parser.add_argument('--img-retry', type=int, default=3,
                        help='文生图 / 图生图的重试次数（默认 3，独立于 LLM 的 -r）')
    parser.add_argument('-W', '--width', type=int, default=1280, help='成片画布宽度（像素，默认 1280）')
    parser.add_argument('--height', type=int, default=720, help='成片画布高度（像素，默认 720）')
    parser.add_argument('--fps', type=int, default=30, help='成片帧率（默认 30）')
    # S5 字幕
    parser.add_argument('--subtitle-max-len', type=int, default=15, help='单条字幕最大字数（默认 15）')
    parser.add_argument('--no-subtitle', action='store_true', help='不烧录字幕')
    # 控制
    parser.add_argument('--force', action='store_true', help='忽略缓存强制重跑')
    parser.set_defaults(func=tuiwen)
