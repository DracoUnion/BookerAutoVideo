"""re 子命令编排器：逐镜拆解一条视频（rea-video 改编，固定工作流模式）。

给定一条视频，回答"它是怎么做出来的、怎么复刻"。工作流 S1~S7：
  S1 容器取证  确定性（ffmpeg -i 解析：时长/分辨率/帧率/编码/音频/AIGC 元数据线索）
  S2 切镜      确定性（ffmpeg 场景检测，切点 + 场景变化分）
  S3 抽帧      确定性（ffmpeg 每镜抽一张代表帧，供 VLM 看图）
  S4 逐镜判定  VLM（ReAgent.judge_all，看画面 + 取证 → 制作方式 + 证据 + 复刻提示词）
  S5 音频分析  确定性（音频流信息）
  S6 复刻方案  LLM（ReAgent.plan_remake，把可批量镜头合并成生成单元）
  S7 拆解报告  LLM（ReAgent.write_report，写给人看的 Markdown 报告）

各阶段产物落盘到输出目录（probe.json / shots.json / frames/*.png / cache/* / breakdown.json /
report.md），支持断点续跑：确定性产物已存在则复用，LLM 产物走 agent 缓存，--force 强制重跑。
未配置 VLM/LLM 时优雅降级（判镜标记 uncertain、复刻方案与报告走模板兜底），保证整条流程可跑通。
"""
import os
import re as _re
import json
import time
import shutil
import logging
import subprocess
from os import path
from typing import List, Dict, Optional, Tuple

from .util import safe_mkdir, is_video, write_text
from .re_agent import ReAgent
from .re_models import (
    ReProbe, ReShot, ReShotJudgment, ReAudio, RemakeUnit, ReSummary, ReBreakdown,
)

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s][%(name)s][%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

EXIT_ERROR = 2

# 确定性取证里用于"来源线索"的关键词（小写匹配）
AIGC_KEYWORDS = ('aigc', 'ai_generated', 'generated_by', 'com.apple.quicklook',
                 'softwarelib', 'lens_model', 'xmp.video')


def _ffmpeg() -> str:
    exe = shutil.which('ffmpeg')
    if not exe:
        raise SystemExit('未找到 ffmpeg：请先安装 ffmpeg 并加入 PATH（re 子命令依赖 ffmpeg 取证）')
    return exe


def _run(cmd: List[str]) -> str:
    """执行命令，返回 stdout+stderr 合并文本（ffmpeg 的信息都在 stderr）。"""
    p = subprocess.run(cmd, capture_output=True)
    out = (p.stdout or b'').decode('utf8', 'ignore')
    err = (p.stderr or b'').decode('utf8', 'ignore')
    if p.returncode not in (0, None):
        logger.debug('cmd failed(%d): %s\n%s', p.returncode, cmd, err[-2000:])
    return out + '\n' + err


def _probe(video: str) -> ReProbe:
    """S1：解析 ffmpeg -i 的容器/流信息（仅读 banner，不解码，秒级返回）。"""
    # 不给输出文件：ffmpeg 打印 banner（Duration/Stream 信息）后即报错退出，不做全片解码
    text = _run([_ffmpeg(), '-hide_banner', '-i', video])
    low = text.lower()

    def m(rx: str, s: str = text, group: int = 1) -> str:
        g = _re.search(rx, s)
        return g.group(group).strip() if g else ''

    container = m(r'Input #0,\s*(.+?),\s*from')
    md = _re.search(r'Duration:\s*(\d+):(\d+):(\d+(?:[.,]\d+)?)', text)
    duration = 0.0
    if md:
        duration = (int(md.group(1)) * 3600 + int(md.group(2)) * 60
                    + float(md.group(3).replace(',', '.')))
    vcodec = m(r'Video:\s*(\w+)')
    wh = _re.search(r'Video:.*?(\d{2,5})x(\d{2,5})', text)
    width = int(wh.group(1)) if wh else 0
    height = int(wh.group(2)) if wh else 0
    fps = m(r'Video:.*?(\d+(?:\.\d+)?)\s*fps')
    fps = float(fps) if fps else 0.0
    has_audio = 'Audio:' in text
    acodec = m(r'Audio:\s*(\w+)') if has_audio else ''
    sr = m(r'Audio:.*?(\d+)\s*Hz') if has_audio else ''
    sample_rate = int(sr) if sr else 0
    if has_audio:
        channels = 1 if 'mono' in low else 2
    else:
        channels = 0

    hints = [k for k in AIGC_KEYWORDS if k in low]
    aigc_tag = any(k in low for k in ('aigc', 'ai_generated', 'generated_by'))
    return ReProbe(
        filename=path.basename(video), container=container, duration=round(duration, 3),
        width=width, height=height, fps=fps, vcodec=vcodec, acodec=acodec,
        sample_rate=sample_rate, channels=channels, has_audio=has_audio,
        aigc_tag=aigc_tag, hints=hints,
    )


def _detect_shots(video: str, duration: float, threshold: float = 0.3,
                  min_shot: float = 0.25) -> List[ReShot]:
    """S2：场景检测切镜。返回 [0..t1, t1..t2, ..., tN..duration]，切点带场景变化分。"""
    cmd = [_ffmpeg(), '-hide_banner', '-i', video,
           '-vf', f"select='gt(scene,{threshold})',metadata=print:file=-",
           '-an', '-f', 'null', '-']
    text = _run(cmd)
    cuts: List[Tuple[float, float]] = []
    for t, score in _re.findall(r'pts_time:([\d.]+)\s+lavfi\.scene_score=([\d.]+)', text):
        cuts.append((float(t), float(score)))
    cuts.sort()

    # 边界：0 起、各切点、duration 止；切点的场景变化分归属"该切点起的新镜头"
    bounds = [0.0] + [c[0] for c in cuts] + [duration]
    sccore = [0.0] + [c[1] for c in cuts] + [0.0]
    shots: List[ReShot] = []
    for i in range(len(bounds) - 1):
        start, end = min(bounds[i], duration), min(bounds[i + 1], duration)
        if end - start < min_shot and shots:
            shots[-1].end = end
            shots[-1].duration = end - shots[-1].start
            continue
        shots.append(ReShot(index=len(shots) + 1, start=round(start, 3), end=round(end, 3),
                            duration=round(end - start, 3), scene_score=sccore[i]))
    # 规整 index 连续
    for i, s in enumerate(shots, 1):
        s.index = i
    return shots


def _capture_frame(video: str, t: float, out_png: str, width: int = 640) -> str:
    """S3：在时间 t 抽一张代表帧（缩到 width 宽），保存到 out_png。"""
    cmd = [_ffmpeg(), '-y', '-ss', f'{t}', '-i', video,
           '-frames:v', '1', '-vf', f'scale={width}:-2', '-q:v', '2', out_png]
    _run(cmd)
    return out_png


def _audio_info(probe: ReProbe) -> ReAudio:
    """S5：音频流信息（确定性）。"""
    note = ''
    if not probe.has_audio:
        note = '无音频流'
    else:
        note = f'音频 {probe.acodec or "未知"}，{probe.sample_rate}Hz，{probe.channels} 声道'
    return ReAudio(present=probe.has_audio, codec=probe.acodec, duration=probe.duration,
                   sample_rate=probe.sample_rate, channels=probe.channels,
                   bpm=None, note=note)


def _fallback_judgments(shots: List[ReShot]) -> List[ReShotJudgment]:
    """无可用 VLM 时的兜底判定：全部标 uncertain。"""
    return [ReShotJudgment(index=s.index, label='uncertain', confidence=0.0,
                           evidence=['未判定（VLM 不可用或未启用）'], camera='', lighting='',
                           gen_prompt='')
            for s in shots]


def _fallback_remake(judgments: List[ReShotJudgment], shots: List[ReShot],
                     engine: str) -> List[RemakeUnit]:
    """无 LLM 时的兜底复刻方案：每镜一条 keep_still / 占位。"""
    units = []
    for s in shots:
        j = next((x for x in judgments if x.index == s.index), None)
        method = 'ai_video_gen' if j and j.label in ('ai_video', 'cg_3d') else 'keep_still'
        units.append(RemakeUnit(shot_indexes=[s.index], method=method, engine=engine,
                                prompt='（未启用 LLM，需人工补充生成/实现提示词）',
                                refs=[], note=''))
    return units


def _fallback_report(bd: ReBreakdown) -> str:
    """无 LLM 时的兜底报告：用模板把拆解数据写成 Markdown。"""
    counts: Dict[str, int] = {}
    for j in bd.judgments:
        counts[j.label] = counts.get(j.label, 0) + 1
    lines = [
        '# 视频拆解报告',
        '',
        f'- 文件：{bd.source.filename}（{bd.source.width}x{bd.source.height}，{bd.source.fps}fps，'
        f'容器 {bd.source.container or "?"}，时长 {bd.source.duration}s）',
        f'- 结论：{bd.summary.verdict}',
        f'- 各方式镜数：{json.dumps(counts, ensure_ascii=False)}',
        '',
        '## 逐镜头',
        '| # | 时间(s) | 制作方式 | 置信度 |',
        '|---|---|---|---|',
    ]
    jmap = {j.index: j for j in bd.judgments}
    for s in bd.shots:
        j = jmap.get(s.index)
        lines.append(f'| {s.index} | {s.start:.2f}-{s.end:.2f} | '
                     f'{(j.label if j else "?")} | {(j.confidence if j else 0):.2f} |')
    lines += ['', '## 音频', bd.audio.note or '（无）', '',
              '> 说明：未启用 LLM，本报告为确定性数据兜底；配置 -m/-vm 后可得到完整分析。']
    return '\n'.join(lines)


class ReOrchestrator:
    """协调逐镜拆解七阶段：S1 取证 → S2 切镜 → S3 抽帧 → S4 判定 → S5 音频 → S6 复刻 → S7 报告。"""

    def __init__(self, args):
        self.args = args
        self.agent = ReAgent(args, path.abspath(getattr(args, 'out', 'output/re')))
        self.out_dir = self.agent.out_dir
        self.frames_dir = path.join(self.out_dir, 'frames')
        safe_mkdir(self.out_dir)
        safe_mkdir(self.frames_dir)
        self._probe: Optional[ReProbe] = None
        self._shots: Optional[List[ReShot]] = None

    # ── S1：容器取证 ───────────────────────────────────────────
    def step_probe(self, video: str) -> ReProbe:
        logger.info('[1] S1 容器取证')
        f = path.join(self.out_dir, 'probe.json')
        if not self.args.force and path.isfile(f) and path.getsize(f):
            p = ReProbe(**json.load(open(f, encoding='utf8')))
            logger.info(f'[1] 复用缓存 {f}')
            self._probe = p
            return p
        p = _probe(video)
        json.dump(p.model_dump(), open(f, 'w', encoding='utf8'), ensure_ascii=False, indent=2)
        logger.info(f'[1] {p.filename} {p.width}x{p.height} {p.fps}fps {p.duration}s '
                    f'audio={p.has_audio} aigc={p.aigc_tag} hints={p.hints or "无"} → {f}')
        self._probe = p
        return p

    # ── S2：切镜 ───────────────────────────────────────────────
    def step_shots(self, probe: ReProbe) -> List[ReShot]:
        logger.info('[2] S2 场景检测切镜')
        f = path.join(self.out_dir, 'shots.json')
        if not self.args.force and path.isfile(f) and path.getsize(f):
            shots = [ReShot(**s) for s in json.load(open(f, encoding='utf8'))]
            logger.info(f'[2] 复用缓存 {f}（{len(shots)} 镜）')
            self._shots = shots
            return shots
        threshold = float(getattr(self.args, 'scene_th', 0.3))
        shots = _detect_shots(self.args.video, probe.duration, threshold=threshold)
        json.dump([s.model_dump() for s in shots], open(f, 'w', encoding='utf8'),
                  ensure_ascii=False, indent=2)
        logger.info(f'[2] 共 {len(shots)} 个镜头 → {f}')
        self._shots = shots
        return shots

    # ── S3：抽帧 ───────────────────────────────────────────────
    def step_frames(self, shots: List[ReShot]) -> Dict[int, Optional[bytes]]:
        logger.info('[3] S3 逐镜抽代表帧')
        frames: Dict[int, Optional[bytes]] = {}
        for s in shots:
            t = min((s.start + s.end) / 2, max(0.0, s.end - 0.05))
            rel = f'shot_{s.index:03d}.png'
            full = path.join(self.frames_dir, rel)
            s.frame_path = path.join('frames', rel)
            if not self.args.force and path.isfile(full) and path.getsize(full):
                logger.info(f'  镜 {s.index} 复用 {rel}')
            else:
                _capture_frame(self.args.video, t, full)
                logger.info(f'  镜 {s.index} 抽帧 t={t:.2f} → {rel}')
            frames[s.index] = open(full, 'rb').read() if path.isfile(full) else None
        return frames

    # ── 确定性取证文本（喂给 S4 提示词）────────────────────────
    def _evidence(self, probe: ReProbe, shots: List[ReShot]) -> Dict[int, str]:
        ev0 = (
            f'容器 {probe.container or "?"}；{probe.width}x{probe.height}，{probe.fps}fps，'
            f'编码 {probe.vcodec or "?"}；AIGC 元数据标识={probe.aigc_tag}；线索 {probe.hints or "无"}'
        )
        out: Dict[int, str] = {}
        for s in shots:
            out[s.index] = (f'{ev0}；本镜 {s.start:.2f}-{s.end:.2f}s（{s.duration:.2f}s），'
                            f'场景切分 {s.scene_score:.2f}')
        return out

    # ── S4：逐镜判定（VLM）────────────────────────────────────
    def step_judge(self, shots: List[ReShot], probe: ReProbe,
                   frames: Dict[int, Optional[bytes]]) -> List[ReShotJudgment]:
        logger.info('[4] S4 逐镜制作方式判定')
        if not self.agent.vlm_model:
            logger.warning('[4] 未配置 VLM/LLM（-vm 或 -m），判镜走兜底（全部 uncertain）')
            return _fallback_judgments(shots)
        try:
            return self.agent.judge_all(shots, probe, self._evidence(probe, shots), frames,
                                        force=self.args.force)
        except Exception as e:
            logger.warning(f'[4] VLM 判镜失败（{e.__class__.__name__}: {str(e)[:120]}），走兜底')
            return _fallback_judgments(shots)

    # ── S5：音频分析 ───────────────────────────────────────────
    def step_audio(self, probe: ReProbe) -> ReAudio:
        logger.info('[5] S5 音频分析')
        return _audio_info(probe)

    # ── S6：复刻方案（LLM）─────────────────────────────────────
    def step_remake(self, judgments: List[ReShotJudgment], probe: ReProbe,
                    shots: List[ReShot]) -> List[RemakeUnit]:
        logger.info('[6] S6 复刻方案规划')
        engine = getattr(self.args, 'engine', '') or 'minimax-h3'
        if not self.agent.model:
            logger.warning('[6] 未配置 LLM（-m），复刻方案走兜底（每镜占位）')
            return _fallback_remake(judgments, shots, engine)
        try:
            return self.agent.plan_remake(judgments, probe, engine, force=self.args.force)
        except Exception as e:
            logger.warning(f'[6] LLM 复刻方案失败（{e.__class__.__name__}: {str(e)[:120]}），走兜底')
            return _fallback_remake(judgments, shots, engine)

    # ── S7：拆解报告（LLM）────────────────────────────────────
    def step_report(self, bd: ReBreakdown) -> str:
        logger.info('[7] S7 生成拆解报告')
        lang = getattr(self.args, 'lang', 'zh')
        if not self.agent.model:
            logger.warning('[7] 未配置 LLM（-m），报告走兜底模板')
            return _fallback_report(bd)
        try:
            breakdown_json = json.dumps(json_dump_obj(bd), ensure_ascii=False, indent=2)
            return self.agent.write_report(breakdown_json, lang, force=self.args.force)
        except Exception as e:
            logger.warning(f'[7] LLM 报告失败（{e.__class__.__name__}: {str(e)[:120]}），走兜底模板')
            return _fallback_report(bd)

    # ── 主流程 ─────────────────────────────────────────────────
    def run(self):
        t0 = time.time()
        video = self.args.video
        if not is_video(video) or not path.isfile(video):
            logger.error(f'无效的视频文件：{video}')
            raise SystemExit(EXIT_ERROR)

        probe = self.step_probe(video)
        shots = self.step_shots(probe)
        frames = self.step_frames(shots)
        judgments = self.step_judge(shots, probe, frames)
        audio = self.step_audio(probe)
        remake = self.step_remake(judgments, probe, shots)

        # 汇总
        counts: Dict[str, int] = {}
        for j in judgments:
            counts[j.label] = counts.get(j.label, 0) + 1
        avg_conf = (sum(j.confidence for j in judgments) / len(judgments)) if judgments else 0.0
        top = sorted(counts.items(), key=lambda kv: -kv[1])
        label_zh = {'live_action': '实拍', 'ai_video': 'AI生成', 'avatar': '数字人口播',
                    'cg_3d': '3D/CG', 'code_render': '代码/模板', 'screen_capture': '屏幕录制',
                    'still_motion': '静态图动效', 'static_hold': '静态定格',
                    'anim_2d': '2D动画', 'stop_motion': '定格动画', 'uncertain': '未判定'}
        if top and top[0][0] != 'uncertain':
            main = label_zh.get(top[0][0], top[0][0])
            verdict = f'全片 {len(judgments)} 镜，以{main}为主（{top[0][1]} 镜）'
        else:
            verdict = f'全片 {len(judgments)} 镜，制作方式未判定'
        summary = ReSummary(verdict=verdict, confidence=round(avg_conf, 3), counts=counts)

        bd = ReBreakdown(source=probe, shots=shots, judgments=judgments, audio=audio,
                        remake=remake, summary=summary)
        bdf = path.join(self.out_dir, 'breakdown.json')
        json.dump(json_dump_obj(bd), open(bdf, 'w', encoding='utf8'), ensure_ascii=False, indent=2)
        logger.info(f'[*] 拆解数据 → {bdf}')

        report = self.step_report(bd)
        rptf = path.join(self.out_dir, 'report.md')
        write_text(rptf, report)
        logger.info(f'[*] 拆解报告 → {rptf}')

        res = {
            'out': self.out_dir,
            'verdict': summary.verdict,
            'confidence': summary.confidence,
            'shots': len(shots),
            'counts': counts,
            'report': rptf,
            'breakdown': bdf,
        }
        print(json.dumps(res, ensure_ascii=False, indent=2))
        logger.info(f'[*] re 完成，总耗时 {time.time() - t0:.1f}s')


def json_dump_obj(obj) -> dict:
    """pydantic 模型 → 可 JSON 化的 dict（供落盘与喂提示词）。"""
    from .util import _to_serializable
    return _to_serializable(obj)


# ── 入口 ────────────────────────────────────────────────────────

def re(args) -> None:
    """re 子命令入口：创建编排器并运行。"""
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    ReOrchestrator(args).run()


def reg_subparser(subparsers):
    """注册 re 子命令。"""
    parser = subparsers.add_parser(
        're', help='re：逐镜拆解一条视频（rea-video 改编：制作方式 + 证据 + 复刻方案 + 报告）')
    parser.add_argument('video', help='待拆解的视频文件路径')
    parser.add_argument('-o', '--out', default='output/re', help='输出目录（默认 output/re）')
    parser.add_argument('--lang', choices=['zh', 'en'], default='zh', help='报告语言（默认 zh）')
    parser.add_argument('--engine', default='minimax-h3',
                        help='复刻方案按哪个视频模型规划（默认 minimax-h3）')
    parser.add_argument('--scene-th', type=float, default=0.3,
                        help='场景检测切镜阈值（默认 0.3，越大切得越少）')
    parser.add_argument('--force', action='store_true', help='忽略缓存强制重跑')
    parser.set_defaults(func=re)
