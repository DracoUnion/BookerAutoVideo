import logging
import yaml
import os
from os import path
import sys
import cv2
import math
import numpy as np
import librosa
import random
import hashlib
import argparse
from .util import *
from .ffmpeg import *
from .autovideo_pmt import *
from .ffmpeg import (
    cat, 
    add_srt, 
    merge_video_audio,
    resize_video_noaud,
    repeat_video_nsec,
    load_indextts,
)
from EpubCrawler.util import request_retry
import base64
from concurrent.futures import ThreadPoolExecutor
from .openai import OpenAIClient, logger as oai_logger
from .pixabay import PixabayClient, logger as pb_logger
from .ffmpeg import logger as ff_logger

indextts_model = None

def init_indextts(args):
    global indextts_model
    if args.tts_model == 'indextts':
        indextts_model = load_indextts(args.indextts)

def ttv(text, args):
    hash_ = hashlib.md5(text.encode('utf8')).hexdigest()
    cache = load_ttv(hash_)
    if cache: return cache
    oai_client = OpenAIClient.from_args(args)
    # Pixabay 图片检索：先用 LLM 从文本提取英文检索关键词，再用 PixabayClient 取图
    ques = render_prompt(
        PSE_KEYWORD_PMT,
        text=text,
        extra=args.tti_command,
    )
    query = oai_client.ask_chatgpt_retry(
        ques, args.model, args,
        ext_cont_block,
    ).strip() or text
    ttv_client = PixabayClient(api_key=args.pixabay_key)
    vid = ttv_client.call_ttv_retry(
        text=query,
        model_name=args.tti_model,
        size=args.tti_size,
        retry=args.retry,
    )
    if vid is None: vid = open(args.default_img, 'rb').read()
    save_ttv(hash_, vid)
    return vid

def tti(text, args):
    hash_ = hashlib.md5(text.encode('utf8')).hexdigest()
    cache = load_tti(hash_)
    if cache: return cache
    if args.one_pic:
        img =  open(args.one_pic, 'rb').read()
        save_tti(hash_, img)
        return img
    oai_client = OpenAIClient.from_args(args)
    if getattr(args, 'pixabay', False):
        # Pixabay 图片检索：先用 LLM 从文本提取英文检索关键词，再用 PixabayClient 取图
        ques = render_prompt(
            PSE_KEYWORD_PMT,
            text=text,
            extra=args.tti_command,
        )
        query = oai_client.ask_chatgpt_retry(
            ques, args.model, args,
            ext_cont_block,
        ).strip() or text
        tti_client = PixabayClient(api_key=args.pixabay_key)
    else:
        # 文生图：先用 LLM 把文章内容转写为文生图提示词，再用 OpenAIClient 生成
        ques = render_prompt(
            TTI_META_PMT,
            text=text,
            extra=args.tti_command,
            size=args.tti_size,
        )
        query = oai_client.ask_chatgpt_retry(
            ques, args.model, args,
            ext_cont_block,
        )
        tti_client = OpenAIClient(
            api_key=args.tti_key,
            base_url=args.tti_host,
        )
    img = tti_client.call_tti_retry(
        text=query,
        model_name=args.tti_model,
        size=args.tti_size,
        retry=args.retry,
    )
    if img is None: img = open(args.default_img, 'rb').read()
    save_tti(hash_, img)
    return img

def get_rand_asset_kw(dir, kw, func_filter=is_pic):
    tree = list(os.walk(dir))
    fnames = [path.join(d, n) for d, _, fnames in tree for n in fnames]
    pics = [n for n in fnames if func_filter(n)]
    cand = [n for n in pics if kw in n]
    return random.choice(cand) if len(cand) else  random.choice(pics)

def tts(text, args):
    hash_ = hashlib.md5(text.encode('utf8')).hexdigest()
    cache = load_tts(hash_, '', '', '')
    if cache: return cache
    if args.tts_model == 'edgetts':
        data = edgetts_cli(
            text,
            args.edgetts_voice,
            args.edgetts_rate,
            args.edgetts_volumn,
        )
    else:
        data = indextts_tts(
            indextts_model, 
            text, 
            ref_audio=args.indextts_ref_audio,
        )
    save_tts(hash_, '', '', '', data)
    return data

def srt_time_fmt(num):
    sec = int(num) % 60
    min_ = int(num) // 60 % 60
    hr = int(num) // 3600
    msec = int(num * 1000) % 1000
    return f'{hr:02d}:{min_:02d}:{sec:02d},{msec:03d}'

# 生成字幕
def gen_srt(frames, args):
    # 提取 audios 数组中的字幕
    subs = [
        {
            'text': a['subtitle'],
            'len': a['len'],
        }
        for a in frames
    ]
    # 将每个字幕按指定长度分割
    for s in subs:
        text = s['text']
        if not text: continue
        parts = split_sentence(text, getattr(args, 'subtitle_max_len', 30))
        s['parts'] = [
            {
                'text': p,
                'len': len(p) / len(text) * s['len'],
            }
            for p in parts
        ]
    # 将分割后的字幕替换原字幕
    subs = sum([
        s.get('parts', s) for s in subs
    ], [])
    # 计算起始时间
    offset = 0
    for s in subs:
        s['start'] = offset
        offset += s['len']
    # 组装 SRT 文件
    srts = []
    for i, s in enumerate(subs):
        if not s['text']: continue
        st, ed = srt_time_fmt(s['start']), srt_time_fmt(s['start'] + s['len'])
        text = s['text']
        srts.append(f'{i+1}\n{st} --> {ed}\n{text}\n')
    srt = '\n'.join(srts)
    return srt

# 组装视频
def make_video(frames, args):
    # 合并视频
    video = cat([f['video'] for f in frames])
    # 合并片头片尾
    if args.header:
        header = open(args.header, 'rb').read()
        video = cat([header, video])
    if args.footer:
        footer = open(args.footer, 'rb').read()
        video = cat([video, footer])
    return video

def tr_tts_tti(frame, args):
    text = frame['subtitle']
    frame['audio'] = tts(text, args)
    if args.ttv:
        frame['video_noaud'] = ttv(text, args)
    else:
        frame['image'] = tti(text, args)

def tr_asm_audio_video(frame, args):
    w, h = [int(x) for x in args.size.split('x')]
    mode = args.resize_mode
    frame['len'] = audio_len(frame['audio'])
    if 'video_noaud' in frame:
        # 首先缩放画面
        frame['video_noaud'] = resize_video_noaud(frame['video_noaud'], w, h, args.fps)
        # 然后裁切或重复到指定长度
        frame['video_noaud'] = repeat_video_nsec(frame['video_noaud'], frame['len'])
    else:
        # 缩放图像尺寸
        frame['image'] = resize_img(frame['image'], w, h)
        # 静态图片转视频
        frame['video_noaud'] = img_nsec_2video(frame['image'], frame['len'], args.fps)
        # 组装音频和视频
    frame['video'] = merge_video_audio(frame['video_noaud'], frame['audio'], audio_fmt='mp3')

def autovideo(args):
    if args.debug:
        oai_logger.setLevel(logging.DEBUG)
        pb_logger.setLevel(logging.DEBUG)
        ff_logger.setLevel(logging.DEBUG)
    ext = extname(args.fname)
    if ext not in ['md', 'txt']:
        raise ValueError('文件扩展名必须是 TXT 或 MD')
    video_fname = args.fname[:-len(ext)-1] + '.' + args.format
    if path.isfile(video_fname):
        raise ValueError('该文件已生成视频')
    # 加载模型
    init_indextts()
    # 将文件内容切分成行
    cont = open(args.fname, encoding='utf8').read()
    lines = md2lines(cont)
    print(lines)
    # 使用 TTS 和 TTI 工具生成语音和图像
    frames = [
        { 'subtitle': text }
        for text in lines
    ]
    pool = ThreadPoolExecutor(args.threads)
    hdls = []
    for f in frames:
        h = pool.submit(tr_tts_tti, f, args)
        hdls.append(h)
    for h in hdls:
        h.result()
    hdls.clear()
    for f in frames:
        h = pool.submit(tr_asm_audio_video, f, args)
        hdls.append(h)
    for h in hdls:
        h.result()
    # 组装视频
    video = make_video(frames, args)
    # 添加字幕
    srt = gen_srt(frames, args)
    video = add_srt(video, srt)
    # 写文件
    print(video_fname)
    open(video_fname, 'wb').write(video)

def reg_subparser(subparsers):
    parser = subparsers.add_parser("gen", help="generate video")
    parser.add_argument("fname", help="src file name")
    parser.add_argument("-r", "--retry", type=int, default=1_000_000, help="times of retry")
    parser.add_argument("-t", "--threads", type=int, default=8, help="num of threads")
    parser.add_argument("-p", "--one-pic", help="whether to use one pic for all frames, and it's path")
    parser.add_argument("-is", "--tti-size", default='1024x1024', help="TTI size")
    parser.add_argument("-ic", "--tti-command", default='（无）', help="TTI extra command")
    parser.add_argument("-pb", "--pixabay", action="store_true", help="使用 Pixabay 图片检索替代文生图生成图片（需 -pk/--pixabay-key）")
    parser.add_argument("--ttv", action="store_true", help="是否调用文生视频而不是文生图")
    parser.set_defaults(func=autovideo)

    