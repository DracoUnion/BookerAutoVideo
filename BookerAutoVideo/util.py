import os
import re
import shutil
import tempfile
import uuid
import imgyaso
import cv2
import math
import numpy  as np
import json
import openai
import httpx
import sys
import subprocess  as subp
from io import BytesIO
from scipy.io import wavfile
import requests
from os import path
from typing import *
import yaml
from pydantic import BaseModel, parse_obj_as, ValidationError

DATA_DIR = path.join(tempfile.gettempdir(), 'autovideo')

IMWRITE_PNG_FLAG = [cv2.IMWRITE_PNG_COMPRESSION, 9]

DIR = path.abspath(path.dirname(__file__))
RE_MD_IMG = r'!\[.*?\]\((.*?)\)'
RE_MD_TITLE = r'^#+ (.+?)$'
RE_MD_PRE = r'```\w*[\s\S]+?```'
RE_MD_TR = r'^\|.+?\|$'
RE_MD_PREFIX = r'^\s*(\+|\-|\*|\d+\.|\>|\#+)'
RE_SENT_DELIM = r'\n|。|\?|？|;|；|:|：|!|！'
RE_MD_PIC = r'!\[[^\]]*\]\([^\)]*\)'
RE_MD_LINK = r'(?<!!)\[([^\]]*)\]\([^\)]*\)'
RE_MD_BI = r'(?<!\\)\*+'

def ensure_grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) \
           if img.ndim == 3 else img

# 英文标点转成中文
def punc_en2zh(text):
    return  (
        text.replace(',', '，')
            .replace('.', '。')
            .replace('?', '？')
            .replace('!', '！')
            .replace(';', '；')
            .replace(':', '：')
    )

# 
def add_end_punc(text):
    pass

def stylish_text(text):
    # 英文标点转成中文，并补齐末尾句号
    text = punc_en2zh(text) + '。'
    # 连续多个标点只取一个
    text = re.sub(r'[。，！？：；]{2,}', lambda m: m.group()[0], text)
    # 50~100 个字为一段
    text = re.sub(r'(.{50,100}[。，！？：；])', r'\1\n\n', text)
    # 段尾逗号变句号
    text = re.sub(r'，$', '。', text, flags=re.M)
    return text

def opti_img(img, mode, colors):
    if mode == 'quant':
        return imgyaso.pngquant_bts(img, colors)
    elif mode == 'grid':
        return imgyaso.grid_bts(ensure_grayscale(img))
    elif mode == 'trunc':
        return imgyaso.trunc_bts(ensure_grayscale(img), colors)
    elif mode == 'thres':
        return imgyaso.adathres_bts(ensure_grayscale(img))
    else:
        return img

def is_pic(fname):
    ext = [
        'jpg', 'jpeg', 'jfif', 'png', 
        'gif', 'tiff', 'webp'
    ]
    m = re.search(r'\.(\w+)$', fname.lower())
    return bool(m and m.group(1) in ext)

def is_video(fname):
    ext = [
        'mp4', 'm4v', '3gp', 'mpg', 'flv', 'f4v', 
        'swf', 'avi', 'gif', 'wmv', 'rmvb', 'mov', 
        'mts', 'm2t', 'webm', 'ogg', 'mkv', 
    ]
    m = re.search(r'\.(\w+)$', fname.lower())
    return bool(m and m.group(1) in ext)

def is_audio(fname):
    ext = [
        'mp3', 'aac', 'ape', 'flac', 'wav', 'wma', 'amr', 'mid', 'm4a',
    ]
    m = re.search(r'\.(\w+)$', fname.lower())
    return bool(m and m.group(1) in ext)

def is_video_or_audio(fname):
    return is_video(fname) or is_audio(fname)

def safe_mkdir(dir):
    try: os.mkdir(dir)
    except: pass

def safe_remove(name):
    try: os.remove(name)
    except: pass

def safe_rmdir(name):
    try: shutil.rmtree(name)
    except: pass

def load_module(fname):
    if not path.isfile(fname) or \
        not fname.endswith('.py'):
        raise FileNotFoundError('外部模块应是 *.py 文件')
    tmpdir = path.join(tempfile.gettempdir(), 'load_module')
    safe_mkdir(tmpdir)
    if tmpdir not in sys.path:
        sys.path.insert(0, tmpdir)
    mod_name = 'x' + uuid.uuid4().hex
    nfname = path.join(tmpdir, mod_name + '.py')
    shutil.copy(fname, nfname)
    mod = __import__(mod_name)
    safe_remove(nfname)
    return mod

def edgetts_cli(
    text, voice='zh-CN-XiaoyiNeural',
    rate='-10%', volume='+0%', fmt='mp3',
):
    fname = path.join(tempfile.gettempdir(), uuid.uuid4().hex + '.' + fmt)
    cmd = [
        'edge-tts', '-t', text, f'--rate={rate}',
        f'--volume={volume}',
        '-v', voice, '--write-media', fname,
    ]
    print(f'cmd: {cmd}')
    subp.Popen(cmd, shell=is_windows()).communicate()
    res = open(fname, 'rb').read()
    safe_remove(fname)
    return res


def load_indextts(model_dir):
    from indextts.infer_v2_5 import IndexTTS2
    model = IndexTTS2(cfg_path=path.join(model_dir, 'config.yaml'), model_dir=model_dir)
    return model

def indextts_tts(
    model, text, ref_audio=None, fmt='wav', lang='ZH',
):
    """使用 Index-TTS 合成语音。

    参数:
        text: 要合成的文本
        model_dir: Index-TTS 模型目录（包含 config.yaml 和模型文件）
        ref_audio: 参考音频文件路径（用于声音克隆，可选）
        fmt: 输出音频格式（wav/mp3）
        lang: 语言代码（ZH/EN等）
    """
    if not ref_audio:
        ref_audio = path.join(path.dirname(path.abspath(__file__)), 'asset', 'sample.mp3')
    fname = path.join(tempfile.gettempdir(), uuid.uuid4().hex + '.' + fmt)
    model.infer(
        spk_audio_prompt=ref_audio, 
        text=text, 
        output_path=fname, 
        lang=lang, 
        verbose=True
    )
    res = open(fname, 'rb').read()
    safe_remove(fname)
    return res

def fname_escape(name):
    return name.replace('\\', '＼') \
               .replace('/', '／') \
               .replace(':', '：') \
               .replace('*', '＊') \
               .replace('?', '？') \
               .replace('"', '＂') \
               .replace('<', '＜') \
               .replace('>', '＞') \
               .replace('|', '｜')

def load_asr(hash_):
    fname = path.join(DATA_DIR, f'asr-{hash_}.json')
    if not path.isfile(fname):
        return None
    try:
        j = json.loads(open(fname, encoding='utf8').read())
        return j
    except:
        return None

def save_asr(hash_, j):
    safe_mkdir(DATA_DIR)
    fname = path.join(DATA_DIR, f'asr-{hash_}.json')
    open(fname, 'w', encoding='utf8').write(json.dumps(j))

def load_tti(hash_):
    fname = path.join(DATA_DIR, f'tti-{hash_}.png')
    if path.isfile(fname):
        return open(fname, 'rb').read()
    else:
        return None

def load_ttv(hash_):
    fname = path.join(DATA_DIR, f'tti-{hash_}.mp4')
    if path.isfile(fname):
        return open(fname, 'rb').read()
    else:
        return None

def save_tti(hash_, data):
    safe_mkdir(DATA_DIR)
    fname = path.join(DATA_DIR, f'tti-{hash_}.png')
    open(fname, 'wb').write(data)

def save_ttv(hash_, data):
    safe_mkdir(DATA_DIR)
    fname = path.join(DATA_DIR, f'tti-{hash_}.mp4')
    open(fname, 'wb').write(data)

def load_tts(hash_, voice, volume, rate):
    fname = path.join(DATA_DIR, f'{hash_}-{voice}-{volume}-{rate}')
    if path.isfile(fname):
        return open(fname, 'rb').read()
    else:
        return None
        
def save_tts(hash_, voice, volume, rate, data):
    safe_mkdir(DATA_DIR)
    fname = path.join(DATA_DIR, f'{hash_}-{voice}-{volume}-{rate}')
    open(fname, 'wb').write(data)

def resize_img_blur(img, nw, nh, *args, **kw):
    fmt_bytes = isinstance(img, bytes)
    if fmt_bytes:
        img = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
    h, w, *_ = img.shape
    # 生成模糊背景
    x_scale = nw / w
    y_scale = nh / h
    bg_scale = max(x_scale, y_scale)
    rh, rw = math.ceil(h * bg_scale), math.ceil(w * bg_scale)
    bg = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_CUBIC)
    # 剪裁成预定大小
    cut_w = rw - nw
    cut_h = rh - nh
    bg = bg[
        cut_h // 2 : cut_h // 2 + nh,
        cut_w // 2 : cut_w // 2 + nw,
    ]
    # 模糊
    bg = cv2.blur(bg, (199, 199))
    # 生成清晰前景
    fg_scale = min(x_scale, y_scale)
    rh, rw = int(h * fg_scale), int(w * fg_scale)
    fg = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_CUBIC)
    # 将背景覆盖到前景上
    pad_w = nw - rw
    pad_h = nh - rh
    bg[
        pad_h // 2 : pad_h // 2 + rh,
        pad_w // 2 : pad_w // 2 + rw 
    ] = fg
    if fmt_bytes:
        bg = bytes(cv2.imencode('.png', bg, IMWRITE_PNG_FLAG)[1])
    return bg
    
resize_img = resize_img_blur

    
    
    
    
def get_img_size(img):
    if isinstance(img, bytes):
        img = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
    assert isinstance(img, np.ndarray) and img.ndim in [2, 3]
    return img.shape[1], img.shape[0]

def split_text_even(text, maxlen):
    textlen = len(text)
    num = math.ceil(textlen / maxlen)
    reallen = math.ceil(textlen / num)
    res = [text[i:i+reallen] for i in range(0, textlen, reallen)]
    return res
    
def split_sentence(text, limit,  delims='。，、！？；：'):
    # 按照标点分割
    re_punc = ''.join([f'\\u{ord(ch):04x}' for ch in delims])
    sentences = re.split(f'(?<=[{re_punc}])', text)
    # 将后引号与前面的标点放到一起
    for i in range(1, len(sentences)):
        if sentences[i].startswith('”'):
            sentences[i] = sentences[i][:-1]
            sentences[i-1] += '”'
    # 如果单个句子长度超限，继续分割
    sentences = sum([
        ([s] if len(s) <= limit 
        else split_text_even(s, limit))
        for s in sentences
    ], [])
    # 组装不大于长度限制的文本
    res = ['']
    for s in sentences:
        if len(res[-1]) + len(s) <= limit:
            res[-1] += s
        else:
            res.append(s)
            
    return res

def word_ngram_diff(text1, text2, n=3):
    words1 = re.findall(r'\w+|[\u4e00-\u9fff]', text1)
    words2 = re.findall(r'\w+|[\u4e00-\u9fff]', text2)
    set1 = {tuple(words1[i:i+n]) for i in range(0, len(words1) - n + 1)}
    set2 = {tuple(words2[i:i+n]) for i in range(0, len(words2) - n + 1)}
    return 1 - len(set1 & set2) / (len(set1 | set2) + 1e-8)



def gen_mono_color(w, h, bgr):
    assert len(bgr) == 3
    img = np.zeros([h, w, 3])
    img[:, :] = bgr
    img = cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1]
    return bytes(img)
    
def md2lines(cont):
    # 去掉代码块
    cont = re.sub(RE_MD_PRE, '', cont)
    # 去掉表格
    cont = re.sub(RE_MD_TR, '', cont, flags=re.M)
    # 去掉各种格式
    cont = re.sub(RE_MD_PREFIX, '', cont, flags=re.M)
    cont = re.sub(RE_MD_BI, '', cont, flags=re.M)
    # 去掉图片和链接
    cont = re.sub(RE_MD_PIC, '', cont, flags=re.M)
    cont = re.sub(RE_MD_LINK, r'\1', cont, flags=re.M)
    # 英文标点转中文
    # cont = punc_en2zh(cont)
    # 切分
    # lines = re.split(RE_SENT_DELIM, cont)
    lines = cont.split('\n')
    lines = [l.strip() for l in lines]
    lines = [l for l in lines if l]

    # 补充末尾标点
    for i, l in enumerate(lines):
        if not re.search(r'[。，：；！？]$', l):
            lines[i] =  l + '。'
    # 合并较短的段落
    for i in range(1, len(lines)):
        if len(lines[i - 1]) < 100:
            lines[i] = lines[i - 1] + lines[i]
            lines[i - 1] = ''
    lines = [l for l in lines if l]

    return lines

def extname(fname):
    m = re.search(r'\.(\w+)$', fname.lower())
    return m.group(1) if m else ''

RE_SRT = r'''
    ^(\d+)\n
    ^(\d+:\d+:\d+.\d+)\x20+\-+>\x20+(\d+:\d+:\d+.\d+)\n
    ^(.+)\n
'''

def parse_srt(srt):
    ms = re.findall(RE_SRT, srt, flags=re.M | re.VERBOSE)
    frames = []
    for m in ms:
        f = {
            'idx': int(m[0]),
            'start': hhmmss2time(m[1]),
            'end': hhmmss2time(m[2]),
            'text': m[3],
        }
        f['time'] = f['start']
        frames.append(f)
    return frames

def hhmmss2time(text):
    hhmmmss, ms = text.split('.')
    h, m, s = hhmmmss.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 10000

def _to_serializable(obj):
    """将对象（含 pydantic 模型/嵌套列表）递归转换为可 JSON/YAML 序列化的数据。"""
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if isinstance(obj, list):
        return [_to_serializable(it) for it in obj]
    return obj

def json_dump_model(obj) -> str:
    """将对象（含 pydantic 模型/列表/嵌套列表）序列化为 JSON 字符串。"""
    return json.dumps(_to_serializable(obj), ensure_ascii=False)

def json_load_model(text: str, model: Type[BaseModel]):
    """将 JSON 文本解析为指定 pydantic 模型。"""
    try:
        return parse_obj_as(model, json.loads(text))
    except json.JSONDecodeError:
        return None
    except ValidationError:
        return None

def write_text(fname: str, text: str, append: bool = False) -> None:
    """将 text 以 UTF-8 写入 fname（自动创建父目录）。"""
    os.makedirs(path.dirname(fname), exist_ok=True)
    open(fname, 'a' if append else 'w', encoding='utf8').write(text)

def read_text(fname: str) -> str:
    """以 UTF-8 读取 fname 的文本内容。"""
    return open(fname, encoding='utf8').read()

def write_yaml_model(fname: str, obj: Any) -> None:
    """将对象（含 pydantic 模型/列表/嵌套列表）以 YAML 形式写入 fname。"""
    obj = _to_serializable(obj)
    os.makedirs(path.dirname(fname), exist_ok=True)
    with open(fname, 'w', encoding='utf8') as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)

def read_yaml_model(fname: str, model: Optional[Type[BaseModel]]):
    """从 fname 读取 YAML 并解析为指定 pydantic 模型；文件缺失或损坏时返回 None。"""
    if not path.isfile(fname) or not path.getsize(fname):
        return None
    try:
        data = yaml.safe_load(open(fname, encoding='utf8').read())
        return parse_obj_as(model, data) if model else data
    except yaml.error.YAMLError:
        return None
    except ValidationError:
        return None

def render_prompt(pmt: str, **kw) -> str:
    """将提示词模板中的 {key} 占位符替换为 kw[key]。"""
    return re.sub(r"{(\w+)}", lambda g: kw.get(g.group(1), g.group(0)), pmt)

ext_code_block = lambda s: re.search(r'```\w*([\s\S]+)```', s).group(1)
ext_cont_block = lambda s: re.search(r'\[content\]([\s\S]+)\[/content\]', s).group(1)


def repl_code_block(md: str) -> Tuple[str, List[str]]:
    blocks = []
    def repl_func(g):
        s = g.group()
        tk = f'[PRE{len(blocks)}]'
        blocks.append(s)
        return tk
    CODE_BLOCK_RE = r'''
        # 代码块
        ```[\s\S]+?```
        |
        # 图片
        !\[.*?\]\(.+?\)
        |
        # 公式块
        \$\$[\s\S]+?\$\$
    '''
    md = re.sub(CODE_BLOCK_RE, repl_func, md, flags=re.VERBOSE)
    return md, blocks


def rec_code_block(md: str, blocks: List[str]) -> str:
    for i, b in enumerate(blocks):
        md = md.replace(f'[PRE{i}]', b)
    return md

def is_windows():
    return sys.platform == 'win32'


# ── 文生图/图生图 尺寸换算 + 后端分发（--tti-type） ──────────────────────
# 两个客户端的"尺寸"入参不同：OpenAIClient 用 size(WxH)；SeedanceClient 用 宽高比+档位。
# 用统一的一张表（见 seedance._IMAGE_SIZE_TABLE）提供两个方向换算，供按 --tti-type 分发。

def size_to_ratio_resolution(size, default_res='2k'):
    """'WxH' 像素串 → (宽高比, 分辨率档位)。无法解析时回退 ('16:9', norm(default_res))。"""
    from .seedance import _size_to_ratio_res
    return _size_to_ratio_res(size, default_res)


def ratio_resolution_to_size(ratio, resolution='1080p'):
    """(宽高比, 分辨率档位) → 'WxH'。未知宽高比回退该档 16:9。"""
    from .seedance import _ratio_res_to_size
    return _ratio_res_to_size(ratio, resolution)


def create_tti_client(args):
    """按 --tti-type（默认 env TTI_API_TYPE）选 TTI/ITI 后端，返回统一接口的客户端。

    - 'seedance'：SeedanceClient（方舟 Seedream）；调用方的 size(WxH) 经
      size_to_ratio_resolution 换算成 宽高比/档位 后再调 SeedanceClient。
    - 'minimax'：MinimaxClient（MiniMax H3-Image，/api/minimax/v2 异步生图），
      size(WxH) 直传；参考图 bytes/本地文件在客户端内转 data URI。
    - 其它（默认）：OpenAIClient（OpenAI 兼容 /images 接口），size 直传。
    返回的客户端都提供 call_tti_retry / call_iti_retry（size 版，与 OpenAIClient 同签名）。
    """
    tti_type = (getattr(args, 'tti_type', 'openai') or 'openai').lower()
    if tti_type == 'seedance':
        from .seedance import SeedanceClient, DEFAULT_BASE_URL
        key = (getattr(args, 'ttv_key', None)
               or os.environ.get('SEEDANCE_API_KEY')
               or getattr(args, 'tti_key', None))
        host = (getattr(args, 'ttv_host', None)
                or os.environ.get('SEEDANCE_BASE_URL')
                or getattr(args, 'tti_host', None)
                or DEFAULT_BASE_URL)
        model = (getattr(args, 'ttv_model', None)
                 or getattr(args, 'tti_model', None) or 'seedance-2.0')
        return _SeedanceTTIAdapter(SeedanceClient(api_key=key, base_url=host, model=model))
    if tti_type == 'minimax':
        from .minimax import MinimaxClient, DEFAULT_BASE_URL
        key = getattr(args, 'tti_key', None)
        host = getattr(args, 'tti_host', None) or DEFAULT_BASE_URL
        model = getattr(args, 'tti_model', None) or 'MiniMax-H3-Image'
        return MinimaxClient(api_key=key, base_url=host, model=model)
    from .openai import OpenAIClient
    return OpenAIClient(api_key=getattr(args, 'tti_key', None),
                        base_url=getattr(args, 'tti_host', None))


class _SeedanceTTIAdapter:
    """把 SeedanceClient 包装成 OpenAI 式 size 接口：size(WxH) 经 size_to_ratio_resolution
    转 宽高比/档位 后再调用；ref_imgs 走方舟 image 字段。"""

    def __init__(self, client):
        self._c = client

    def call_tti_retry(self, text, model_name=None, size=None, retry=10, nothrow=True):
        ratio, res = size_to_ratio_resolution(size)
        return self._c.call_tti_retry(text, model_name, ratio=ratio, resolution=res,
                                      retry=retry, nothrow=nothrow)

    def call_iti_retry(self, text, model_name=None, ref_imgs=None, size=None,
                       retry=10, nothrow=True):
        ratio, res = size_to_ratio_resolution(size)
        return self._c.call_iti_retry(text, model_name, ref_imgs, ratio=ratio, resolution=res,
                                      retry=retry, nothrow=nothrow)


def create_ttv_client(args):
    """按 --ttv-type（默认 env TTV_API_TYPE，缺省 'seedance'）选 TTV（图生视频）后端。

    - 'minimax'：MinimaxClient（metaso 原生 H3 视频协议 /video_generation +
      /query/video_generation/{id}，参考音频 data URI 可用）；base 复用 TTI
      （minimax 原生根）地址，未设时回退 -vh/--ttv-host，再缺省 metaso 根。
    - 其它（默认 'seedance'）：SeedanceClient（Ark 兼容协议），等价
      seedance.create_client_from_args。
    返回的客户端都提供 call_ttv_retry（一步式图生视频，dest_path 给出时返回
    本地路径）与 create_video_task/wait_video_task/download_video（可续跑）。
    """
    ttv_type = (getattr(args, 'ttv_type', 'seedance') or 'seedance').lower()
    if ttv_type == 'minimax':
        from .minimax import MinimaxClient, DEFAULT_BASE_URL
        key = (getattr(args, 'ttv_key', None)
               or getattr(args, 'tti_key', None)
               or os.environ.get('SEEDANCE_API_KEY'))
        host = (getattr(args, 'tti_host', None)
                or getattr(args, 'ttv_host', None)
                or DEFAULT_BASE_URL)
        model = getattr(args, 'ttv_model', None) or 'MiniMax-H3'
        return MinimaxClient(api_key=key, base_url=host, model=model)
    from .seedance import create_client_from_args
    return create_client_from_args(args)
