import math
from os import path
import re
import subprocess  as subp
import tempfile
import uuid
import os
from io import BytesIO
from scipy.io import wavfile
import shutil
import cv2
import numpy as np
from .util import is_windows, safe_remove, get_img_size, resize_img_blur
import logging

logger = logging.getLogger(__name__)

def _safe_mkdir(dir):
    try: os.mkdir(dir)
    except: pass

def exec_cmd(cmd, **kw):
    print(f'cmd: {cmd}')
    debug = logger.level == logging.DEBUG
    output_kw = dict(stdout=None, stderr=None) \
        if debug else dict(stdout=subp.PIPE, stderr=subp.PIPE)
    subp.run(cmd, shell=is_windows(), stdin=subp.PIPE, **output_kw, **kw)
    

def _safe_remove(name):
    try: os.remove(name)
    except: pass

def _safe_rmdir(name):
    try: shutil.rmtree(name)
    except: pass


def conv_fmt(video, from_, to):
    prefix = uuid.uuid4().hex
    from_fname = path.join(tempfile.gettempdir(), f'{prefix}.{from_}')
    to_fname = path.join(tempfile.gettempdir(), f'{prefix}.{to}')
    open(from_fname, 'wb').write(video)
    cmd = ['ffmpeg', '-i', from_fname, '-c', 'copy', to_fname, '-y']
    exec_cmd(cmd)
    res = open(to_fname, 'rb').read()
    _safe_remove(from_fname)
    _safe_remove(to_fname)
    return res


def cat(videos, fmt='mp4'):
    tmpdir = path.join(tempfile.gettempdir(), uuid.uuid4().hex)
    _safe_mkdir(tmpdir)
    for i, video in enumerate(videos):
        fname = path.join(tmpdir, f'{i}.{fmt}')
        open(fname, 'wb').write(video)
    video_fnames = [
        'file ' + path.join(tmpdir, f'{i}.{fmt}').replace('\\', '\\\\')
        for i in range(len(videos))
    ]
    video_li_fname = path.join(tmpdir, f'list.txt') 
    open(video_li_fname, 'w', encoding='utf8').write('\n'.join(video_fnames))
    ofname = path.join(tmpdir, f'res.{fmt}')
    cmd = [
        'ffmpeg', '-f', 'concat', '-safe', '0',
        '-i', video_li_fname, '-c', 'copy', ofname, '-y',
    ]
    exec_cmd(cmd)
    res = open(ofname, 'rb').read()
    _safe_rmdir(tmpdir)
    return res


def cut_audio(src, dst, seconds):
    """把 src 音频裁到前 seconds 秒，写到 dst（用于音色参考：网关要求参考音频 2–15s）。"""
    cmd = ['ffmpeg', '-i', src, '-t', str(seconds), dst, '-y']
    exec_cmd(cmd)
    return dst


def add_srt(video, srt, fontname='黑体', video_fmt='mp4', font_size=None):
    tmpdir = path.join(tempfile.gettempdir(), uuid.uuid4().hex)
    _safe_mkdir(tmpdir)
    vfname = path.join(tmpdir, f'video.{video_fmt}')
    open(vfname, 'wb').write(video)
    sfname = path.join(tmpdir, f'subtitle.srt')
    open(sfname, 'w', encoding='utf8').write(srt)
    res_fname = path.join(tmpdir, f'merged.{video_fmt}')
    style = f'FontName={fontname}'
    if font_size is not None:
        style += f',FontSize={font_size}'
    cmd = [
        'ffmpeg', '-i', f'video.{video_fmt}',
        '-vf', f"subtitles=subtitle.srt:force_style='{style}'",
        res_fname, '-y',
    ]
    '''
    cmd = [
        'ffmpeg', '-i', vfname, '-i', sfname, 
        '-c', 'copy', res_fname, '-y',
    ]
    if video_fmt == 'mp4': cmd += ['-c:s', 'mov_text']
    '''
    exec_cmd(cmd, cwd=tmpdir)
    res = open(res_fname, 'rb').read()
    _safe_rmdir(tmpdir)
    return res

def ext_video_audio(video, video_fmt='mp4', audio_fmt='mp3'):
    tmpdir = path.join(tempfile.gettempdir(), uuid.uuid4().hex)
    _safe_mkdir(tmpdir)
    vfname = path.join(tmpdir, f'video.{video_fmt}')
    open(vfname, 'wb').write(video)
    afname = path.join(tmpdir, f'video.{audio_fmt}')
    cmd = ['ffmpeg', '-i', vfname, '-acodec', 'copy', '-vn', afname, '-y']
    exec_cmd(cmd)
    res = open(afname, 'rb').read()
    _safe_rmdir(tmpdir)
    return res

def merge_video_audio(video, audio, video_fmt='mp4', audio_fmt='mp4'):
    tmpdir = path.join(tempfile.gettempdir(), uuid.uuid4().hex)
    _safe_mkdir(tmpdir)
    vfname = path.join(tmpdir, f'video.{video_fmt}')
    v0fname = path.join(tmpdir, f'video0.{video_fmt}')
    open(vfname, 'wb').write(video)
    afname = path.join(tmpdir, f'audio.{audio_fmt}')
    a0fname = path.join(tmpdir, f'audio0.{audio_fmt}')
    open(afname, 'wb').write(audio)
    res_fname = path.join(tmpdir, f'merged.{video_fmt}')
    cmds = [
        ['ffmpeg', '-i', vfname, '-vcodec', 'copy', '-an', v0fname, '-y'],
        ['ffmpeg', '-i', afname, '-acodec', 'copy', '-vn', a0fname, '-y'],
        ['ffmpeg', '-i', a0fname, '-i', v0fname, '-c', 'copy', res_fname, '-y'],
    ]
    for cmd in cmds:
            exec_cmd(cmd)
    res = open(res_fname, 'rb').read()
    _safe_rmdir(tmpdir)
    return res


def get_info_fname(fname):
    cmd = ['ffmpeg', '-i', fname]
    r = subp.Popen(
            cmd, stdin=subp.PIPE,
            stdout=subp.PIPE, 
            stderr=subp.PIPE, shell=is_windows()
    ).communicate()
    text = r[1].decode('utf8')
    res = {}
    m = re.search(r'Duration:\x20(\d+):(\d+):(\d+)(.\d+)', text)
    if m:
        hr = int(m.group(1))
        min_ = int(m.group(2))
        sec = int(m.group(3))
        ms = float(m.group(4))
        res['duration'] = hr * 3600 + min_ * 60 + sec + ms
    m = re.search(r'(\d+)\x20fps', text)
    if m:
        res['fps'] = int(m.group(1))
    m = re.search(r'(\d+)\x20Hz', text)
    if m:
        res['sr'] = int(m.group(1))
    return res

def get_info(video, fmt='mp4'):
    if isinstance(video, bytes):
        fname = path.join(tempfile.gettempdir(), uuid.uuid4().hex + '.' + fmt)
        open(fname, 'wb').write(video)
    else:
        fname = video
    info = get_info_fname(fname)
    
    if isinstance(video, bytes):
        _safe_remove(fname)
    return info
    


def repeat_video_nsec(video, total):
    nsec = get_info(video)['duration']
    if total == nsec:
        return video
    elif total < nsec:
        return slice_video_noaud(video, total)
    # 先确定最多能容纳多少个完整片段
    nrepeat = int(total // nsec)
    # 再把总时长平均分摊到每个片段中，计算新的片段时长
    new_len = total / nrepeat
    # 计算变速因子
    multi = nsec / new_len
    # 视频变速
    one_video = speedup_video_noaud(video, multi)
    # 拼接视频
    return cat([one_video] * nrepeat)

    
def get_video_imgs(video, fps=0):
    if isinstance(video, bytes):
        fname = path.join(tempfile.gettempdir(), uuid.uuid4().hex + '.mp4')
        open(fname, 'wb').write(video)
    else:
        fname = video
    
    info = get_info(fname)
    fps = fps or info['fps']
    
    cap = cv2.VideoCapture(fname) 
    if not cap.isOpened():
        raise Exception(f'无法打开文件 {fname}')
    tm = 0
    total = info['duration']
    imgs = []
    while tm < total:
        cap.set(cv2.CAP_PROP_POS_MSEC, tm * 1000)
        succ, img = cap.read()
        if not succ: break
        imgs.append(img)
        tm += 1 / fps
    
    cap.release()
    if isinstance(video, bytes):
        safe_remove(fname)
    return imgs, fps


def resize_video_noaud(video, nw, nh, fps=0):
    imgs, fps = get_video_imgs(video, fps)
    imgs = [resize_img_blur(img, nw, nh) for img in imgs]
    video = imgs2video(imgs, fps)
    return video


def imgs2video(imgs, fps=30):
    ofname = path.join(tempfile.gettempdir(), uuid.uuid4().hex + '.mp4')
    fmt = cv2.VideoWriter_fourcc('M', 'P', '4', 'V')
    w, h = get_img_size(imgs[0])
    vid = cv2.VideoWriter(ofname, fmt, fps, [w, h])
    for img in imgs:
        if isinstance(img, bytes):
            img = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
        vid.write(img)
    vid.release()
    res = open(ofname, 'rb').read()
    safe_remove(ofname)
    return res
 
 
def img_nsec_2video(img, nsec, fps=30):
    count = math.ceil(fps * nsec)
    imgs = [img] * count
    return imgs2video(imgs, fps)
   
def imgs_nsecs_2video(imgs, nsecs, fps=30):
    if isinstance(nsecs, int):
        nsecs = [nsecs] * len(imgs)
    assert len(imgs) == len(nsecs)
    counts = [math.ceil(fps * nsec) for nsec in nsecs]
    imgs = sum([[img] * count for img, count in zip(imgs, counts)])
    return imgs2video(imgs, fps)

def speedup_video_noaud(video, multi, fps=0):
    imgs, fps = get_video_imgs(video, fps)
    imgs = [imgs[int(i)] for i in np.arange(0, len(imgs), multi)]
    video = imgs2video(imgs, fps)
    return video
    
def slice_video_noaud(video, nsec, fps=0):
    imgs, fps = get_video_imgs(video, fps)
    count = nsec * fps
    video = imgs2video(imgs[:count], fps)



def gen_blank_audio(nsec, sr=22050, fmt='wav'):
    audio = np.zeros(int(nsec * sr), dtype=np.uint8)
    bio = BytesIO()
    wavfile.write(bio, sr, audio)
    audio = bio.getvalue()
    if fmt != 'wav':
        audio = conv_fmt(audio, 'wav', fmt)
    return audio

def audio_len(data):
    return get_info(data)['duration']