import httpx
import os
import traceback
import yaml
import argparse
import copy
from os import path
import json
import random
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import functools
from .util import *
from .openai import OpenAIClient

DFT_PMT = '''
把以下内容翻译成中文并整理成一篇教程，要注意：

1.  删除一切语气词（如啊/哦/嗯），
2.  markdown格式输出。
3.  保留原文**每一句**话含义。
4.  标题配上合适的emoji
5.  核心概念用**公式**或**代码**描述。
6.  保证行文流畅，每一小节前后带有自然的过渡（例如，上一节我们介绍了xxx，本节中我们来看看yyy），特别是每个列表前要有简短的一句话介绍（例如，以下是xxx）
7.  内容尽可能直白，用大白话解释，让初学者能够看懂
8.  添加一些废话，使每一段长一点，行文更加自然
8.  开头要有概述（例如，在本节课中我们将要学习xxx），结尾要有总结（本节课中我们一起学习了yyy）
9.  标题格式为“{课程名称}：{章节编号}：{章节名称}”。
0.  标题，正文，列表，引用彼此之间隔两个换行符（\n\n）。
1.  只需要输出教程，不需要什么其他东西（例如，根据您的要求...以下是为您生成的xxx），教程包含在“[content]...[/content]”中。

[content]
{text}
[/content]
'''


def mknote_file_safe(args):
    try:
        mknote_file(args)
    except KeyboardInterrupt:
        raise
    except:
        traceback.print_exc()

def mknote_text(text, args):
    llm = OpenAIClient.from_args(args)
    # 提取并移除图片链接
    total = len(text)
    RE_PIC = r'!\[.*?\]\(.+?\)'
    ms = re.finditer(RE_PIC, text)
    pics = [
        (m.span()[0] / total, m.group())
        for m in ms
    ]
    text = re.sub(RE_PIC, '', text)
    # 调用 LLM 生成笔记
    ques = render_prompt(DFT_PMT, text=text)
    res = llm.ask_chatgpt_retry(ques, args.oai_model, args, ext_cont_block)
    # 提取代码块
    res, blocks = repl_code_block(res)
    # 还原图片链接
    lines = re.split(r'\n\n(?=\S)', res)
    total = len(lines)
    for frac, link in pics[::-1]:
        idx = int(frac * total)
        if idx == 0: idx = 1
        lines.insert(idx, link)
    res = '\n\n'.join(lines)
    # 还原代码块
    res = rec_code_block(res, blocks)
    return res

def mknote_file(args):

    if not args.fname.endswith('.md'):
        print('请提供 MD 文件!')
        return
    if args.fname.endswith('_note.md'):
        print('文件已总结')
        return
    ofname = args.fname[:-3] + '_note.md'
    if path.isfile(ofname):
        print('文件已总结')
        return

    text = open(args.fname, encoding='utf8').read()
    res = mknote_text(text, args)
    open(ofname, 'w', encoding='utf8').write(res)

def mknote(args):
    print(args)

    if path.isfile(args.fname):
        fnames = [args.fname]
    else:
        fnames = [
            path.join(args.fname, f) 
            for f in os.listdir(args.fname)
        ]


    pool = ThreadPoolExecutor(args.threads)
    hdls = []
    for f in fnames:
        args = copy.deepcopy(args)
        args.fname = f
        h = pool.submit(mknote_file_safe, args)
        hdls.append(h)
        # if len(hdls) > args.threads:
        #     for h in hdls: h.result()
        #     hdls = []

    for h in hdls: h.result()


def reg_subparser(subparsers):
    note_parser = subparsers.add_parser("md2note", help="MD 原始文本生成笔记")
    note_parser.add_argument("fname", help="文件名")
    note_parser.add_argument("-t", "--threads", type=int, default=8, help="线程数")
    note_parser.set_defaults(func=mknote)