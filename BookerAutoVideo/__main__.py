import argparse
import os
import sys
import logging
import math
import warnings
from . import __version__, ext_ppt, md2note, video2note
from . import autovideo, imgsim, clip, split, remotion, sv2api, comic_drama, digiman, tuiwen, re, copy

warnings.filterwarnings("ignore")



def setup_debug_logging(args):
    """若 args.debug (--debug/-D) 开启，把所有 BookerAutoVideo 子模块的 logger 调至 DEBUG 级别，
    并在根日志器上挂一个 stderr 处理器，以便调试输出可见。"""
    if not getattr(args, "debug", False):
        return

    import logging

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter("%(name)s:%(levelname)s: %(message)s"))
        root.addHandler(handler)

    prefix = "BookerAutoVideo."
    for name, logger in logging.Logger.manager.loggerDict.items():
        if isinstance(logger, logging.Logger) and name.startswith(prefix):
            logger.setLevel(logging.DEBUG)
    logging.getLogger("BookerAutoVideo").setLevel(logging.DEBUG)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    openai_key = os.environ.get('OPENAI_API_KEY')
    openai_url = os.environ.get('OPENAI_BASE_URL')
    openai_model = os.environ.get('OPENAI_CHAT_MODEL', 'gpt-3.5-turbo')
    openai_vmodel = os.environ.get('OPENAI_VIS_MODEL', '')
    tti_key = os.environ.get('TTI_API_KEY')
    tti_url = os.environ.get('TTI_BASE_URL')
    tti_model = os.environ.get('TTI_MODEL', '')
    tti_type = os.environ.get('TTI_API_TYPE', 'openai')
    seed_key = os.environ.get('TTV_API_KEY')
    seed_url = os.environ.get('TTV_BASE_URL')
    seed_model = os.environ.get('TTV_MODEL', '')
    ttv_type = os.environ.get('TTV_API_TYPE', 'seedance')
    sv_model_path = os.environ.get('SENCEVOICE_MODEL_PATH')
    pixabay_key = os.environ.get('PIXABAY_API_KEY')

    parser = argparse.ArgumentParser(prog="BookerAutoVideo", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--version", action="version", version=f"PYBP version: {__version__}")
    parser.add_argument("-om", "--oai-model", default=openai_model, help="OpenAI 模型名称（默认环境变量 OPENAI_CHAT_MODEL）")
    parser.add_argument("-ok", "--oai-key", default=openai_key, help="OpenAI API Key（默认环境变量 OPENAI_API_KEY）")
    parser.add_argument("-oh", "--oai-host", default=openai_url, help="OpenAI API 地址（默认环境变量 OPENAI_BASE_URL）")
    parser.add_argument("-ov", "--oai-vmodel", default=openai_vmodel, help="OpenAI 视觉模型名称（默认环境变量 OPENAI_VIS_MODEL）")
    parser.add_argument("-ik", "--tti-key", default=tti_key, help="TTI API Key（默认环境变量 TTI_API_KEY）")
    parser.add_argument("-ih", "--tti-host", default=tti_url, help="TTI API 地址（默认环境变量 TTI_BASE_URL）")
    parser.add_argument("-im", "--tti-model", default=tti_model, help="文生图模型名称（默认环境变量 TTI_MODEL）")
    parser.add_argument("-ip", "--tti-type", default=tti_type,
                        help="文生图/图生图后端：seedance（方舟 Seedream）、minimax（MiniMax H3-Image）或 openai（默认；默认取环境变量 TTI_API_TYPE）")
    parser.add_argument('-vk', '--ttv-key', default=seed_key, help='TTV API Key（默认环境变量 TTV_API_KEY）')
    parser.add_argument('-vh', '--ttv-host', default=seed_url, help='TTV Base URL（默认环境变量 TTV_BASE_URL）')
    parser.add_argument('-vm', '--ttv-model', default=seed_model, help='图生视频模型名（默认环境变量 TTV_MODEL）')
    parser.add_argument('-vp', '--ttv-type', default=ttv_type,
                        help='图生视频后端：minimax（MiniMax H3 原生）或 seedance（Ark 兼容，默认；默认取环境变量 TTV_API_TYPE）')
    parser.add_argument('-pk', '--pixabay-key', default=pixabay_key, help='Pixabay API Key（默认环境变量 PIXABAY_API_KEY）')
    parser.add_argument('-sv', '--sencevoice', default=sv_model_path, help='SenceVoice 模型路径')
    # Index-TTS 全局参数
    parser.add_argument("--tts-model", default='edgetts', choices=['edgetts', 'indextts'], help='TTS 模型')
    parser.add_argument("-it", "--indextts", default=os.environ.get('INDEXTTS_MODEL_PATH', ''), help='Index-TTS 模型目录（包含 config.yaml 等模型文件）')
    parser.add_argument("-ra", "--indextts-ref-audio", default='', help='Index-TTS 参考音频路径（用于声音克隆，可选）')
    parser.add_argument("--edgetts-voice", default='zh-CN-XiaoyiNeural', help='edge-tts 说话人')
    parser.add_argument("--edgetts-rate", default='+10%', help='edge-tts 语速')
    parser.add_argument("--edgetts-volume", default='+0%', help='edge-tts 音量')
    # 视频输出全局参数
    parser.add_argument("--format", default='mp4', help='输出视频格式（默认 mp4）')
    parser.add_argument("--font", default='kaiti.ttf', help='字体文件名（默认 kaiti.ttf）')
    parser.add_argument("--bgm", default='', help='背景音乐文件路径')
    parser.add_argument("--bg-img", default='', help='背景图片文件路径')
    parser.add_argument("--size", default='1920x1080', help='视频尺寸 WxH（默认 1920x1080）')
    parser.add_argument("--fps", type=int, default=30, help='视频帧率（默认 30）')
    parser.add_argument("--sr", type=int, default=22050, help='音频采样率（默认 22050）')
    parser.add_argument("--padding", type=int, default=0, help='视频边距（默认 0）')
    parser.add_argument("--header", default='', help='片头视频文件路径')
    parser.add_argument("--footer", default='', help='片尾视频文件路径')
    parser.add_argument("--external", default='', help='外部素材文件路径')
    parser.add_argument("--resize-mode", default='wrap', help='缩放模式（默认 wrap）')
    parser.add_argument("--subtitle-max-len", type=int, default=30, help='单条字幕最大字数（默认 30）')
    parser.add_argument("--asset-dir", default=None, help='素材目录路径')
    parser.add_argument("--default-img", default=None, help='默认占位图片路径')
    parser.add_argument("-r", "--retry", type=int, default=1_000_000, help="重试次数")
    parser.add_argument("-tm", "--temp", type=float, default=1, help="温度")
    parser.add_argument("-tp", "--top-p", type=float, help="top-p")
    parser.add_argument("-fp", "--frequency-penalty", type=float, help="频率惩罚")
    parser.add_argument("-pp", "--presence-penalty", type=float, help="存在惩罚")
    parser.add_argument("-mt", "--max-tokens", type=int, default=None, help="最大 token 数")
    parser.add_argument("--emb", default=os.environ.get('EMB_MODEL_PATH', 'moka-ai/m3e-base'), help="Embedding 模型路径")
    parser.add_argument("-ua", "--user-agent", default='claude-cli/2.1.41 (external, cli)', help="HTTP User-Agent 请求头")
    parser.add_argument("-ST", "--no-stream", action='store_true' , help="关闭流式输出模式")
    parser.add_argument("-eb", "--extra-body", help="额外请求体")
    parser.add_argument("-ct", "--conn-timeout", type=int, default=60, help="连接超时秒数")
    parser.add_argument("-rt", "--read-timeout", type=int, default=120, help="读取超时秒数")
    parser.add_argument("-rr", "--repetition-regex", default='', help="重复检测正则")
    parser.add_argument("-TN", "--no-think", action='store_true', help="关闭思考模式")
    parser.add_argument("-D", "--debug", action='store_true', help="调试模式")
    parser.set_defaults(func=lambda x: parser.print_help())
    subparsers = parser.add_subparsers()

    autovideo.reg_subparser(subparsers)
    video2note.reg_subparser(subparsers)
    ext_ppt.reg_subparser(subparsers)
    imgsim.reg_subparser(subparsers)
    clip.reg_subparser(subparsers)
    split.reg_subparser(subparsers)
    remotion.reg_subparser(subparsers)
    sv2api.reg_subparser(subparsers)
    comic_drama.reg_subparser(subparsers)
    md2note.reg_subparser(subparsers)
    digiman.reg_subparser(subparsers)
    tuiwen.reg_subparser(subparsers)
    re.reg_subparser(subparsers)
    copy.reg_subparser(subparsers)


    args = parser.parse_args()
    setup_debug_logging(args)
    args.func(args)
    
if __name__ == '__main__': main()