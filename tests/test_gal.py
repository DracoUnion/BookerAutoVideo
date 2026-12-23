# -*- coding: utf-8 -*-
"""`gal` 子命令（小说→Galgame 六阶段管线）的 LLM-free 测试。

覆盖：选章规格解析、确定性切章（txt/epub）、圣经/剧本校验器、确定性渲染
（Story-to-game 兼容剧本 + 单文件 HTML + Ren'Py 工程 + 出图任务）、检查点
可恢复，以及（有 node 时）内嵌 JS 运行时的完整游玩冒烟。
不依赖在线 LLM：profile/script 两个 LLM 方法被桩替换。
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from os import path
from types import SimpleNamespace

import pytest

from BookerNovelTool.gal import GalOrchestrator, parse_chapter_spec
from BookerNovelTool.gal_agent import GalAgent
from BookerNovelTool.gal_html import build_story, render_html, validate_story
from BookerNovelTool.gal_models import (
    CharCard, Choice, ChoiceChanges, EndingSpec, GalChapter, GameMeta,
    IngestManifest, Node, ProfileBundle, SceneCard, Segment,
)
from BookerNovelTool.util import read_text


# ── 测试基础设施 ─────────────────────────────────────────


def make_args(novel, output, **over):
    """构造满足编排器 + agent 的全部命令行参数字段。"""
    d = dict(
        model='test-model', key=None, host=None, user_agent='test',
        no_stream=True, read_timeout=5, conn_timeout=5, repetition_regex='',
        no_think=True, retry=1, temp=0.0, top_p=None, frequency_penalty=None,
        presence_penalty=None, max_tokens=None, extra_body=None,
        novel=novel, output=output, title=None, chapters=None,
        format='both', up_to='images', force=False,
        val_name=None, style=None, allow_branch=True,
        tti_key=None, tti_host=None, tti_model=None,
    )
    d.update(over)
    return SimpleNamespace(**d)


@pytest.fixture(autouse=True)
def _no_env_tti_key(monkeypatch):
    """避免单测意外沿用宿主环境 TTI_API_KEY 真调远端出图接口。"""
    monkeypatch.delenv('TTI_API_KEY', raising=False)


def make_orch(novel, output, **over):
    o = GalOrchestrator(make_args(novel, output, **over))
    return o


class StubGalAgent:
    """桩 agent：返回与校验器/渲染器一致的最小合法 Profile/GalChapter。"""

    def __init__(self):
        self.script_calls = []

    def profile(self, title, digest, chapters_text, val_name, style,
                episode_count, **_):
        return ProfileBundle(
            meta=GameMeta(title='测试视觉小说', author='原作者',
                          description='一段测试剧情。',
                          variable_name='心象', initial_variable=50,
                          cover_label='TEST / 01', cover_tagline='测试'),
            characters=[
                CharCard(id='li_ming', name='李明', role='主角',
                         appearance='白衣少年，黑短发'),
                CharCard(id='zhang_san', name='张三', role='配角',
                         appearance='黑衣老者'),
            ],
            scenes=[
                SceneCard(id='street', name='街道', scene_type='major',
                          description='路灯昏暗的长街'),
                SceneCard(id='home', name='老宅', scene_type='major',
                          description='木门半掩的老宅'),
                SceneCard(id='alley', name='巷尾', scene_type='transient',
                          description='狭窄的巷尾'),
            ],
            tone='平静克制，第二人称旁白',
            style_anchor='浮世绘水彩',
        )

    def script(self, profile, chapter_no, chapter_text, previous_tail,
               episode_count, allow_branch, **_):
        self.script_calls.append(chapter_no)
        if chapter_no < episode_count:
            return GalChapter(
                chapter_no=chapter_no, title=f'第{chapter_no}章 出发',
                nodes=[
                    Node(id='s01', scene='street',
                         segments=[Segment(text='夜色里，你站在街口。')],
                         choices=[Choice(
                             text='转身回家', next='s02',
                             changes=ChoiceChanges(
                                 val=5, important_flag='went_home｜回家'))]),
                    Node(id='s02', scene='home',
                         segments=[Segment(speaker='李明', text='你回来了。'),
                                  Segment(text='灯还亮着。')]),
                ])
        return GalChapter(
            chapter_no=chapter_no, title=f'第{chapter_no}章 终局',
            nodes=[
                Node(id='s01', scene='street',
                     segments=[Segment(text='最后一夜。')],
                     choices=[Choice(text='告别', next='e1'),
                              Choice(text='同行', next='e2',
                                     condition='default')]),
                Node(id='e1', is_ending=True,
                     ending=EndingSpec(title='结局：别过',
                                      ending_type='NORMAL ENDING',
                                      description='两人在街口道别。',
                                      closing='风没有回头。')),
                Node(id='e2', is_ending=True,
                     ending=EndingSpec(title='结局：同行',
                                      ending_type='TRUE ENDING',
                                      description='你们结伴上路。',
                                      closing='路还长。',
                                      achievement='ach_together')),
            ])


def make_novel_txt(tmp: str, n_ch: int = 2) -> str:
    """生成 n_ch 章的测试 txt（每章 > 100 字，触发默认选章）。"""
    p = path.join(tmp, f'test_novel_{n_ch}.txt')
    parts = []
    for i in range(1, n_ch + 1):
        body = ('这是第{}章的正文内容。'.format(i)) * 15
        parts.append(f'第{i}章 第{i}个章节标题\n\n{body}')
    write = path.join(tmp, 'novel.txt')
    open(write, 'w', encoding='utf8').write('\n\n'.join(parts))
    return write


def run_pipeline(tmp: str, n_ch: int = 2, **over):
    """stub agent 跑完整六阶段，返回 (orch, novel_path, out_dir)。"""
    novel = make_novel_txt(tmp, n_ch)
    out = path.join(tmp, 'out')
    o = make_orch(novel, out, **over)
    o.agent = StubGalAgent()
    o.run()
    return o, novel, out


# ── 选章规格解析 ─────────────────────────────────────────


def test_parse_chapter_spec():
    assert parse_chapter_spec('2-5,7', 10) == [2, 3, 4, 5, 7]
    assert parse_chapter_spec('3,3,1', 10) == [1, 3]          # 去重升序
    assert parse_chapter_spec('9-12', 10) == [9, 10]          # 越界截断
    assert parse_chapter_spec('', 10) == []
    assert parse_chapter_spec('0,-1', 10) == []


# ── 确定性切章（ingest）──────────────────────────────────


def test_ingest_txt(tmp_path):
    tmp = str(tmp_path)
    o, novel, out = run_pipeline(tmp, 2)
    man = json.loads(read_text(path.join(out, 'source/manifest.json')))
    assert man['source_kind'] == 'txt'
    assert man['chapter_count'] == 2
    assert man['selected'] == [1, 2]
    assert os.path.isfile(path.join(out, 'source/chapters/ch001.txt'))
    assert os.path.isfile(path.join(out, 'source/chapters/ch002.txt'))


def test_ingest_epub(tmp_path):
    """epub 走 extract_text_from_epub 切章。"""
    tmp = str(tmp_path)
    try:
        from ebooklib import epub
    except ImportError:
        pytest.skip('ebooklib 不可用')
    book = epub.EpubBook()
    book.set_identifier('gal01')
    book.set_title('测试书')
    book.set_language('zh')
    c1 = epub.EpubHtml(title='第一章', file_name='c1.xhtml', lang='zh')
    c1.content = ('<html><body><h1>第一章</h1>'
                  + '<p>' + ('段落内容甲。' * 12) + '</body></html>')
    c2 = epub.EpubHtml(title='第二章', file_name='c2.xhtml', lang='zh')
    c2.content = ('<html><body><h1>第二章</h1>'
                  + '<p>' + ('段落内容乙。' * 12) + '</body></html>')
    book.add_item(c1); book.add_item(c2)
    book.toc = [c1, c2]; book.spine = [c1, c2]
    book.add_item(epub.EpubNcx()); book.add_item(epub.EpubNav())
    epub_path = path.join(tmp, 'test.epub')
    epub.write_epub(epub_path, book)
    o = make_orch(epub_path, path.join(tmp, 'out'))
    o.agent = StubGalAgent()
    o.run()
    man = json.loads(read_text(path.join(o.output_dir, 'source/manifest.json')))
    assert man['source_kind'] == 'epub'
    assert man['chapter_count'] == 2
    assert man['selected'] == [1, 2]


def test_ingest_chapters_spec(tmp_path):
    tmp = str(tmp_path)
    novel = make_novel_txt(tmp, 4)
    o = make_orch(novel, path.join(tmp, 'out'), chapters='2-3')
    o.agent = StubGalAgent()
    o.run()
    man = json.loads(read_text(path.join(o.output_dir, 'source/manifest.json')))
    assert man['selected'] == [2, 3]
    # 剧本按选章序位编号（1..2），源章为 2、3
    ch1 = json.loads(read_text(path.join(o.output_dir, 'script/ch001.json')))
    assert ch1['chapter_no'] == 1


# ── 校验器 ───────────────────────────────────────────────


def test_validate_profile_issues():
    from BookerNovelTool.gal_agent import GalAgent as A
    bad = ProfileBundle(
        meta=GameMeta(title='', description='x', variable_name='v',
                      initial_variable=50),
        characters=[CharCard(id='Bad Id', name='a', role='r',
                             appearance='x')],
        scenes=[SceneCard(id='s1', name='a', description='x'),
                SceneCard(id='s2', name='b', description='x'),
                SceneCard(id='s3', name='c', description='x')],
    )
    v = A._validate_profile(bad)
    assert not v.valid
    assert any('title' in i for i in v.issues)
    assert any('id' in i for i in v.issues)


def test_validate_script_dangling_and_ending():
    from BookerNovelTool.gal_agent import GalAgent as A
    prof = StubGalAgent().profile('t', '', '', '', '', 2)
    # 末章无结局
    ch = GalChapter(chapter_no=2, title='t',
                    nodes=[Node(id='s01', segments=[Segment(text='x')],
                                next='s99')])
    v = A._validate_script(ch, prof, is_last=True, allow_branch=True,
                           episode_count=2)
    assert not v.valid
    assert any('未定义节点' in i for i in v.issues)
    assert any('结局' in i for i in v.issues)
    # 非末章带结局
    ch2 = GalChapter(chapter_no=1, title='t',
                     nodes=[Node(id='s01', segments=[Segment(text='x')],
                                 is_ending=True,
                                 ending=EndingSpec(
                                     title='e', description='d', closing='c'))])
    v2 = A._validate_script(ch2, prof, is_last=False, allow_branch=True,
                           episode_count=2)
    assert not v2.valid
    assert any('非最后一章' in i for i in v2.issues)
    # 全部选项带条件
    ch3 = GalChapter(chapter_no=1, title='t',
                     nodes=[
                         Node(id='s01', segments=[Segment(text='x')],
                              choices=[Choice(text='a', next='s02',
                                              condition="val >= 10"),
                                       Choice(text='b', next='s03',
                                              condition="val < 10")],
                              next=None),
                         Node(id='s02', segments=[Segment(text='y')]),
                         Node(id='s03', segments=[Segment(text='z')])])
    v3 = A._validate_script(ch3, prof, is_last=False, allow_branch=True,
                           episode_count=2)
    assert not v3.valid
    assert any('无条件' in i for i in v3.issues)


def test_validate_script_last_chapter_no_next_chapter():
    from BookerNovelTool.gal_agent import GalAgent as A
    prof = StubGalAgent().profile('t', '', '', '', '', 1)
    ch = GalChapter(chapter_no=1, title='t',
                    nodes=[Node(id='s01', segments=[Segment(text='x')],
                                 choices=[Choice(text='a', next='NEXT_CHAPTER')])])
    v = A._validate_script(ch, prof, is_last=True, allow_branch=True,
                           episode_count=1)
    assert not v.valid
    assert any('NEXT_CHAPTER' in i for i in v.issues)


# ── 确定性渲染（HTML / Ren'Py / 出图任务）───────────────


def test_build_story_wiring(tmp_path):
    tmp = str(tmp_path)
    o, novel, out = run_pipeline(tmp, 2)
    story = json.loads(read_text(path.join(out, 'html/script.json')))
    nodes = story['nodes']
    # 跨章接线：第 1 章端点 s02 → 第 2 章首节点
    assert nodes['ch001_s02']['next'] == 'ch002_s01'
    # 结局齐备（双层）
    e1, e2 = nodes['ch002_e1'], nodes['ch002_e2']
    assert e1['isEnding'] and e1['description'] and e1['closing']
    assert e2['achievement'] == 'ach_together'
    assert e2['achievement'] in story['achievements']
    assert story['startNodeId'] == 'ch001_s01'
    assert story['meta']['variableName'] == '心象'
    # 章节幕
    assert nodes['ch001_s01'].get('chapterTitle')
    assert validate_story(story) == []


def test_html_single_file(tmp_path):
    tmp = str(tmp_path)
    o, novel, out = run_pipeline(tmp, 2)
    html_p = path.join(out, 'html/game.html')
    assert os.path.isfile(html_p)
    html = read_text(html_p)
    assert 'const STORY = ' in html
    assert 'const ASSETS = ' in html
    assert '__STORY_JSON__' not in html and '__TITLE__' not in html
    assert '__ASSETS_JSON__' not in html
    assert '测试视觉小说' in html
    assert os.path.getsize(html_p) > 8000        # 含运行时


def test_renpy_project(tmp_path):
    tmp = str(tmp_path)
    o, novel, out = run_pipeline(tmp, 2)
    gd = path.join(out, 'renpy/game')
    script = read_text(path.join(gd, 'script.rpy'))
    assert 'label start:' in script
    assert 'label ch001_s01:' in script and 'label ch002_s01:' in script
    assert 'menu:' in script and 'jump ch002' in script
    assert '$ val = 50' in script
    chars = read_text(path.join(gd, 'characters.rpy'))
    assert 'Character(' in chars and 'li_ming' in chars
    bgs = read_text(path.join(gd, 'backgrounds.rpy'))
    assert 'bg.street' in bgs and 'bg.home' in bgs
    head = read_text(path.join(gd, 'head.rpy'))
    assert 'char_center' in head and 'default val = 50' in head
    tasks = json.loads(read_text(path.join(out, 'images/image-tasks.json')))
    kinds = {t['kind'] for t in tasks['tasks']}
    assert 'char' in kinds and 'bg' in kinds
    assert all(t['backend'] == 'tti' for t in tasks['tasks'])
    assert os.path.isfile(path.join(gd, 'README.md'))


def test_placeholder_images(tmp_path):
    tmp = str(tmp_path)
    o, novel, out = run_pipeline(tmp, 2)
    gd = path.join(out, 'renpy/game/images')
    assert os.path.isfile(path.join(gd, 'bg', 'street.png'))
    assert os.path.isfile(path.join(gd, 'char', 'li_ming.png'))


def test_tti_backend_generates_images(tmp_path, monkeypatch):
    """images 阶段一律走 TTI：清占位图 → openai images.generate → 落盘真图。"""
    import base64
    import openai

    fake_png = b'\x89PNG\r\n\x1a\n' + b'tti-image-data'
    calls = []

    class FakeImage:
        url = None
        b64_json = base64.b64encode(fake_png).decode()

    class FakeResp:
        data = [FakeImage()]

    class FakeImages:
        def generate(self, **kw):
            calls.append(kw)
            return FakeResp()

    class FakeClient:
        def __init__(self, **kw):
            self.kw = kw
            self.images = FakeImages()

    monkeypatch.setattr(openai, 'OpenAI', FakeClient)
    tmp = str(tmp_path)
    o, novel, out = run_pipeline(
        tmp, 2, tti_key='test-key',
        tti_host='http://tti.local/v1', tti_model='m')
    tasks = json.loads(read_text(path.join(out, 'images/image-tasks.json')))
    assert tasks['tasks'] and all(t['backend'] == 'tti' for t in tasks['tasks'])
    for t in tasks['tasks']:
        fp = path.join(out, t['target'])
        assert os.path.isfile(fp)
        assert open(fp, 'rb').read() == fake_png
    assert len(calls) == len(tasks['tasks'])
    assert all(c['model'] == 'm' and c['prompt'] for c in calls)
    # 占位图被真图替换后标记已清除
    assert not os.path.isfile(
        path.join(out, 'renpy/game/images/PLACEHOLDERS.txt'))
    # 出图后 HTML 已把背景/立绘嵌为 data URI
    import re
    html = read_text(path.join(out, 'html/game.html'))
    m = re.search(r'const ASSETS = (\{.*\});\n', html)
    assert m, 'ASSETS 未嵌入 HTML'
    assets = json.loads(m.group(1))
    assert 'street' in assets['bg'] and 'home' in assets['bg']
    assert assets['bg']['street'].startswith('data:image/png;base64,')
    assert '李明' in assets['char']            # 说话人（角色名）→ 立绘
    assert assets['char']['李明'].startswith('data:image/png;base64,')


# ── 可恢复（重跑跳过）────────────────────────────────────


def test_resume_skips(tmp_path):
    tmp = str(tmp_path)
    o, novel, out = run_pipeline(tmp, 2)
    # 第二个编排器实例（模拟重跑）：应跳过全部已完成阶段
    o2 = make_orch(novel, out)
    o2.agent = StubGalAgent()
    before_calls = 0
    o2.run()
    assert o2.agent.script_calls == []          # LLM 零调用（全命中检查点）


# ── JS 运行时完整游玩（需要 node）───────────────────────


def test_js_runtime_playthrough(tmp_path):
    tmp = str(tmp_path)
    o, novel, out = run_pipeline(tmp, 2)
    harness = path.join(os.path.dirname(__file__), '_gal_js_runtime.js')
    html_p = path.join(out, 'html/game.html')
    r = subprocess.run(['node', harness, html_p],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f'node 运行时失败：{r.stdout}\n{r.stderr}'
    assert 'RUNTIME_OK' in r.stdout


if __name__ == '__main__':
    import sys
    sys.exit(pytest.main([os.path.dirname(__file__), '-k', 'gal']))
