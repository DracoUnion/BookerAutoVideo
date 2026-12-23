# -*- coding: utf-8 -*-
"""`comic` 子命令（十阶段管线）的 LLM-free 测试。

覆盖：确定性阶段（ingest 切章 / compose 组版 / bind 落盘）、五个新校验器的
报错/修复、以及用桩 agent 跑完整十阶段 + 可恢复（重跑跳过）+ 权利门禁。
不依赖在线 LLM：所有 LLM 方法都被桩替换；确定性落盘用 PIL/zipfile 实做。
"""

import glob
import json
import os
import tempfile
import zipfile
from os import path
from types import SimpleNamespace

from BookerNovelTool.comic import ComicOrchestrator, PHASES
from BookerNovelTool.comic_agent import ComicAgent
from BookerNovelTool.comic_models import (
    AdaptPlan, AdaptValidation, BiblesBundle, BindManifest, BriefsBundle,
    ChapSlice, CharCard, CharacterBible, ComposePage, ComposeManifest,
    CoverageReport, ImageTask, ImageTaskList, IngestManifest, LetteringPlan,
    Page, PageBrief, Panel, PanelScript, PageLettering, TextBox,
    PortraitTask, PortraitTaskList, StoryBible, VisualBible,
)
from BookerNovelTool.util import read_text, write_text


# ── 测试基础设施 ─────────────────────────────────────────


def make_args(novel, output, **over):
    """构造满足编排器 + agent 的全部命令行参数字段。"""
    d = dict(
        model='test-model', key=None, host=None, user_agent='test',
        no_stream=True, read_timeout=5, conn_timeout=5, repetition_regex='',
        no_think=True, retry=1, temp=0.0, top_p=None, frequency_penalty=None,
        presence_penalty=None, max_tokens=None, extra_body=None,
        novel=novel, output=output, title=None, episodes=None,
        up_to='bind', force=False, gate=False, review_aliases=False,
        approve=None, rights=None, bind=True, page_size='a4',
        image_backend='none',
    )
    d.update(over)
    return SimpleNamespace(**d)


def make_orch(novel, output, **over):
    o = ComicOrchestrator(make_args(novel, output, **over))
    return o


# 桩 agent：返回与校验器/跨阶段一致的最小合法模型集。
class StubAgent:
    image_backend = 'none'

    def _one_char(self):
        return CharCard(id='char_001', name='主角', role='主角',
                        l1_prompt='黑发、红衣、少年', first_appearance='第1章')

    def adapt(self, title, text, **_):
        return AdaptPlan(
            novel_title=title, source_provenance='自著/洁本',
            rights_mode='private_experiment', clean_text=True,
            target_finish='comic-slice', art_style='写实国漫',
            episode_count=1, pages_per_episode=1, target_pages_total=1,
            chapters=[ChapSlice(chapter_range='第1章', source_span='第1章',
                                summary='主角登场', key_beats=['登场'])],
            adaptation_plan='1 话 1 页，主角登场建立焦点',
            locked_decisions=['画风'], open_decisions=[],
        )

    def bible(self, plan, text, **_):
        return BiblesBundle(
            story=StoryBible(core_drive='生存', main_arcs=['求生'],
                              key_scenes=[]),
            characters=CharacterBible(characters=[self._one_char()],
                                       alias_review=[]),
            visual=VisualBible(style_statement='写实', palette='冷色',
                               line_work='硬线', aspect='1.414',
                               page_layout='单格'),
            alias_review=[],
        )

    def portrait(self, plan, bibles, **_):
        return PortraitTaskList(characters=[
            PortraitTask(char_id='char_001', name='主角',
                         l1_prompt='黑发、红衣、少年',
                         portrait_prompt='正面全身，写实国漫，无文字',
                         backend='none', size='1024x1024', seed=0,
                         negative='文字、对白、水印、logo',
                         reference_locks=[])
        ])

    def panels(self, plan, bibles, ep, slice_json, fp, **_):
        return PanelScript(episode=ep, pages=[
            Page(page_no=1, panels=[
                Panel(panel_no=1, panel_type='single', shot='中景',
                      characters=['char_001'], action='主角站立于废墟',
                      dialogue=[{'speaker': 'char_001', 'text': '终于到了'}],
                      sfx=None, box=[0.0, 0.0, 1.0, 1.0],
                      source_span='第1章…废墟', adapted=False),
            ])
        ])

    def briefs(self, plan, bibles, panels, ep, fp, **_):
        return BriefsBundle(episode=ep, briefs=[
            PageBrief(page_no=1, reference_locks=['portraits/char_001.png'],
                      layout='单格满版', panel_directives=['第1格：废墟中景'],
                      lettering=[{'speaker': 'char_001', 'text': '终于到了'}],
                      image_prompt='废墟中景，冷色调，无文字', notes=''),
        ])

    def image(self, briefs, ep, fp, **_):
        return ImageTaskList(tasks=[
            ImageTask(episode=ep, page_no=1, panel_no=1,
                      prompt='废墟中景', backend='none', size='1024x1024',
                      seed=0, negative='文字、对白、水印、logo'),
        ])

    def letter(self, briefs, ep, fp, **_):
        return LetteringPlan(episode=ep, pages=[
            PageLettering(page_no=1, boxes=[
                TextBox(text='终于到了', x=0.1, y=0.1, w=0.3, h=0.12,
                        tail_to='char_001'),
            ])
        ])

    def bind(self, plan, image_tasks, ep, fp, **_):
        return BindManifest(episodes=ep, total_pages=1, formats=['cbz', 'pdf'],
                            pages_dir='pages', bound=False, rendered_pages=0,
                            output_files=[], notes='')

    # 横切：复用真实静态实现
    def coverage(self, panels):
        return ComicAgent.coverage(panels)

    def pending_aliases(self, bibles):
        return ComicAgent.pending_aliases(bibles)


# ── ⓪ ingest ────────────────────────────────────────────


def test_ingest_txt(tmp_path):
    tmp = str(tmp_path)
    novel = path.join(tmp, 'n.txt')
    write_text(novel, '第一章 起点\n\n少年站在山崖边。\n\n第二章 离别\n\n他转身下山。')
    out = path.join(tmp, 'out')
    o = make_orch(novel, out)
    o._run_ingest(o._novel_fp(), 1)
    man = IngestManifest(**json.loads(read_text(o._p('source/manifest.json'))))
    assert man.source_kind == 'txt', man.source_kind
    assert man.chapter_count == 2, man.chapter_count
    assert man.chapters[0].title.startswith('第一章'), man.chapters[0].title
    assert man.total_chars > 0
    assert read_text(o._p('source/chapters/ch001.txt')).startswith('第一章')
    assert '他转身下山。' in read_text(o._p('source/source.txt'))
    # 下游取用归一化源文本
    assert '少年站在山崖边。' in o._source_text()
    print('ingest(txt) OK')


def test_ingest_epub(tmp_path):
    tmp = str(tmp_path)
    from ebooklib import epub
    book = epub.EpubBook()
    book.set_identifier('t'); book.set_title('测试书'); book.set_language('zh')
    c1 = epub.EpubHtml(title='第一章', file_name='c1.xhtml', lang='zh')
    c1.content = '<html><body><h1>第一章</h1><p>甲内容。</p></body></html>'
    c2 = epub.EpubHtml(title='第二章', file_name='c2.xhtml', lang='zh')
    c2.content = '<html><body><h2>第二章</h2><p>乙内容。</p></body></html>'
    book.add_item(c1); book.add_item(c2)
    book.toc = [c1, c2]; book.spine = [c1, c2]
    book.add_item(epub.EpubNcx()); book.add_item(epub.EpubNav())
    novel = path.join(tmp, 'book.epub')
    epub.write_epub(novel, book)
    out = path.join(tmp, 'out_epub')
    o = make_orch(novel, out)
    o._run_ingest(o._novel_fp(), 1)
    man = IngestManifest(**json.loads(read_text(o._p('source/manifest.json'))))
    assert man.source_kind == 'epub', man.source_kind
    assert man.chapter_count == 2, man.chapter_count
    assert '甲内容。' in read_text(o._p('source/source.txt'))
    print('ingest(epub) OK')


# ── 五个新校验器 ─────────────────────────────────────────


def _agent_stub():
    """校验器是 @staticmethod，用一个最小实例即可调用。"""
    return ComicAgent(make_args('x', 'x'))


def test_validate_adapt():
    ok = _agent_stub()
    good = AdaptPlan(novel_title='t', source_provenance='洁本',
                     target_finish='comic-slice', art_style='x',
                     adaptation_plan='1话',
                     chapters=[ChapSlice(chapter_range='第1章',
                                          source_span='第1章', summary='s')])
    assert ComicAgent._validate_adapt(good).valid
    bad = AdaptPlan(novel_title='t', source_provenance='洁本',
                    target_finish='comic-slice', art_style='x',
                    adaptation_plan='', chapters=[])
    v = ComicAgent._validate_adapt(bad)
    assert not v.valid and len(v.issues) >= 2, v.issues
    print('validate_adapt OK')


def test_validate_bible():
    def bible(l1='x'):
        return BiblesBundle(
            story=StoryBible(core_drive='c'),
            characters=CharacterBible(characters=[
                CharCard(id='c1', name='n', role='主角', l1_prompt=l1,
                         first_appearance='第1章')]),
            visual=VisualBible(style_statement='s', palette='p',
                               line_work='l', aspect='1', page_layout='L'))
    assert ComicAgent._validate_bible(bible('硬描述')).valid
    v = ComicAgent._validate_bible(bible(''))
    assert not v.valid and any('L1' in i for i in v.issues), v.issues
    print('validate_bible OK')


def test_validate_portrait():
    bib = BiblesBundle(
        story=StoryBible(core_drive='c'),
        characters=CharacterBible(characters=[
            CharCard(id='c1', name='n', role='主角', l1_prompt='x',
                     first_appearance='第1章')]),
        visual=VisualBible(style_statement='s', palette='p', line_work='l',
                          aspect='1', page_layout='L'))
    good = PortraitTaskList(characters=[
        PortraitTask(char_id='c1', name='n', portrait_prompt='正面全身',
                     negative='文字、对白、水印')])
    assert ComicAgent._validate_portrait(good, bib).valid
    bad = PortraitTaskList(characters=[
        PortraitTask(char_id='zzz', name='n', portrait_prompt='x',
                     negative='')])
    v = ComicAgent._validate_portrait(bad, bib)
    assert not v.valid, '未知角色/空负向应报错'
    print('validate_portrait OK')


def test_validate_image():
    briefs = BriefsBundle(episode=1, briefs=[
        PageBrief(page_no=1, layout='L', image_prompt='x')])
    good = ImageTaskList(tasks=[
        ImageTask(episode=1, page_no=1, panel_no=1, prompt='画面',
                  negative='文字、对白、水印、logo')])
    assert ComicAgent._validate_image(good, briefs).valid
    bad = ImageTaskList(tasks=[
        ImageTask(episode=1, page_no=1, panel_no=1, prompt='',
                  negative='文字、对白、水印、logo')])
    assert not ComicAgent._validate_image(bad, briefs).valid
    print('validate_image OK')


def test_validate_letter():
    briefs = BriefsBundle(episode=1, briefs=[
        PageBrief(page_no=1, layout='L', image_prompt='x',
                  lettering=[{'speaker': 'c1', 'text': '你好'}])])
    good = LetteringPlan(episode=1, pages=[
        PageLettering(page_no=1, boxes=[
            TextBox(text='你好', x=0.1, y=0.1, tail_to='c1')])])
    assert ComicAgent._validate_letter(good, briefs).valid
    bad = LetteringPlan(episode=1, pages=[
        PageLettering(page_no=1, boxes=[])])  # 0 框 vs 1 条台词
    v = ComicAgent._validate_letter(bad, briefs)
    assert not v.valid and any('不一致' in i for i in v.issues), v.issues
    print('validate_letter OK')


def test_validate_bind():
    m = BindManifest(episodes=1, pages_dir='pages')
    assert ComicAgent._validate_bind(m, 1).valid
    m2 = BindManifest(episodes=2, pages_dir='pages')
    assert not ComicAgent._validate_bind(m2, 1).valid
    print('validate_bind OK')


# ── 组版 + 装订落盘（PIL/zipfile 实做）────────────────────


def test_compose_and_bind_disk(tmp_path):
    tmp = str(tmp_path)
    novel = path.join(tmp, 'n.txt')
    write_text(novel, '第一章\n\n内容')
    out = path.join(tmp, 'out')
    o = make_orch(novel, out)
    o.agent = StubAgent()
    o._run_ingest(o._novel_fp(), 1)
    o._run_adapt(o._novel_fp(), 1)
    o._run_bible(o._novel_fp(), 1)
    o._run_panels(o._novel_fp(), 1)

    # 造一格图（PIL）
    from PIL import Image
    img_dir = o._p('image/ep001')
    os.makedirs(img_dir, exist_ok=True)
    Image.new('RGB', (64, 64), (200, 30, 30)).save(path.join(img_dir, 'p001_s01.png'))

    # 组版
    o._run_compose(o._novel_fp(), 1)
    comp = ComposeManifest(**json.loads(read_text(o._p('compose/ep001.json'))))
    assert comp.rendered is True, f'组版未栅格化: {comp.notes}'
    assert path.isfile(o._p('pages/ep001/p001.png')), '组版页图缺失'

    # 装订（stub bind 出声明，编排器负责落盘）
    o._run_bind(o._novel_fp(), 1)
    man = BindManifest(**json.loads(read_text(o._p('bind/MANIFEST.json'))))
    assert man.bound is True and man.rendered_pages >= 1, man.output_files
    cbzs = glob.glob(o._p('bind/*.cbz'))
    assert cbzs, '未产出 CBZ'
    with zipfile.ZipFile(cbzs[0]) as z:
        assert any(n.endswith('p001.png') for n in z.namelist()), z.namelist()
    # PDF 若 PIL 可用应存在
    if _pil():
        assert glob.glob(o._p('bind/*.pdf')), 'PIL 可用却无 PDF'
    print('compose+bind disk OK')


def test_bind_no_pages(tmp_path):
    tmp = str(tmp_path)
    novel = path.join(tmp, 'n.txt')
    write_text(novel, '第一章\n\n内容')
    out = path.join(tmp, 'out2')
    o = make_orch(novel, out)
    o.agent = StubAgent()
    o._run_ingest(o._novel_fp(), 1)
    o._run_adapt(o._novel_fp(), 1)
    o._run_bible(o._novel_fp(), 1)
    o._run_panels(o._novel_fp(), 1)
    # 无组版页图 → bind 应如实 bound=false
    o._run_bind(o._novel_fp(), 1)
    man = BindManifest(**json.loads(read_text(o._p('bind/MANIFEST.json'))))
    assert man.bound is False and man.output_files == [], man.output_files
    assert '待页面' in man.notes or '未生成' in man.notes, man.notes
    print('bind(no pages) OK')


def _pil():
    try:
        import PIL  # noqa: F401
        return True
    except Exception:
        return False


# ── 全管线（桩 agent）+ 可恢复 + 权利门禁 ─────────────────


def test_full_pipeline_stub(tmp_path):
    tmp = str(tmp_path)
    novel = path.join(tmp, 'n.txt')
    write_text(novel, '第一章 起点\n\n少年站在山崖边。\n\n第二章 离别\n\n他下山。')
    out = path.join(tmp, 'full')
    o = make_orch(novel, out)
    o.agent = StubAgent()
    o.run()
    # 十阶段产物齐备
    for rel in ('source/manifest.json', 'adapt.json', 'bible.json',
                'portraits/portrait-tasks.json', 'panels/ep001.json',
                'briefs/ep001.json', 'image/image-tasks.json',
                'lettering/ep001.json', 'compose/ep001.json',
                'bind/MANIFEST.json', 'state.json'):
        assert path.isfile(o._p(rel)), f'缺失 {rel}'
    state = json.loads(read_text(o._p('state.json')))
    assert state['next_hint'] == '全部阶段完成', state['next_hint']
    assert 'bind' in state['completed'], state['completed']

    # 可恢复：重跑（不 --force）应全部跳过、不覆盖
    calls = []
    real_bind = o.agent.bind

    def spy_bind(*a, **k):
        calls.append('bind')
        return real_bind(*a, **k)
    o.agent.bind = spy_bind
    o2 = make_orch(novel, out)
    o2.agent = o.agent  # 同一桩，带 spy
    o2.run()
    assert calls == [], '重跑不应重新触发 LLM（bind）'
    print('full pipeline + resume OK')


def test_rights_gate(tmp_path):
    tmp = str(tmp_path)
    novel = path.join(tmp, 'n.txt')
    write_text(novel, '第一章\n\n内容')
    out = path.join(tmp, 'gate')
    o = make_orch(novel, out, gate=True, up_to='bible')
    o.agent = StubAgent()
    o.run()
    # gate 且无 RIGHTS_APPROVED → adapt 后停在权利门禁
    state = json.loads(read_text(o._p('state.json')))
    assert not path.isfile(o._p('bible.json')), '不应越过权利门禁进 bible'
    assert '权利门禁' in state.get('next_hint', ''), state
    # 显式 --rights 视为权利已清 → 继续到 bible
    o2 = make_orch(novel, out, gate=True, up_to='bible', rights='public_domain')
    o2.agent = StubAgent()
    o2._apply_approve()
    o2._write_marker('rights')
    assert o2._approved('rights')
    o2._run_bible(o2._novel_fp(), 1)
    assert path.isfile(o2._p('bible.json'))
    print('rights gate OK')


# ── 驱动器 ───────────────────────────────────────────────


def _run(fn, *a):
    with tempfile.TemporaryDirectory() as d:
        fn(d, *a)


def main():
    test_validate_adapt()
    test_validate_bible()
    test_validate_portrait()
    test_validate_image()
    test_validate_letter()
    test_validate_bind()
    _run(test_ingest_txt)
    _run(test_ingest_epub)
    _run(test_compose_and_bind_disk)
    _run(test_bind_no_pages)
    _run(test_full_pipeline_stub)
    _run(test_rights_gate)
    print('\nALL COMIC TESTS PASSED')
    print('PHASES =', PHASES)


if __name__ == '__main__':
    main()
