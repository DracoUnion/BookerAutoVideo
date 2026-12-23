# -*- coding: utf-8 -*-
"""Integration test: mock LLM calls, exercise orchestrators end-to-end."""
import json
import os
import tempfile
from argparse import Namespace
from os import path

from BookerNovelTool.comic import ComicAgent, ComicOrchestrator
from BookerNovelTool.comic_models import (
    AdaptPlan, AliasCandidate, BiblesBundle, BindManifest, BriefsBundle,
    CharacterBible, CharCard, ChapSlice, ImageTask, ImageTaskList, KeyScene,
    LetteringPlan, Line, Page, PageBrief, Panel, PanelScript, PageLettering,
    PortraitTask, PortraitTaskList, StoryBible, TextBox, VisualBible,
)
from BookerNovelTool.gts_fiction import GtsFictionOrchestrator
from BookerNovelTool.util import write_text

from BookerNovelTool.write_novel import WriteNovelOrchestrator
from BookerNovelTool.write_novel_models import (
    ConceptPlanningResult, OpeningPlanResult, VolumeOutlineResult,
    VolumeOutlineItem, ChapterOutlineItem, CharacterState,
    ConsistencyReviewResult,
)

# ── 构造 args（保持与 __main__ 全局参数一致）────────────
def make_args(**over):
    args = Namespace(
        model='fake-model',
        key=None, host=None, retry=1, temp=1.0, top_p=None,
        frequency_penalty=None, presence_penalty=None,
        max_tokens=None, extra_body=None, stream=False,
        user_agent='test', conn_timeout=60, read_timeout=120,
        repetition_regex='', no_think=False,
    )
    for k, v in over.items():
        setattr(args, k, v)
    return args

# ── write-novel：mock 全部 LLM 调用，跑通完整流程 ─────────
def test_write_novel():
    work = tempfile.mkdtemp()
    args = make_args(out=os.path.join(work, 'novel'), chapters=3, check=2,
                     preview_len=50, debug=False, blurb='测试简介')

    orc = WriteNovelOrchestrator(args)
    orc.agent.gen_concept_planning = lambda blurb: ConceptPlanningResult(
        title='测试书', genre='玄幻', sub_genre='都市', main_consumption_points=['爽'],
        hook='hook', premise='premise', protagonist_goal='goal',
        main_conflict_source='conflict', story_engine='engine',
        target_length='短篇', length_reasoning='理由',
        volume_one_goal='v1goal', volume_one_ending_change='v1change',
        confidence_score=0.8, diagnosis_notes=[])
    orc.agent.gen_opening_plan = lambda concept: OpeningPlanResult(
        golden_three_chapters=['e1', 'e2', 'e3'], chapter_one_hook='hook1',
        chapter_one_selling_point='sp', chapter_one_protagonist_reveal='reveal',
        abnormal_situation='ab', first_6000_words_plan='plan')
    orc.agent.gen_volume_outline = lambda concept, opening_plan, chapter_count: \
        VolumeOutlineResult(
            golden_three_chapters_detail=['a', 'b', 'c'],
            volumes=[VolumeOutlineItem(no=1, title='卷1', goal='g',
                                       core_conflict='c', climax='cl', ending_change='ec')],
            chapter_outlines=[
                ChapterOutlineItem(no=i, title=f'第{i}章', core_event='e',
                                   protagonist_goal='g', obstacle='o',
                                   situation_change='s', hook_next='h')
                for i in range(1, chapter_count + 1)
            ])
    orc.agent.gen_opening_content = lambda concept, opening_plan: \
        '# 第1章\n开头正文一。\n\n# 第2章\n开头正文二。\n\n# 第3章\n开头正文三。'
    orc.agent.gen_chapter_body = lambda *a, **k: '模型生成的正文。'
    orc.agent.gen_character_state = lambda *a, **k: CharacterState(
        chapter_no=1, goal='g', emotion='e', key_relationships={},
        physical_state='p', knowledge_state='k', voice_style='v')
    orc.agent.check_consistency = lambda *a, **k: ConsistencyReviewResult(
        chapter_no=1, plot_logic_ok=True, character_goal_ok=True,
        emotion_relationship_ok=True, physical_info_ok=True,
        scene_transition_ok=True, chapter_end_hook_ok=True,
        overall_pass=True, issues=[])
    orc.agent.fix_chapter_body = lambda *a, **k: '修复后正文。'

    orc.run()

    # chapter_count=3 → 文件宽 1：article_1.md / article_2.md / article_3.md
    for i in range(1, 4):
        f = os.path.join(args.out, f'article_{i}.md')
        assert os.path.isfile(f), f
    assert os.path.isfile(os.path.join(args.out, 'README.md'))
    assert os.path.isdir(os.path.join(args.out, 'asset'))
    print('write-novel OK; files:', sorted(os.listdir(args.out)))

# ── gts-fiction：mock 全部 LLM 调用，跑通完整流程 ─────────
def test_gts_fiction():
    args = make_args(idea='测试创意', out_dir=tempfile.mkdtemp(), chapters=2,
                     words=500, write_command='cmd', polish_command='pc',
                     style_example='')
    orc = GtsFictionOrchestrator(args)
    orc.agent.generate_setting = lambda idea, command: '世界观'
    orc.agent.generate_roles = lambda setting, command: '角色'
    orc.agent.generate_outline = lambda setting, roles, nchapters, command: '大纲'
    orc.agent.generate_detail = lambda setting, roles, outline, i, command: f'细纲{i}'
    orc.agent.generate_body = lambda setting, roles, detail, i, command, nword: f'正文{i}'
    orc.agent.polish_body = lambda body, command, style: f'润色：{body}'

    orc.run()

    for f in ['世界观.md', '角色.md', '大纲.md', '细纲1.md', '细纲2.md',
              '正文1.md', '正文2.md', '润色正文1.md', '润色正文2.md']:
        assert os.path.isfile(os.path.join(args.out_dir, f)), f
    assert '润色：' in open(os.path.join(args.out_dir, '润色正文1.md'), encoding='utf8').read()
    print('gts-fiction OK; files:', sorted(os.listdir(args.out_dir)))

# ── comic：小说→漫画管线（mock LLM）────────────────────────


def _comic_fixtures(with_alias=False):
    plan = AdaptPlan(
        novel_title='雪夜', source_provenance='原创测试文本',
        target_finish='comic-slice', art_style='水墨',
        episode_count=1, pages_per_episode=3, target_pages_total=3,
        chapters=[ChapSlice(chapter_range='第1章', source_span='第1章',
                            summary='雪夜城门', key_beats=['身份掩护'])],
        adaptation_plan='大纲', locked_decisions=['画风水墨'], open_decisions=[],
    )
    alias = []
    if with_alias:
        alias = [AliasCandidate(alias='老白', canonical='char_002',
                                evidence='第2章称呼不一', action='pending')]
    bibles = BiblesBundle(
        story=StoryBible(core_drive='少年卷入权谋', main_arcs=['开局'],
                         key_scenes=[KeyScene(scene='城门对峙', source_span='第1章',
                                              stakes='身份暴露', playable=False)]),
        characters=CharacterBible(
            characters=[CharCard(id='char_001', name='阿衡', role='主角',
                                 l1_prompt='披蓑衣背药半袋的少年',
                                 reference_image=None, first_appearance='第1章',
                                 aliases=[], notes='')],
            alias_review=alias),
        visual=VisualBible(style_statement='水墨晕染', palette='冷色调',
                           line_work='细线', aspect='16:9',
                           page_layout='九宫格', visual_targets=[]),
        alias_review=alias,
    )
    panels = PanelScript(episode=1, pages=[
        Page(page_no=1, panels=[
            Panel(panel_no=1, panel_type='single', shot='中景',
                  characters=['char_001'], action='雪夜北城门对峙',
                  dialogue=[Line(speaker='char_001', text='我是郎中')],
                  sfx=None, box=[0.0, 0.0, 1.0, 1.0],
                  source_span='第1章', adapted=False)])])
    briefs = BriefsBundle(episode=1, briefs=[
        PageBrief(page_no=1,
                  reference_locks=['visual-bible/char_001.png'],
                  layout='九宫格', panel_directives=['格1：雪夜城门'],
                  lettering=[Line(speaker='char_001', text='我是郎中')],
                  image_prompt='雪夜北城门，水墨，少年立于城下', notes='')])
    image = ImageTaskList(tasks=[
        ImageTask(episode=1, page_no=1, panel_no=1,
                  prompt='雪夜北城门，水墨', backend='none', size='1024x1024',
                  seed=0, negative='对白、文字、水印')])
    letter = LetteringPlan(episode=1, pages=[
        PageLettering(page_no=1, boxes=[
            TextBox(text='我是郎中', x=0.1, y=0.1, w=0.3, h=0.12, tail_to='char_001')])])
    bind = BindManifest(episodes=1, total_pages=3, formats=['cbz'],
                        pages_dir='pages', notes='出图后端未就绪，装订待页面就绪')
    return plan, bibles, panels, briefs, image, letter, bind


def _mock_agent(orc, fx):
    plan, bibles, panels, briefs, image, letter, bind = fx
    a = orc.agent
    a.adapt = lambda title, text: plan
    a.bible = lambda plan_, text: bibles
    a.portrait = lambda plan_, bibles_: PortraitTaskList(characters=[
        PortraitTask(char_id=c.id, name=c.name, l1_prompt=c.l1_prompt,
                     portrait_prompt='正面全身参考卡，无文字',
                     backend='none', negative='文字、对白、水印、logo',
                     reference_locks=[])
        for c in bibles_.characters.characters])
    a.panels = lambda plan_, bibles_, ep, slice_, fp='': panels
    a.briefs = lambda plan_, bibles_, panels_, ep, fp='': briefs
    a.image = lambda briefs_, ep, fp='': image
    a.letter = lambda briefs_, ep, fp='': letter
    a.bind = lambda plan_, image_, eps_, fp='': bind


def test_comic_pipeline():
    work = tempfile.mkdtemp()
    novel = path.join(work, 'novel.txt')
    write_text(novel, '雪夜，北镇城门下，少年阿衡背着草药被甲士拦住。')
    args = make_args(novel=novel, output=path.join(work, 'comic'),
                      up_to='bind')
    orc = ComicOrchestrator(args)
    _mock_agent(orc, _comic_fixtures())
    orc.run()
    for rel in ['source/manifest.json', 'adapt.json', 'bible.json',
                'portraits/portrait-tasks.json', 'panels/ep001.json',
                'panels/ep001.coverage.json', 'briefs/ep001.json',
                'image/image-tasks.json', 'lettering/ep001.json',
                'compose/ep001.json', 'bind/MANIFEST.json', 'state.json']:
        assert os.path.isfile(path.join(args.output, rel)), rel
    print('comic pipeline OK; files:', sorted(os.listdir(args.output)))


def test_comic_skip_done():
    """不覆盖已有产物：adapt 已存在则跳过（LLM 不再调用）。"""
    work = tempfile.mkdtemp()
    novel = path.join(work, 'novel.txt')
    write_text(novel, '正文')
    out = path.join(work, 'comic')
    os.makedirs(out, exist_ok=True)
    fx = _comic_fixtures()
    plan, bibles, panels, briefs, image, letter, bind = fx
    write_text(path.join(out, 'adapt.json'), plan.model_dump_json())
    args = make_args(novel=novel, output=out, up_to='bind')
    orc = ComicOrchestrator(args)
    _mock_agent(orc, fx)
    called = []
    orc.agent.adapt = lambda *a, **k: (called.append('adapt'), plan)
    orc.run()
    assert not called, '不覆盖已有产物：adapt 已完成不应再调用 LLM'
    assert os.path.isfile(path.join(out, 'panels/ep001.json'))
    assert os.path.isfile(path.join(out, 'bind/MANIFEST.json'))
    print('comic skip-done OK')


# ── comic：分镜严格校验与回填（compile_chapter 风格）──────


def test_comic_validate_panels():
    """确定性校验：未知角色 / 非法归一化坐标 / 对白说话人未知 / 缺出处。"""
    from BookerNovelTool.comic_agent import ComicAgent
    args = make_args(novel='/tmp/x.txt', output=tempfile.mkdtemp())
    agent = ComicAgent(args)
    _, bibles, panels, _, _, _, _ = _comic_fixtures()
    ok = ComicAgent._validate_panels(panels, bibles)
    assert ok.valid, ok.issues

    bad_char = PanelScript(episode=1, pages=[
        Page(page_no=1, panels=[
            Panel(panel_no=1, action='a', characters=['char_999'],
                  source_span='第1章')])])
    bad_box = PanelScript(episode=1, pages=[
        Page(page_no=1, panels=[
            Panel(panel_no=1, action='a', box=[0.9, 0.0, 0.1, 1.0],
                  source_span='第1章')])])
    bad_line = PanelScript(episode=1, pages=[
        Page(page_no=1, panels=[
            Panel(panel_no=1, action='a',
                  dialogue=[Line(speaker='char_999', text='x')], source_span='第1章')])])
    assert not ComicAgent._validate_panels(bad_char, bibles).valid
    assert not ComicAgent._validate_panels(bad_box, bibles).valid
    assert not ComicAgent._validate_panels(bad_line, bibles).valid
    print('comic validate_panels OK')


def test_comic_panel_backfill():
    """分镜校验失败 → 回填 LLM 修复（≤max_fix 次）。"""
    from BookerNovelTool.comic_agent import ComicAgent
    args = make_args(novel='/tmp/x.txt', output=tempfile.mkdtemp())
    agent = ComicAgent(args)
    _, bibles, good, _, _, _, _ = _comic_fixtures()
    bad = PanelScript(episode=1, pages=[
        Page(page_no=1, panels=[
            Panel(panel_no=1, action='a', characters=['char_999'],
                  source_span='第1章')])])
    results = iter([bad, good])
    calls = {'n': 0}

    def fake_call_phase(pmt, model, key, input_fingerprint='', **ctx):
        calls['n'] += 1
        return next(results)

    agent._call_phase = fake_call_phase
    out = agent.panels(plan=None, bibles=bibles, episode=1,
                       chapter_slice='[]')
    assert out is good, '回填后应返回合法分镜'
    assert calls['n'] == 2, f'期望 1 次无效 + 1 次合法 = 2 次，实际 {calls["n"]}'
    print('comic panel backfill OK')


# ── comic：审批门禁（--gate + --approve）──────────────────


def test_comic_gate():
    """gate 模式：权利门禁（adapt 后）+ 审批门禁（bible/panels）。"""
    work = tempfile.mkdtemp()
    novel = path.join(work, 'novel.txt')
    write_text(novel, '正文')
    fx = _comic_fixtures()
    state_of = lambda out: json.loads(
        open(path.join(out, 'state.json'), encoding='utf8').read())

    # 第 0 步：gate 且无权利/审批 → 停在权利门禁（adapt 后），未产 bible
    out0 = path.join(work, 'gate0')
    orc0 = ComicOrchestrator(make_args(novel=novel, output=out0,
                                       up_to='bind', gate=True))
    _mock_agent(orc0, fx)
    orc0.run()
    assert not os.path.isfile(path.join(out0, 'bible.json')), '未清权利不应进 bible'
    assert '权利门禁' in state_of(out0)['next_hint'], state_of(out0)

    # 第 1 步：gate + 声明权利（清权利门禁）→ 停在 bible 审批门禁
    out1 = path.join(work, 'gate1')
    orc1 = ComicOrchestrator(make_args(novel=novel, output=out1,
                                       up_to='bind', gate=True,
                                       rights='private_experiment'))
    _mock_agent(orc1, fx)
    orc1.run()
    assert os.path.isfile(path.join(out1, 'bible.json'))
    assert not os.path.isfile(path.join(out1, 'panels/ep001.json')), '未审批不应产出下游'
    assert '审批' in state_of(out1)['next_hint'], state_of(out1)

    # 第 2 步：gate + --approve all → 放行全部门禁，跑完到 bind
    out2 = path.join(work, 'gate2')
    orc2 = ComicOrchestrator(make_args(novel=novel, output=out2,
                                       up_to='bind', gate=True, approve='all'))
    _mock_agent(orc2, fx)
    orc2.run()
    assert os.path.isfile(path.join(out2, 'panels/ep001.json'))
    assert os.path.isfile(path.join(out2, 'bind/MANIFEST.json'))
    print('comic gate OK')


# ── comic：别名变体不静默（--review-aliases）──────────────


def test_comic_alias_pause():
    """bible 有 pending 别名变体 → review 模式停在 bible，不静默合并。"""
    work = tempfile.mkdtemp()
    novel = path.join(work, 'novel.txt')
    write_text(novel, '正文')
    out = path.join(work, 'comic')
    fx = _comic_fixtures(with_alias=True)
    args = make_args(novel=novel, output=out, up_to='bind', review_aliases=True)
    orc = ComicOrchestrator(args)
    _mock_agent(orc, fx)
    orc.run()
    assert os.path.isfile(path.join(out, 'bible.json'))
    assert not os.path.isfile(path.join(out, 'panels/ep001.json')), '别名未处置不应放行下游'
    state = json.loads(open(path.join(out, 'state.json'), encoding='utf8').read())
    assert any(a['alias'] == '老白' for a in state['pending_alias_review']), state
    print('comic alias-pause OK')


if __name__ == '__main__':
    test_write_novel()
    test_gts_fiction()
    test_comic_pipeline()
    test_comic_skip_done()
    test_comic_validate_panels()
    test_comic_panel_backfill()
    test_comic_gate()
    test_comic_alias_pause()
    print('ALL INTEGRATION TESTS PASSED')
