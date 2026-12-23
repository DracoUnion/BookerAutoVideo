# -*- coding: utf-8 -*-
"""metrics 子命令回归测试：EPUB 输入的 A/B 档离线计算（不触发 LLM）。"""
import json
import os
import tempfile
from argparse import Namespace

from ebooklib import epub

from BookerNovelTool.metrics.tool import MetricsOrchestrator, _default_output


def _make_epub(path: str) -> None:
    book = epub.EpubBook()
    book.set_identifier('metric001')
    book.set_title('测试书')
    book.set_language('zh')
    items = []
    for i in (1, 2):
        it = epub.EpubHtml(title=f'第{i}章', file_name=f'c{i}.xhtml', lang='zh')
        it.content = (
            f'<html><body><h1>第{i}章</h1>'
            f'<p>第{i}章正文内容，用于测试章节统计。</p></body></html>'
        )
        book.add_item(it)
        items.append(it)
    book.toc = items
    book.spine = items
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(path, book)


def test_metrics_epub_offline():
    """EPUB 输入不应因章节对象非字符串而在 chapter_stats 处崩溃。"""
    work = tempfile.mkdtemp()
    epub_path = os.path.join(work, 'book.epub')
    out_path = os.path.join(work, 'report.json')
    _make_epub(epub_path)

    args = Namespace(
        fname=epub_path, output=out_path, tier='ab',
        no_pos=True, no_lexicon=True, no_topic=True,
        no_cohesion=True, no_phonetic=True, budget=0, baseline=None,
    )
    MetricsOrchestrator(args).run()

    assert os.path.isfile(out_path)
    report = json.load(open(out_path, encoding='utf8'))
    chapter = report['ab']['a_text']['chapter']
    assert chapter['n_chapter'] == 2, chapter
    assert chapter['chapter_char']['mean'] > 0
    assert 'chapter_len_hist' in chapter
    print('metrics epub offline OK:', chapter)


def test_default_output_naming():
    """默认输出文件应为 {原文件名}_metrics_report.json。"""
    assert _default_output('/a/b/测试书.epub') == '测试书_metrics_report.json'
    assert _default_output('notes.txt') == 'notes_metrics_report.json'
    assert _default_output('dir') == 'dir_metrics_report.json'


if __name__ == '__main__':
    test_metrics_epub_offline()
    print('ALL METRICS TESTS PASSED')
