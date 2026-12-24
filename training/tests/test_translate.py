import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collect import apart, collect, main  # noqa: E402
from translate import flags  # noqa: E402


class FlagsTest(unittest.TestCase):
    def test_a_swapped_or_invented_side_and_a_lost_direction_or_count_are_flagged(self):
        for english, text, lang, want in (
                ('raises the left arm', '右腕を上げる', 'ja', ['left', 'added right']),
                ('raises an arm', '举起左臂', 'zh', ['added left']), ('raises the left hand', '举起双手', 'zh', ['left']),
                ('touches the right shoulder with the left hand', '双手碰肩', 'zh', ['left', 'right']), ('takes two steps', '走一步', 'zh', ['twice']),
                ('walks backwards then stops', '走几步，然后停下', 'zh', ['back']), ('walks forward', '歩いて、その後止まる', 'ja', ['forward']),
                ('picks up a ball', 'ボールをつかシ取シ取シ取シ取シ取シ取', 'ja', ['stuck']),
                ('gets up right away', '右へ起きる', 'ja', ['added right']),
                ('jogs clockwise', '逆时针慢跑', 'zh', ['clockwise']),
                ('turns counterclockwise twice', '顺时针转一圈', 'zh', ['counterclockwise', 'twice']),
                ('does a vogue dance', '跳vogue舞', 'zh', ['foreign letters']),
                ('turns around', '体の向きを转える', 'ja', ['foreign characters']),
                ('walks', '歩く走路', 'zh', ['foreign characters', 'kana'])):
            self.assertEqual(flags(english, text, lang), want, text)

    def test_faithful_translations_pass(self):
        for english, text, lang in (
                ('raises the left arm', 'ひだりの腕を上げる', 'ja'), ('faces forward', '正面を向く', 'ja'),
                ('jogs in a clockwise circle', '右回りに走る', 'ja'), ('circles the arm anti-clockwise', '逆时针画圈', 'zh'), ('sways left and right', '左右摇摆', 'zh'),
                ('jumps twice', '跳两下', 'zh'),
                ('swings the left arm and the right arm', '摆动双臂', 'zh'), ('turns clockwise', '右回転する', 'ja')):
            self.assertEqual(flags(english, text, lang), [], text)

    def test_a_flagged_translation_is_replaced_by_its_second_try_or_left_out(self):
        picked = [{'text': 'raises the left arm', 'split': 'train'}, {'text': 'bows', 'split': 'dev'}]
        first = [{'en': 'raises the left arm', 'lang': 'zh', 'text': '举起右臂'}, {'en': 'raises the left arm', 'lang': 'ja', 'text': '右腕を上げる'},
                 {'en': 'bows', 'lang': 'zh', 'text': '鞠躬'}, {'en': 'bows', 'lang': 'ja', 'text': 'お辞儀をする'}]
        second = [{'en': 'raises the left arm', 'lang': 'zh', 'text': '举起左臂'}, {'en': 'raises the left arm', 'lang': 'ja', 'text': '腕を上げる'}]
        kept, failed = collect(picked, first, second)
        self.assertEqual([(r['lang'], r['text']) for r in kept], [('zh', '举起左臂'), ('zh', '鞠躬'), ('ja', 'お辞儀をする')])
        self.assertEqual([(r['text'], lang) for r, lang in failed], [('raises the left arm', 'ja')])

    def test_a_training_translation_that_reads_like_a_test_one_or_its_mirror_is_left_out(self):
        rows = [{'split': s, 'lang': 'zh', 'text': t} for s, t in (('train', '一个男子向前走。'), ('train', '挥挥左手'), ('train', '人が前に歩く'), ('dev', '前に歩く。'), ('test', '他向前走'))]
        self.assertEqual([r['text'] for r in apart(rows, ['挥挥右手！'])], ['他向前走', '前に歩く。'])

    def test_a_smaller_set_counts_only_sentences_kept_in_both_languages_and_keeps_mirrors_together(self):
        words = {'raises the left arm': ('举起左臂', '左腕を上げる'), 'raises the right arm': ('举起右臂', '右腕を上げる'), 'bows': ('鞠躬', ''), 'claps': ('拍手', '手を叩く'), 'sits': ('坐下', '座る'), 'nods': ('点头', 'うなずく')}
        picked = [{'text': t, 'split': 'dev' if t == 'sits' else 'train'} for t in words]
        raw = [{'en': t, 'lang': lang, 'text': x} for t, pair in words.items() for lang, x in zip(('zh', 'ja'), pair)]
        with tempfile.TemporaryDirectory() as d:
            for name, rows in (('split', picked), ('pick', picked), ('raw', raw)):
                Path(d, f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            Path(d, 'held-zhja.json').write_text(json.dumps(['点头。']))
            main(d, Path(d, 'raw.jsonl'))
            train, dev, redo = ([json.loads(line) for line in Path(d, f'{n}.jsonl').read_text().splitlines()] for n in ('translated-train', 'translated-dev', 'redo'))
        n = {(r['en'], r['lang']): r['n'] for r in train}
        self.assertEqual({en for en, _ in n}, {'raises the left arm', 'raises the right arm', 'claps'})
        self.assertEqual(len({n[f'raises the {s} arm', lang] for s in ('left', 'right') for lang in ('zh', 'ja')}), 1)
        self.assertEqual(sorted(set(n.values())), [0, 1] if n['claps', 'zh'] == 0 else [0, 2])
        self.assertEqual(([r['en'] for r in dev], [r['text'] for r in redo]), (['sits', 'sits'], ['bows']))


if __name__ == '__main__':
    unittest.main()
