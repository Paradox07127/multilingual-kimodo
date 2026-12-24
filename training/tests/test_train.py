import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batches import Batches, load  # noqa: E402

ACTS = ['waves', 'bows', 'jumps', 'kicks', 'claps', 'sits', 'nods', 'stretches']
ROWS = [{'text': f'a person {act} with the {side} side', 'split': split, 'source': source} for split, source in (('train', 'seed'), ('dev', 'humanml3d'), ('dev', 'seed'))
        for act in (ACTS if split == 'train' else [f'{source} {a}' for a in ACTS]) for side in ('left', 'right')]


def write(folder, train, dev):
    for name, rows in (('split', ROWS), ('translated-train', train), ('translated-dev', dev)):
        (Path(folder) / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


def translated(split):
    return [{'n': n, 'en': r['text'], 'lang': lang, 'text': f"{lang} {r['text']}"} for n, r in enumerate(r for r in ROWS if r['split'] == split) for lang in ('zh', 'ja')]


class BatchesTest(unittest.TestCase):
    def test_a_sentence_of_another_split_among_the_training_translations_stops_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            write(d, translated('train') + translated('dev')[:1], translated('dev'))
            with self.assertRaisesRegex(ValueError, 'holds a dev sentence'):
                load(d, 60000)

    def test_dev_compares_the_languages_on_the_same_sentences(self):
        with tempfile.TemporaryDirectory() as d:
            dev = translated('dev')
            write(d, translated('train'), dev[1:3] + dev[4:])  # the first lacks its Chinese, the second its Japanese
            _, train, dev = load(d, 4)
        self.assertEqual(len(train['zh']), 4)
        self.assertEqual([i for _, i in dev['en']], [i for _, i in dev['zh']])
        self.assertEqual([i for _, i in dev['en']], [i for _, i in dev['ja']])
        self.assertEqual(len(dev['en']), sum(r['split'] == 'dev' for r in ROWS) - 2)

    def test_an_epoch_has_every_sentence_once_and_mirrors_meet_in_a_batch(self):
        pool = [(r['text'], i) for i, r in enumerate(ROWS) if r['split'] == 'train']
        batches = Batches(ROWS, {'en': pool}, {'en': 4}, 0)
        steps = [batches.batch(s) for s in range(len(pool) // 4)]
        self.assertEqual(sorted(i for _, where, _, _ in steps for i in where), [i for _, i in pool])
        for texts, _, _, pairs in steps:
            self.assertEqual(len(pairs), 2)
            for a, b in pairs:
                self.assertEqual({texts[a].replace('left', 'right'), texts[b].replace('left', 'right')}, {texts[a].replace('left', 'right')})


    def test_written_sentences_fill_their_own_share_of_a_batch_and_a_pair_meets_there(self):
        rows = ROWS + [{'text': f'a person {a} and then {b}', 'split': 'train', 'source': 'written', 'pair': k}
                       for k, (x, y) in enumerate((('sits', 'waves'), ('bows', 'jumps'))) for a, b in ((x, y), (y, x))]
        with tempfile.TemporaryDirectory() as d:
            made = [{'n': n, 'en': r['text'], 'lang': lang, 'text': f"{lang} {r['text']}"} for n, r in enumerate(r for r in rows if r['split'] == 'train') for lang in ('zh', 'ja')]
            write(d, made, translated('dev'))
            (Path(d) / 'split.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            rows, train, dev = load(d, 60000)
        self.assertEqual([len(train[k]) for k in ('en', 'en+', 'zh+')], [16, 4, 4])
        self.assertNotIn('en+', dev)
        texts, where, langs, pairs = Batches(rows, train, {'en': 4, 'zh+': 2}, 0).batch(0)
        self.assertEqual(langs, ['en'] * 4 + ['zh+'] * 2)
        self.assertIn((4, 5), pairs)
        self.assertEqual(rows[where[4]]['pair'], rows[where[5]]['pair'])

    def test_every_other_reading_words_a_sentence_like_its_mirror_with_the_sides_exchanged(self):
        rows = [{'text': f'a person raises the {side} {part}'} for part in ('hand', 'leg') for side in ('left', 'right')] + [{'text': 'a person sways'}]
        pool = [('他举起左手', 0), ('一个人把右手抬高', 1), ('左右晃着抬左腿', 2), ('抬起右腿', 3), ('摇晃', 4)]
        batches = Batches(rows, {'zh': pool}, {'zh': 5}, 0, second=True)
        read = [dict(zip(batches.batch(s)[1], batches.batch(s)[0])) for s in range(2)]
        self.assertEqual({read[0][0], read[1][0]}, {'他举起左手', '一个人把左手抬高'})
        self.assertEqual({read[0][1], read[1][1]}, {'一个人把右手抬高', '他举起右手'})
        self.assertEqual({read[0][3], read[1][3]}, {'抬起右腿'})  # its mirror sways left and right, which has no other side
        self.assertEqual({read[0][4], read[1][4]}, {'摇晃'})
        plain = Batches(rows, {'zh': pool}, {'zh': 5}, 0)
        self.assertEqual(sorted(plain.batch(1)[0]), sorted(t for t, _ in pool))

    def test_the_other_order_of_two_acts_is_not_taken_for_a_mirror(self):
        rows = [{'text': t, 'split': 'train', 'source': 'written', 'kind': 'order', 'pair': 'p'} for t in ('waves the left hand, then sits', 'sits, then waves the left hand')]
        pool = [('先挥左手再坐下', 0), ('坐下以后挥左手', 1)]
        batches = Batches(rows, {'zh': pool}, {'zh': 2}, 0, second=True)
        for step in range(4):
            texts, where, _, _ = batches.batch(step)
            self.assertEqual([pool[row][0] for row in where], texts)

@unittest.skipUnless(find_spec('torch') and find_spec('peft'), 'needs the training environment')
class TrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model
        cls.folder = tempfile.TemporaryDirectory()
        words = sorted({w for r in ROWS for w in r['text'].split()} | {'zh', 'ja'})
        tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(['<pad>', '<unk>', *words])}, '<unk>'))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='<pad>', unk_token='<unk>').save_pretrained(cls.folder.name)
        torch.manual_seed(1)
        Qwen3Model(Qwen3Config(vocab_size=len(words) + 2, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                               head_dim=16)).save_pretrained(cls.folder.name)
        cls.teacher = torch.randn(len(ROWS), 4096)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def student(self, pool='last', **more):
        import torch
        import train
        torch.manual_seed(0)
        return train.Student(self.folder.name, '', pool, 4, 8, .1, 'cpu', torch.float32, **more)

    def run_to(self, out, stop=None, **more):
        """Train 12 steps; STOP breaks off after the checkpoint at that step."""
        import torch
        import train
        with tempfile.TemporaryDirectory() as d:
            write(d, [r for r in translated('train') if 'left' in r['en']], translated('dev'))  # no mirror pair among the translations
            rows, pools, dev = load(d, 60000)
        student = self.student(**more)
        error = train.Error([torch.eye(4096)[i::4] for i in range(4)], self.teacher)

        def log(line):
            if line['step'] == stop and 'lr/lora' in line:
                raise KeyboardInterrupt
        config = {**train.DEFAULTS, **more, 'steps': 12, 'every': 5, 'ridge': 16, 'swap': .1, 'lora_lr': 1e-2, 'sizes': {'en': 4, 'zh': 4, 'ja': 4}}
        train.train(config, out, student, rows, pools, dev, self.teacher, error, log)
        return student

    def test_a_resumed_run_ends_with_the_weights_of_an_unbroken_one(self):
        import torch
        with tempfile.TemporaryDirectory() as whole, tempfile.TemporaryDirectory() as broken:
            a = self.run_to(whole)
            with self.assertRaises(KeyboardInterrupt):
                self.run_to(broken, stop=10)
            b = self.run_to(broken)
        self.assertGreater(float(a.residual[2].weight.detach().abs().max()), 0)
        self.assertTrue(all(p.abs().max() > 0 for p in a.lora))  # LoRA's B half starts at zero
        for x, y in zip(a.trained, b.trained):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_a_resumed_run_of_the_whole_model_ends_with_the_weights_of_an_unbroken_one(self):
        import torch
        more = {'tune': 'all', 'layers': [1]}
        before = self.student(**more)
        with tempfile.TemporaryDirectory() as whole, tempfile.TemporaryDirectory() as broken:
            a = self.run_to(whole, **more)
            with self.assertRaises(KeyboardInterrupt):
                self.run_to(broken, stop=10, **more)
            b = self.run_to(broken, **more)
        changed = {k for (k, x), y in zip(before.base.state_dict().items(), a.base.state_dict().values()) if not torch.equal(x, y)}
        self.assertEqual({k for k in before.base.state_dict()} - changed, {'embed_tokens.weight'})
        for x, y in zip(a.trained, b.trained):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_a_sentence_has_the_same_vector_alone_and_in_a_padded_batch(self):
        import torch
        for pool, layers in (('last', ()), ('mean', ()), ('last', (1,))):
            student = self.student(pool, layers=layers).eval()
            texts = ['a person waves', 'a person bows with the left side', 'nods']
            together = student(texts)[0]
            for i, t in enumerate(texts):
                torch.testing.assert_close(student([t])[0][0], together[i], rtol=1e-4, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
