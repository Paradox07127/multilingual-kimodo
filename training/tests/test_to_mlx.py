"""A tiny random student of the real base model's kind goes through the conversion; the service must then give the vectors torch gave."""
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'training'), str(ROOT / 'motion')]
TEXTS = ['a person waves', '一个 人 向前 走', '人 が 左 を 向く', 'a person walks and then turns left']


@unittest.skipUnless(all(map(find_spec, ('torch', 'peft', 'mlx', 'mlx_lm'))), 'needs the motion environment of a Mac')
class ConversionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import train
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import EuroBertConfig, EuroBertModel, PreTrainedTokenizerFast
        cls.folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        base = cls.folder / 'base'
        words = sorted({w for t in TEXTS for w in t.split()} | {'Document', ':'})
        vocabulary = {w: i for i, w in enumerate(['<pad>', '<unk>', '<s>', '</s>', *words])}
        tokenizer = Tokenizer(models.WordLevel(vocabulary, '<unk>'))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.post_processor = processors.TemplateProcessing('<s> $A </s>', special_tokens=[('<s>', 2), ('</s>', 3)])
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='<pad>', unk_token='<unk>').save_pretrained(base)
        torch.manual_seed(1)
        EuroBertModel(EuroBertConfig(vocab_size=len(vocabulary), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                     pad_token_id=0, bos_token_id=2, eos_token_id=3, mask_token_id=1, rope_parameters={'rope_type': 'default', 'rope_theta': 10000.})).save_pretrained(base)
        cls.student = train.Student(base, 'Movement. Document: ', 'last', 4, 8, 0., 'cpu', torch.float32).eval()
        with torch.no_grad():  # LoRA's B half and the residual's last layer start at zero, which would hide a mistake in them
            for p in cls.student.trained:
                p.add_(torch.randn_like(p) * .05)
        torch.save({'config': {'base': 'jina', 'instruction': 'Movement. ', 'alpha': 8, 'rank': 4}, 'student': cls.student.state()}, cls.folder / 'last.pt')
        from text_encoder_multilingual import MultilingualEncoder
        from to_mlx import convert
        cls.encoders = {}
        for bits in (16, 8):
            convert(base, cls.folder / 'last.pt', cls.folder / f'mlx-{bits}', bits)
            cls.encoders[bits] = MultilingualEncoder(cls.folder / f'mlx-{bits}')

    def test_the_service_gives_the_vectors_and_act_guesses_of_training(self):
        import torch
        for bits, least in ((16, .9995), (8, .999)):
            for text in TEXTS:
                with torch.no_grad():
                    vector, acts = self.student([text])
                made, guessed = self.encoders[bits].embed(text)
                want = vector[0].numpy()
                self.assertGreater(made @ want / np.linalg.norm(made) / np.linalg.norm(want), least, (bits, text))
                self.assertAlmostEqual(np.linalg.norm(made) / np.linalg.norm(want), 1, delta=.01)
                self.assertEqual(guessed, tuple((acts[0] > 0).tolist()))

    def test_the_mac_check_finds_no_new_error_in_an_exact_copy(self):
        import torch
        from check_mlx import check
        from export_dev import export
        rows = [{'text': t} for t in TEXTS]
        pool = [(t, i) for i, t in enumerate(TEXTS)]
        teacher = torch.randn(len(TEXTS), 4096)
        weights = [torch.eye(4096)[i::4] for i in range(4)]
        dev = export(self.student, rows, dict.fromkeys(('en', 'zh', 'ja'), pool), teacher, weights, [1024.] * 4)
        result = check(dev, self.encoders[16])
        for lang in ('en', 'zh', 'ja'):
            self.assertGreater(result[lang]['error'], .5)  # nothing was trained
            self.assertLess(abs(result[lang]['added']), .002)


if __name__ == '__main__':
    unittest.main()
