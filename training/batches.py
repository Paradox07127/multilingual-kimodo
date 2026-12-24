"""What a training run reads: the sentences of each language with the row of their English original in the teacher's matrix.
A batch is a function of the seed and the step alone, so a resumed run sees the batches it would have seen."""
import json
import random
import re
from functools import lru_cache
from pathlib import Path

from data import mirror, norm

LANGUAGES = ('en', 'zh', 'ja')
SIDES = str.maketrans('左右', '右左')
BOTH_WAYS = re.compile('左右|右左|时针|時計')  # words that exchanging the two characters would break, or that turn without them


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def load(folder, translated):
    """-> rows, train, dev. rows are split.jsonl's, one per teacher vector; train and dev map a language to its (text, row) list.
    TRANSLATED keeps the translations of the first so many sentences, in the order of collect.py. dev has the same sentences in every language.
    Sentences whose source is `written` go to pools of their own, en+ and so on, so that a batch can hold a fixed number of them."""
    folder = Path(folder)
    rows = read(folder / 'split.jsonl')
    at = {r['text']: i for i, r in enumerate(rows)}
    found = {}
    for part in ('train', 'dev'):
        found[part] = {'en': [], 'zh': [], 'ja': []}
        for r in read(folder / f'translated-{part}.jsonl'):
            if rows[at[r['en']]]['split'] != part:
                raise ValueError(f"translated-{part}.jsonl holds a {rows[at[r['en']]]['split']} sentence: {r['en']}")
            if part == 'dev' or r['n'] < translated:
                found[part][r['lang']].append((r['text'], at[r['en']]))
    found['train']['en'] = [(r['text'], i) for i, r in enumerate(rows) if r['split'] == 'train']
    both = {i for _, i in found['dev']['zh']} & {i for _, i in found['dev']['ja']}
    found['dev'] = {'en': [(rows[i]['text'], i) for i in sorted(both)], **{k: sorted((x for x in found['dev'][k] if x[1] in both), key=lambda x: x[1]) for k in ('zh', 'ja')}}
    for part in found.values():
        for lang in LANGUAGES:
            new = [x for x in part[lang] if rows[x[1]]['source'] == 'written']
            if new:
                part[lang + '+'], part[lang] = new, [x for x in part[lang] if rows[x[1]]['source'] != 'written']
    return rows, found['train'], found['dev']


class Batches:
    """Every language's pool is gone through in a new random order each time, a sentence and its left / right mirror side by side.
    Two rows with the same `pair`, such as two actions in either order, count as mirrors too.
    With SECOND, a translation is worded like its left / right mirror's, with the sides exchanged, every other time it is read."""

    def __init__(self, rows, pools, sizes, seed, second=False):
        self.pools, self.sizes, self.seed = pools, sizes, seed
        at = {norm(r['text']): i for i, r in enumerate(rows)}
        self.mirror = {i: at[m] for k, i in at.items() if (m := mirror(k)) != k and m in at}
        twins = {}
        for i, r in enumerate(rows):
            if r.get('pair') is not None:
                twins.setdefault(r['pair'], []).append(i)
        self.mirror |= {i: j for a, b in twins.values() for i, j in ((a, b), (b, a))}
        self.units, self.second = {}, {}
        for lang, pool in pools.items():
            place = {}
            for n, (_, row) in enumerate(pool):  # a written sentence has several wordings; the k-th goes with the k-th of its mirror
                place.setdefault(row, []).append(n)
            text = {row: t for t, row in pool if second and re.search('[左右]', t) and not BOTH_WAYS.search(t)}
            self.second[lang] = {row: text[m].translate(SIDES) for row in place if (m := self.mirror.get(row)) in text and rows[row].get('kind') != 'order'}
            other = {n: m for row, ns in place.items() for n, m in zip(ns, place.get(self.mirror.get(row), [None] * len(ns)), strict=True)}
            self.units[lang] = [[n] if m is None else [n, m] for n, m in other.items() if m is None or n < m]
        self.order = lru_cache(maxsize=2 * len(pools))(self._order)

    def _order(self, lang, epoch):
        units = self.units[lang][:]
        random.Random(f'{self.seed} {lang} {epoch}').shuffle(units)
        return [n for unit in units for n in unit]

    def batch(self, step):
        """-> texts, rows, languages, and the pairs of places in the batch that hold a sentence and its mirror."""
        texts, where, langs, pairs = [], [], [], []
        for lang, size in self.sizes.items():
            pool = self.pools[lang]
            for p in range(step * size, (step + 1) * size):
                text, row = pool[self.order(lang, p // len(pool))[p % len(pool)]]
                if langs and langs[-1] == lang and self.mirror.get(row) == where[-1]:
                    pairs.append((len(where) - 1, len(where)))
                texts.append(self.second[lang].get(row, text) if (row + p // len(pool)) % 2 else text)
                where.append(row)
                langs.append(lang)
        return texts, where, langs, pairs
