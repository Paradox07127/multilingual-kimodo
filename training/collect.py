"""usage: collect.py DIR RAW.jsonl [REDONE.jsonl]
Keep the translations no rule objects to, from RAW or else from the second try in REDONE -> DIR/translated-train.jsonl, -dev, -test.
DIR holds split.jsonl, pick.jsonl and held-zhja.json, the Chinese and Japanese test prompts; a training translation that reads like one of
them, or like one of dev or test, is left out. The rows with n < k are a fair smaller set. Without REDONE also DIR/redo.jsonl, the sentences to translate again."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from batches import read
from data import ORDER, units
from translate import LANGUAGE, flags


SUBJECT = re.compile('^(?:有人|某人|他|她|(?:一个|这个|那个|一名|这名)(?:男人|女人|男子|女子|男的|女的|人物|人)|(?:(?:この|その|ある)?(?:人物|人|男性|女性|男の人|女の人|男|女)|彼女?|誰か)[はが])')
SWAP = str.maketrans('左右', '右左')


def same(text):
    """A Chinese or Japanese sentence without its subject and punctuation."""
    return SUBJECT.sub('', re.sub(r'\W', '', text))


def apart(kept, held):
    """Without the rows of a later split that read like a row of an earlier one, like a test prompt, or like the mirror of either,
    and without a second row of the same words."""
    blocked, out = {k for t in held for k in (same(t), same(t).translate(SWAP))}, []
    for split in ORDER:
        rows = {(r['lang'], r['text']): r for r in reversed(kept) if r['split'] == split and same(r['text']) not in blocked}
        blocked |= {k for _, t in rows for k in (same(t), same(t).translate(SWAP))}
        out += rows.values()
    return out


def numbered(kept):
    """The sentences left in both languages; `n` counts them in random order, and a sentence and its mirror share one n."""
    by, out, n = {}, [], 0
    for r in kept:
        by.setdefault(r['en'], {})[r['lang']] = r
    for unit in units([{'text': en} for en in sorted(by) if len(by[en]) == len(LANGUAGE)]):
        out += [{'n': n, 'en': r['text'], 'lang': lang, 'text': by[r['text']][lang]['text']} for r in unit for lang in LANGUAGE]
        n += len(unit)
    return out


def collect(picked, *tries):
    """-> kept, and the (sentence, language) pairs that failed every try."""
    made = [{(r['en'], r['lang']): r['text'] for r in t} for t in tries]
    kept, failed = [], []
    for r in picked:
        for lang in LANGUAGE:
            good = next((t[r['text'], lang] for t in made if (r['text'], lang) in t and not flags(r['text'], t[r['text'], lang], lang)), None)
            if good is None:
                failed.append((r, lang))
            else:
                kept.append({'split': r['split'], 'en': r['text'], 'lang': lang, 'text': good})
    return kept, failed


def main(out, raw, redone=None):
    split_of = {r['text']: r['split'] for r in read(Path(out, 'split.jsonl'))}
    picked = [{**r, 'split': split_of[r['text']]} for r in read(Path(out, 'pick.jsonl'))]
    clean, failed = collect(picked, read(raw), *([read(redone)] if redone else []))
    kept = apart(clean, json.loads(Path(out, 'held-zhja.json').read_text(encoding='utf-8')))
    print('picked', len(picked), 'said before or in a test', len(clean) - len(kept))
    for split in ORDER:
        rows = numbered([r for r in kept if r['split'] == split])
        Path(out, f'translated-{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        print(split, dict(Counter(r['lang'] for r in rows)))
    print('failed', dict(Counter(lang for _, lang in failed)))
    if not redone:
        again = list({r['text']: r for r, _ in failed}.values())
        Path(out, 'redo.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in again), encoding='utf-8')


if __name__ == '__main__':
    main(*sys.argv[1:])
