"""usage: data.py CORPUS_DIR HELD.json OUT_DIR
Split the English motion sentences by source clip and pick the ones to translate -> OUT_DIR/split.jsonl, pick.jsonl
(63,000 of train, so that 60,000 are left after the bad translations, then 1,500 of dev and 400 of test).
HumanML3D follows its official lists; SEED clips that share a propagated annotation stay together, 4% dev and 4% test.
A sentence of test (or dev) keeps its mirror and its rewordings of the subject, articles and possessives out of the splits after it."""
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ORDER = ('test', 'dev', 'train')
SUBJECT = re.compile(r'^(?:(?:a|the|this|an) )?(?:(?:male|female|stick|sim|toon|person|man|woman|boy|girl|figure|character|human|individual|guy|subject|actor|dancer|someone|somebody|he|she|they) )+(?:is |are )?')
SMALL = re.compile(r'\b(?:his|her|their|its|the|a|an) ')
SIDES = [('left', 'right'), ('leftward', 'rightward'), ('leftwards', 'rightwards'), ('clockwise', 'counterclockwise')]
OTHER = {**dict(SIDES), **{b: a for a, b in SIDES}}
TAGS = {'side': r'\b(left|right)\b', 'direction': r'\b(forwards?|backwards?|sideways|clockwise|counter ?clockwise|upwards?|downwards?)\b',
        'count': r'\b(one|two|three|four|five|six|several|\d+) (times?|steps?|circles?|laps?)\b|\b(once|twice)\b', 'sequence': r'\b(then|before|after|followed by|while)\b',
        'hands': r'\b(hands?|arms?|elbows?|palms?|fists?|fingers?|wrists?)\b', 'head': r'\b(head|chin|face|cheeks?|forehead|mouth|ears?|neck)\b',
        'manner': r'\b(happily|sadly|shyly|excited(ly)?|angr(y|ily)|tired(ly)?|nervous(ly)?|proud(ly)?|cheerful(ly)?|gentl[ey]|playful(ly)?|joyful(ly)?|confident(ly)?|bored|scared|embarrassed)\b',
        'travel': r'\b(walk\w*|runs?|running|jog\w*|steps?|stepping|march\w*|crawl\w*|jump\w*|hop\w*|skip\w*|climb\w*)\b',
        'floor': r'\b(floor|ground|sits?|sitting|kneel\w*|lies|lying|chair|ball|stairs?|box|rail|weapon|sword|gun|rifle)\b'}
TAGS = {k: re.compile(v) for k, v in TAGS.items()}


def norm(text):
    return re.sub(r'\b(?:counter|anti) ?clockwise\b', 'counterclockwise', re.sub(r'\W+', ' ', text.lower())).strip()


def meaning(text):
    return SMALL.sub('', SUBJECT.sub('', norm(text)))


def mirror(key):
    return ' '.join(OTHER.get(w, w) for w in key.split())


def units(rows):
    """The sentences in random order, each with its left / right mirror if ROWS has it."""
    at, out = {norm(r['text']): r for r in rows}, []
    for k, r in at.items():
        other = at.get(mirror(k))
        if other is None or other is r:
            out.append([r])
        elif k < mirror(k):
            out.append([r, other])
    random.Random(8).shuffle(out)
    return out


def seed_groups(timelines):
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    stem = lambda name: re.split(r'__A\d+', name)[0]
    for d in timelines:
        if d['propagated_from_filename']:
            parent[root(stem(d['filename']))] = root(stem(d['propagated_from_filename']))
    return lambda name: root(stem(name))


def split(humanml, timelines, official, held):
    side = {clip: {'val': 'dev'}.get(k, k) for k, clips in official.items() for clip in clips}
    found = defaultdict(list)
    for clip, texts in humanml.items():
        if clip.lstrip('M') in side:
            found[side[clip.lstrip('M')]] += [(t, 'humanml3d', clip.lstrip('M')) for t in texts]
    group = seed_groups(timelines)
    names = sorted({group(d['filename']) for d in timelines})
    random.Random(42).shuffle(names)
    n = round(.04 * len(names))
    where = {g: 'dev' if i < n else 'test' if i < 2 * n else 'train' for i, g in enumerate(names)}
    for d in timelines:
        g = group(d['filename'])
        found[where[g]] += [(t, 'seed', g) for t in [d['overview_description']] + [e['description'] for e in d['events']]]
    rows, blocked = [], {meaning(t) for t in held}
    for name in ORDER:
        seen, out = set(), set() if name == 'test' else blocked | {mirror(k) for k in blocked}
        for text, source, g in found[name]:
            text = ' '.join(text.split())
            k, m = norm(text), meaning(text)
            if not 2 <= len(k.split()) <= 90 or k in seen or m in out:
                continue
            seen.add(k)
            blocked.add(m)
            rows.append({'text': text, 'source': source, 'group': g, 'split': name, 'tags': [t for t, r in TAGS.items() if r.search(k)]})
    return rows


def pick(rows, n):
    """n training sentences to translate: every count and manner sentence, then mostly short ones about the upper body, both sides
    of a left / right pair together."""
    rows = [r for r in rows if r['split'] == 'train']
    random.Random(7).shuffle(rows)
    by_key, chosen, cells = {norm(r['text']): r for r in rows}, {}, defaultdict(list)

    def take(r):
        chosen[norm(r['text'])] = r
        other = by_key.get(mirror(norm(r['text'])))
        if other:
            chosen[norm(other['text'])] = other
    for r in rows:
        if {'count', 'manner'} & set(r['tags']):
            take(r)
        upper = {'hands', 'head'} & set(r['tags']) and not {'travel', 'floor'} & set(r['tags'])
        cells[len(r['text'].split()) <= 12, bool(upper)].append(r)
    left = n - len(chosen)
    for cell, share in (((True, True), .45), ((False, True), .15), ((True, False), .2), ((False, False), .2)):
        goal = len(chosen) + share * left
        for r in cells[cell]:
            if len(chosen) >= goal:
                break
            take(r)
    for r in rows:
        if len(chosen) >= n:
            break
        take(r)
    return list(chosen.values())


def main(corpus, held, out):
    corpus, out = Path(corpus), Path(out)
    humanml = {}
    with zipfile.ZipFile(corpus / 'raw/humanml3d-texts.zip') as z:
        for n in z.namelist():
            if n.endswith('.txt'):
                humanml[Path(n).stem] = [t for t in (line.split('#')[0].strip() for line in z.read(n).decode('utf-8', 'ignore').splitlines()) if t]
    timelines = [json.loads(line) for line in (corpus / 'raw/seed-timelines.jsonl').open(encoding='utf-8')]
    rows = split(humanml, timelines, json.loads((corpus / 'raw/humanml3d-split.json').read_text()), json.loads(Path(held).read_text()))
    picked = pick(rows, 63000) + [r for unit in units([r for r in rows if r['split'] == 'dev']) for r in unit][:1500]
    for source, n in (('humanml3d', 230), ('seed', 170)):
        picked += random.Random(9).sample([r for r in rows if r['split'] == 'test' and r['source'] == source], n)
    out.mkdir(parents=True, exist_ok=True)
    for name, rs in (('split', rows), ('pick', picked)):
        (out / f'{name}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rs), encoding='utf-8')
    for name, rs in [(s, [r for r in rows if r['split'] == s]) for s in ORDER] + [('pick', picked)]:
        print(name, len(rs), 'groups', len({r['group'] for r in rs}), 'short', sum(len(r['text'].split()) <= 12 for r in rs),
              dict(Counter(r['source'] for r in rs)), dict(Counter(t for r in rs for t in r['tags'])))


if __name__ == '__main__':
    main(*sys.argv[1:])
