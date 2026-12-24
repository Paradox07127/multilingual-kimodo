"""usage: write.py URL OUT.jsonl [LOAD]     ask a local OpenAI-compatible server for new motion sentences; a rerun does the missing requests
       write.py join OLD_DIR OUT.jsonl NEW_DIR     add them to a training folder: NEW_DIR/split.jsonl, new.jsonl (for teacher.py), translated-train.jsonl, -dev.jsonl
Four kinds: everyday requests as people word them, two actions in either order, the same action on either side, counts and manner.
Every meaning has one full English sentence, which the teacher encodes, and several Chinese and Japanese wordings of it."""
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from batches import SIDES, read
from collect import same
from data import OTHER, meaning, mirror

PART = ['the face and head', 'one hand', 'both hands', 'the arms', 'the shoulders', 'the upper body', 'the hips and waist', 'one leg', 'both legs and feet', 'the whole body standing', 'the whole body low to the ground', 'the whole body moving about']
SCENE = ['housework', 'cooking and eating', 'getting dressed and grooming', 'office work', 'studying', 'waiting for someone', 'meeting a friend', 'saying no', 'agreeing', 'being teased', 'winning', 'losing', 'bad weather', 'hot weather',
         'feeling ill', 'just woken up', 'very tired', 'proud', 'shy', 'angry', 'jealous', 'scared', 'surprised', 'bored', 'in love', 'grieving', 'playing with a pet', 'playing with a child', 'a sport', 'a workout', 'stretching',
         'a dance move', 'playing an instrument', 'a martial art', 'pretending to be an animal', 'pretending to be a machine', 'a magic trick', 'a stage performance', 'a photo pose', 'a ceremony', 'a festival', 'shopping', 'travelling',
         'using a phone', 'using a tool', 'carrying things', 'cleaning up', 'gardening', 'giving directions', 'asking for something', 'apologising', 'comforting someone', 'warning someone', 'keeping a secret', 'listening closely',
         'looking for something', 'thinking hard', 'having an idea', 'showing off', 'greeting an elder']
ASK = {
    'everyday': (8, '''Write {n} different things a user could ask a 3D character to do. Topic: {scene}. Movement mainly of {part}.
"en": one plain sentence that starts with "A person" and says which body parts move and how, so that someone who has never heard the idiom could act it out. Name left or right only if the wordings do too.
"zh": three ways a Chinese speaker would ask for it aloud, 2 to 10 characters each, different words, everyday or idiomatic, with no subject.
"ja": three ways a Japanese speaker would ask for it aloud, short, different words, with no subject.'''),
    'order': (6, '''Write {n} pairs of movements that a 3D character does one after the other. Topic: {scene}. Movement mainly of {part}. The two movements of a pair must be clearly different and possible in either order.{sides}
Give each pair twice, first one order and then the other, with the same words for each movement:
"en" and "en_reversed": one plain sentence each that starts with "A person", with the two joined by then, before, after or a comma, never by "while".
"zh" and "zh_reversed", "ja" and "ja_reversed": two natural wordings each that keep the order, one a full sentence and one a short spoken request with no subject. The n-th wordings of both orders match each other.'''),
    'side': (6, '''Write {n} movements of a 3D character that use the LEFT side: the left hand, arm, leg or foot, a turn or lean to the left, or one hand touching the other side of the body. Topic: {scene}. Movement mainly of {part}.
"en": one plain sentence that starts with "A person" and says left (and right, where the other side takes part).
"zh" and "ja": two natural wordings each that say the same sides, one a full sentence and one a short spoken request with no subject.'''),
    'count': (8, '''Write {n} movements of a 3D character in which {what} matters. Topic: {scene}. Movement mainly of {part}.
"en": one plain sentence that starts with "A person" and states it.
"zh" and "ja": two natural wordings each that state it too, one a full sentence and one a short spoken request with no subject.''')}
WHAT = ['the number of repetitions, from once to five times,', 'the speed, slow or fast,', 'the size of the movement, tiny or huge,', 'the mood it is done in']
SHARE = {'everyday': 1.3 * 2500 / 8, 'order': 1.3 * 750 / 6, 'side': 1.3 * 375 / 6, 'count': 1.3 * 250 / 8}  # requests; a quarter is lost to repeats and rules
RULES = '''One person moves, alone; things and other people may be named but nothing about them is needed. Only what a body can do in about four seconds. No camera, clothes, place or feelings that cannot be seen. Chinese is simplified. Reply with JSON only.'''


def requests():
    r = random.Random(1224)
    out = []
    for kind, n in SHARE.items():
        cells = [(s, p) for s in SCENE for p in PART]
        r.shuffle(cells)
        for i in range(round(n)):
            scene, part = cells[i % len(cells)]
            sides = ' Both movements use the same kind of limb, one the left and one the right.' if i % 3 == 0 else ''
            out.append((f'{kind} {i}', kind, ASK[kind][1].format(n=ASK[kind][0], scene=scene, part=part, sides=sides, what=WHAT[i % 4])))
    return out


def schema(kind):
    words = {'type': 'array', 'items': {'type': 'string'}, 'minItems': 3 if kind == 'everyday' else 2, 'maxItems': 3 if kind == 'everyday' else 2}
    keys = {'en': {'type': 'string'}, 'zh': words, 'ja': words}
    if kind == 'order':
        keys |= {f'{k}_reversed': v for k, v in keys.items()}
    return {'type': 'array', 'minItems': ASK[kind][0], 'maxItems': ASK[kind][0], 'items': {'type': 'object', 'properties': keys, 'required': list(keys), 'additionalProperties': False}}


def ask(url, kind, text):
    body = {'model': 'translator', 'temperature': .9, 'max_tokens': 6000, 'chat_template_kwargs': {'reasoning_effort': 'low'}, 'messages': [{'role': 'system', 'content': RULES}, {'role': 'user', 'content': text}],
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'movements', 'schema': schema(kind)}}}
    with urllib.request.urlopen(urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=900) as r:
        answer = json.load(r)['choices'][0]
    return json.loads(answer['message']['content']) if answer['finish_reason'] == 'stop' else []


def write(url, target, load=128):
    done = {r['id'] for r in read(target)} if Path(target).exists() else set()
    with ThreadPoolExecutor(int(load)) as pool, open(target, 'a', encoding='utf-8', buffering=1) as f:
        waiting = {pool.submit(ask, url, kind, text): (i, kind) for i, kind, text in requests() if i not in done}
        for future in as_completed(waiting):
            i, kind = waiting[future]
            f.write(json.dumps({'id': i, 'kind': kind, 'items': future.result()}, ensure_ascii=False) + '\n')


def swapped(text):
    return re.sub(r'\b(left|right)\b', lambda m: OTHER[m[0]], text)


def meanings(answers):
    """-> {kind, pair, en, zh, ja}; both members of a pair share its name."""
    for a in answers:
        for n, m in enumerate(a['items']):
            pair = f"{a['id']}.{n}"
            if a['kind'] == 'order':
                yield {'kind': 'order', 'pair': pair, 'en': m['en'], 'zh': m['zh'], 'ja': m['ja']}
                yield {'kind': 'order', 'pair': pair, 'en': m['en_reversed'], 'zh': m['zh_reversed'], 'ja': m['ja_reversed']}
            elif a['kind'] == 'side':
                yield {'kind': 'side', 'pair': pair, **m}
                yield {'kind': 'side', 'pair': pair, 'en': swapped(m['en']), 'zh': [t.translate(SIDES) for t in m['zh']], 'ja': [t.translate(SIDES) for t in m['ja']]}
            else:
                yield {'kind': a['kind'], 'pair': None, **m}


def fits(m):
    """The rules every wording must keep: script, sides as in the English, the order kept in words."""
    en = m['en']
    if not re.match(r'A person \w', en) or not 4 <= len(en.split()) <= 45:
        return False
    for lang in ('zh', 'ja'):
        for t in m[lang]:
            if re.search('[A-Za-z]', t) or not t.strip() or lang == 'zh' and re.search('[ぁ-ヺ]', t) or '左右' in t and m['kind'] == 'side':
                return False
            try:
                t.encode('gb2312' if lang == 'zh' else 'cp932')
            except UnicodeEncodeError:
                return False
            for side, mark in (('left', '左'), ('right', '右')):
                if (mark in t.replace('左右', '')) != bool(re.search(rf'\b{side}\b', en)) and (mark in t.replace('左右', '') or m['kind'] in ('side', 'order')):
                    return False
    return True


def join(old, answers, new):
    old, new, r = Path(old), Path(new), random.Random(1225)
    rows = read(old / 'split.jsonl')
    held = json.loads((old / 'held-zhja.json').read_text(encoding='utf-8'))
    english = json.loads((old / 'held.json').read_text(encoding='utf-8'))  # the English test prompts
    said = {k for t in english + [row['text'] for row in rows] for m in [meaning(t)] for k in (m, mirror(m))}
    blocked = {k for t in held + [x['text'] for n in ('dev', 'test') for x in read(old / f'translated-{n}.jsonl')] for k in (same(t), same(t).translate(SIDES))}
    known, groups = set(), {}
    for m in meanings(read(answers)):
        groups.setdefault(m['pair'] or f"{m['kind']} {m['en']}", []).append(m)
    kept = []
    for name, g in groups.items():
        keys = [meaning(m['en']) for m in g]
        if len(g) != (2 if g[0]['pair'] else 1) or len(set(keys)) != len(g) or not all(map(fits, g)) or any(k in said or k in known for k in keys):
            continue
        for lang in ('zh', 'ja'):  # a wording lost to a test sentence goes from both members of a pair
            fine = [i for i in range(len(g[0][lang])) if not any(same(m[lang][i]) in blocked for m in g) and len({m[lang][i] for m in g}) == len(g)]
            for m in g:
                m[lang] = list(dict.fromkeys(m[lang][i] for i in fine))
        if all(m['zh'] and m['ja'] for m in g) and len({len(m['zh']) for m in g}) == len({len(m['ja']) for m in g}) == 1:
            known |= {k for key in keys for k in (key, mirror(key))}
            kept.append((name, g))
    r.shuffle(kept)
    per = {}
    for name, g in kept:
        per.setdefault(g[0]['kind'], []).append((name, g))
    made, train, dev = [], read(old / 'translated-train.jsonl'), read(old / 'translated-dev.jsonl')
    n = max(x['n'] for x in train) + 2
    for kind, gs in per.items():
        for i, (name, g) in enumerate(gs):
            part = 'dev' if i < .06 * len(gs) else 'train'
            for m in g:
                made.append({'text': m['en'], 'source': 'written', 'kind': kind, 'group': name, 'split': part, 'tags': [], **({'pair': name} if m['pair'] else {})})
                for lang in ('zh', 'ja'):
                    (dev if part == 'dev' else train).extend({'n': n, 'en': m['en'], 'lang': lang, 'text': t} for t in (m[lang][-1:] if part == 'dev' else m[lang]))
            n += 1
        print(kind, 'meanings', sum(len(g) for _, g in gs), 'of', sum(m['kind'] == kind for g in groups.values() for m in g))
    new.mkdir(parents=True, exist_ok=True)
    for name, rs in (('split', rows + made), ('new', made), ('translated-train', train), ('translated-dev', dev)):
        (new / f'{name}.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rs), encoding='utf-8')


if __name__ == '__main__':
    join(*sys.argv[2:]) if sys.argv[1] == 'join' else write(*sys.argv[1:])
