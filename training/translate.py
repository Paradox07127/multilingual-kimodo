"""usage: translate.py URL IN.jsonl OUT.jsonl [LOAD [EFFORT]]
Translate English motion sentences into Chinese and Japanese with a local OpenAI-compatible server, half of each as plain sentences
and half as short spoken phrases. One line per translation, written as it arrives; a rerun does the missing ones.
LOAD is the number of requests at once; EFFORT is off, low or high: how long the model reasons first. `flags` lists what the side, direction, count and script rules object to."""
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SYSTEM = '''You translate descriptions of human body movement from English into natural {language}. A motion generator reads your translation, so every physical detail must survive:
- which body part, left or right, the direction, how many times, the speed or mood, and the order of the actions;
- left and right are the moving person's own left and right;
- what the English leaves open stays open: if it does not say which hand, do not choose one or say "both"; add no detail and drop none.
- "turns (around) over the left shoulder" means the whole body turns round towards the left; it is not a look back over the shoulder;
- small words matter: across the body, out to the side, bent down, facing, onto, in place; bending is not falling, cross-legged is not kneeling;
- for a named exercise, dance or gesture use its usual {language} name, never a different exercise; if it has none, describe the movement;
- when someone turns, say that the body turns or changes direction (Chinese 转身, Japanese 体の向きを変える); when only the head turns, name the head;
- with several actions, translate each one, in order, and say again how often each repeats.
The English was typed by many people and has typos, wrong words that sound alike and doubled subjects ("person person"; "swats" for squats; "summer salt" for somersault; "sat it" for set it). Work out which movement the writer saw and translate that.
{style}
Write only {language} script, with no foreign words left in and no notes to yourself. Reply with the {language} text only.'''
STYLE = {('zh', 'plain'): 'Write one complete sentence in simplified Chinese; the subject is 一个人 or 他/她 as in the English.',
         ('zh', 'spoken'): 'Write it the way someone would say it aloud in simplified Chinese: short, everyday words, no subject.',
         ('ja', 'plain'): 'Write one complete sentence in Japanese, plain form (する/している); the subject is 人 or 彼/彼女 as in the English.',
         ('ja', 'spoken'): 'Write it the way someone would say it aloud in Japanese: short, everyday words, no subject, in the usual mix of kanji and kana.'}
LANGUAGE = {'zh': 'Chinese', 'ja': 'Japanese'}
RIGHT = r'\bright\b(?! (?:away|after|before|in front|behind|next|angle))'
RULES = [('left', r'\bleft\b', '左|逆时针', '左|反時計|ひだり'), ('right', RIGHT, '右|(?<!逆)顺时针', '右|(?<!反)時計|みぎ'),
         ('back', r'\bbackwards?\b', '(?<![然之最以])后|倒|退|背', '(?<!その)(?<!最)後|後方|うし|バック|背|下が|さが'), ('forward', r'\bforwards?\b', '(?<![之以])前|正面', '(?<!の)(?<!以)前|(?<![体手身顔胸腹足頭])の前|まえ|正面'),
         ('counterclockwise', r'\b(?:counter|anti)[ -]?clockwise\b', '逆时针', '反時計|左回'), ('clockwise', r'(?<!counter[ -])(?<!anti[ -])\bclockwise\b', '(?<!逆)顺时针|(?<!逆)顺时', '(?<!反)時計|右回'),
         ('twice', r'\b(?:twice|(?:two|2) (?:times|steps))\b', '两|二|2|俩', '二|2|２|ふた'), ('three', r'\b(?:three|3)\b', '三|3', '三|3|３|みっ'), ('four', r'\b(?:four|4)\b', '四|4', '四|4|４|よん|よっ'),
         ('five', r'(?<!high )(?<!low )\b(?:five|5)\b', '五|5', '五|5|５|いつつ')]


def flags(english, text, lang):
    """Rules the translation breaks: an English side, direction or number it lacks, or a side it adds."""
    sides = re.search(r'\b(?:left|right)(?: \w+)? and (?:\w+ )?(?:left|right)\b', english, re.I)  # "both hands" says it too
    out = [name for name, en, zh, ja in RULES if re.search(en, english, re.I) and not re.search(zh if lang == 'zh' else ja, text)
           and not (sides and name in ('left', 'right') and re.search('[双两両]', text))]
    out += [f'added {name}' for name, en, mark in (('left', r'\bleft', '左'), ('right', RIGHT + '|rightward', '右')) if re.search(mark + '(?!回)', text) and not re.search(en, english, re.I) and '左右' not in text]
    out += ['stuck'] if re.search(r'(.{1,8}?)\1{4}', text) else []
    out += ['foreign letters'] if re.search(r'[A-Za-z]{2,}', text) or not text else []
    try:  # the national character set of each language lacks the other's forms (转, 転) and, in Chinese, kana are looked for by name
        text.encode('gb2312' if lang == 'zh' else 'cp932')
    except UnicodeEncodeError:
        out.append('foreign characters')
    return out + (['kana'] if lang == 'zh' and re.search('[ぁ-ヺ]', text) else [])


def ask(url, lang, style, english, effort):
    body = {'model': 'translator', 'temperature': 0, 'max_tokens': 400 if effort == 'off' else 3000, 'chat_template_kwargs': {'enable_thinking': False} if effort == 'off' else {'reasoning_effort': effort},
            'messages': [{'role': 'system', 'content': SYSTEM.format(language=LANGUAGE[lang], style=STYLE[lang, style])}, {'role': 'user', 'content': english}]}
    request = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=900) as r:
        d = json.load(r)
    answer = d['choices'][0]
    return ' '.join((answer['message']['content'] or '').split()) if answer['finish_reason'] == 'stop' else ''


def main(url, source, target, load=256, effort='low'):
    texts = [json.loads(line)['text'] for line in open(source, encoding='utf-8')]
    done = {(r['en'], r['lang']) for r in map(json.loads, open(target, encoding='utf-8'))} if Path(target).exists() else set()
    jobs = [(t, lang, ('plain', 'spoken')[(i if lang == 'zh' else i // 2) % 2]) for i, t in enumerate(texts) for lang in LANGUAGE if (t, lang) not in done]
    start, flagged = time.time(), 0
    pool = ThreadPoolExecutor(int(load))
    with open(target, 'a', encoding='utf-8', buffering=1) as f:
        waiting = [pool.submit(lambda j: (j, ask(url, j[1], j[2], j[0], effort)), j) for j in jobs]
        for n, future in enumerate(as_completed(waiting), 1):
            try:
                (english, lang, style), text = future.result()
            except Exception:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            broken = flags(english, text, lang)
            flagged += bool(broken)
            f.write(json.dumps({'en': english, 'lang': lang, 'style': style, 'text': text, 'flags': broken}, ensure_ascii=False) + '\n')
            if n % 2000 == 0 or n == len(jobs):
                print(f'{n}/{len(jobs)} at {n / (time.time() - start):.1f}/s, {flagged} flagged', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
