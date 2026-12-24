"""usage: motions.py URL TOKEN_FILE SENTENCES.json OUT_DIR SEEDS [ROWS]
Ask a running motion service for every sentence in every language it has, with seeds 0 to SEEDS - 1, 4 seconds each.
SENTENCES.json is a list of {"en", "zh", "ja", ...}, any of the three; ROWS (0,3,8-15) takes some of them. OUT_DIR gets joints.npz,
one [sentences, frames, 30, 3] array per LANG-seedN, and meta.json with the rows each language's arrays hold."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'motion')]
from bench import SECONDS, START, Client  # noqa: E402

LANGUAGES = ('en', 'zh', 'ja')


def main(url, token_file, sentences, out, seeds, only=None):
    client, out = Client(url, Path(token_file).read_text().strip()), Path(out)
    rows = json.loads(Path(sentences).read_text(encoding='utf-8'))
    if only:
        spans = [[int(x) for x in part.split('-')] for part in only.split(',')]
        rows = [rows[i] for span in spans for i in range(span[0], span[-1] + 1)]
    health, names = json.loads(client.request('/v1/health')[1]), json.loads(client.request('/v1/skeleton')[1])['names']
    joints = {}
    for lang in LANGUAGES:
        texts = [r[lang] for r in rows if lang in r]
        for seed in range(int(seeds)):
            if texts:
                joints[f'{lang}-seed{seed}'] = np.stack([client.generate(prompt=t, seconds=SECONDS, seed=seed, constraints={'root': START})[0]['posed_joints'][0].astype('f4') for t in texts])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'joints.npz', **joints)
    meta = {'model': health['model'], 'text_encoder': health.get('text_encoder', {}).get('kind', 'qwen3-8b'), 'device': health['device'], 'steps': health['parameters']['steps']['default'],
            'names': names, 'rows': {lang: [r for r in rows if lang in r] for lang in LANGUAGES}}
    (out / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main(*sys.argv[1:])
