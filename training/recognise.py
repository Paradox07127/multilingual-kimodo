"""usage: recognise.py TMR_DIR SENTENCES.json TEACHER.npy NAME=MOTIONS_DIR...     (the motion service's environment, with Kimodo)
Can each motion be told apart? NVIDIA's TMR-SOMA-RP-v1 compares a motion with every sentence of the set; the score is the share of
motions that match their own sentence best. SENTENCES.json is a list of {"en", "zh", "ja", "group"}; TEACHER.npy has the original encoder's
vector of each English sentence, which TMR reads in every language. MOTIONS_DIR is motions.py's. TMR_DIR is as motion/eval_tmr.py takes it.
Prints each score, and the first NAME minus every other one, with a 95% interval over the sentences' groups."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'motion')]
LANGUAGES = ('en', 'zh', 'ja')


def hits(motions, texts):
    """Whether motion i is nearest to text i, of unit vectors [N, D] each; a tie counts as half a place."""
    scores = motions @ texts.T
    assert np.isfinite(scores).all()
    own = np.diag(scores)[:, None]
    return (scores > own).sum(1) + ((scores == own).sum(1) - 1) / 2 < 1


def interval(values, groups, rounds=2000):
    """(mean, low, high) in percent; whole groups are drawn again, since sentences of one group describe the same clip."""
    names, member = np.unique(groups, return_inverse=True)
    r = np.random.default_rng(0)
    rows = [np.flatnonzero(member == i) for i in range(len(names))]
    means = [values[np.concatenate([rows[i] for i in r.integers(0, len(names), len(names))])].mean() for _ in range(rounds)]
    return [round(100 * float(x), 1) for x in (values.mean(), *np.percentile(means, [2.5, 97.5]))]


def main(tmr_dir, sentences, teacher, *named):
    import torch
    from eval_tmr import Tmr, tmr_input
    rows = json.loads(Path(sentences).read_text(encoding='utf-8'))
    groups = [r['group'] for r in rows]
    tmr = Tmr(tmr_dir, '.')
    vectors = torch.from_numpy(np.load(teacher).astype('f4'))[:, None]
    texts = tmr.model.encode_text({'x': vectors, 'mask': torch.ones((len(rows), 1), dtype=torch.bool)}, unit_vector=True).numpy()
    share = {}
    for name, folder in (n.split('=', 1) for n in named):
        with np.load(Path(folder, 'joints.npz')) as z:
            for lang in LANGUAGES:
                found = [hits(tmr.motions([tmr_input(m, 30) for m in z[key]]), texts) for key in z.files if key.startswith(lang)]
                if not found:  # the original encoder has only English
                    continue
                share[name, lang] = np.mean(found, 0)
                print(name, lang, interval(share[name, lang], groups), flush=True)
    first = named[0].split('=', 1)[0]
    for name, lang in share:
        if name != first and (first, lang) in share:
            print(f'{first} minus {name}', lang, interval(share[first, lang] - share[name, lang], groups))


if __name__ == '__main__':
    main(*sys.argv[1:])
