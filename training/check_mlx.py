"""usage: check_mlx.py DEV.npz ENCODER_DIR...     (Mac)
What the conversion to MLX costs: for each encoder and language the dev error as train.py measures it, how much of it is new since
torch, on all four text layers together and on the worst one, and the lowest cosine between the two vectors of a sentence.
The line set for this project: no text layer's error may grow by more than 0.01."""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'motion')]
from text_encoder_multilingual import MultilingualEncoder  # noqa: E402

LANGUAGES = ('en', 'zh', 'ja')
SHARES = np.array((.2, .3, .2, .3))  # train.py's ENTRIES, which would import torch and peft here


def check(dev, encoder):
    weights, teacher = mx.array(dev['entries'].astype('f4')), dev['teacher'].astype('f4')

    def parts(vectors):
        difference = mx.array(vectors - teacher)
        return np.array([float(mx.square(difference @ w.T).sum(1).mean()) for w in weights]) / dev['variance']
    out = {}
    for lang in LANGUAGES:
        torch_vectors = dev[f'{lang}_vec']
        made = np.stack([encoder.embed(str(t))[0] for t in dev[f'{lang}_text']])
        before, after = parts(torch_vectors), parts(made)
        cosine = (made * torch_vectors).sum(1) / np.linalg.norm(made, axis=1) / np.linalg.norm(torch_vectors, axis=1)
        out[lang] = {'error': round(float(SHARES @ after), 4), 'added': round(float(SHARES @ (after - before)), 4),
                     'worst layer added': round(float((after - before).max()), 4), 'lowest cosine': round(float(cosine.min()), 4)}
    return out


if __name__ == '__main__':
    with np.load(sys.argv[1]) as z:
        dev = dict(z)
    for directory in sys.argv[2:]:
        print(Path(directory).name, json.dumps(check(dev, MultilingualEncoder(directory))), flush=True)
