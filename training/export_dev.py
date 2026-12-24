"""usage: export_dev.py RUN_DIR DEV.npz     (training machine, after train.py)
What check_mlx.py needs on the Mac: the dev sentences in every language, the teacher's vectors, this run's own vectors and act guesses
in torch, and the motion models' text layers the error is seen through."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import train
from batches import LANGUAGES, load


def export(student, rows, dev, teacher, weights, variance):
    """TEACHER holds one row per sentence of ROWS; WEIGHTS and VARIANCE are train.Error's."""
    where = [i for _, i in dev['en']]
    out = {'teacher': teacher[where].float().numpy(), 'entries': np.stack([w.cpu().half().numpy() for w in weights]), 'variance': np.array(variance),
           'acts': train.labels([rows[i] for i in where], 'cpu').numpy()}
    student.eval()
    for lang in LANGUAGES:
        texts = [t for t, _ in dev[lang]]
        with torch.no_grad():
            made = [student(texts[i:i + 64]) for i in range(0, len(texts), 64)]
        out |= {f'{lang}_text': np.array(texts), f'{lang}_vec': torch.cat([v for v, _ in made]).cpu().numpy(), f'{lang}_acts': torch.cat([a for _, a in made]).cpu().numpy()}
    return out


def main(run, target):
    run = Path(run)
    config = json.loads((run / 'run.json').read_text())['config']
    rows, pools, dev = load(config['data'], config['translated'])
    teacher = torch.from_numpy(np.load(Path(config['data']) / 'teacher.f16.npy'))
    error = train.Error([w.cuda() for w in train.entries(config['motion'])], teacher[[i for _, i in pools['en']]].cuda().float())
    folder, prefix, pool = train.BASES[config['base']]
    student = train.Student(Path(config['models']) / folder, config['instruction'] + prefix, pool, config['rank'], config['alpha'], config['dropout'], 'cuda',
                            tune=config['tune'], layers=config['layers'])
    student.restore(torch.load(run / 'last.pt', map_location='cuda', weights_only=True)['student'])
    np.savez(target, **export(student, rows, dev, teacher, error.weights, error.variance))


if __name__ == '__main__':
    main(*sys.argv[1:])
