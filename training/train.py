"""usage: train.py CONFIG.json OUT_DIR
Train LoRA and a connector that turn a small embedding model into the motion models' text encoder: a Chinese, Japanese or English
sentence gets the vector the teacher gives its English. CONFIG.json holds the keys of DEFAULTS that differ, and `base`, `data`,
`models`, `motion`, `steps`. OUT_DIR gets best.pt, last.pt, log.jsonl and run.json; a rerun goes on from last.pt."""
import hashlib
import json
import math
import os
import re
import sys
import uuid
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
MOTION = HERE.parent / 'motion'
sys.path[:0] = [str(HERE), str(MOTION)]
from acts import TURNS, travels  # noqa: E402
from batches import LANGUAGES, Batches, load  # noqa: E402
from curves import rate  # noqa: E402

BASES = {'jina': ('jinaai__jina-embeddings-v5-text-nano-text-matching', 'Document: ', 'last'), 'f2llm': ('codefuse-ai__F2LLM-v2-330M', '', 'last'),
         'qwen': ('Qwen__Qwen3-Embedding-0.6B', '', 'last'), 'nemotron': ('Nemotron-3-Embed-1B-BF16', 'query: ', 'mean')}
DEFAULTS = {'group': 'screen', 'sizes': {'en': 24, 'zh': 20, 'ja': 20}, 'translated': 60000, 'instruction': '', 'rank': 16, 'alpha': 32, 'dropout': .05,
            'tune': 'lora', 'layers': [], 'lora_lr': 1e-4, 'head_lr': 2e-4, 'acts_lr': 1e-2, 'swap': 0., 'second': False, 'seed': 0, 'every': 250, 'ridge': 8000, 'wandb': False}
REQUIRED = {'base', 'data', 'models', 'motion', 'steps'}
LAYER_DECAY = .9  # with tune = all, each layer learns this much slower than the one above it
ENTRIES = (('ardy_root', .2), ('ardy_body', .3), ('kimodo_root', .2), ('kimodo_body', .3))
FULL = .25
ACTS_WEIGHT = (1., 4.)  # a sentence that travels, one that turns: one in eight turns, and unweighted a quarter of those are missed
MAX_TOKENS = 256


def entries(folder):
    """The text layers of both motion models: [1024, 4096] each, in the order of ENTRIES."""
    out = []
    for pattern, prefix in (('ARDY*/denoiser.safetensors', 'denoiser.'), ('Kimodo*/model.safetensors', '')):
        with safe_open(str(next(Path(folder).glob(pattern))), 'pt') as f:
            out += [f.get_tensor(f'{prefix}{part}_model.embed_text.weight').float() for part in ('root', 'body')]
    return out


class Error:
    """Squared error as the motion models' text layers see it, each as a share of the teacher's variance there."""

    def __init__(self, weights, teacher):
        self.weights = weights
        centred = teacher - teacher.mean(0)
        self.variance = [float(((centred @ w.T) ** 2).sum(1).mean()) for w in weights]
        self.full = float((centred ** 2).sum(1).mean())

    def score(self, difference):
        return sum(share * e for (_, share), e in zip(ENTRIES, self.parts(difference)))

    def parts(self, difference):
        return [((difference @ w.T) ** 2).sum(1).mean() / v for w, v in zip(self.weights, self.variance)]

    def loss(self, difference):
        return self.score(difference) + FULL * (difference ** 2).sum(1).mean() / self.full


class Student(nn.Module):
    """TUNE is lora, or all: every weight but the word table, in fp32 under bf16 autocast. LAYERS adds the mean over the sentence after each of those layers to what the connector reads."""

    def __init__(self, path, prefix, pool, rank, alpha, dropout, device, dtype=torch.bfloat16, tune='lora', layers=()):
        super().__init__()
        self.prefix, self.pool, self.device, self.tune, self.layers, self.dtype = prefix, pool, device, tune, layers, dtype
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side='right')
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        base = AutoModel.from_pretrained(path, local_files_only=True, dtype=dtype if tune == 'lora' else torch.float32, attn_implementation='sdpa')
        width = base.config.hidden_size * (1 + len(layers))
        if tune == 'lora':
            kinds = sorted({name.split('.')[-1] for name, m in base.named_modules() if isinstance(m, nn.Linear)})
            self.base = get_peft_model(base, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=kinds))
        else:
            self.base = base
            base.get_input_embeddings().requires_grad_(False)
        named = [(name, p) for name, p in self.base.named_parameters() if p.requires_grad]
        self.lora = [p for _, p in named]
        depth = [int(m[1]) if (m := re.search(r'layers\.(\d+)\.', name)) else base.config.num_hidden_layers - 1 for name, _ in named]
        self.slower = [1. if tune == 'lora' else LAYER_DECAY ** (base.config.num_hidden_layers - 1 - d) for d in depth]
        for p in self.lora:
            p.data = p.data.float()
        self.linear = nn.Linear(width, 4096)
        self.residual = nn.Sequential(nn.Linear(width, 512), nn.GELU(), nn.Linear(512, 4096))
        self.acts = nn.Linear(width, 2)  # travels, turns
        nn.init.zeros_(self.residual[2].weight)
        nn.init.zeros_(self.residual[2].bias)
        self.to(device)
        self.connector = [p for m in (self.linear, self.residual) for p in m.parameters()]
        self.trained = self.lora + self.connector + list(self.acts.parameters())

    def embed(self, texts):
        x = self.tokenizer([self.prefix + t for t in texts], return_tensors='pt', padding=True, truncation=True, max_length=MAX_TOKENS).to(self.device)
        mask = x['attention_mask']
        with torch.autocast(torch.device(self.device).type, self.dtype, enabled=self.tune == 'all' and self.dtype != torch.float32):
            made = self.base(input_ids=x['input_ids'], attention_mask=mask, output_hidden_states=bool(self.layers))

        def mean(h):
            return (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        h = made.last_hidden_state.float()
        h = mean(h) if self.pool == 'mean' else h[torch.arange(len(texts)), mask.sum(1) - 1]
        return torch.cat([F.normalize(h, dim=1), *(F.normalize(mean(made.hidden_states[n].float()), dim=1) for n in self.layers)], 1)

    def forward(self, texts):
        e = self.embed(texts)
        return self.linear(e) + self.residual(e), self.acts(e.detach())

    @torch.no_grad()
    def solve(self, texts, teacher):
        """Start the linear connector at the ridge solution for the untrained base."""
        self.eval()
        x, y = torch.cat([self.embed(texts[i:i + 64]) for i in range(0, len(texts), 64)]).double(), teacher.double()
        mx, my = x.mean(0), y.mean(0)
        a = torch.linalg.solve((x - mx).T @ (x - mx) + .1 * torch.eye(x.shape[1], device=x.device, dtype=x.dtype), (x - mx).T @ (y - my))
        self.linear.weight.copy_(a.T)
        self.linear.bias.copy_(my - mx @ a)

    def state(self):
        weights = get_peft_model_state_dict(self.base) if self.tune == 'lora' else {k: v for k, v in self.base.state_dict().items() if 'embed_tokens' not in k}
        return {'lora' if self.tune == 'lora' else 'base': weights, 'heads': {k: v for k, v in self.state_dict().items() if not k.startswith('base.')}}

    @torch.no_grad()
    def restore(self, state):
        if self.tune == 'lora':
            set_peft_model_state_dict(self.base, state['lora'])
        else:
            self.base.load_state_dict(state['base'], strict=False)
        self.load_state_dict(state['heads'], strict=False)


def labels(rows, device):
    return torch.tensor([[travels(r['text']), bool(TURNS.search(r['text']))] for r in rows], dtype=torch.float32, device=device)


@torch.no_grad()
def answers(student, pool, teacher):
    """-> the rows of POOL's sentences, how far each vector is from the teacher's, and the two act guesses."""
    student.eval()
    made = [student([t for t, _ in pool[i:i + 64]]) for i in range(0, len(pool), 64)]
    where = [i for _, i in pool]
    return where, torch.cat([v for v, _ in made]) - teacher[where].float(), torch.cat([a for _, a in made])


def evaluate(student, dev, rows, teacher, acts, error, sides, mirror):
    """dev error of every language, as the loss weighs the four entries, and of its parts; `worst` is the worst language's.
    `swap` is the error of the difference between a sentence and its mirror; `travels` and `turns` are the share guessed right among
    the sentences that do or among those that do not, whichever is lower."""
    out = {}
    for lang, pool in dev.items():
        where, difference, guessed = answers(student, pool, teacher)
        for (name, _), e in zip(ENTRIES, error.parts(difference)):
            out[f'{lang}/{name}'] = float(e)
        out[lang], out[f'{lang}/full'] = float(error.score(difference)), float((difference ** 2).sum(1).mean()) / error.full
        place = {i: n for n, i in enumerate(where)}
        a, b = zip(*((n, place[mirror[i]]) for i, n in place.items() if mirror.get(i) in place and i < mirror[i]))
        out[f'{lang}/swap'] = float(sides.score(difference[list(a)] - difference[list(b)]))
        for source in sorted({rows[i].get('kind', rows[i]['source']) for i in where}):
            pick = torch.tensor([rows[i].get('kind', rows[i]['source']) == source for i in where], device=difference.device)
            out[f'{lang}/{source}'] = float(error.score(difference[pick]))
        for n, name in enumerate(('travels', 'turns')):
            does = acts[where, n] > 0
            right = (guessed[:, n] > 0) == does
            out[f'{lang}/{name}'] = min(float(right[does == c].float().mean()) for c in does.unique())
    out['worst'] = max(out[lang] for lang in LANGUAGES)
    return out


def save(path, state):
    torch.save(state, f'{path}.new')
    os.replace(f'{path}.new', path)


def train(config, out, student, rows, pools, dev, teacher, error, log):
    """TEACHER holds one row per sentence of ROWS. Stops with an error on the first number that is not finite."""
    out, device, steps = Path(out), student.device, config['steps']
    acts, batches = labels(rows, device), Batches(rows, pools, config['sizes'], config['seed'], config['second'])
    pairs = torch.tensor([[pool[n][1] for n in unit] for lang, pool in pools.items() if lang.startswith('en') for unit in batches.units[lang] if len(unit) == 2])
    apart = teacher[pairs[:, 0]].float() - teacher[pairs[:, 1]].float()
    sides = Error(error.weights, torch.cat([apart, -apart]))
    first_500 = {i for _, i in pools['zh'][:500]}
    fit = {lang: [x for x in pools[lang] if x[1] in first_500] for lang in LANGUAGES}  # training sentences, to tell learning by heart
    speeds = {}
    for p, slower in zip(student.lora, student.slower):
        speeds.setdefault((slower, p.ndim > 1), []).append(p)
    optimizer = torch.optim.AdamW([*({'params': ps, 'weight_decay': .01 if wide else 0., 'peak': config['lora_lr'] * slower} for (slower, wide), ps in sorted(speeds.items(), reverse=True)),
                                   {'params': student.connector, 'weight_decay': 1e-4, 'peak': config['head_lr']},
                                   {'params': list(student.acts.parameters()), 'weight_decay': 1e-4, 'peak': config['acts_lr']}])
    first, best = 0, math.inf

    def check(step):
        nonlocal best
        result = evaluate(student, dev, rows, teacher, acts, error, sides, batches.mirror)
        if not all(map(math.isfinite, result.values())):
            raise FloatingPointError(f'step {step}: {result}')
        log({'step': step, **{f'dev/{k}': v for k, v in result.items()}, **{f'fit/{lang}': float(error.score(answers(student, pool, teacher)[1])) for lang, pool in fit.items()}})
        if result['worst'] < best:
            best = result['worst']
            save(out / 'best.pt', {'config': config, 'step': step, 'dev': result, 'student': student.state()})
        save(out / 'last.pt', {'config': config, 'step': step, 'best': best, 'student': student.state(), 'optimizer': optimizer.state_dict()})
    if (out / 'last.pt').exists():
        last = torch.load(out / 'last.pt', map_location=device, weights_only=True)
        student.restore(last['student'])
        optimizer.load_state_dict(last['optimizer'])
        first, best = last['step'], last['best']
    else:
        quarter = config['ridge'] // 4  # the same sentences whatever `translated` is
        start = [pools['en'][n] for n in batches.order('en', 0)[:2 * quarter]] + pools['zh'][:quarter] + pools['ja'][:quarter]
        student.solve([t for t, _ in start], teacher[[i for _, i in start]].float())
        check(0)
    for step in range(first, steps):
        for g in optimizer.param_groups:
            g['lr'] = g['peak'] * rate(step, steps)
        torch.manual_seed(config['seed'] * 1_000_003 + step)  # dropout depends on the step alone, so a resumed run repeats it
        student.train()
        texts, where, langs, pairs = batches.batch(step)
        made, guessed = student(texts)
        difference = made - teacher[where].float()
        loss = error.loss(difference)
        if config['swap'] and pairs:
            a, b = zip(*pairs)
            loss = loss + config['swap'] * sides.loss(difference[list(a)] - difference[list(b)])
        (loss + F.binary_cross_entropy_with_logits(guessed, acts[where], pos_weight=acts.new_tensor(ACTS_WEIGHT))).backward()
        loss = float(loss.detach())
        norms = [float(nn.utils.get_total_norm([p.grad for p in group])) for group in (student.lora, student.connector)]
        if not math.isfinite(loss) or not all(map(math.isfinite, norms)):
            raise FloatingPointError(f'step {step}: loss {loss}, gradient norms {norms}')
        nn.utils.clip_grad_norm_(student.lora + student.connector, 1.)
        optimizer.step()
        optimizer.zero_grad()
        if step % 10 == 0:
            by = {lang: [n for n, x in enumerate(langs) if x == lang] for lang in config['sizes']}
            log({'step': step, 'lr/lora': optimizer.param_groups[0]['lr'], 'lr/head': optimizer.param_groups[-2]['lr'], 'train/loss': loss, 'train/grad_lora': norms[0],
                 'train/grad_head': norms[1], **{f'train/{lang}': float(error.score(difference.detach()[at])) for lang, at in by.items()}})
        if (step + 1) % config['every'] == 0 or step + 1 == steps:
            check(step + 1)
    return best


def main(config_path, out):
    given, out = json.loads(Path(config_path).read_text()), Path(out)
    if unknown := given.keys() - DEFAULTS.keys() - REQUIRED:
        raise ValueError(f'{config_path} has unknown keys: {sorted(unknown)}')
    config = {**DEFAULTS, **given}
    out.mkdir(parents=True, exist_ok=True)
    rows, pools, dev = load(config['data'], config['translated'])
    files = [*sorted(HERE.glob('*.py')), MOTION / 'acts.py', *(Path(config['data']) / n for n in ('split.jsonl', 'translated-train.jsonl', 'translated-dev.jsonl', 'teacher.f16.npy'))]
    record = {'config': config, 'sentences': {k: len(v) for k, v in pools.items()}, 'sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    if (out / 'run.json').exists() and json.loads((out / 'run.json').read_text()) != record:
        raise ValueError(f'{out} holds a run with another configuration, code or data')
    (out / 'run.json').write_text(json.dumps(record, indent=1))
    folder, prefix, pool = BASES[config['base']]
    teacher = torch.from_numpy(np.load(Path(config['data']) / 'teacher.f16.npy')).cuda()
    assert len(teacher) == len(rows)
    error = Error([w.cuda() for w in entries(config['motion'])], teacher[[i for _, i in pools['en']]].float())
    torch.manual_seed(config['seed'])
    student = Student(Path(config['models']) / folder, config['instruction'] + prefix, pool, config['rank'], config['alpha'], config['dropout'], 'cuda', tune=config['tune'], layers=config['layers'])
    run = None
    if config['wandb']:
        from curves import start
        name = out / 'wandb-id'
        if not name.exists():
            name.write_text(uuid.uuid4().hex[:12])
        run = start(out.name, config['group'], {k: v for k, v in config.items() if k not in ('data', 'models', 'motion')}, str(out), name.read_text())
    with open(out / 'log.jsonl', 'a') as f:
        def log(line):
            f.write(json.dumps(line) + '\n')
            f.flush()
            if run:
                run.log(line)
            if 'dev/worst' in line:
                print(out.name, line['step'], 'worst', round(line['dev/worst'], 4), ' '.join(f"{lang} {line[f'dev/{lang}']:.4f} seen {line[f'fit/{lang}']:.4f}" for lang in LANGUAGES), flush=True)
        best = train(config, out, student, rows, pools, dev, teacher, error, log)
    if run:
        run.finish()
    print(out.name, 'done, best worst-case dev error', round(best, 4), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
