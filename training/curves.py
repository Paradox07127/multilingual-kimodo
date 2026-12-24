"""The learning-rate schedule and, with "wandb": true, the W&B curves of a training run. Only numbers and settings leave the machine."""
import math

PROJECT = 'multilingual-kimodo'  # of the account WANDB_ENTITY names, else of the default one
WARMUP, FLOOR = .03, .05


def rate(step, steps):
    """Share of the peak learning rate at STEP: linear warm-up, then a cosine down to FLOOR."""
    warm = max(1, round(WARMUP * steps))
    if step < warm:
        return (step + 1) / warm
    return FLOOR + (1 - FLOOR) * (1 + math.cos(math.pi * (step - warm) / max(1, steps - 1 - warm))) / 2


def start(name, group, config, folder, run_id):
    """RUN_ID goes on with the curves of an interrupted run."""
    import wandb
    options = dict(project=PROJECT, name=name, group=group, config=config, dir=folder, id=run_id, resume='allow',
                   settings=wandb.Settings(console='off', disable_code=True, disable_git=True, x_disable_meta=True))
    try:
        run = wandb.init(**options)
    except wandb.errors.CommError as e:  # no network: training goes on, `wandb sync` sends the curves later
        print('W&B offline:', e, flush=True)
        run = wandb.init(**options, mode='offline')
    run.define_metric('step')
    for part in ('lr', 'train', 'dev', 'fit'):
        run.define_metric(f'{part}/*', step_metric='step')
    return run
