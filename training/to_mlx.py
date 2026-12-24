"""usage: to_mlx.py BASE_DIR last.pt OUT_DIR [BITS]
A trained student for the motion service's `--text-encoder multilingual`: LoRA merged into the base, quantized to BITS (8; 16 keeps
bf16) in groups of 64, the connector and the act heads in bf16. BASE_DIR is the base model's folder, last.pt train.py's (tune = lora)."""
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import torch
from mlx.utils import tree_flatten

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'motion')]
from text_encoder_multilingual import HEADS, base_model, quantize  # noqa: E402

LORA = 'base_model.model.'
PREFIX = 'Document: '  # train.py's BASES['jina']


def array(tensor):
    return mx.array(tensor.float().numpy())


def convert(base, checkpoint, out, bits=8):
    base, out = Path(base), Path(out)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['config']['base'] != 'jina':
        raise ValueError(f"the service runs only the jina base, not {saved['config']['base']}")
    if saved['config'].get('tune', 'lora') != 'lora' or saved['config'].get('layers'):
        raise ValueError('the service runs only a student trained with tune = lora and no extra layers')
    lora = {k.removeprefix(LORA): array(v) for k, v in saved['student']['lora'].items()}
    scale = saved['config']['alpha'] / saved['config']['rank']
    weights = mx.load(str(base / 'model.safetensors'))
    for name in list(weights):
        layer = name.removesuffix('.weight')
        if f'{layer}.lora_A.weight' in lora:
            delta = lora.pop(f'{layer}.lora_B.weight') @ lora.pop(f'{layer}.lora_A.weight')
            weights[name] = (weights[name].astype(mx.float32) + scale * delta).astype(mx.bfloat16)
    if lora:
        raise ValueError(f'{base} has no weight for {next(iter(lora))}')
    model = base_model(base)
    model.load_weights(list(weights.items()))
    quantize(model, bits)
    heads = {HEADS + k: array(v).astype(mx.bfloat16) for k, v in saved['student']['heads'].items()}
    out.mkdir(parents=True)
    mx.save_safetensors(str(out / 'model.safetensors'), {**dict(tree_flatten(model.parameters())), **heads}, metadata={'format': 'mlx'})
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
        shutil.copy(base / name, out / name)
    (out / 'encoder.json').write_text(json.dumps({'bits': bits, 'prefix': saved['config']['instruction'] + PREFIX}))


if __name__ == '__main__':
    convert(*sys.argv[1:4], *map(int, sys.argv[4:]))
