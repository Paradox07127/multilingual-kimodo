"""The multilingual text encoder: a small model that reads Chinese, Japanese and English as typed and gives the vector the
original LLM2Vec encoder gives the English. In MLX on Apple Silicon, from a directory training/to_mlx.py made. It also says
itself whether an act travels or turns, which acts.py can tell only from English."""
import gc
import json
from pathlib import Path

import numpy as np

from text_encoder_mlx import EmbedCache, LazyTextEncoder

FILES = ('config.json', 'encoder.json', 'tokenizer.json', 'model.safetensors')
GROUP = 64
HEADS = 'heads.'
CACHE_BYTES = 32 << 20  # MLX's own buffer cache; it grows with every new sentence length


def base_model(directory):
    """The unloaded base model, laid out like Llama, of directory's config.json."""
    from mlx_lm.models.llama import LlamaModel, ModelArgs
    config = json.loads((Path(directory) / 'config.json').read_text(encoding='utf-8'))
    rope = config['rope_parameters']
    if rope['rope_type'] != 'default':
        raise ValueError(f'{directory}: rope type {rope["rope_type"]} is not supported')
    return LlamaModel(ModelArgs.from_dict({**config, 'rope_theta': rope['rope_theta']}))


def quantize(model, bits):
    if bits < 16:
        import mlx.nn as nn
        nn.quantize(model, group_size=GROUP, bits=bits)


class MultilingualEncoder:
    def __init__(self, directory):
        import mlx.core as mx
        from tokenizers import Tokenizer
        directory = Path(directory)
        settings = json.loads((directory / 'encoder.json').read_text(encoding='utf-8'))
        mx.set_cache_limit(CACHE_BYTES)
        self.prefix = settings['prefix']
        self.tokenizer = Tokenizer.from_file(str(directory / 'tokenizer.json'))
        self.model = base_model(directory)
        quantize(self.model, settings['bits'])
        weights = mx.load(str(directory / 'model.safetensors'))
        self.heads = {k.removeprefix(HEADS): weights.pop(k).astype(mx.float32) for k in list(weights) if k.startswith(HEADS)}
        self.model.load_weights(list(weights.items()))
        mx.eval(self.model.parameters(), self.heads)

    def sentence(self, text):
        """The unit vector [1, width] of text's last token."""
        import mlx.core as mx
        x = self.model.embed_tokens(mx.array([self.tokenizer.encode(self.prefix + text).ids]))
        for layer in self.model.layers:
            x = layer(x)  # no mask: this model reads both ways, unlike the Llama whose layers it shares
        last = self.model.norm(x)[:, -1].astype(mx.float32)
        return last / mx.linalg.norm(last, axis=1, keepdims=True)

    def embed(self, text):
        """(the float32 [4096] vector, (travels, turns)) of text."""
        import mlx.core as mx
        import mlx.nn as nn

        def linear(x, name):
            return x @ self.heads[f'{name}.weight'].T + self.heads[f'{name}.bias']
        z = self.sentence(text)
        vector, acts = linear(z, 'linear') + linear(nn.gelu(linear(z, 'residual.0')), 'residual.2'), linear(z, 'acts')
        mx.eval(vector, acts)
        travels, turns = (np.array(acts[0]) > 0).tolist()
        return np.array(vector[0]), (travels, turns)

    def close(self):
        import mlx.core as mx
        self.model = self.heads = self.tokenizer = None
        gc.collect()
        mx.clear_cache()


class LazyMultilingualEncoder(LazyTextEncoder):
    """Keeps (travels, turns) with each vector, in place of the English. Only in memory: a sentence takes milliseconds."""

    def __init__(self, load, idle_s):
        super().__init__(load, idle_s, EmbedCache(None), 'multilingual')

    def _made(self, encoder, text):
        return encoder.embed(text)

    def travels(self, prompt):
        return self._entry(prompt)[1][0]

    def goes(self, prompt):
        return any(self._entry(prompt)[1])
