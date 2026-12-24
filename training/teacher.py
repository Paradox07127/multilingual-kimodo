"""usage: teacher.py MODELS_DIR SPLIT.jsonl OUT_STEM SHARD SHARDS
Encode every sentence of SPLIT.jsonl with LLM2Vec, the encoder the motion models were trained on, one sentence per pass.
OUT_STEM.f16.npy holds one 4096-d row per line of SPLIT.jsonl; run SHARDS processes, 0 first. A rerun goes on where it stopped,
if SPLIT.jsonl still has the same sentences in the same order."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

models, split, stem, shard, shards = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
texts = [json.loads(line)['text'] for line in open(split, encoding='utf-8')]
digest, made_for = hashlib.sha256('\n'.join(texts).encode()).hexdigest(), Path(stem + '.sha256')
if not Path(stem + '.f16.npy').exists():
    made_for.write_text(digest)
    np.lib.format.open_memmap(stem + '.f16.npy', 'w+', 'f2', (len(texts), 4096)).flush()
out = np.load(stem + '.f16.npy', mmap_mode='r+')
assert out.shape == (len(texts), 4096) and made_for.read_text() == digest, f'{stem}.f16.npy was made for other sentences'
todo = [i for i in range(shard, len(texts), shards) if not out[i].any()]
print(f'shard {shard}: {len(todo)} to do', flush=True)

from ardy.model.llm2vec import LLM2Vec  # noqa: E402
from ardy.model.llm2vec.models.bidirectional_llama import LlamaBiModel  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
mntp = models / 'McGill-NLP__LLM2Vec-Meta-Llama-3-8B-Instruct-mntp'
tok = AutoTokenizer.from_pretrained(mntp)
tok.pad_token, tok.padding_side = tok.eos_token, 'left'
model = LlamaBiModel.from_pretrained(models / 'NousResearch__Meta-Llama-3-8B-Instruct', dtype=torch.bfloat16)
model.config._name_or_path = json.load(open(mntp / 'config.json'))['_name_or_path']  # selects the Llama-3 chat prefix
model = PeftModel.from_pretrained(PeftModel.from_pretrained(model, mntp).merge_and_unload(), str(mntp) + '-supervised')
encoder = LLM2Vec(model=model, tokenizer=tok).to('cuda').eval()
with torch.inference_mode():
    for n, i in enumerate(todo):
        v = torch.as_tensor(encoder.encode([texts[i]], batch_size=1, show_progress_bar=False, device='cuda'))[0].float()
        assert v.isfinite().all()
        out[i] = v.cpu().numpy()
        if n % 1000 == 0:
            out.flush()
            print(f'shard {shard}: {n}/{len(todo)}', flush=True)
out.flush()
print(f'shard {shard}: done', flush=True)
