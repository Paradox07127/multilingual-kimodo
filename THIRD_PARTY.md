# Third-party work

Checked on 2026-12-24. This is our reading of the licenses, not legal advice.

## In this repository

| What | From | License |
|---|---|---|
| Bone names, parents and rest pose in `web/examples/skeleton.json`; the denoiser functions in `motion/backend_kimodo.py` that follow Kimodo's own | [nv-tlabs/kimodo](https://github.com/nv-tlabs/kimodo) at `e1c219c` | Apache-2.0 |
| The motions in `web/examples` | made by us with Kimodo-SOMA-RP-v1.2 and ARDY-SOMA-RP-30FPS-KimodoRep-Horizon60 from sentences we wrote | NVIDIA claims no ownership of outputs (NVIDIA Open Model License) |
| `huggingface/model/LICENSE-LLAMA-3.txt` | [meta-llama/llama3](https://github.com/meta-llama/llama3) | the license text itself |

## Downloaded by the setup scripts

| What | Version | License |
|---|---|---|
| [nv-tlabs/ardy](https://github.com/nv-tlabs/ardy) | `e706e27` | Apache-2.0 |
| [nv-tlabs/kimodo](https://github.com/nv-tlabs/kimodo) | `e1c219c` | Apache-2.0 |
| [nvidia/ARDY-SOMA-RP-30FPS-KimodoRep-Horizon60](https://huggingface.co/nvidia/ARDY-SOMA-RP-30FPS-KimodoRep-Horizon60) | `e6c6804` | NVIDIA Open Model License |
| [nvidia/Kimodo-SOMA-RP-v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) | `0e3c890` | NVIDIA Open Model License |
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `97b0c61` | Apache-2.0 |
| [ubaada/kimodo-qwen3-0.6b-adapter](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter) | `96a6b9e` | Apache-2.0 |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | `15852e8` | Apache-2.0 |
| Windows: [Qwen/Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF) | `7c41481` | Apache-2.0 |
| Windows: [Qian2501/kimodo-qwen3-projection](https://huggingface.co/Qian2501/kimodo-qwen3-projection) | `8b1cb2c` | Apache-2.0 |
| Windows: [llama.cpp](https://github.com/ggml-org/llama.cpp) | b13145 | MIT |

Python packages and their versions are in `motion/requirements-mac.lock` and `training/requirements.lock`.

The setup also downloads our own encoder, [Iridium-193/Multilingual-kimodo](https://huggingface.co/Iridium-193/Multilingual-kimodo), under CC BY-NC 4.0.

## Used in training

| What | License | What it means here |
|---|---|---|
| Base model [jinaai/jina-embeddings-v5-text-nano](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano), its text-matching version | CC BY-NC 4.0 | our weights are a modified version: non-commercial only, with credit to Jina AI |
| Meta Llama 3 8B Instruct, through [LLM2Vec](https://github.com/McGill-NLP/llm2vec) (MIT); training copies its output | [Meta Llama 3 Community License](huggingface/model/LICENSE-LLAMA-3.txt) | no Llama 3 weights are used or published. The model card names it, shows "Built with Meta Llama 3" and carries the license. Clause 1.b.i asks for a name that starts with "Llama 3" when the Llama Materials are used to train a model; it does not name their output, and we keep our own name. Clause 1.b.v forbids using the output to improve another large language model; whether a text encoder is one is not settled |
| English sentences of [HumanML3D](https://github.com/EricGuo5513/HumanML3D) | MIT | credit |
| [nvidia/SEED-Timeline-Annotations](https://huggingface.co/datasets/nvidia/SEED-Timeline-Annotations) | CC BY 4.0 | credit, and a note that we translated them |
| Qwen4-35B, the translator | not checked | check before publishing the translations |

HumanML3D's motions come from AMASS, which does not allow redistribution. No motion data is used or included.

Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.

We are not affiliated with NVIDIA, Meta, Jina AI or the authors above, and they do not endorse this project.
