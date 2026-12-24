# Multilingual Kimodo

**English** · [中文](README.zh.md)

Write a movement in Chinese, Japanese or English and a 3D robot does it.

[![Model on Hugging Face](https://img.shields.io/badge/model-Hugging%20Face-c98a00)](https://huggingface.co/Iridium-193/Multilingual-kimodo)
[![License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-0b4f8a)](LICENSE)
[![Tests](https://github.com/Paradox07127/multilingual-kimodo/actions/workflows/test.yml/badge.svg)](https://github.com/Paradox07127/multilingual-kimodo/actions/workflows/test.yml)
![Generates on macOS with Apple silicon](https://img.shields.io/badge/generates%20on-macOS%20%28Apple%20silicon%29-10131a)

![Three robots side by side. The same sentence, in Chinese, Japanese and English, makes each of them walk and turn, touch the left shoulder with the right hand, and dance](docs/media/three-languages.gif)

*Each column got its sentence in one language, as written above it. Kimodo-SOMA-RP-v1.2 with the new encoder, 25 steps, seed 0, first try, real speed. These are 3 of the 8 sentences recorded in `web/examples`; the ones it gets wrong are there too, and under [Limits](#limits).*

## What it does

- Turns one sentence into a motion of 1 to 10 seconds, with NVIDIA's motion models Kimodo or ARDY.
- Reads Chinese, Japanese and English as typed. Nothing is translated first.
- Compares the new encoder with translating first, which is how [our desktop app](https://github.com/Paradox07127/Automated-Agentic-Complex) reads Chinese and Japanese today.
- Saves motions as BVH, which Blender opens, or as NPZ, the raw arrays.

![The page: a sentence is typed, two motions are generated and play](docs/media/page-en.gif)

*Prompt "A person walks forward, bends down and picks something up from the floor.", Kimodo, 4 seconds, seed 0, first try, real speed on an Apple M5 Max. The models were loaded beforehand.*

## Quick start

See the recorded motions. Python 3 is all it needs:

```bash
git clone https://github.com/Paradox07127/multilingual-kimodo
cd multilingual-kimodo
python3 demo.py
```

Generate your own, on a Mac with Apple silicon:

```bash
python3.12 motion/setup_mac.py runtime --kimodo
python3 demo.py
```

The setup downloads our encoder ([Iridium-193/Multilingual-kimodo](https://huggingface.co/Iridium-193/Multilingual-kimodo), version 2026-12-24) and the motion models. A better version will get a new date; until then this is our best. Add `--compare` to also install the translate-first way, which the page can put beside it (6 GB more). Weights you train yourself with [training/](training/README.md) work with `demo.py --encoder DIR`.

On Windows with an NVIDIA GPU, the encoder is another one, [kimodo-qwen3-projection](https://huggingface.co/Qian2501/kimodo-qwen3-projection): ours runs only on a Mac so far. Save a password of your choice as `token.txt`, then run these lines and leave the second one running. This path is written from the code; it has not been run on Windows.

```bat
py -3.12 motion\setup_windows.py runtime
motion\run_windows.bat runtime\venv\Scripts\python.exe runtime\models token.txt 48932
py -3.12 demo.py --connect http://127.0.0.1:48932 --token-file token.txt
```

The service without the page:

```bash
motion/run_mac.sh runtime/venv/bin/python3 runtime/models TOKEN_FILE 48932
```

`TOKEN_FILE` is a text file with a password of your choice; requests send it as `Authorization: Bearer …`.

`POST /v1/generate` takes `{"prompt": "一个人挥挥右手", "seconds": 4, "seed": 0}` and answers with an `.npz`. `GET /v1/health` lists the limits.

## How it works

```mermaid
flowchart LR
  A["English sentence"] --> B["Original text model<br>8 billion parameters"] --> C["4096 numbers"]
  D["The same sentence in<br>Chinese, Japanese, English"] --> E["New encoder<br>212 million parameters"] --> F["4096 numbers"] --> G["Kimodo / ARDY<br>unchanged"] --> H["Motion"]
  C -. "training: make these match" .-> F
```

The motion models see only 4096 numbers per sentence. We trained a small multilingual model to give the numbers that the original English-only text model gives, from the English sentence and from its Chinese and Japanese translations. The motion models needed no training.

- **Ours:** the new encoder, its training data (translations, split), the training and evaluation code, the page.
- **Not ours:** the motion models (NVIDIA), the base model of the encoder (Jina AI), the English sentences (HumanML3D, NVIDIA). See [License and sources](#license-and-sources).

The training text is 100,969 English descriptions; 97,229 of them were machine-translated into both languages. No motion data is used. Every step is in [training/README.md](training/README.md).

## Measured results

Each generated motion has to find its own sentence among 300. The share that does, Kimodo / ARDY, in percent:

| | English | Chinese | Japanese |
|---|---|---|---|
| Original text model, reading the English | 55.6 / 51.5 | | |
| **New encoder, as typed** | **53.9 / 48.4** | **49.0 / 44.7** | **50.9 / 45.4** |
| Our app today, translating first | 51.2 / 46.0 | 42.8 / 40.1 | 40.0 / 36.4 |

2026-12-23, workstation with an NVIDIA GPU, 4 seeds per sentence, a test set opened once.

| Reading one sentence | Memory added | Time |
|---|---|---|
| **New encoder, 8-bit** | **354 MB** | **3 ms** |
| Our app's encoder, without its translator | 1,525 MB | 16.6 ms |

2026-12-23 and 24, Apple M5 Max.

Intervals, the skeleton measurements and the conditions of every number are in [training/RESULTS.md](training/RESULTS.md).

## Requirements and download size

| | |
|---|---|
| Recorded examples | Python 3 and a browser |
| Generating | a Mac with Apple silicon, Python 3.12; tested on an M5 Max with 36 GB of memory, no other Mac was tested |
| Kimodo, ARDY | 1.13 GB, 0.77 GB |
| With `--compare`: translate-first encoder and its translator | 1.28 GB and 4.57 GB; the translator takes 1.9 GB once converted |
| Python packages | about 1.4 GB installed |
| New encoder | 242 MB |

## Limits

- **The new encoder has not passed the line we set before training.** At the worst end of the 95% interval, Chinese and Japanese may be 5 points below its own English; they are 8.1 and 6.1 below.
- **It mixes up what comes first.** "Raises the left arm and then the right arm" and its reverse are right 15 times in 200 in English, 22 in Chinese, 3 in Japanese. The original text model: 104.
- **Everyday Chinese and Japanese phrases are weak.** On 50 of them it scores 31.5 / 29.0 and 42.0 / 32.5; the original reading English scores 58.0 / 55.5.
- **It cannot count.** "Jumps twice" fails with the original text model too.
- How natural the motions look has not been rated by people. Feet can slide or sink into the floor: motions are shown as the models make them.

## License and sources

The code is under [Apache-2.0](LICENSE). The models it downloads belong to others and have their own licenses. The new encoder's weights are for non-commercial use only (CC BY-NC 4.0), because its base model is.

Motion models: [Kimodo](https://github.com/nv-tlabs/kimodo) and [ARDY](https://github.com/nv-tlabs/ardy) by NVIDIA. Base model: [jina-embeddings-v5-text-nano](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano) by Jina AI. English sentences: [HumanML3D](https://github.com/EricGuo5513/HumanML3D) and [SEED-Timeline-Annotations](https://huggingface.co/datasets/nvidia/SEED-Timeline-Annotations). All sources, versions, licenses and required credits are in [THIRD_PARTY.md](THIRD_PARTY.md).

We are not affiliated with any of these authors, and they do not endorse this project.

## Tests

```bash
python3 -m unittest discover -s motion/tests
python3 -m unittest discover -s training/tests
python3 -m unittest discover -s tests
node --test web/tests/*.test.mjs
```

The first needs numpy. Tests that need torch or MLX are skipped without them.

## Citation

```bibtex
@software{multilingual_kimodo_2026,
  title  = {Multilingual Kimodo: a small Chinese, Japanese and English text encoder for motion generation},
  author = {Paradox07127},
  year   = {2026},
  url    = {https://github.com/Paradox07127/multilingual-kimodo}
}
```

Please also cite [Kimodo](https://research.nvidia.com/labs/sil/projects/kimodo/) and [ARDY](https://research.nvidia.com/labs/sil/projects/ardy/), whose models make the motions.
