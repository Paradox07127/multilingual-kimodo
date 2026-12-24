# Multilingual Kimodo

[中文说明](README.zh.md)

Write a movement in Chinese, Japanese or English and get a 3D skeleton that does it.

NVIDIA's motion models Kimodo and ARDY read English through a text encoder built on Llama 3 8B. We trained a small encoder, 212 million parameters, that takes its place. It reads all three languages as typed, with no translation, and adds 354 MB of memory on a Mac.

**Built with Meta Llama 3**

![The demo page: one sentence, two skeletons side by side](docs/page.jpg)

## Try it

```bash
python3 demo.py
```

This opens a page with recorded motions in three languages: the new encoder beside the way our desktop app works today, which translates first. It needs Python 3 and nothing else.

To generate your own motions, on a Mac with Apple silicon and Python 3.12:

```bash
python3.12 motion/setup_mac.py runtime --kimodo
python3 demo.py
```

The first command downloads about 8 GB (the motion models, the translate-first encoder and its translator) and keeps about 5 GB of models. **The new encoder's weights are not published yet**, so for now its side of the page plays recordings. With weights of your own from [training/](training/README.md), add `--encoder DIR`.

On Windows with an NVIDIA GPU, run `motion/setup_windows.py`, start `motion/run_windows.bat`, then `python demo.py --connect http://127.0.0.1:PORT --token-file FILE`. This path is written from the code and has not been run on Windows.

Motions download as BVH, which Blender opens, or as NPZ, the raw arrays.

## How good is it

The share of motions that can be matched with their own sentence among 300 (Kimodo / ARDY, percent):

| | English | Chinese | Japanese |
|---|---|---|---|
| Original encoder, reading the English | 55.6 / 51.5 | | |
| New encoder, as typed | 53.9 / 48.4 | 49.0 / 44.7 | 50.9 / 45.4 |
| Our app today, translating first | 51.2 / 46.0 | 42.8 / 40.1 | 40.0 / 36.4 |

It has **not passed the line we set before training**. It mixes up what comes first ("the left arm, then the right"), it is weak on everyday Chinese and Japanese phrases, and it cannot count. The conditions, the intervals and every line we missed are in [training/RESULTS.md](training/RESULTS.md).

## What is here

| | |
|---|---|
| `demo.py`, `web/` | the page, and the program that runs the service behind it |
| `motion/` | the motion service: ARDY and Kimodo with three text encoders. `--text-encoder multilingual` is the new one; the default is unchanged |
| `training/` | data split, translation, the original's vectors, training, conversion to MLX, evaluation ([guide](training/README.md)) |
| `huggingface/` | drafts of the model card and the dataset card. Nothing is uploaded |
| `tools/record_examples.py` | makes the recordings in `web/examples` again |

The service without the page, with the interface our app uses:

```bash
motion/run_mac.sh runtime/venv/bin/python3 runtime/models TOKEN_FILE 48932 --text-encoder multilingual --text-model ENCODER_DIR
```

`POST /v1/generate` takes `{"prompt": "一个人挥挥右手", "seconds": 4, "seed": 0}` and answers with an `.npz`. `GET /v1/health` lists the limits.

## Tests

```bash
python3 -m unittest discover -s motion/tests
python3 -m unittest discover -s training/tests
python3 -m unittest discover -s tests
node --test web/tests/*.test.mjs
```

The motion tests need numpy. Tests that need torch or MLX are skipped without them.

## Licenses

Our code is Apache-2.0. The models it downloads are not ours and have their own licenses; the new encoder's weights will be for non-commercial use only, because its base model is. See [THIRD_PARTY.md](THIRD_PARTY.md).

We are not affiliated with NVIDIA, Meta or Jina AI, and they do not endorse this project.
