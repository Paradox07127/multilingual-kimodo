# Training the encoder

Kimodo and ARDY take one 4096-number vector per sentence, made by their original text model, which has 8 billion parameters and reads English. We leave the motion models alone and train a small multilingual model (Jina, 212 million parameters) to give the same vector, for the English sentence and for its Chinese and Japanese translations.

The encoder in [RESULTS.md](RESULTS.md) was trained on 2026-12-23 with [config.json](config.json): 18,000 steps of 64 sentences (24 English, 20 Chinese, 20 Japanese), about 10 minutes on one NVIDIA GPU. `data.py`, `translate.py`, `collect.py` and `teacher.py` are the files of that run. `train.py` and `batches.py` have since gained options that are off by default (`tune`, `layers`, `written` sentences), and `motion/acts.py` has a fuller list of travelling verbs, so a rerun labels a few sentences differently.

## Set up

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r training/requirements.lock
```

This is the environment of the NVIDIA machine (Linux). `teacher.py` also needs the [ardy](https://github.com/nv-tlabs/ardy) package. The steps marked "Mac" use the environment of `motion/setup_mac.py`.

## Steps

Run them from the project folder, each with `.venv/bin/python` in front, and those marked "Mac" with `runtime/venv/bin/python3`.

| | Command | Reads | Writes |
|---|---|---|---|
| 1 | `training/data.py CORPUS HELD.json data/set` | the corpus (below); `HELD.json`, a list of English test prompts to keep out of training | `split.jsonl`: every sentence with its split. `pick.jsonl`: what to translate |
| 2 | `training/teacher.py MODELS data/set/split.jsonl data/set/teacher 0 1` | the original text model, `split.jsonl` | `teacher.f16.npy`: one vector per line of `split.jsonl` |
| 3 | `training/translate.py URL data/set/pick.jsonl data/set/raw.jsonl` | `pick.jsonl`; a local server with the OpenAI interface | `raw.jsonl`: one Chinese and one Japanese sentence each |
| 4 | `training/collect.py data/set data/set/raw.jsonl` | the files so far; `held-zhja.json` in `data/set`, a list of Chinese and Japanese test prompts | `translated-train`, `-dev`, `-test.jsonl`, and `redo.jsonl`: what broke a rule |
| 5 | `training/translate.py URL data/set/redo.jsonl data/set/redone.jsonl 256 high`, then step 4 again with `data/set/redone.jsonl` at the end | `redo.jsonl` | the final `translated-*.jsonl` |
| 6 | `training/train.py training/config.json runs/encoder` | `data/set`, the base model, both motion models | `last.pt`, `best.pt`, `log.jsonl`. A rerun goes on from `last.pt` |
| 7 | `training/export_dev.py runs/encoder dev.npz` | `last.pt` | what step 9 compares with |
| 8, Mac | `training/to_mlx.py BASE last.pt runtime/models/Multilingual-kimodo-DAY` | the base model, `last.pt` | the encoder `demo.py` and `motion/server.py --text-encoder multilingual` load |
| 9, Mac | `training/check_mlx.py dev.npz ENCODER` | steps 7 and 8 | the error that compression added |

`HELD.json` and `held-zhja.json` are lists of test prompts of your own: JSON arrays of strings, `[]` for none. Ours are in no file here, since some come from test sets of others.

`data.py` picks 63,000 sentences. The published run also translated the other training sentences of `split.jsonl`; no command here makes the list of them.

**The corpus** is a folder with `raw/humanml3d-texts.zip` (`HumanML3D/texts.zip` of [HumanML3D](https://github.com/EricGuo5513/HumanML3D)), `raw/humanml3d-split.json` (`{"train": [...], "val": [...], "test": [...]}`, the clip names of its three lists) and `raw/seed-timelines.jsonl` ([SEED-Timeline-Annotations](https://huggingface.co/datasets/nvidia/SEED-Timeline-Annotations)). No motion data is needed.

**The models** are folders named `OWNER__NAME`: the three that `teacher.py` names for step 2, `jinaai__jina-embeddings-v5-text-nano-text-matching` for steps 6 and 8. `models/motion` holds the ARDY and Kimodo folders that `motion/setup_mac.py` downloads.

**The translator** was Qwen4-35B, served as `translator`.

`write.py` asks a local model for new sentences about the weak spots (everyday phrases, order, sides, counts). It is for the next round: nothing published here used it.

## What the training does

- **Splits by source.** Clips that share an annotation stay together, and a test sentence keeps its left / right mirror and its rewordings out of training.
- **Error as the motion models see it.** The loss is the squared error after each motion model's own text layers, four in all, each as a share of the original's variance there, plus a quarter of the plain error.
- **What is trained.** LoRA (rank 16) on every projection of the base, and a connector to 4096 numbers that starts from a closed-form fit. Two small heads say whether an act travels or turns, because the rules that chose the motion model read only English.

## Evaluate

```bash
runtime/venv/bin/python training/motions.py URL TOKEN_FILE training/sentences.json out/new 10
runtime/venv/bin/python training/joints.py out/new
```

`motions.py` asks a running motion service for every sentence. `joints.py` measures the skeletons: did the right hand wave, did the body turn left, which arm went up first. `recognise.py` is the main score in RESULTS.md: NVIDIA's TMR model looks for each motion's own sentence among all of them. It is a tidied version of the script that made those numbers; its arithmetic is tested, but it has not been run again with TMR.

## Tests

```bash
python3 -m unittest discover -s training/tests
```

Without torch, peft and MLX the tests of training and conversion are skipped.
