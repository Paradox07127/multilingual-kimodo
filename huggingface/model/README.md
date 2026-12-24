---
license: cc-by-nc-4.0
language: [zh, ja, en]
library_name: mlx
base_model: jinaai/jina-embeddings-v5-text-nano-text-matching
tags: [text-to-motion, kimodo, ardy, text-encoder, distillation]
---

# Multilingual-kimodo: a Chinese, Japanese and English text encoder (MLX, 8-bit)

**Built with Meta Llama 3**

A text encoder for NVIDIA's motion models Kimodo and ARDY. It turns a Chinese, Japanese or English description of a movement into the 4096-number vector those models expect, which their own encoder, LLM2Vec on Llama 3 8B, makes from English only.

**Version 2026-12-24.** Our best one so far, and one we mean to replace: training goes on. A better one will get its own tag, named after its day, and this page will show its scores; the older tags stay.

[中文说明](#中文说明)

- 212 million parameters, 242 MB with the tokenizer, 354 MB of memory added on a Mac, 3 ms per sentence (Apple M5 Max)
- Works with Kimodo-SOMA-RP-v1.2 and ARDY-SOMA-RP-30FPS-KimodoRep-Horizon60, unchanged. Others that use the same LLM2Vec vectors were not tried
- Two extra outputs say whether the act travels and whether it turns

## Use

With the code at https://github.com/Paradox07127/multilingual-kimodo, whose setup downloads this model and a motion model (Mac with Apple silicon, Python 3.12):

```bash
python3.12 motion/setup_mac.py runtime --kimodo
python3 demo.py
```

Or from Python, in the environment that the setup makes, with this repository's files in `DIR`:

```python
import sys; sys.path.insert(0, 'motion')
from text_encoder_multilingual import MultilingualEncoder
vector, (travels, turns) = MultilingualEncoder('DIR').embed('一个人挥挥右手')
```

It runs on Apple silicon with MLX. `transformers` cannot load these files.

## Results

Share of generated motions that match their own sentence among 300, Kimodo / ARDY, percent, 4 seeds, 2026-12-23:

| | English | Chinese | Japanese |
|---|---|---|---|
| Original encoder, reading the English | 55.6 / 51.5 | | |
| Version 2026-12-24 | 53.9 / 48.4 | 49.0 / 44.7 | 50.9 / 45.4 |

## Limits

- **It did not pass the line set before training**: at the worst end of the 95% interval Chinese is 8.1 points below its own English and Japanese 6.1; the line was 5.
- **Order**: "raises the left arm, then the right" is right 15 (English), 22 (Chinese) and 3 (Japanese) times in 200; the original 104.
- **Everyday phrases** in Chinese and Japanese: 31.5 / 29.0 and 42.0 / 32.5 on 50 phrases, against 58.0 / 55.5 for the original reading English.
- **Counting** fails, with the original encoder too.
- Nobody has rated how natural the motions look.

## Training

LoRA (rank 16) on the base model and a new connector, trained for 18,000 steps to copy LLM2Vec's vectors of 100,969 English sentences, from the English and from 97,229 Chinese and 97,229 Japanese machine translations. The text comes from HumanML3D (MIT) and NVIDIA's SEED-Timeline-Annotations (CC BY 4.0). No motion data was used.

## License

**Non-commercial use only**, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (`LICENSE`): the weights are a modified version of [jina-embeddings-v5-text-nano](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano-text-matching) by Jina AI, which has that license.

Training copied the output vectors of [LLM2Vec](https://github.com/McGill-NLP/llm2vec) on Meta Llama 3 8B Instruct. No Llama 3 weights are in this repository. The Meta Llama 3 Community License is included as `LICENSE-LLAMA-3.txt`. `NOTICE` lists the sources and the changes.

Not affiliated with or endorsed by NVIDIA, Meta or Jina AI.

## 中文说明

给 NVIDIA 动作模型 Kimodo 和 ARDY 用的文本编码器。直接读中文、日文、英文的动作描述，给出这两个模型要的 4096 个数，不用先翻译成英文。

**版本 2026-12-24。** 这是目前跑分最好的一版，还在继续训练，之后会换成更好的。每一版按日期打标签，旧标签保留。

- 2.12 亿参数，下载 242 MB（含分词器），在 Mac 上多占 354 MB 内存，一句 3 毫秒（Apple M5 Max）
- 安装和网页界面：https://github.com/Paradox07127/multilingual-kimodo
- 认回原句的比例（Kimodo / ARDY）：英文 53.9 / 48.4，中文 49.0 / 44.7，日文 50.9 / 45.4；原版编码器读英文是 55.6 / 51.5
- 还没过我们训练前定的验收线；先后顺序常弄反；中日文的日常短语偏弱；数不清次数
- **只能用于非商业用途**（CC BY-NC 4.0），因为底模是这个许可
