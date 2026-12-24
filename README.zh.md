# Multilingual Kimodo

[English](README.md) · **中文**

用中文、日文或英文写一句动作，一个 3D 机器人就照着做。

[![Hugging Face 上的模型](https://img.shields.io/badge/model-Hugging%20Face-c98a00)](https://huggingface.co/Iridium-193/Multilingual-kimodo)
[![许可：Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-0b4f8a)](LICENSE)
[![测试](https://github.com/Paradox07127/multilingual-kimodo/actions/workflows/test.yml/badge.svg)](https://github.com/Paradox07127/multilingual-kimodo/actions/workflows/test.yml)
![在 Apple 芯片的 Mac 上生成](https://img.shields.io/badge/generates%20on-macOS%20%28Apple%20silicon%29-10131a)

![三个机器人并排。同一句话分别用中文、日文、英文说，三个机器人都先往前走再转身，然后用右手摸左肩，最后跳舞](docs/media/three-languages.gif)

*每一列只收到上方那一种语言的句子。Kimodo-SOMA-RP-v1.2 加新编码器，25 步，种子 0，第一次生成的结果，原速。这是 `web/examples` 里 8 句录像中的 3 句；做错的也在那里，并写在[限制](#限制)一节。*

## 它能做什么

- 用 NVIDIA 的动作模型 Kimodo 或 ARDY，把一句话变成 1 到 10 秒的动作。
- 直接读中文、日文和英文，不先翻译。
- 和「先翻译成英文」的做法并排对比。[我们的桌面 app](https://github.com/Paradox07127/Automated-Agentic-Complex) 现在就是先翻译的。
- 动作可以存成 BVH（Blender 能打开）或 NPZ（原始数据）。

![页面：输入一句话，生成两段动作并播放](docs/media/page-zh.gif)

*提示词“一个人往前走，弯腰捡起地上的东西”，Kimodo，4 秒，种子 0，第一次生成的结果，Apple M5 Max 上的原速。模型事先已经读入。*

## 快速开始

看录好的动作，只需要 Python 3：

```bash
git clone https://github.com/Paradox07127/multilingual-kimodo
cd multilingual-kimodo
python3 demo.py
```

自己生成动作，需要 Apple 芯片的 Mac：

```bash
python3.12 motion/setup_mac.py runtime --kimodo
python3 demo.py
```

安装脚本会下载我们的编码器（[Iridium-193/Multilingual-kimodo](https://huggingface.co/Iridium-193/Multilingual-kimodo)，版本 2026-12-24）和动作模型。这是目前最好的一版，更好的出来后会换一个新日期。加上 `--compare` 会再装「先翻译」的做法，页面可以把两种并排放（多下 6 GB）。你用 [training/](training/README.md) 自己训练出的权重，加上 `demo.py --encoder 目录` 就能用。

Windows（NVIDIA 显卡）用的是另一个编码器 [kimodo-qwen3-projection](https://huggingface.co/Qian2501/kimodo-qwen3-projection)，我们的目前只能在 Mac 上跑。先把一串你自己定的密码存成 `token.txt`，再依次运行下面三行，第二行开着不关。这一路按代码写成，没有在 Windows 上跑过。

```bat
py -3.12 motion\setup_windows.py runtime
motion\run_windows.bat runtime\venv\Scripts\python.exe runtime\models token.txt 48932
py -3.12 demo.py --connect http://127.0.0.1:48932 --token-file token.txt
```

不用页面，只启动服务：

```bash
motion/run_mac.sh runtime/venv/bin/python3 runtime/models TOKEN_FILE 48932
```

`TOKEN_FILE` 是一个文本文件，里面放一串你自己定的密码；请求用 `Authorization: Bearer …` 带上它。

`POST /v1/generate` 接收 `{"prompt": "一个人挥挥右手", "seconds": 4, "seed": 0}`，返回一个 `.npz`。`GET /v1/health` 列出各项上限。

## 怎么做到的

```mermaid
flowchart LR
  A["英文句子"] --> B["原来的大文字模型<br>80 亿参数"] --> C["4096 个数"]
  D["同一句的<br>中文、日文、英文"] --> E["新编码器<br>2.12 亿参数"] --> F["4096 个数"] --> G["Kimodo / ARDY<br>没有改动"] --> H["动作"]
  C -. "训练：让两边相等" .-> F
```

动作模型对每句话只看 4096 个数。原来的大文字模型只读英文；我们训练了一个小的多语言模型，让它读英文原句和中日文译文时，都给出同样的那组数。动作模型不用重新训练。

- **我们做的：**新编码器、训练数据（译文和划分）、训练和评测代码、页面。
- **不是我们做的：**动作模型（NVIDIA）、编码器的底模（Jina AI）、英文句子（HumanML3D、NVIDIA）。见[许可和来源](#许可和来源)。

训练文字是 100,969 句英文动作描述，其中 97,229 句用机器译成了中文和日文。没有用到动作数据。每一步都写在 [training/README.md](training/README.md)（英文）。

## 实测数字

用每段生成的动作，去 300 句话里找它自己那一句。找对的比例，Kimodo / ARDY，%：

| | 英文 | 中文 | 日文 |
|---|---|---|---|
| 原来的大文字模型，读英文原句 | 55.6 / 51.5 | | |
| **新编码器，直接读** | **53.9 / 48.4** | **49.0 / 44.7** | **50.9 / 45.4** |
| app 现在的做法，先翻译 | 51.2 / 46.0 | 42.8 / 40.1 | 40.0 / 36.4 |

2026-12-23，工作站（NVIDIA 显卡），每句 4 个种子，这批考题只开过一次。

| 读一句话 | 多占的内存 | 用时 |
|---|---|---|
| **新编码器，8 位** | **354 MB** | **3 ms** |
| app 现在的编码器，不算翻译模型 | 1,525 MB | 16.6 ms |

2026-12-23 和 24，Apple M5 Max。

误差范围、量骨架的结果和每个数字的条件，都在 [training/RESULTS.md](training/RESULTS.md)（英文）。

## 系统要求和下载大小

| | |
|---|---|
| 看录好的示例 | Python 3 和浏览器 |
| 生成动作 | Apple 芯片的 Mac，Python 3.12；在 36 GB 内存的 M5 Max 上测过，别的 Mac 没有测过 |
| Kimodo、ARDY | 1.13 GB、0.77 GB |
| 加 `--compare` 时：先翻译的编码器和它的翻译模型 | 1.28 GB 和 4.57 GB；翻译模型转换后占 1.9 GB |
| Python 依赖 | 装好约 1.4 GB |
| 新编码器 | 242 MB |

## 限制

- **新编码器没有过我们开训前定的验收线。**按 95% 区间最差的一端算，中文、日文可以比它自己的英文低 5 个百分点；实际低 8.1 和 6.1。
- **分不清先后。**“先抬左臂再抬右臂”和反过来的句子，200 次里英文对 15 次、中文 22 次、日文 3 次；原来的大文字模型对 104 次。
- **中日文的日常短语偏弱。**50 句里中文 31.5 / 29.0、日文 42.0 / 32.5；原来的大文字模型读英文是 58.0 / 55.5。
- **数不清次数。**“跳两下”，原来的大文字模型也做不对。
- 动作自不自然，还没有请人打分。脚可能会滑，也可能陷进地面：页面放的是模型给出的原样。

## 许可和来源

代码用 [Apache-2.0](LICENSE)。它下载的模型是别人的，各有各的许可。新编码器的权重只能非商用（CC BY-NC 4.0），因为底模如此。

动作模型：NVIDIA 的 [Kimodo](https://github.com/nv-tlabs/kimodo) 和 [ARDY](https://github.com/nv-tlabs/ardy)。底模：Jina AI 的 [jina-embeddings-v5-text-nano](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano)。英文句子：[HumanML3D](https://github.com/EricGuo5513/HumanML3D) 和 [SEED-Timeline-Annotations](https://huggingface.co/datasets/nvidia/SEED-Timeline-Annotations)。全部来源、版本、许可和要求的署名都在 [THIRD_PARTY.md](THIRD_PARTY.md)。

我们和这些作者没有隶属关系，他们也没有为这个项目背书。

## 测试

```bash
python3 -m unittest discover -s motion/tests
python3 -m unittest discover -s training/tests
python3 -m unittest discover -s tests
node --test web/tests/*.test.mjs
```

第一条需要 numpy。需要 torch 或 MLX 的测试，在没有它们时会跳过。

## 引用

```bibtex
@software{multilingual_kimodo_2026,
  title  = {Multilingual Kimodo: a small Chinese, Japanese and English text encoder for motion generation},
  author = {Paradox07127},
  year   = {2026},
  url    = {https://github.com/Paradox07127/multilingual-kimodo}
}
```

也请引用做出这些动作的 [Kimodo](https://research.nvidia.com/labs/sil/projects/kimodo/) 和 [ARDY](https://research.nvidia.com/labs/sil/projects/ardy/)。
