# Multilingual Kimodo

[English](README.md)

用中文、日文或英文写一句动作，得到一副会做这个动作的 3D 骨架。

NVIDIA 的动作模型 Kimodo 和 ARDY 靠一个用 Llama 3 8B 做的文字编码器读英文。我们训练了一个小编码器来代替它，参数 2.12 亿。它直接读三种语言，不用先翻译，在 Mac 上多占 354 MB 内存。

**Built with Meta Llama 3**

![演示页面：一句话，两副骨架并排](docs/page.jpg)

## 试一试

```bash
python3 demo.py
```

它会打开一个页面，播放录好的三种语言的动作：一边是新编码器，一边是我们桌面 app 现在的做法（先翻译）。只需要 Python 3。

要自己生成动作，需要 Apple 芯片的 Mac 和 Python 3.12：

```bash
python3.12 motion/setup_mac.py runtime --kimodo
python3 demo.py
```

第一条命令下载约 8 GB（动作模型、先翻译的编码器和它的翻译模型），装好后模型约占 5 GB。**新编码器的权重还没有公开**，所以页面上它那一边现在只能放录好的动作。如果你用 [training/](training/README.md) 自己训练出了权重，加上 `--encoder 目录` 就能用。

Windows（NVIDIA 显卡）：运行 `motion/setup_windows.py`，启动 `motion/run_windows.bat`，再运行 `python demo.py --connect http://127.0.0.1:端口 --token-file 文件`。这一路按代码写成，没有在 Windows 上跑过。

动作可以下载成 BVH（Blender 能打开）或 NPZ（原始数据）。

## 准不准

用一段生成的动作，去 300 句话里找它自己那一句，找对的比例（Kimodo / ARDY，%）：

| | 英文 | 中文 | 日文 |
|---|---|---|---|
| 原版编码器，读英文原句 | 55.6 / 51.5 | | |
| 新编码器，直接读 | 53.9 / 48.4 | 49.0 / 44.7 | 50.9 / 45.4 |
| app 现在的做法，先翻译 | 51.2 / 46.0 | 42.8 / 40.1 | 40.0 / 36.4 |

它**没有过我们开训前定的验收线**：分不清动作先后（“先抬左臂再抬右臂”），中日文日常短语偏弱，数不清次数。测试条件、误差范围和没过的每一条都在 [training/RESULTS.md](training/RESULTS.md)。

## 这里有什么

| | |
|---|---|
| `demo.py`、`web/` | 页面，和在背后启动服务的程序 |
| `motion/` | 动作服务：ARDY 和 Kimodo，配三种文字编码器。`--text-encoder multilingual` 是新的那个，默认值没有变 |
| `training/` | 数据划分、翻译、原版编码器的向量、训练、转成 MLX、评测（[说明](training/README.md)） |
| `huggingface/` | 模型说明和数据说明的草稿，什么都没有上传 |
| `tools/record_examples.py` | 重新录制 `web/examples` 里的示例 |

不用页面、只启动服务的命令，接口和测试命令见 [README.md](README.md)。

## 许可

我们的代码用 Apache-2.0。它下载的模型不是我们的，各有各的许可；新编码器的权重公开后也只能非商用，因为底模如此。详见 [THIRD_PARTY.md](THIRD_PARTY.md)。

我们和 NVIDIA、Meta、Jina AI 没有隶属关系，他们也没有为这个项目背书。
