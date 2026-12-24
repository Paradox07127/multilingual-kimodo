---
license: cc-by-4.0
language: [zh, ja, en]
task_categories: [translation, text-to-3d]
size_categories: [100K<n<1M]
---

> Draft. The dataset is not published yet.

# Movement descriptions in Chinese, Japanese and English

English descriptions of human movement, a split without leaks between training and test, and machine translations into Chinese and Japanese. Text only: no motion data.

| File | One line is |
|---|---|
| `split.jsonl` | an English sentence: `text`, `source` (`humanml3d` or `seed`), `group` (the clip or clips it describes), `split`, `tags` |
| `translated-train.jsonl`, `-dev.jsonl`, `-test.jsonl` | a translation: `en`, `lang` (`zh` or `ja`), `text`, `n` (sentences in random order; a sentence and its left / right mirror share one) |

100,969 training sentences, 5,421 for development and 11,688 for testing. 97,229 of the training sentences and 1,476 of the development ones have both translations.

## How it was made

- **Split.** HumanML3D follows its official lists. SEED clips that share an annotation stay together. A test sentence keeps its mirror (left for right) and its rewordings out of the other splits.
- **Translation.** Qwen4-35B, run locally; half as full sentences, half as short spoken phrases. Rules check sides, directions, counts and script. What fails is translated once more, then dropped.
- **Check.** In 300 random translations per language, 1.0% (Chinese) and 1.3% (Japanese) were plainly wrong.

## Limits

The translations are by a machine and most were not read by a person. Only 784 of the 97,229 Chinese training sentences have six characters or fewer, so short everyday phrases are rare. Few sentences name a mood or a count.

## Sources and license

CC BY 4.0. Please credit both sources:

- [nvidia/SEED-Timeline-Annotations](https://huggingface.co/datasets/nvidia/SEED-Timeline-Annotations), CC BY 4.0. We split and translated its descriptions.
- [HumanML3D](https://github.com/EricGuo5513/HumanML3D), MIT. We split and translated its texts. Its motions are not included.

Not affiliated with or endorsed by the authors of either.
