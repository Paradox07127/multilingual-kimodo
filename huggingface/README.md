# Drafts for Hugging Face

Nothing here is uploaded. Before anything is:

- the owner decides whether the weights and the dataset are published at all; the encoder has not passed its own line yet;
- clause 1.b.v of the Llama 3 license is considered (see THIRD_PARTY.md);
- the translator's license is checked;
- the links marked `(not published yet)` in the README files, the page and these cards are filled in.

| Folder | Becomes | Goes with it |
|---|---|---|
| `model/` | [Iridium-193/Multilingual-kimodo](https://huggingface.co/Iridium-193/Multilingual-kimodo), the model repository | `config.json`, `encoder.json`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors` from `training/to_mlx.py` |
| `dataset/` | the dataset repository | `split.jsonl` and `translated-*.jsonl` from `training/collect.py`. Not `teacher.f16.npy`: it is output of a Llama 3 model, and `training/teacher.py` makes it again |
