# What goes to Hugging Face

The model is published. To publish a better one: upload it with this card and its new scores, tag it with the day (`hf repos tag create Iridium-193/Multilingual-kimodo YYYY-MM-DD`), and write that tag in `ENCODER` of `motion/setup_mac.py`.

The dataset is not published. Before it is, the license of the translator that made the translations is checked.

| Folder | Becomes | Goes with it |
|---|---|---|
| `model/` | [Iridium-193/Multilingual-kimodo](https://huggingface.co/Iridium-193/Multilingual-kimodo), the model repository | `config.json`, `encoder.json`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors` from `training/to_mlx.py` |
| `dataset/` | the dataset repository | `split.jsonl` and `translated-*.jsonl` from `training/collect.py`. Not `teacher.f16.npy`: it is output of a Llama 3 model, and `training/teacher.py` makes it again |
