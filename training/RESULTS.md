# Results

The encoder: Jina base, 18,000 steps, 97,229 Chinese and 97,229 Japanese translations, compressed to 8 bits. "Original" is the 8-billion-parameter text model the motion models were trained with; it reads the English. "Our app today" is Qwen3-Embedding-0.6B with the `kimodo-qwen3-0.6b` adapter; Chinese and Japanese go through a translator (Qwen3.5-2B) first. For Japanese the translator's instructions were changed to say Japanese; the app itself does not do that.

Motions were made on a workstation with an NVIDIA GPU, ARDY with 8 steps and Kimodo with 25. Memory and speed were measured on an Apple M5 Max. Intervals are 95%.

## Finding the sentence again

The share of motions that NVIDIA's TMR-SOMA-RP-v1 matches with their own sentence. TMR reads the original's vector of the English sentence, which favours the original.

**Final test, 2026-12-23.** 300 meanings (150 HumanML3D test, 100 SEED test, 50 everyday phrases) × 4 seeds, opened once. Kimodo / ARDY, in percent:

| | English | Chinese | Japanese |
|---|---|---|---|
| Original | 55.6 / 51.5 | | |
| New encoder | 53.9 / 48.4 | 49.0 / 44.7 | 50.9 / 45.4 |
| Our app today | 51.2 / 46.0 | 42.8 / 40.1 | 40.0 / 36.4 |

New encoder minus the others, in points:

| | English | Chinese | Japanese |
|---|---|---|---|
| minus our app, Kimodo | +2.7 [−0.3, 5.7] | +6.2 [2.9, 9.4] | +10.9 [7.2, 14.9] |
| minus our app, ARDY | +2.4 [−0.3, 5.1] | +4.6 [1.2, 7.8] | +9.0 [5.5, 12.6] |
| minus the original's English, Kimodo | −1.7 [−4.2, 1.1] | −6.6 [−10.0, −3.3] | −4.7 [−8.0, −1.5] |
| minus the original's English, ARDY | −3.1 [−5.9, −0.5] | −6.8 [−10.1, −3.5] | −6.1 [−9.3, −2.8] |

**All English together, 2026-12-24.** 809 different sentences, both motion models: −2.8 [−4.2, −1.4] to the original, +2.5 [1.1, 3.8] to our app. 200 of them were also used to choose versions.

**The 50 everyday phrases alone.** Kimodo / ARDY; so few that the numbers move a lot:

| | English | Chinese | Japanese |
|---|---|---|---|
| Original | 58.0 / 55.5 | | |
| New encoder | 52.0 / 47.0 | 31.5 / 29.0 | 42.0 / 32.5 |
| Our app today | 48.0 / 49.5 | 34.0 / 32.0 | 37.5 / 35.5 |

**The original reading Chinese or Japanese itself** (200 development sentences, ARDY): 38.4 and 21.5, against 61.6 for English. With a translation first: 57.2 and 51.9. The new encoder: 59.5 and 59.1.

## Measured on the skeleton

**Eight simple acts** (walk forward and back, wave right, jump, turn left, crouch, kick right, both arms up), three wordings, 10 seeds, ARDY, 2026-12-24. Passed: original 99.2%; new encoder 99.2% English, 99.2% Chinese, 98.3% Japanese; short commands 95.4% Chinese, 90.0% Japanese.

**Sides and order**, ARDY, 200 motions per language (English / Chinese / Japanese), 2026-12-23:

| | New encoder | Original (English) |
|---|---|---|
| Touch the opposite shoulder | 200 / 200 / 200 | 200 |
| Wave the named hand | 170 / 169 / 178 | 170 |
| Raise one arm, then the other | 15 / 22 / 3 | 104 |

**Counting.** "Jumps twice" on Kimodo: the original is right once in 20.

**The same checks with the code in this repository**, 2026-12-24, on an Apple M5 Max, ARDY with 8 steps, 2 seeds: `motions.py` with `sentences.json`, then `joints.py`.

| | English | Chinese | Japanese |
|---|---|---|---|
| Eight simple acts, sentences | 48 / 48 | 48 / 48 | 48 / 48 |
| Eight simple acts, short commands | | 48 / 48 | 43 / 48 |
| Wave the named hand | 4 / 4 | 4 / 4 | 4 / 4 |
| Touch the opposite shoulder | 4 / 4 | 4 / 4 | 4 / 4 |
| Jump once, twice | 2 / 4 | 2 / 4 | 2 / 4 |
| Raise one arm, then the other | 0 / 4 | 0 / 4 | 0 / 4 |

## Memory and speed

| Apple M5 Max, 2026-12-23 / 24 | Memory added | One sentence |
|---|---|---|
| New encoder, 8 bits | 354 MB (424, 354, 354 in three runs, the first on a busy machine) | 3 ms |
| Our app's encoder, without its translator | 1,525 MB | 16.6 ms |

Compression to 8 bits adds at most 0.0002 to the error of any of the four text layers. Checked again with `check_mlx.py` on 2026-12-24.

## Error on unseen sentences

0 is the original's vector exactly; 1,476 development meanings: English 0.105, Chinese 0.168, Japanese 0.174. On sentences seen in training: 0.077, 0.124, 0.132.

The heads that say whether an act travels or turns agree with the English rules on at least 97.7% (travels) and 94.8% (turns) of the sentences in each language, counting the worse of yes and no.

## Against our own line

Set before training: at the worst end of the 95% interval, no more than 5 points lower. **It did not pass.**

| | Passed | Kimodo / ARDY, worst end |
|---|---|---|
| Not worse than our app, three languages | yes | |
| Chinese not worse than its own English | **no** | −8.1 / −6.8 |
| Japanese not worse than its own English | **no** | −6.1 / −5.9 |
| English not worse than a larger encoder we trained before (1.14 billion parameters) | **no** | −0.4 / −5.5 |
| Chinese and Japanese not worse than that encoder | yes | |
| Compression, memory | yes | |
| People compare 30 motions without knowing which is which | not finished | |
