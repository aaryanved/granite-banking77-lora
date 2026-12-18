# Granite 4.0 1B + LoRA on Banking77, measured against TF-IDF

I fine-tuned IBM's Granite 4.0 1B with a rank-8 LoRA adapter on a MacBook Air (M4, 16 GB) to sort online-banking questions into 77 intents. On the full 3,080-query Banking77 test set the adapter reaches 89.6% strict accuracy (95% CI 88.5 to 90.6), up from 59.9% for few-shot prompting of the same model. A TF-IDF + logistic regression classifier trained on the same data scores 91.1% (95% CI 90.1 to 92.1) and beats the adapter by 1.5 points (exact McNemar p = 0.010). That test covers the choice of test items, not training randomness, and the full-data adapter was trained once, so the careful reading is that this training setup does not beat a classical baseline on this task.

## Results at a glance

All methods are scored on the same 3,080 official test queries. Strict accuracy counts an answer as correct only if it is exactly a valid label after normalisation; it is the headline metric. Intervals are 95% bootstrap intervals over test items.

<!-- table:main -->
| Method | Strict accuracy % [95% CI] | Macro-F1 % [95% CI] | Lenient accuracy % | Invalid output % | Test items |
|---|---|---|---|---|---|
| Majority class | 1.3 [0.9, 1.7] | 0.0 [0.0, 0.0] | 1.3 | 0.0 | 3,080 |
| TF-IDF + logistic regression | 91.1 [90.1, 92.1] | 91.1 [90.0, 92.0] | 91.1 | 0.0 | 3,080 |
| Granite zero-shot | 52.8 [50.9, 54.5] | 51.3 [49.5, 52.6] | 54.0 | 3.8 | 3,080 |
| Granite few-shot (77 examples) | 59.9 [58.2, 61.7] | 59.5 [57.7, 60.8] | 63.0 | 4.1 | 3,080 |
| Granite + LoRA (rank 8, full train) | 89.6 [88.5, 90.6] | 89.8 [88.6, 90.7] | 89.7 | 0.4 | 3,080 |
<!-- /table:main -->

![Strict accuracy by method with 95% intervals](figures/accuracy_by_method.png)

## Why this project

Intent detection is a common first step in banking chat assistants: a customer types a question and the system has to decide which of a fixed set of intents it belongs to before anything else happens. Banking77 is a hard version of this problem because many of its 77 intents differ by one detail (`card_arrival` vs `card_delivery_estimate`, `verify_my_identity` vs `why_verify_identity`).

I wanted to measure what a small open model can do on this task with a cheap adapter trained on a laptop, and to compare it with the classical baseline most people would try first. The project is built to be checked: every number in this README is produced by a script from files in `results/`, and a second script fails if they ever disagree.

## Setup

| | |
|---|---|
| Hardware | MacBook Air, Apple M4, 16 GB unified memory, no discrete GPU |
| Software | macOS 27.2, Python 3.11.16, MLX 0.32.5, mlx-lm 0.32.2, datasets 5.2.0, scikit-learn 1.9.1 (full pins in `requirements.txt`) |
| Model | [`ibm-granite/granite-4.0-1b`](https://huggingface.co/ibm-granite/granite-4.0-1b), commit `6a7381ba1f54d684ff508d991aeb7dc580157103`, bf16, 1.63B parameters, 40 layers, Apache 2.0 |
| Dataset | [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77), 10,003 train and 3,080 test queries, 77 intents, CC BY 4.0 |

The model's config file says `granitemoehybrid`, but every one of its 40 layers is an attention layer and it has no experts, so this is the dense transformer variant (checked in `results/env.json`). No quantisation was used anywhere. Warm speed for a single prompt was 951 prompt tokens per second and 30.1 generated tokens per second, with 3.67 GB peak memory (`src/bench_speed.py`).

## Method

### Splits

The official test split is used only for the final evaluation of each method. No choice was made using a test result of the method it affects. The TF-IDF regularisation strength and every LoRA checkpoint were picked on validation data, the prompt wording and few-shot examples were fixed before any evaluation, and LoRA training lengths were set by the time budget. Some of those budget decisions (the main run's length, adding a second seed) were made after baseline test results existed. The list of choices and the reason for each is in `results/decisions.json`.

<!-- table:data -->
| Split | Items |
|---|---|
| train_full | 9,002 |
| valid | 1,001 |
| valid_500 | 500 |
| train_1000 | 1,000 |
| train_100 | 100 |
| test | 3,080 |
<!-- /table:data -->

- `valid`: a stratified 10% of the official training split (seed 0). `train_full` is the rest.
- `valid_500`: a fixed stratified subset of `valid`, used to pick LoRA checkpoints.
- `train_1000` is a stratified subset of `train_full`, and `train_100` is drawn from `train_1000`, so the subsets are nested. Plain stratified sampling at 100 examples left out 2 of the 77 intents, so `train_100` takes one example of every intent plus 23 more at random.

I also checked how much the test set overlaps with the training data:

<!-- table:overlap -->
| Check (official train vs test, 3,080 test queries) | Count |
|---|---|
| Test queries identical to a train query after normalisation | 25 |
| ... of which the train copy has the same label | 25 |
| Test queries sharing a 13-word sequence with a train query | 23 |
| Test queries with at least 13 words | 761 |
<!-- /table:overlap -->

These items were left in the test set so the numbers stay comparable with other Banking77 results.

### Two prompt formats

Both formats are defined once in `src/prompts.py` and go through Granite's own chat template.

**Baseline prompt (zero-shot and few-shot).** The system message holds the instruction and the full list of 77 labels; for few-shot it also holds 77 examples, one per intent, drawn at random from `train_full` (seed 0, listed in `data/fewshot_examples.json`). The query comes last in the user message. Because the system message is identical for every query, its key-value cache is computed once and reused, so each query only pays for its own tokens.

```text
[system]
You are an intent classifier for an online banking app. Classify the customer query into exactly one of the intent labels listed below. Reply with the label only, written exactly as it appears in the list, and nothing else.

Labels:
activate_my_card
age_limit
... (all 77 labels)

Examples:                      <- few-shot only
Query: I want to close my account due to poor customer service.
Label: terminate_account
... (77 examples)

[user]
Query: <customer query>
```

Mean prompt length is 458.6 tokens for zero-shot and 2163.6 tokens for few-shot, of which 441 and 2146 tokens are the shared prefix.

**Fine-tuning prompt (LoRA training and LoRA evaluation).** A short instruction and the query, with no label list. The model learns the label set from the training targets.

```text
[system]
Classify the online banking customer query into its intent label. Reply with the label only.

[user]
Query: <customer query>

[assistant]
<label>
```

This prompt averages 45.6 tokens. Adding the label list would make every training example about 10 times longer and training about that much slower. The cost of leaving it out is that the fine-tuned model can produce a label that does not exist; this happened on 0.4% of test queries. It also means the baselines and the fine-tuned model do not see the same prompt.

### LoRA configuration

Training uses `mlx_lm.lora` from mlx-lm 0.32.2 with its defaults, apart from the rank, prompt masking and training length:

| Setting | Value |
|---|---|
| Adapted modules | q, k, v, o, gate, up and down projections in the last 16 of 40 layers |
| Rank / scale / dropout | 8 / 20 / 0 |
| Optimizer | Adam, constant learning rate `1e-5` |
| Batch size | 4 |
| Loss | `--mask-prompt`: loss only on the label tokens and the end-of-text token |
| Length (main run) | 3,000 iterations, about 1.3 passes over `train_full` |
| Checkpoints | every 250 iterations; validation loss at the same points, each time on a different random 100 validation queries (mlx-lm reshuffles on every evaluation) |
| Seed | 0 |

`src/train_lora.py` is mlx-lm's own `main()` (same parser, config merge, dataset loader and `train_model`) with one addition: a callback that writes each loss report to `results/train_log_<run>.json`.

**Checkpoint selection.** Every saved checkpoint is run on `valid_500` with the same prompt, decoding and scorer as the test evaluation, and the one with the highest strict accuracy is kept (ties go to the earlier checkpoint). For the main run this picked the last checkpoint, iteration 3,000, at 88.2% on `valid_500`. The test set plays no part in this choice.

### Decoding

Greedy decoding, at most 16 new tokens, batched with `mlx_lm.batch_generate`. To make sure batching and prefix caching do not change answers, I compared them with plain one-at-a-time generation without any cache on 32 validation queries: the outputs matched on 32 of 32 zero-shot queries and 31 of 32 few-shot queries (in the one difference the two runs answered `visa_or_mastercard` and `supported_cards_and_currencies`; I did not record the scores, so I cannot say why; `results/batching_check.json`).

### Scoring

- **Normalisation:** lowercase, strip, turn spaces and hyphens into underscores, drop other punctuation. Labels are normalised the same way, which matters because two Banking77 labels are `Refund_not_showing_up` and `reverted_card_payment?`.
- **Strict accuracy (headline):** the whole normalised output must equal a normalised label. `Label: atm_support` counts as wrong.
- **Lenient accuracy:** an output that is not a label is mapped to the most similar label by string similarity, then scored.
- **Invalid output rate:** share of outputs that are not a label under the strict rule.
- **Macro-F1:** on strict predictions, averaged over the 77 intents; an invalid output counts as a miss for the true intent.
- **Intervals:** 10,000 bootstrap resamples of the test items, seed 0, percentile method. Paired comparisons use the exact McNemar test on the items where exactly one of the two methods is correct, plus a paired bootstrap interval on the accuracy difference. For macro-F1 the bootstrap distribution sits slightly below the point estimate, so those intervals are a little lopsided.

`tests/` checks the normaliser, label matching on near-duplicate labels, the bootstrap against a known case, macro-F1 against scikit-learn, McNemar against a hand-computed example, and that `check_readme.py` catches edited numbers.

## Baselines and why each is there

- **Majority class:** always answer the most common training intent. This is the floor; the test set is balanced (40 queries per intent), so it scores close to 1 in 77.
- **TF-IDF + logistic regression:** word 1-2 grams plus character 2-5 grams, regularisation strength chosen on `valid` (C = 10 from a grid of six values), trained on `train_full`. It is the cheap thing to try first, so it is the bar the fine-tune has to clear to be worth its cost.
- **Granite zero-shot:** the same base model with the label list in the prompt and no examples. It shows what the model knows before any task data.
- **Granite few-shot:** the same, plus one example of every intent. It shows how far prompting alone gets with task data in the prompt instead of in the weights.

## Results

### Main comparison

<!-- table:mcnemar -->
| A | B | A acc % | B acc % | A minus B, points [95% CI] | A right, B wrong | A wrong, B right | Exact McNemar p |
|---|---|---|---|---|---|---|---|
| LoRA r8 (full) | Few-shot | 89.6 | 59.9 | 29.6 [27.8, 31.4] | 994 | 81 | 1.5e-200 |
| LoRA r8 (full) | TF-IDF | 89.6 | 91.1 | -1.5 [-2.7, -0.4] | 136 | 183 | 0.010 |
| LoRA r8 (full) | Zero-shot | 89.6 | 52.8 | 36.8 [35.0, 38.7] | 1207 | 73 | 1.9e-265 |
| Few-shot | Zero-shot | 59.9 | 52.8 | 7.2 [5.6, 8.7] | 424 | 203 | 6.7e-19 |
| TF-IDF | Few-shot | 91.1 | 59.9 | 31.2 [29.4, 33.0] | 1037 | 77 | 1.9e-215 |
| LoRA r8 (1,000 ex.) | TF-IDF (1,000 ex.) | 80.3 | 74.4 | 5.8 [4.2, 7.4] | 419 | 240 | 3.0e-12 |
| LoRA r8 (100 ex.) | TF-IDF (100 ex.) | 41.5 | 32.7 | 8.8 [6.8, 10.8] | 661 | 390 | 5.5e-17 |
| LoRA r8 (100 ex.) | Few-shot | 41.5 | 59.9 | -18.5 [-20.6, -16.3] | 348 | 917 | 1.9e-59 |
| LoRA r16 (full, 1,000 it.) | LoRA r8 (full, 1,000 it.) | 86.0 | 82.2 | 3.8 [2.6, 5.0] | 247 | 130 | 1.7e-09 |
| LoRA r4 (full, 1,000 it.) | LoRA r8 (full, 1,000 it.) | 81.3 | 82.2 | -0.9 [-2.2, 0.5] | 201 | 228 | 0.209 |
| LoRA r8 (100 ex., seed 1) | LoRA r8 (100 ex.) | 39.9 | 41.5 | -1.5 [-2.9, -0.2] | 197 | 244 | 0.028 |
| LoRA r8 (1,000 ex., seed 1) | LoRA r8 (1,000 ex.) | 80.3 | 80.3 | 0.1 [-1.2, 1.3] | 192 | 190 | 0.959 |
<!-- /table:mcnemar -->

The LoRA adapter is far ahead of prompting the same model: 29.6 points over few-shot and 36.8 points over zero-shot. TF-IDF is ahead of the adapter by 1.5 points; the paired interval for that difference is -2.7 to -0.4 points and the exact McNemar p-value is 0.010, so the gap is unlikely to be noise in the choice of test items. It does not cover training randomness: at 100 examples two seeds of the same setup differed by 1.5 points (see below).

Few-shot prompting is often wrong in a specific way: in 4.1% of test queries it answers in the format of its examples (`Label: atm_support`) or invents a label. Lenient scoring recovers some of these (63.0% lenient vs 59.9% strict), but most few-shot errors are a real wrong intent, not a format problem.

### Training-set size

At full data TF-IDF beats the adapter (see above). With less data the order flips. At 1,000 training queries the adapter scores 80.3% and TF-IDF trained on the same queries 74.4% (5.8 points, p = 3.0e-12). At 100 queries it is 41.5% against 32.7% (8.8 points, p = 5.5e-17). Few-shot prompting scores 18.5 points more than the 100-query adapter (59.9% against 41.5%). That compares two different systems, not prompting against training: the few-shot prompt holds all 77 label names and 77 examples from `train_full` (only 2 of them are in `train_100`), while the adapter never sees the label list and answers with a label that does not exist on 46.0% of test queries. Under lenient scoring, which maps each invented label to its closest real one, the gap shrinks to 6.2 points (63.0% against 56.9%).

I repeated both small-data runs with seed 1 and nothing else changed. They scored 39.9% at 100 queries and 80.3% at 1,000, so both still beat TF-IDF, and both again picked their last checkpoint. At 1,000 queries the two seeds are 0.1 points apart (p = 0.959). At 100 queries they are 1.5 points apart, and McNemar gives p = 0.028 for that gap. That test asks whether two fixed adapters differ on these test items, not whether retraining would give the same score, so the result says that training randomness alone can move a 100-example run by about this much. The bootstrap intervals in the tables do not include that source of variation.

<!-- table:size -->
| Training examples | Selected / total iterations | Valid-500 strict % | LoRA test strict % [95% CI] | TF-IDF test strict % [95% CI] | LoRA seed 1 test strict % [95% CI] |
|---|---|---|---|---|---|
| 100 | 250 / 250 | 39.0 | 41.5 [39.7, 43.2] | 32.7 [31.0, 34.4] | 39.9 [38.2, 41.7] |
| 1,000 | 1,000 / 1,000 | 80.8 | 80.3 [78.8, 81.7] | 74.4 [72.9, 76.0] | 80.3 [78.9, 81.7] |
| 9,002 | 3,000 / 3,000 | 88.2 | 89.6 [88.5, 90.6] | 91.1 [90.1, 92.1] | n/a |
<!-- /table:size -->

![Accuracy vs training-set size](figures/accuracy_vs_train_size.png)

### LoRA rank

At the same budget of 1,000 iterations on the full training data, rank 16 reached 86.0% on test, 3.8 points above rank 8 (paired 95% CI 2.6 to 5.0, exact McNemar p = 1.7e-09). Rank 4 scored 0.9 points below rank 8, which is within noise (p = 0.209). Validation picked iteration 750 for ranks 4 and 16 and the last checkpoint for rank 8.

Two things limit what this shows. First, mlx-lm multiplies the low-rank update by a fixed scale (20.0 here) and does not divide it by the rank, so at the same learning rate a higher rank also takes larger steps. The learning rate is the untuned default, and if it is on the low side for 1,000 iterations, rank 16 may win by learning faster, not by having more capacity. I did not run the test that would separate the two, such as rank 16 with half the scale. Second, each rank ran once with one seed, and all three are well below the main run's 89.6% after 3,000 iterations. The table says which rank learns most in 1,000 steps, not which rank is best when trained to convergence.

<!-- table:rank -->
| LoRA rank | Trainable parameters | Selected iteration (of 1,000) | Valid-500 strict % | Test strict % [95% CI] | Test macro-F1 % [95% CI] |
|---|---|---|---|---|---|
| 4 | 2,031,616 | 750 | 79.6 | 81.3 [79.9, 82.7] | 81.9 [80.4, 82.9] |
| 8 | 4,063,232 | 1,000 | 81.0 | 82.2 [80.8, 83.5] | 82.4 [81.0, 83.5] |
| 16 | 8,126,464 | 750 | 85.2 | 86.0 [84.8, 87.2] | 86.7 [85.4, 87.7] |
<!-- /table:rank -->

### Training curves

![Training and validation loss](figures/training_curves.png)

Validation loss on the label tokens of the main run fell from 9.68 before training to 0.03 at iteration 3,000, but not steadily: it crept up through the second half of training and dropped only at the last point. Validation accuracy on `valid_500` stayed within about one point for the four checkpoints before the last, then rose to 88.2% at iteration 3,000, which is the checkpoint selection picked. A longer run could score higher, but these curves do not show that it would.

The two small-data runs behave differently. Their validation loss reaches its lowest point early and then rises while training loss keeps falling, which looks like overfitting. Their validation accuracy, however, keeps rising to the last checkpoint. My reading is that the model gets more queries right while becoming overconfident on the ones it gets wrong; since checkpoints are selected on accuracy, the last one wins. Each validation-loss point is computed on a different random 100 validation queries; you can see this at iteration 0, where the starting model is the same in every run but the loss is not. Single points are noisy, so the overfitting reading is tentative.

### Runtime and memory

<!-- table:runtime -->
| Method | Training wall clock | Test ms per item | Test eval wall clock | Eval peak memory GB |
|---|---|---|---|---|
| TF-IDF | 7.6 s | 0.045 | 0.1 s |  |
| Zero-shot |  | 92.4 | 4.7 min | 5.22 |
| Few-shot |  | 144.1 | 7.4 min | 6.62 |
| LoRA r8 (full) | 44.8 min | 128.4 | 6.6 min | 4.87 |
<!-- /table:runtime -->

<!-- table:compute -->
| Run | Data | Rank | Seed | Iterations | Training wall clock | Training peak memory GB | Checkpoint selection wall clock |
|---|---|---|---|---|---|---|---|
| full_r8 | full | 8 | 0 | 3,000 | 44.8 min | 5.02 | 16.1 min |
| n1000_r8 | n1000 | 8 | 0 | 1,000 | 16.5 min | 5.02 | 5.7 min |
| n100_r8 | n100 | 8 | 0 | 250 | 4.8 min | 4.75 | 6.4 min |
| full_r4 | full | 4 | 0 | 1,000 | 15.9 min | 4.97 | 5.5 min |
| full_r16 | full | 16 | 0 | 1,000 | 15.5 min | 5.06 | 5.0 min |
| n1000_r8_s1 | n1000 | 8 | 1 | 1,000 | 13.9 min | 5.02 | 4.6 min |
| n100_r8_s1 | n100 | 8 | 1 | 250 | 4.1 min | 4.73 | 4.9 min |
<!-- /table:compute -->

Adding up training, checkpoint selection and every LLM evaluation (including the zero-shot and few-shot runs on `valid_500`) gives 229 minutes of GPU time on the laptop. That total leaves out the speed benchmark, profiling and the stopped runs, which are listed in `results/commands.log`. The highest training peak was 5.06 GB (rank 16) and the highest evaluation peak 6.62 GB (few-shot, with its long prompt), so a 16 GB machine is enough for every step. The training time and memory shown for n100_r8_s1 come from a re-run with bitwise-identical weights, made to restore a log file that a duplicate job overwrote (see `results/commands.log`).

## Error analysis

Most confused intent pairs (gold intent, predicted intent) for few-shot Granite:

<!-- table:confused_fewshot -->
| Gold intent | Predicted intent | Count |
|---|---|---|
| fiat_currency_support | supported_cards_and_currencies | 37 |
| why_verify_identity | verify_my_identity | 33 |
| card_arrival | card_delivery_estimate | 31 |
| unable_to_verify_identity | verify_my_identity | 28 |
| pending_card_payment | pending_transfer | 28 |
| exchange_via_app | supported_cards_and_currencies | 27 |
| getting_spare_card | order_physical_card | 27 |
| get_physical_card | pin_blocked | 25 |
| receiving_money | supported_cards_and_currencies | 25 |
| failed_transfer | transfer_timing | 24 |
<!-- /table:confused_fewshot -->

And for the LoRA adapter (main run):

<!-- table:confused_lora -->
| Gold intent | Predicted intent | Count |
|---|---|---|
| exchange_via_app | fiat_currency_support | 20 |
| extra_charge_on_statement | card_payment_fee_charged | 7 |
| transfer_not_received_by_recipient | balance_not_updated_after_bank_transfer | 7 |
| card_not_working | declined_card_payment | 6 |
| card_payment_not_recognised | compromised_card | 6 |
| failed_transfer | beneficiary_not_allowed | 6 |
| reverted_card_payment? | declined_card_payment | 5 |
| card_arrival | card_delivery_estimate | 4 |
| card_delivery_estimate | card_arrival | 4 |
| top_up_by_bank_transfer_charge | transfer_fee_charged | 4 |
<!-- /table:confused_lora -->

Eight misclassified test queries from the LoRA adapter, sampled at random (seed 0) from its errors:

<!-- table:errors_lora -->
| Query (test set) | Gold | Model output |
|---|---|---|
| why do your exchange rates change | exchange_rate | card_payment_wrong_exchange_rate |
| What extra charges are there? | transfer_fee_charged | card_payment_fee_charged |
| Can I use a bank transfer to refill my account? | transfer_into_account | top_up_by_bank_transfer_charge |
| whats your exchange rate | exchange_charge | exchange_rate |
| Why did I get a fee? | cash_withdrawal_charge | card_payment_fee_charged |
| I need some help with identity verification. | verify_my_identity | why_verify_identity |
| How do I go through the process of currency exchange? | exchange_via_app | fiat_currency_support |
| My bags were stolen. I need a new card but need to cancel the stolen one. | lost_or_stolen_card | card_linking |
<!-- /table:errors_lora -->

The two models fail in different ways. Few-shot Granite has to tell intents apart from their names plus one example each, so its errors pile up on pairs whose names overlap: `fiat_currency_support` read as `supported_cards_and_currencies` 37 times, `why_verify_identity` read as `verify_my_identity` 33 times, `card_arrival` read as `card_delivery_estimate` 31 times. These are the distinctions that the label names alone do not settle.

After fine-tuning, most of those pairs drop out of the top ten and the counts get much smaller. One pair stands out: `exchange_via_app` predicted as `fiat_currency_support` 20 times, about half of the 40 test queries for that intent. The rest are pairs a human annotator could also mix up, such as a fee on the statement vs a card payment fee, or a card that does not work vs a declined payment.

Reading the eight sampled errors, my own judgment is that five are plain mistakes (a stolen-bags query labelled `card_linking`, for example), two are queries too vague to settle ("Why did I get a fee?" gives no hint whether it was a card payment or a cash withdrawal), and in one the model's answer looks better than the gold label ("whats your exchange rate" is labelled `exchange_charge`; the model said `exchange_rate`). This is a judgment on eight examples, not a measurement, but it suggests that part of the remaining error comes from label ambiguity in the dataset rather than from the model.

## What the TF-IDF comparison means

On Banking77 with 9,002 labelled training queries, a TF-IDF classifier that trains in 7.6 s on the CPU is more accurate than a 1.63B-parameter model with a LoRA adapter that took 44.8 min of training on the laptop GPU and needs 128.4 ms per query at test time. The gap is small (1.5 points) but it is unlikely to be a test-set fluke (p = 0.010), and it points the wrong way for the LLM.

The picture changes with less data. With 1,000 training queries the adapter beats TF-IDF trained on the same 1,000 queries by 5.8 points, and with 100 queries by 8.8 points. My guess is that the pretrained model already knows how people phrase banking questions, which matters most when there are few examples per intent. With 117 examples per intent on average (32 to 168), word and character n-grams already cover most of the ways people phrase each intent.

There are two caveats. First, the main LoRA run had its best validation score at its last checkpoint and the learning rate was the untuned mlx-lm default, so a longer or better-tuned run might close the 1.5-point gap; I did not test that, and TF-IDF also had only one hyperparameter tuned. Second, this is one dataset with short, keyword-heavy queries, which suits n-gram features. The practical reading is: try the classical baseline first, and reach for an LLM adapter when labelled data is scarce or when the model has to do more than pick a label.

## Limitations

- **One dataset, one model.** All results are Banking77 and Granite 4.0 1B. Nothing here says how other datasets or model sizes behave.
- **Training length.** The main run and both small-data runs had their best validation accuracy at their last checkpoint, so longer training cannot be ruled out (see Training curves). Only the rank 4 and rank 16 runs peaked before their last checkpoint, at iteration 750 of 1,000. The learning rate (`1e-5`, constant) is the mlx-lm default and was not tuned. A longer or better-tuned run might score higher than the numbers here; I did not test that.
- **Seeds.** The main run and the rank runs used one seed. The 100- and 1,000-example runs were repeated with a second seed; two seeds show whether results move, not how much they vary in general. The full-data comparison with TF-IDF rests on one training run. The bootstrap intervals and McNemar p-values cover test-set sampling only, not training randomness.
- **Prompt formats differ.** The baselines see all 77 labels in the prompt; the fine-tuned model does not. This is a deliberate cost trade-off (see Method), but it means the comparison is between two systems, not two training methods on identical inputs. It is likely also why the 100-example adapter produces so many labels that do not exist.
- **Prompts were not tuned.** The zero-shot and few-shot prompts were written once. A better prompt, for example one that stops the few-shot model from repeating `Label:`, would raise the few-shot numbers.
- **Limited hyperparameter search.** TF-IDF: C only, six values. At 100 examples its validation accuracy was still rising at the largest C tried (100), so that baseline is slightly under-tuned. LoRA: rank 4, 8 and 16 at 1,000 iterations; nothing else.
- **Checkpoint selection on 500 queries.** Neighbouring checkpoints often differ by about one point on `valid_500`, which is within the noise of a 500-item set.
- **Batching.** Batched, prefix-cached decoding matched one-at-a-time decoding on 32 of 32 zero-shot and 31 of 32 few-shot validation queries, so a small share of baseline answers may differ from unbatched decoding.
- **Overlap.** The 25 test queries that also appear in the training data were kept in the test set.
- **No quantisation, no test subsetting.** Every model ran in bf16 and every number is on the full test set.

## Reproduce

From a clean clone on an Apple Silicon Mac with [uv](https://docs.astral.sh/uv/):

```sh
uv venv --python 3.11
uv pip install -r requirements.txt
sh scripts/reproduce_all.sh
```

`scripts/reproduce_all.sh` runs every step in order: environment record, speed benchmark, data splits, unit tests, batching check, classical baselines, Granite zero-shot and few-shot, the main LoRA run, its checkpoint selection and test evaluation, the ablations, the second-seed runs, and finally `src/make_report.py --write-readme` and `src/check_readme.py`. The first run downloads the model (about 3 GB) and the dataset. Expect about 4 to 5 hours on an M4 MacBook Air, almost all of it LoRA training and LLM evaluation; the compute table above lists the time for each run. Every command I ran, with timestamps and including the runs I stopped or that were only used for profiling, is in `results/commands.log`.

To check the README against the results without re-running anything:

```sh
export PYTHONPATH=src
python src/make_report.py      # regenerates figures/ and results/report_tables.md from results/
python src/check_readme.py     # fails if any README number differs from results/
python -m pytest -q
```

## Repository structure

```text
src/
  prompts.py              both prompt formats (the only place prompt text lives)
  data.py                 splits, nested subsets, few-shot examples, overlap check
  score.py, stats.py      normalisation, strict/lenient scoring, macro-F1, bootstrap, McNemar
  baselines_classic.py    majority class and TF-IDF + logistic regression
  eval_llm.py             Granite zero-shot, few-shot and LoRA evaluation (batched, prefix cache)
  train_lora.py           mlx_lm.lora main() plus a JSON loss log
  select_checkpoint.py    picks the LoRA checkpoint on valid_500
  make_report.py          every table and figure, from results/ only
  check_readme.py         fails if README numbers and results/ disagree
  env_info.py, bench_speed.py, adapter_stats.py, check_batching.py, check_fused.py,
  profile_fewshot_batching.py, profile_lora_batch.py   environment record and checks
tests/                    unit tests (pytest)
configs/                  LoRA YAML configs
scripts/                  shell scripts that ran each stage
data/                     generated splits (JSONL) and few-shot examples
results/                  metrics, per-item predictions, training logs, decisions, command log
figures/                  the three figures above
```

The selected rank-8 adapter (main run) is attached to the v1.0 GitHub release rather than committed.

## Licence and citations

Code in this repository is released under the Apache 2.0 licence (`LICENSE`). Banking77 is CC BY 4.0 and the Granite model is Apache 2.0; neither is redistributed here except for the derived data splits in `data/`.

- Casanueva, Temčinas, Gerz, Henderson, Vulić. *Efficient Intent Detection with Dual Sentence Encoders.* 2020. [arXiv:2003.04807](https://arxiv.org/abs/2003.04807)
- Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* 2021. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- IBM Granite team. *Granite 4.0 1B model card.* [huggingface.co/ibm-granite/granite-4.0-1b](https://huggingface.co/ibm-granite/granite-4.0-1b)
- Apple machine learning research. *MLX* and *mlx-lm.* [github.com/ml-explore/mlx](https://github.com/ml-explore/mlx), [github.com/ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm)
