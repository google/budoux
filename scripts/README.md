# BudouX scripts

This directory is a collection of scripts to generate BudouX model files.
The figure below provides an overview of how each script transforms data files,
from corpora and synthetic sample generation to compiled machine learning models.

```mermaid
flowchart TB
    %% Phase 1: External KNBC Corpus Preparation
    subgraph P1 ["1. KNBC External Corpus Preparation"]
        direction TB
        KNBC_RAW["curl Download<br>KNBC_v1.0_090925_utf8.tar.bz2"] --> KNBC_PREP["prepare_knbc.py"]
        KNBC_PREP --> KNBC_SRC["source_knbc.txt<br>(Full Unsplit Corpus)"]

        KNBC_PREP -->|"80% Train Split (--split-dir)"| KNBC_TRAIN["knbc_train.txt"]
        KNBC_PREP -->|"10% Val Split (--split-dir)"| KNBC_VAL["knbc_val.txt"]
        KNBC_PREP -->|"10% Test Split (--split-dir)"| KNBC_TEST["knbc_test.txt<br>(Generalization Benchmark)"]
    end

    %% Phase 2: Candidate Sample Authoring & Base-Parser Overlay
    subgraph P2 ["2. Candidate Sample Authoring & Base-Parser Overlay (overlay_samples.py)"]
        direction TB
        PLAIN_IN["Plain Sentences<br>(Human or Any LLM)"] --> OVERLAY["Deterministic Base-Parser Overlay<br>(overlay_samples.py)"]
        OVERLAY --> STAGING["Reviewed '▁'-Segmented Samples"]
    end

    %% Phase 3: Dataset & Test Suite Persistence
    subgraph P3 ["3. Dataset & Quality Suite Persistence"]
        direction TB
        STAGING -->|"Training variations"| SYNTH_STORE["data/finetuning/ja/issue_*.txt<br>(Issue-specific Samples)"]
        STAGING -->|"Distinct holdout cases"| REG_TSV["tests/quality/ja.tsv<br>(Canonical Test Suite)"]
    end

    %% Phase 4: Data Merging & Training Loop
    subgraph P4 ["4. Data Encoding & JAX Training Loop (run_training_pipeline.py)"]
        direction TB
        SYNTH_STORE -->|"Fail-fast auto-lint (lint_data.py)"| FT_LINT["Validated Fine-Tuning Data"]
        KNBC_TRAIN -->|"encode_data.py --scale 1"| BASE_ENC["base_encoded.txt<br>(temp or --work-dir)"]
        FT_LINT -->|"encode_data.py --scale <scale>"| FT_ENC["ft_encoded.txt<br>(temp or --work-dir)"]

        BASE_ENC --> ENCODED_TXT["encoded.txt<br>(temp or --work-dir)"]
        FT_ENC --> ENCODED_TXT
        ENCODED_TXT --> CONFLICT_PY["Conflict Resolution<br>(find_conflicts.py -t 0.8)"]
        CONFLICT_PY --> TRAIN_PY["JAX LogitBoost Training<br>(train.py --iter=200000)"]

        TRAIN_PY --> BUILD_PY["Model Compilation<br>(build_model.py)"]
    end

    %% Phase 5: Unified QA & Output Artifacts
    subgraph P5 ["5. Unified QA Benchmark & Baseline Comparison"]
        direction TB
        BUILD_PY --> OUTPUT_MODEL["budoux/models/ja.json<br>(Candidate Model)"]
        OUTPUT_MODEL --> EVAL_PY["Model Evaluation & Comparison<br>(python -m budoux.evaluate_model --baseline)"]

        REG_TSV -->|"1. Quality Suite Regression Check"| EVAL_PY
        KNBC_TEST -->|"2. Generalization F-score & Diff"| EVAL_PY
    end

    %% Direct Connections (Validation Feature Encoding)
    KNBC_VAL -->|"encode_data.py"| VAL_ENCODED["val_encoded.txt<br>(temp or --work-dir)"]
    VAL_ENCODED -->|"Validation Loss Monitoring"| TRAIN_PY

    %% Border Styles
    style REG_TSV stroke-width:2px
    style OUTPUT_MODEL stroke-width:2px
```

## Preparing a source text

A source text file is a collection of human-readable sentences that have been
annotated with segmentation.
This is the format used to describe a labeled dataset, which is the very first
step in the training pipeline.
Typically, the file content should look like below.
Note that you should use `▁` (U+2581) for segmentation, not underscore.

```text
今日は▁良い▁天気ですね。
明日も▁天気でしょう。
昨日は▁気候が▁良かった。
```

There is no set way to segment sentences.
You can segment sentences however you need to for your specific purpose.
BudouX attempts to learn the rules behind segmentation and provides you with a
machine learning model that segments unseen sentences in the same way.

The default [Japanese model](https://github.com/google/budoux/tree/main/budoux/models/ja.json)
is trained on sentences that have been segmented into [phrases (Bunsetsu)](https://en.wikipedia.org/wiki/Japanese_grammar#Sentences,_phrases_and_words).
The default [Simplified Chinese](https://github.com/google/budoux/tree/main/budoux/models/zh-hans.json),
[Traditional Chinese](https://github.com/google/budoux/tree/main/budoux/models/zh-hant.json),
and [Thai](https://github.com/google/budoux/tree/main/budoux/models/th.json)
models are trained on sentences segmented into words.
We picked these segmentations to provide a satisfactory reading experience in
those languages, but you can apply another segmentation method that works best
for your purpose when you build a custom model.

You can make a source data file by hand or running data preparation scripts
(`prepare_*.py`) that extracts segmented sentences from a corpus.
Currently, this directory provides data preparation scripts such as
[`prepare_knbc.py`](https://github.com/google/budoux/tree/main/scripts/prepare_knbc.py),
[`prepare_unicode.py`](https://github.com/google/budoux/tree/main/scripts/prepare_unicode.py),
and [`prepare_wisesight.py`](https://github.com/google/budoux/tree/main/scripts/prepare_wisesight.py).
For Japanese phrase segmentation, `prepare_knbc.py` generates a source text file
from [Kyoto University and NTT Blog (KNBC) Corpus](https://nlp.ist.i.kyoto-u.ac.jp/kuntt/),
which segments Japanese sentences by phrase.
For Japanese word segmentation (`ja_word`) and Chinese (`zh-hans` and `zh-hant`),
`prepare_unicode.py` extracts segmented sentences from the
[Unicode Test Corpora](https://github.com/unicode-org/test-corpora) (passing
`--line-break` to attach standalone punctuation and normalize whitespace for
line-breaking models).
For Thai (`th`), `prepare_wisesight.py` extracts segmented sentences from the
[Wisesight Sentiment Corpus](https://github.com/PyThaiNLP/wisesight-sentiment).
When we support other corpora as data sources, we should add the data
preparation scripts for them in this directory with the `prepare_` prefix.

The below snippet shows how you can prepare a source text file (`source_knbc.txt`)
from the KNBC corpus.

```bash
curl -o knbc.tar.bz2 https://nlp.ist.i.kyoto-u.ac.jp/kuntt/KNBC_v1.0_090925_utf8.tar.bz2
tar -xf knbc.tar.bz2  # outputs KNBC_v1.0_090925_utf8 directory
python scripts/prepare_knbc.py KNBC_v1.0_090925_utf8 -o source_knbc.txt
```

## Encoding a dataset

The next step is to encode a source text file into a format that can be used for
binary classification.
BudouX segments a sentence by analyzing each character to determine if it should
be the end of a segment or connected to the next character.
Hence, each character in a sentence becomes a data point for the binary
classification model, where a positive example indicates that the character is
the end of a segment and a negative example indicates that the character should
be connected to the next.

The encoding process should also extract *features* from the inputs.
A feature is a generated data from the input, which becomes a good signal for a
machine learning algorithm to make useful inferences based on.
BudouX's machine learning model's goal is to predict if the character is
positive or negative from the features generated from.

The encoding script [`encode_data.py`](https://github.com/google/budoux/tree/main/scripts/encode_data.py)
does this job by outputting an encoded data file from a source text file.
You can output an encoded data file named `encoded.txt` from a source file named
`source.txt` by running:

```bash
python scripts/encode_data.py source.txt -o encoded.txt
```

Currently, this script extracts the following types of features looking at the
surrounding 6 characters around the character of interest.
Let's say we're looking at the `i`-th character in a `sentence` and determining
if it's positive (i.e. the end of a segment) or negative (i.e. not the end of a
segment).
The encoding script extracts the features below to make an inference.

- UW1: `sentence.slice(i-2, 1)`
- UW2: `sentence.slice(i-1, 1)`
- UW3: `sentence.slice(i, 1)`
- UW4: `sentence.slice(i+1, 1)`
- UW5: `sentence.slice(i+2, 1)`
- UW6: `sentence.slice(i+3, 1)`
- BW1: `sentence.slice(i-1, 2)`
- BW2: `sentence.slice(i, 2)`
- BW3: `sentence.slice(i+1, 2)`
- TW1: `sentence.slice(i-2, 3)`
- TW2: `sentence.slice(i-1, 3)`
- TW3: `sentence.slice(i, 3)`
- TW4: `sentence.slice(i+1, 3)`

In other words, they are [$n$-grams](https://en.wikipedia.org/wiki/N-gram)
(unigrams, bigrams, and trigrams specifically) around the character of interest.
This encoding approach is heavily influenced by [TinySegmenter](http://chasen.org/~taku/software/TinySegmenter/),
a lightweight Japanese word segmenter.
We could include `sentence.slice(i-2, 2)` and `sentence.slice(i+2, 2)`
technically speaking, but we're not following the convention of the segmenter.

An encoded data file generated by the script is a TSV file that typically looks
like below.
Please note that the snippet shown below is only a portion of the data generated
from the previous example, and is for illustrative purposes only.

```text
-1	UW1:良	UW2:い	UW3:天	UW4:気	UW5:で
-1	UW1:日	UW2:も	UW3:天	UW4:気	UW5:で
1	UW1:昨	UW2:日	UW3:は	UW4:気	UW5:候
```

Each line in the file represents a single data point. The first column of each
line should be either 1 or -1, which indicates whether the data point is a
positive example or a negative example. This is the target output $y$ that the
machine learning model must eventually predict. Each line may have an arbitrary
number of following items. These following items represent the features, which
become the input $\mathbf{x}$ for the machine learning model.

Let's see the mathematical notation for an input $\mathbf{x}$ and an output $y$
that derives from this file.
If we look at the example output above, there are 11 unique features in the
second column and beyond.

1. UW1:日
1. UW1:昨
1. UW1:良
1. UW2:い
1. UW2:も
1. UW2:日
1. UW3:は
1. UW3:天
1. UW4:気
1. UW5:で
1. UW5:候

This means that each input can be represented as a 11-dimensional vector of
features i.e. $\mathbf{x} = (x_1, \cdots, x_{11}) \in \{-1, +1\}^{11}$, where
each value becomes $+1$ if the corresponding feature is present in the line or
$-1$ otherwise.
Following this rule, the snippet above can be read as a list of inputs
$\mathbf{x}$ and outputs $y$ as follows:

| $y$  | $(x_1, x_2, x_3, x_4, x_5, x_6, x_7, x_8, x_9, x_{10}, x_{11})$ |
|------|-----------------------------------------------------------------|
| $-1$ | $(-1, -1, +1, +1, -1, -1, -1, +1, +1, +1, -1)$                  |
| $-1$ | $(+1, -1, -1, -1, +1, -1, -1, +1, +1, +1, -1)$                  |
| $+1$ | $(-1, +1, -1, -1, -1, +1, +1, -1, +1, -1, +1)$                  |

The goal of our model training is to design a good function $f$ that predicts
the output from the input, i.e. $y = f(\mathbf{x})$ with generalization ability.

We're intentionally keeping the extracted features as simple as possible to make
the entire library language-neutral and easy to port to other programming
environments.
That being said, you can build a custom parser that is strongly optimized for
your specific needs by adding custom features if you have a good insight around
what type of feature would be beneficial.
Historically, we used to employ features that look to specific [Unicode blocks](https://en.wikipedia.org/wiki/Unicode_block),
but we removed them to make the parsing logic simpler and faster to execute
after we found that their contribution is not significant at <https://github.com/google/budoux/pull/86>.

## Training a model

You can train a BudouX model by passing your encoded data file to [`train.py`](https://github.com/google/budoux/tree/main/scripts/train.py),
and it outputs a weight file, a raw representation of the trained model.

```bash
python scripts/train.py encoded.txt -o weights.txt
```

The encoded data file passed to the positional argument is used as a *training*
dataset, which the training script uses to learn the best parameters for the
model to minimize the error in a greedy manner.
You can also pass another encoded data file as a *validation* dataset with the
optional `--val-data` arg, which is strongly recommended to avoid the machine
learning from overfitting to the training data.
The script reports the metrics over the training and validation data on console
and outputs the trace of them to a log file, which you can specify with the
optional `--log` arg.
You can use these metrics to evaluate if the model is underfitting or
overfitting during the training.

The machine learning algorithm employed behind is [LogitBoost](https://en.wikipedia.org/wiki/LogitBoost)
(with optional `--learning-rate` shrinkage and `--patience` validation-based
early stopping),
which calculates how much each feature contributes to the end of a segment.
Each contribution is reprensented by a score, which can be a positive or
negative value; a positive value means positive contribution, while a negative
value means negative contribution.
The longer you run the training (i.e. assigning a larger number of iterations to
the `--iter` arg), the more accurate the output model will be, although it
entails a larger model file size by assigning non-zero contribution scores to
more features.
The contributions scores are the parameters that the machine learning algorithm
can tune, and they are what we call *weights*.

A good nature of this algorithm is that it iteratively updates the weights from
the most important features to the least ones.
The training script appends the weight diffs to the output file, which is
specified by the `-o` / `--output` arg, at a frequency specified by the
`--out-span` arg.
Hence, you can build a model file from the output weight file even if you needed
to interrupt the program before it ends (cf. [Anytime algorithm](https://en.wikipedia.org/wiki/Anytime_algorithm)).

A weight file is a TSV file that saves weight *diffs* as a result of training.
The file content looks like below typically.
This is only showing a part of the weight file generated by the example encoded
data above for illustrative purposes.

```text
UW2:日	1.68
UW1:日	-0.76
UW2:日	0.86
UW3:天	-0.73
UW2:日	0.77
UW1:良	-0.68
```

Please note that the same feature may appear more than once, like the `UW2:日`
in the example above.
It's because they're score diffs the program outputs iteratively throughout the
training process.
The values need to be aggregated by features to get the final weight scores.

Let's see how the weights work in BudouX.
The learned weights should be represented as a weight vector $\mathbf{w}$, which
should have the same length as the input vector (i.e. the number of features).
If we take the example weight file above, the vector should be represented as:

$$
\mathbf{w} = (-0.76, 0, 0, 0, 0, (1.68 + 0.86 + 0.77), 0, -0.73, 0, 0, 0) = (
    -0.76, 0, 0, 0, 0, 3.31, 0, -0.73, 0, 0, 0)
$$

Please note that the weight scores corresponding to the features that don't
appear in the weight file become zero.
Also, as shown in the 6th element in the vector, the values should be summed up
if the same feature appears multiple times in the weight file.

BudouX uses a weight vector for prediction by taking the dot product between the
input vector and the weight vector.
If the dot product's sign is positive, the output $y$ becomes $+1$ (positive),
while it becomes $-1$ (negative) otherwise.
In other words, BudouX does the binary classification with the equation below:

$$y = \text{sgn}(\mathbf{w}^\top \mathbf{x})$$

where $\text{sgn}$ is a sign function that is represented as:

```math
\text{sgn}(x) = \left\{
\begin{array}{ll}
+1 & (x > 0) \\
-1 & (\text{otherwise})
\end{array}
\right.
```

Most computations in `train.py` are written in [JAX](https://github.com/google/jax)
to take advantage of just-in-time compilation and computational accelerators
such as GPU and TPU.
Running the training script over a big dataset may take time on CPUs, so we
recommend to run the script in the environment with accelerators such as [Colab](https://colab.research.google.com/).

### Exporting a model file

A model file for BudouX is a JSON file that saves aggregated weight scores
grouped by their feature types.
Below shows an example model generated from the example weight file presented above.

```json
{
    "UW1":{
        "日":-760,
        "良":-680
    },
    "UW2":{
        "日":3310
    },
    "UW3":{
        "天":-730
    }
}
```

Notice that the features are separated between the colon mark, and the latters
are grouped by the former.
The scores are summed up if there are multiple items that belong to the same group.
Also, the scores are scaled and round to integers.
We apply these conversions to make the output model file smaller and the
inference faster.

The keys in the first layer (e.g. `UW1` and `UW2`) are the feature types that
represent how the corresponding features are extracted from the source data, as
covered by the data encoding section in detail.
The keys in the second layer (e.g. `日` and `天`) are the corresponding feature
values.

You can generate a model file by simply passing the weight file to [`build_model.py`](https://github.com/google/budoux/tree/main/scripts/build_model.py).

```bash
python scripts/build_model.py weights.txt -o model.json
```

### Translating a model

JSON is the primary format for the BudouX models, but some libraries (e.g. [ICU](https://icu.unicode.org/))
may want to use another serialization format to store  model data.
You can translate a model JSON file to another format with [`translate_model.py`](https://github.com/google/budoux/tree/main/scripts/translate_model.py)
if it's more useful for your specific purpose.
For example, you can convert a model file to an ICU Resource Bundle by running:

```bash
python scripts/translate_model.py model.json --format=icu > icu_bundle.txt
```

This script is where to add code when we need to support other formats.

## Remediating and updating model weights

When a model file misclassifies character transition boundaries in specific edge
cases (for example, missing phrase segmentations across newly observed character
combinations), resolving the discrepancy requires performing full LogitBoost
retraining using `train.py` across updated feature records (`encoded.txt`).

Historically, partial gradient-descent fine-tuning over established base JSON
models (`finetune.py`) was supported. However, because partial fine-tuning
optimizes existing $n$-gram weights strictly across pre-established vocabulary
keys, it cannot register or weight out-of-vocabulary character transition
features across newly triaged phrases.

Therefore, full boosting model optimization via `train.py` paired with
dataset linting (`lint_data.py`), statistical conflict resolution
(`find_conflicts.py -t 0.8`), and model building (`build_model.py`) is the sole
canonical methodology for updating and tuning BudouX segmentation models.

### End-to-End Retraining & Base-Parser Overlay

To automate fail-fast fine-tuning linting (`lint_data.py`, opt out via
`--skip-lint`), dataset partitioning (80:10:10 train/val/test splits from KNBC
for `ja`, Wisesight for `th`, or the Unicode Test Corpora for `zh-hans`,
`zh-hant`, and `<lang>_word` models), auto-balanced fine-tuning weight scaling,
JAX LogitBoost model fitting, and holdout quality benchmarking, run:

```bash
python scripts/run_training_pipeline.py --lang=ja --iter=200000 --split-dir=tmp/splits
python scripts/run_training_pipeline.py --lang=ja_word --iter=20000 --split-dir=tmp/splits
python scripts/run_training_pipeline.py --lang=zh-hans --iter=20000 --split-dir=tmp/splits
python scripts/run_training_pipeline.py --lang=zh-hant --iter=20000 --split-dir=tmp/splits
python scripts/run_training_pipeline.py --lang=th --iter=200000 --split-dir=tmp/splits
```

Pass `--work-dir=tmp/work` if you want to keep intermediate encoded/cleaned
datasets, weights, and training logs on disk for iterative experiments instead
of using an ephemeral temporary directory.

Model identifiers follow the `<bcp47_lang>` or `<bcp47_lang>_<flavor>`
convention, where underscore (`_`) separates the BCP-47 language tag (which may
contain hyphens, e.g., `zh-hans`) from the optional model flavor (e.g., `word`
for raw word + standalone punctuation segmentation without `--line-break`).

To check whether the current model reproduces a reported segmentation defect
and apply deterministic Base-Parser Overlay to plain candidate sentences (from
a human author or any LLM):

```bash
python scripts/overlay_samples.py --lang=ja --target='いよいよ/はじまる' --check
python scripts/overlay_samples.py --lang=ja --target='いよいよ/はじまる' plain_468.txt -o staging_468.txt
```

### Typical Workflow: Authoring, Overlaying, and Retraining

To remediate a model defect reported in a GitHub issue (e.g., Issue #468):

1. **Verify Reproduction and Apply Base-Parser Overlay:**
   Confirm the current model reproduces the reported defect, then draft natural
   plain sentences containing the target phrase (plus contrastive sentences) and
   align all unrelated boundaries to the current production model using
   `overlay_samples.py`:

   ```bash
   python scripts/overlay_samples.py --lang=ja --target='いよいよ/はじまる' --check
   python scripts/overlay_samples.py --lang=ja --target='いよいよ/はじまる' plain_468.txt -o staging_468.txt
   ```

2. **Review and Edit Candidates:**
   Open `staging_468.txt` in a text editor to:

   - Remove any unsatisfactory candidate lines.
   - Verify `▁` (U+2581) phrase boundary markers around the target phrase.
   - **Follow the Base-Parser Overlay rule:** Always run plain sentences through
     `overlay_samples.py` first so unrelated parts of each sentence stay aligned
     with the current production model.
   - **Ensure strict separation between training and test sets:** Do **not**
     include identical entries (or trivial punctuation-only duplicates) in both
     the training dataset (`data/finetuning/<lang>/*.txt`) and the test dataset
     (`tests/quality/<lang>.tsv` or `knbc_test.txt`). Hold out the test phrases
     in `tests/quality/<lang>.tsv` and use distinct contextual variations in
     `data/finetuning/<lang>/issue_<id>.txt` so the benchmark evaluates
     generalization rather than memorization.

3. **Save to Fine-Tuning Corpus and Verify Integrity:**
   Save the reviewed file into `data/finetuning/ja/issue_468.txt`. While
   `run_training_pipeline.py` automatically runs `lint_data.py` on
   `data/finetuning/<lang>/*.txt`, you can also run it directly beforehand
   (passing `tmp/splits/knbc_train.txt` is diagnostic only and will also report
   KNBC's own internal annotation ambiguities):

   ```bash
   mkdir -p data/finetuning/ja
   cp staging_468.txt data/finetuning/ja/issue_468.txt
   python scripts/lint_data.py
   # Optional diagnostic check against KNBC once tmp/splits exists:
   python scripts/lint_data.py data/finetuning/ja tmp/splits/knbc_train.txt
   ```

4. **Run Retraining Pipeline and Compare Against Baseline:**
   Save a copy of the current production model before retraining, execute
   `run_training_pipeline.py` (optionally with `--work-dir=tmp/work` to retain
   intermediate artifacts), and run `budoux.evaluate_model --baseline` to
   inspect metric deltas, model size deltas, and sentence-level fixed/regressed
   diffs:

   ```bash
   mkdir -p tmp
   cp budoux/models/ja.json tmp/baseline_ja.json
   python scripts/run_training_pipeline.py --lang=ja --iter=200000 --split-dir=tmp/splits --work-dir=tmp/work
   python -m budoux.evaluate_model -m budoux/models/ja.json --baseline tmp/baseline_ja.json -t tmp/splits/knbc_test.txt
   python -m budoux.evaluate_model -m budoux/models/ja.json --baseline tmp/baseline_ja.json -t tests/quality/ja.tsv
   ```

5. **Review Before Opening a PR:**
   Aggregate metrics on a small holdout set can hide collateral boundary flips
   on overlapping n-grams. Before opening a PR:

   - Prefer batching multiple accumulated quality issues into periodic retrains
     rather than retraining on every single bug report.
   - Include contrastive sentences alongside target fixes to preserve boundary
     balance on shared particles and n-grams.
   - Include Before / After segmentation examples (and sentence-level fixed or
     regressed diffs on the holdout split) in the PR description.
