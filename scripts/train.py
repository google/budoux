# Copyright 2021 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Runs model training and exports the learned scores to build a model."""

import argparse
import array
import os
import shutil
import sys
from collections import Counter
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

EPS = float(jnp.finfo(float).eps)
DEFAULT_OUTPUT_NAME = 'weights.txt'
DEFAULT_LOG_NAME = 'train.log'
DEFAULT_FEATURE_THRES = 10
DEFAULT_ITERATION = 10000
DEFAULT_ALGORITHM = 'adaboost'
ALGORITHMS = ('adaboost', 'logitboost')
DEFAULT_LEARNING_RATE = 1.0
DEFAULT_MIN_SCORE_SUM = 0.5
ArgList = list[str] | None


class Result(NamedTuple):
  tp: int
  tn: int
  fp: int
  fn: int
  accuracy: float
  precision: float
  recall: float
  fscore: float


class Dataset(NamedTuple):
  """A dataset tuple.

  X_rows (jax.Array): Row indices of True values in the input data.
  X_cols (jax.Array): Column indices of True values in the input data.
  Y (jax.Array): The target output.
  """

  X_rows: jax.Array
  X_cols: jax.Array
  Y: jax.Array


def extract_features(data_path: str, thres: int) -> list[str]:
  """Extracts a features list from the given encoded data file. This filters out
     features whose number of occurrences does not exceed the threshold.

  Args:
    data_path (str): The path to the encoded data file that contains the
      features to be extracted, which is typically a training data file.
    thres (int): A threshold to filter out features whose scaled number of occurrences
      does not exceed the threshold.

  Returns:
    A list of features
  """
  counter: Counter[str] = Counter()
  with open(data_path, encoding='utf-8') as f:
    for row in f:
      cols = row.strip().split('\t')
      if len(cols) < 2:
        continue
      scale = abs(int(cols[0]))
      for feature in cols[1:]:
        counter[feature] += scale
  return [item[0] for item in counter.most_common() if item[1] > thres]


def load_dataset(data_path: str, findex: dict[str, int]) -> Dataset:
  """Loads a dataset from the given encoded data file.

  Args:
    data_path (str): A file path for the encoded data file.
    findex (Dict[str, int]): A dictionary that maps a feature to its index.

  Returns:
    A dataset
  """
  Y = array.array('i')
  X_rows = array.array('I')
  X_cols = array.array('I')
  with open(data_path, encoding='utf-8') as f:
    i = 0
    for row in f:
      cols = row.strip().split('\t')
      if len(cols) < 2:
        continue
      Y.append(int(cols[0]))
      hit_indices = [findex[feat] for feat in cols[1:] if feat in findex]
      X_rows.extend(i for _ in range(len(hit_indices)))
      X_cols.extend(hit_indices)
      i += 1
  return Dataset(jnp.asarray(X_rows), jnp.asarray(X_cols), jnp.asarray(Y))


def preprocess(
  train_data_path: str, feature_thres: int, val_data_path: str | None = None
) -> tuple[Dataset, list[str], Dataset | None]:
  """Loads entries and translates them into JAX arrays. The boolean matrix of
  the input data is represented by row indices and column indices of True values
  instead of the matrix itself for memory efficiency, assuming the matrix is
  highly sparse. Row and column indices are not guaranteed to be sorted.

  Args:
    train_data_path (str): A file path to the training data file.
    feature_thres (str): A threshold to filter out features whose number of
      occurances does not exceed the value.
    val_data_path (str, optional): A file path to the validation data file.

  Returns:
    A tuple of following items:
    - train_dataset (Dataset): The training dataset.
    - features (List[str]): The list of features.
    - val_dataset (Optional[Dataset]): The validation dataset.
        This becomes None if val_data_path is None.
  """
  features = extract_features(train_data_path, feature_thres)
  feature_index = {feature: i for i, feature in enumerate(features)}
  train_dataset = load_dataset(train_data_path, feature_index)
  val_dataset = load_dataset(val_data_path, feature_index) if val_data_path else None
  return train_dataset, features, val_dataset


@partial(jax.jit, static_argnums=[3])
def pred(scores: jax.Array, rows: jax.Array, cols: jax.Array, N: int) -> jax.Array:
  """Predicts the target output from the learned scores and input entries.

  Args:
    scores (jax.Array): Contribution scores of features.
    rows (jax.Array): Row indices of True values in the input.
    cols (jax.Array): Column indices of True values in the input.
    N (int): The number of input entries.

  Returns:
    res (jax.Array): A prediction of the target.
  """
  # This is equivalent to scores.dot(2X - 1) = 2 * scores.dot(X) - scores.sum()
  # but in a sparse matrix-friendly way.
  r: jax.Array = 2 * jax.ops.segment_sum(scores.take(cols), rows, N) - scores.sum()
  return r > 0


@jax.jit
def get_metrics(pred: jax.Array, actual: jax.Array) -> Result:
  """Gets evaluation metrics from the prediction and the actual target.

  Args:
    pred (jax.Array): A prediction of the target.
    actual (jax.Array): The actual target.

  Returns:
    result (Result): A result.
  """
  tp: int = jnp.sum(jnp.logical_and(pred == 1, actual == 1))  # type: ignore
  tn: int = jnp.sum(jnp.logical_and(pred == 0, actual == 0))  # type: ignore
  fp: int = jnp.sum(jnp.logical_and(pred == 1, actual == 0))  # type: ignore
  fn: int = jnp.sum(jnp.logical_and(pred == 0, actual == 1))  # type: ignore
  accuracy = (tp + tn) / (tp + tn + fp + fn + EPS)
  precision = tp / (tp + fp + EPS)
  recall = tp / (tp + fn + EPS)
  fscore = 2 * precision * recall / (precision + recall + EPS)
  return Result(
    tp=tp,
    tn=tn,
    fp=fp,
    fn=fn,
    accuracy=accuracy,
    precision=precision,
    recall=recall,
    fscore=fscore,
  )


@jax.jit
def update(
  w: jax.Array, scores: jax.Array, rows: jax.Array, cols: jax.Array, Y: jax.Array
) -> tuple[jax.Array, jax.Array, int, float]:
  """Calculates the new weight vector and the contribution scores.

  Args:
    w (jax.Array): A weight vector.
    scores (JAX array): Contribution scores of features.
    rows (jax.Array): Row indices of True values in the input data.
    cols (jax.Array): Column indices of True values in the input data.
    Y (jax.Array): The target output.


  Returns:
    A tuple of following items:
    - w (jax.Array): The new weight vector.
    - scores (JAX array): The new contribution scores.
    - best_feature_index (int): The index of the best feature.
    - score (float): The newly added score for the best feature.
  """
  N = w.shape[0]
  M = scores.shape[0]
  # This is equivalent to w.dot(Y[:, None] ^ X). Note that y ^ x = y + x - 2yx,
  # hence w.dot(y ^ x) = w.dot(y) - w(2y - 1).dot(x).
  # `segment_sum` is used to implement sparse matrix-friendly dot products.
  res = w.dot(Y) - jax.ops.segment_sum((w * (2 * Y - 1)).take(rows), cols, M)
  err = 0.5 - jnp.abs(res - 0.5)
  best_feature_index: int = err.argmin()  # type: ignore
  positivity: bool = res.at[best_feature_index].get() < 0.5  # type: ignore
  err_min = err.at[best_feature_index].get()
  amount: float = jnp.log((1 - err_min) / (err_min + EPS))  # type: ignore

  # This is equivalent to X_best = X[:, best_feature_index]
  X_best = (
    jnp.zeros(N, dtype=bool)
    .at[jnp.where(cols == best_feature_index, rows, N)]
    .set(True, mode='drop')
  )
  w = w * jnp.exp(amount * (Y ^ X_best == positivity))
  w = w / w.sum()
  score = amount * (2 * positivity - 1)
  scores = scores.at[best_feature_index].add(score)
  return w, scores, best_feature_index, score


def _apply_score_sum_floor(
  unconstrained_idx: jax.Array,
  unconstrained_score: jax.Array,
  scores: jax.Array,
  g_sparse: jax.Array,
  h: jax.Array,
  rows: jax.Array,
  cols: jax.Array,
  M: int,
  sample_weights: jax.Array,
  learning_rate: float,
  min_sum: float,
) -> tuple[jax.Array, jax.Array]:
  """Enforces the one-sided KKT floor `sum(scores) >= min_sum`.

  On dense word-segmented corpora (e.g. `ja_word`, `zh-hans`, `zh-hant`), the
  unconstrained optimum has `sum(scores) < 0` (`base_score > 0`), which would
  split unseen OOV text at every character. On the active hyperplane
  `sum(scores) = c`, global `-1` intercept shifts cancel across zero-sum tangent
  displacements, leaving the L2-damped active tangent Newton step.
  """
  band = 0.1 * learning_rate
  mid_floor = min_sum + 0.5 * band
  upper_floor = min_sum + band
  cur_sum = jnp.sum(scores)

  # Once cur_sum >= min_sum, unconditionally block any drop below min_sum even
  # if all g_sparse <= 0; before reaching min_sum (e.g. t=0), require at least
  # one positive-gradient feature so purely negative toy datasets do not
  # deadlock at pos_step = 0.
  can_enforce = (cur_sum >= min_sum - 1e-6) | (jnp.max(g_sparse) > 0.0)
  violates_floor = (
    can_enforce
    & (unconstrained_score < 0.0)
    & (cur_sum + unconstrained_score < upper_floor - 1e-6)
  )

  def _compute_floor_step(_: None) -> tuple[jax.Array, jax.Array]:
    h_sparse = jax.ops.segment_sum(h.take(rows), cols, M)
    reg = 2.0 * (jnp.mean(sample_weights) + EPS)
    gain = jnp.square(g_sparse) / (h_sparse + reg)
    j_pos = jnp.argmax(jnp.where(g_sparse > 0.0, gain, -1.0))
    j_neg = jnp.argmax(jnp.where(g_sparse < 0.0, gain, -1.0))

    need_pos = cur_sum < mid_floor
    pos_step = jnp.minimum(
      upper_floor - cur_sum,
      learning_rate
      * 0.25
      * jnp.clip(g_sparse.at[j_pos].get() / (h_sparse.at[j_pos].get() + reg), 0.0, 2.0),
    ).astype(unconstrained_score.dtype)
    neg_step = jnp.maximum(
      min_sum - cur_sum,
      learning_rate
      * 0.25
      * jnp.clip(
        g_sparse.at[j_neg].get() / (h_sparse.at[j_neg].get() + reg), -2.0, 0.0
      ),
    ).astype(unconstrained_score.dtype)
    return (jnp.where(need_pos, j_pos, j_neg), jnp.where(need_pos, pos_step, neg_step))

  result: tuple[jax.Array, jax.Array] = jax.lax.cond(
    violates_floor,
    _compute_floor_step,
    lambda _: (unconstrained_idx, unconstrained_score),
    operand=None,
  )
  return result


def _select_logitboost_step(
  F: jax.Array,
  scores: jax.Array,
  rows: jax.Array,
  cols: jax.Array,
  M: int,
  Y: jax.Array,
  sample_weights: jax.Array,
  learning_rate: float,
  min_sum: float | None,
) -> tuple[jax.Array, jax.Array]:
  """Selects the next `(best_idx, best_score)` coordinate Newton step."""
  p = jnp.clip(jax.nn.sigmoid(2.0 * F), 1e-6, 1.0 - 1e-6)
  g = sample_weights * (Y - p)
  h = sample_weights * jnp.clip(p * (1.0 - p), 1e-4, 0.25)
  denom = jnp.sum(h) + EPS

  # Exact 1D coordinate Newton step on F_i = sum_j s_j (2 X_{i,j} - 1).
  # Sparse-break corpora (such as phrase models like `ja` and `th`) naturally
  # maintain sum(scores) >> min_sum and use this unconstrained step directly.
  g_sparse = jax.ops.segment_sum(g.take(rows), cols, M)
  G = 2.0 * g_sparse - jnp.sum(g)
  best_idx = jnp.argmax(jnp.abs(G))
  best_score = learning_rate * 0.5 * (G.at[best_idx].get() / denom)

  if min_sum is not None:
    best_idx, best_score = _apply_score_sum_floor(
      best_idx,
      best_score,
      scores,
      g_sparse,
      h,
      rows,
      cols,
      M,
      sample_weights,
      learning_rate,
      min_sum,
    )
  return best_idx, best_score


class _IndexedDataset(NamedTuple):
  """Dual sparse views of training features for fast LogitBoost scanning.

  - `rows`, `cols`: row-ordered (CSR) int32 arrays for sequential `g.take(rows)`
    reads in `segment_sum`.
  - `rows_csc`, `indptr`: column-ordered (CSC) int32 arrays for updating `F`
    only on active rows of `best_idx`.
  """

  rows: jax.Array
  cols: jax.Array
  rows_csc: jax.Array
  indptr: jax.Array


def _build_indexed_dataset(rows: jax.Array, cols: jax.Array, M: int) -> _IndexedDataset:
  """Builds row-ordered and CSC-indexed int32 views for LogitBoost scanning."""
  rows_i32 = rows.astype(jnp.int32)
  cols_i32 = cols.astype(jnp.int32)
  valid = (cols_i32 >= 0) & (cols_i32 < M)
  rows_valid = rows_i32[valid]
  cols_valid = cols_i32[valid]
  if cols_valid.size > jnp.iinfo(jnp.int32).max:
    raise ValueError(
      f'Number of non-zero entries ({cols_valid.size}) exceeds int32 capacity.'
    )
  if cols_valid.size == 0:
    return _IndexedDataset(
      rows=rows_i32,
      cols=cols_i32,
      rows_csc=jnp.zeros(0, dtype=jnp.int32),
      indptr=jnp.zeros(M + 1, dtype=jnp.int32),
    )
  order = jnp.argsort(cols_valid, stable=True)
  rows_csc = rows_valid[order]
  counts = jnp.bincount(cols_valid, length=M)
  indptr = jnp.concatenate(
    [jnp.zeros(1, dtype=jnp.int32), jnp.cumsum(counts, dtype=jnp.int32)]
  )
  return _IndexedDataset(rows=rows_i32, cols=cols_i32, rows_csc=rows_csc, indptr=indptr)


@partial(jax.jit, static_argnums=[7])
def _scan_logitboost_steps(
  F: jax.Array,
  scores: jax.Array,
  indexed: _IndexedDataset,
  Y: jax.Array,
  sample_weights: jax.Array,
  learning_rate: float,
  min_sum: float | None,
  n_steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Runs `n_steps` LogitBoost updates inside a single XLA-compiled scan loop."""
  M = scores.shape[0]

  def _step(
    carry: tuple[jax.Array, jax.Array], _: None
  ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    F_cur, scores_cur = carry
    best_idx, best_score = _select_logitboost_step(
      F_cur,
      scores_cur,
      indexed.rows,
      indexed.cols,
      M,
      Y,
      sample_weights,
      learning_rate,
      min_sum,
    )

    # Update F only on the active rows of `best_idx` via CSC indptr instead of
    # scanning all non-zero entries of `cols`. Using `.set(F_cur[r] + best_score)`
    # is idempotent on duplicate `(row, col)` pairs and avoids subtract-then-add
    # rounding drift relative to `update_logitboost`.
    start = indexed.indptr.at[best_idx].get()
    end = indexed.indptr.at[best_idx + 1].get()
    F_base = F_cur - best_score

    def _update_active_row(k: jax.Array, acc: jax.Array) -> jax.Array:
      r = indexed.rows_csc.at[k].get()
      return acc.at[r].set(F_cur.at[r].get() + best_score, mode='drop')

    F_next = jax.lax.fori_loop(start, end, _update_active_row, F_base)
    scores_next = scores_cur.at[best_idx].add(best_score)
    return (F_next, scores_next), (best_idx, best_score)

  (F_out, scores_out), (idxs, vals) = jax.lax.scan(
    _step, (F, scores), None, length=n_steps
  )
  return F_out, scores_out, idxs, vals


@partial(jax.jit, static_argnums=[4, 5])
def update_logitboost(
  F: jax.Array,
  scores: jax.Array,
  rows: jax.Array,
  cols: jax.Array,
  M: int,
  N: int,
  Y: jax.Array,
  sample_weights: jax.Array | None = None,
  learning_rate: float = DEFAULT_LEARNING_RATE,
  min_sum: float | None = DEFAULT_MIN_SCORE_SUM,
) -> tuple[jax.Array, jax.Array, int, float]:
  """Calculates the new ensemble score vector and contribution scores via LogitBoost.

  Args:
    F (jax.Array): Cumulative prediction score vector for training examples.
    scores (jax.Array): Contribution scores of features.
    rows (jax.Array): Row indices of True values in the input data.
    cols (jax.Array): Column indices of True values in the input data.
    M (int): Number of features.
    N (int): Number of training examples.
    Y (jax.Array): The target output (float 0.0 or 1.0).
    sample_weights (Optional[jax.Array]): Per-sample cost/importance weights.
      Defaults to ones if None.
    learning_rate (float): Shrinkage factor multiplying step size. Defaults to 1.0.
    min_sum (Optional[float]): One-sided lower floor on `sum(scores)` so the
      parser's `base_score` (`-0.5 * sum(scores)`) stays negative on dense word
      corpora. Pass `None` to disable the floor constraint.

  Returns:
    A tuple of following items:
    - F (jax.Array): The new cumulative score vector.
    - scores (jax.Array): The new contribution scores.
    - best_feature_index (int): The index of the best feature.
    - score (float): The newly added score for the best feature.
  """
  if sample_weights is None:
    sample_weights = jnp.ones(N, dtype=jnp.float32)
  best_idx, best_score = _select_logitboost_step(
    F, scores, rows, cols, M, Y, sample_weights, learning_rate, min_sum
  )

  best_feature_index: int = best_idx  # type: ignore
  score: float = best_score  # type: ignore

  X_best = (
    jnp.zeros(N, dtype=jnp.float32)
    .at[jnp.where(cols == best_feature_index, rows, N)]
    .set(1.0, mode='drop')
  )
  return (
    F + score * (2.0 * X_best - 1.0),
    scores.at[best_feature_index].add(score),
    best_feature_index,
    score,
  )


def fit(
  dataset_train: Dataset,
  dataset_val: Dataset | None,
  features: list[str],
  iters: int,
  weights_filename: str,
  log_filename: str,
  out_span: int,
  patience: int | None = None,
  min_delta: float = 0.0001,
  algorithm: str = DEFAULT_ALGORITHM,
  learning_rate: float = DEFAULT_LEARNING_RATE,
) -> jax.Array:
  """Trains an AdaBoost or LogitBoost binary classifier.

  Args:
    dataset_train (Dataset): A training dataset.
    dataset_val (Optional[Dataset]): A validation dataset.
    features (List[str]): Features, which correspond to the columns of entries.
    iters (int): A number of training iterations.
    weights_filename (str): A file path to write the learned weights.
    log_filename (str): A file path to log the accuracy along with training.
    out_span (int): Iteration span to output metics and weights.
    patience (Optional[int]): Number of evaluations without improvement before
      stopping early.
    min_delta (float): Minimum change in validation F-score to qualify as an
      improvement.
    algorithm (str): Boosting algorithm to use ('adaboost' or 'logitboost').
    learning_rate (float): Learning rate (shrinkage factor) for LogitBoost.
      Defaults to 1.0.

  Returns:
    scores (jax.Array): The contribution scores.
  """
  algorithm = algorithm.lower()
  if algorithm not in ALGORITHMS:
    raise ValueError(f"Unknown algorithm: {algorithm}. Must be one of {ALGORITHMS}")
  if iters <= 0:
    raise ValueError(f"iters must be positive, got {iters}")
  if out_span <= 0:
    raise ValueError(f"out_span must be positive, got {out_span}")
  if learning_rate <= 0:
    raise ValueError(f"learning_rate must be positive, got {learning_rate}")

  with open(weights_filename, 'w', encoding='utf-8') as f:
    f.write('')
  with open(log_filename, 'w', encoding='utf-8') as f:
    f.write('iter\ttrain_accuracy\ttrain_precision\ttrain_recall\ttrain_fscore')
    if dataset_val:
      f.write('\tval_accuracy\tval_precision\tval_recall\tval_fscore')
    f.write('\n')
  print(f'Outputting learned weights to {weights_filename} ...')

  M = len(features)
  scores = jnp.zeros(M, dtype=jnp.float32)
  feature_score_buffer: list[tuple[str, float]] = []
  N_train = dataset_train.Y.shape[0]
  N_val = dataset_val.Y.shape[0] if dataset_val else 0
  Y_train = dataset_train.Y > 0
  Y_val = dataset_val.Y > 0 if dataset_val else None
  best_val_fscore = -1.0
  patience_counter = 0
  best_weights_path = weights_filename + '.best'
  if os.path.exists(best_weights_path):
    os.remove(best_weights_path)

  if algorithm == 'logitboost':
    F = jnp.zeros(N_train, dtype=jnp.float32)
    Y_train_float = Y_train.astype(jnp.float32)
    sample_weights = jnp.abs(dataset_train.Y).astype(jnp.float32)
  else:
    w = jnp.abs(dataset_train.Y) / jnp.sum(jnp.abs(dataset_train.Y))

  def output_progress(t: int) -> bool:
    with open(weights_filename, 'a', encoding='utf-8') as f:
      f.write('\n'.join(f'{p[0]}\t{p[1]:.6f}' for p in feature_score_buffer) + '\n')
    feature_score_buffer.clear()

    print(f'=== {t} ===')
    print()

    with open(log_filename, 'a', encoding='utf-8') as f:
      pred_train = pred(scores, dataset_train.X_rows, dataset_train.X_cols, N_train)
      metrics_train = get_metrics(pred_train, Y_train)
      print(f'train accuracy:\t{metrics_train.accuracy:.5f}')
      print(f'train prec.:\t{metrics_train.precision:.5f}')
      print(f'train recall:\t{metrics_train.recall:.5f}')
      print(f'train fscore:\t{metrics_train.fscore:.5f}')
      print()
      f.write(
        f'{t}\t{metrics_train.accuracy:.5f}\t{metrics_train.precision:.5f}\t{metrics_train.recall:.5f}\t{metrics_train.fscore:.5f}'
      )

      if dataset_val:
        pred_val = pred(scores, dataset_val.X_rows, dataset_val.X_cols, N_val)
        metrics_val = get_metrics(pred_val, Y_val)
        print(f'val accuracy:\t{metrics_val.accuracy:.5f}')
        print(f'val prec.:\t{metrics_val.precision:.5f}')
        print(f'val recall:\t{metrics_val.recall:.5f}')
        print(f'val fscore:\t{metrics_val.fscore:.5f}')
        print()

        f.write(
          f'\t{metrics_val.accuracy:.5f}\t{metrics_val.precision:.5f}\t{metrics_val.recall:.5f}\t{metrics_val.fscore:.5f}'
        )

        if patience is not None:
          nonlocal best_val_fscore, patience_counter
          current_fscore = float(metrics_val.fscore)
          if current_fscore > best_val_fscore + min_delta:
            best_val_fscore = current_fscore
            patience_counter = 0
            shutil.copyfile(weights_filename, best_weights_path)
          else:
            patience_counter += 1
            if patience_counter >= patience:
              print(
                f'Early stopping triggered at iteration {t}: validation fscore'
                f' did not improve for {patience} consecutive evaluations.'
              )
              f.write('\n')
              return True

      f.write('\n')
      sys.stdout.flush()
    return False

  if algorithm == 'logitboost':
    indexed = _build_indexed_dataset(dataset_train.X_rows, dataset_train.X_cols, M)
    t_done = 0
    while t_done < iters:
      chunk_size = min(out_span, iters - t_done)
      F, scores, chunk_idxs, chunk_vals = _scan_logitboost_steps(
        F,
        scores,
        indexed,
        Y_train_float,
        sample_weights,
        learning_rate,
        DEFAULT_MIN_SCORE_SUM,
        chunk_size,
      )
      feature_score_buffer.extend(
        (features[idx], val)
        for idx, val in zip(chunk_idxs.tolist(), chunk_vals.tolist(), strict=True)
      )
      t_done += chunk_size
      if output_progress(t_done):
        break
  else:
    # TODO: Remove AdaBoost support and standardize on LogitBoost in a follow-up PR.
    for t in range(iters):
      w, scores, best_feature_index, score = update(
        w, scores, dataset_train.X_rows, dataset_train.X_cols, Y_train
      )
      w.block_until_ready()
      feature = features[best_feature_index]
      feature_score_buffer.append((feature, score))
      if (t + 1) % out_span == 0:
        stopped = output_progress(t + 1)
        if stopped:
          break
    else:
      if len(feature_score_buffer) > 0:
        output_progress(t + 1)

  if patience is not None and os.path.exists(best_weights_path):
    shutil.move(best_weights_path, weights_filename)
    print(f'Restored best weights with validation fscore {best_val_fscore:.5f}')
  elif os.path.exists(best_weights_path):
    os.remove(best_weights_path)
  return scores


def parse_args(test: ArgList = None) -> argparse.Namespace:
  """Parses commandline arguments.

  Args:
    test (typing.Optional[typing.List[str]], optional): Commandline args for
      testing. Defaults to None.

  Returns:
    argparse.Namespace: Parsed data of args.
  """
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    'encoded_train_data', help='File path for the encoded training data.'
  )
  parser.add_argument(
    '-o',
    '--output',
    help=f'Output file path for the learned weights. (default: {DEFAULT_OUTPUT_NAME})',
    type=str,
    default=DEFAULT_OUTPUT_NAME,
  )
  parser.add_argument(
    '--log',
    help=f'Output file path for the training log. (default: {DEFAULT_LOG_NAME})',
    type=str,
    default=DEFAULT_LOG_NAME,
  )
  parser.add_argument(
    '--feature-thres',
    help=f'Threshold value of the minimum feature frequency. (default: {DEFAULT_FEATURE_THRES})',
    type=int,
    default=DEFAULT_FEATURE_THRES,
  )
  parser.add_argument(
    '--iter',
    help=f'Number of iterations for training. (default: {DEFAULT_ITERATION})',
    type=int,
    default=DEFAULT_ITERATION,
  )
  parser.add_argument(
    '--out-span',
    help='Iteration span to output metrics and weights. (default: min(5000, max(1, iter // 10)))',
    type=int,
    default=None,
  )
  parser.add_argument(
    '--val-data', help='File path for the encoded validation data.', type=str
  )
  parser.add_argument(
    '--patience',
    help='Number of evaluation spans without improvement before early stopping.',
    type=int,
    default=None,
  )
  parser.add_argument(
    '--min-delta',
    help='Minimum improvement in validation fscore required to reset patience.',
    type=float,
    default=0.0001,
  )
  parser.add_argument(
    '--algorithm',
    help=f'Boosting algorithm to use. (choices: {", ".join(ALGORITHMS)}, default: {DEFAULT_ALGORITHM})',
    choices=ALGORITHMS,
    default=DEFAULT_ALGORITHM,
  )
  parser.add_argument(
    '--learning-rate',
    '-lr',
    dest='learning_rate',
    help=f'Learning rate (shrinkage factor) for LogitBoost. (default: {DEFAULT_LEARNING_RATE})',
    type=float,
    default=DEFAULT_LEARNING_RATE,
  )
  args = parser.parse_args(test)
  if args.out_span is None:
    args.out_span = min(5000, max(1, args.iter // 10))
  return args


def main() -> None:
  args = parse_args()
  data_filename: str = args.encoded_train_data
  weights_filename: str = args.output
  log_filename: str = args.log
  feature_thres = int(args.feature_thres)
  iterations = int(args.iter)
  out_span = int(args.out_span)
  val_data: str | None = args.val_data
  patience: int | None = args.patience
  min_delta: float = args.min_delta
  algorithm: str = args.algorithm
  learning_rate: float = args.learning_rate

  dataset_train, features, dataset_val = preprocess(
    data_filename, feature_thres, val_data
  )
  fit(
    dataset_train,
    dataset_val,
    features,
    iterations,
    weights_filename,
    log_filename,
    out_span,
    patience=patience,
    min_delta=min_delta,
    algorithm=algorithm,
    learning_rate=learning_rate,
  )
  print(
    f'Training done. Export the model by passing {weights_filename} to build_model.py'
  )


if __name__ == '__main__':
  main()
