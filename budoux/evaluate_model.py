# Copyright 2026 Google LLC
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
"""Compiled model evaluation benchmark utility."""

import argparse
import json
import os
import typing

from . import parser as parser_module
from . import utils


class EvaluationMetrics(typing.TypedDict):
  accuracy: float
  precision: float
  recall: float
  fscore: float
  errors: list[tuple[str, str]]


class ModelSummary(typing.TypedDict):
  accuracy: float
  precision: float
  recall: float
  fscore: float
  error_count: int
  model_size_bytes: int


class MetricDelta(typing.TypedDict):
  accuracy: float
  precision: float
  recall: float
  fscore: float
  error_count: int
  model_size_bytes: int


class ComparisonMetrics(typing.TypedDict):
  baseline: ModelSummary
  candidate: ModelSummary
  delta: MetricDelta
  fixed: list[tuple[str, str]]
  regressed: list[tuple[str, str]]
  changed_errors: list[tuple[str, str, str]]


def _load_test_sentences(test_data_path: str | os.PathLike) -> list[str]:
  """Reads ground-truth '▁'-separated sentences from a text or TSV file."""
  test_data_path_str = str(test_data_path)
  is_tsv = test_data_path_str.endswith('.tsv')
  sentences: list[str] = []
  with open(test_data_path_str, encoding='utf-8') as f:
    for line in f:
      line = line.strip()
      if not line or line.startswith('#'):
        continue
      if is_tsv or '\t' in line:
        parts = line.split('\t')
        if len(parts) >= 2:
          line = parts[-1].strip()
        if not line:
          continue
      sentences.append(line)
  return sentences


def _evaluate_sentences(
  parser: parser_module.Parser, sentences: list[str]
) -> tuple[EvaluationMetrics, list[tuple[str, str]]]:
  """Evaluates a parser over pre-loaded ground-truth sentences.

  Returns:
    A tuple of `(metrics, sentence_results)` where `sentence_results` holds
    `(expected, predicted)` pairs in input order.
  """
  tp = 0
  tn = 0
  fp = 0
  fn = 0
  errors: list[tuple[str, str]] = []
  sentence_results: list[tuple[str, str]] = []

  for line in sentences:
    raw_chars: list[str] = []
    ground_truth_breaks: list[bool] = []
    next_is_break = False
    for char in line:
      if char == utils.SEP:
        next_is_break = True
      else:
        if raw_chars:
          ground_truth_breaks.append(next_is_break)
        next_is_break = False
        raw_chars.append(char)

    if not raw_chars:
      continue

    raw_sentence = ''.join(raw_chars)
    predicted_chunks = parser.parse(raw_sentence)
    predicted_sentence = utils.SEP.join(predicted_chunks)
    sentence_results.append((line, predicted_sentence))
    if predicted_sentence != line:
      errors.append((line, predicted_sentence))

    chunk_start_indices = set()
    curr_idx = 0
    for chunk in predicted_chunks:
      chunk_start_indices.add(curr_idx)
      curr_idx += len(chunk)

    predicted_breaks = [i in chunk_start_indices for i in range(1, len(raw_chars))]

    for p, g in zip(predicted_breaks, ground_truth_breaks):
      if p and g:
        tp += 1
      elif not p and not g:
        tn += 1
      elif p and not g:
        fp += 1
      elif not p and g:
        fn += 1

  total = tp + tn + fp + fn
  accuracy = (tp + tn) / total if total > 0 else 0.0
  precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
  recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
  fscore = (
    2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
  )

  metrics: EvaluationMetrics = {
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'fscore': fscore,
    'errors': errors,
  }
  return metrics, sentence_results


def evaluate(
  model_path: str | os.PathLike, test_data_path: str | os.PathLike
) -> EvaluationMetrics:
  """Loads the JSON model and evaluates it against the test dataset.

  Args:
    model_path (str | os.PathLike): Path to the compiled model JSON file.
    test_data_path (str | os.PathLike): Path to the test dataset file. Each
      line must contain one sentence split by '▁' (U+2581). For '.tsv' files,
      comment lines starting with '#' are ignored, and only the last column
      after tab splitting is evaluated.

  Returns:
    EvaluationMetrics: A dictionary containing precision, recall, accuracy,
      fscore, and errors.
  """
  with open(str(model_path), encoding='utf-8') as f:
    model = json.load(f)
  parser = parser_module.Parser(model)
  sentences = _load_test_sentences(test_data_path)
  metrics, _ = _evaluate_sentences(parser, sentences)
  return metrics


def compare(
  baseline_model_path: str | os.PathLike,
  candidate_model_path: str | os.PathLike,
  test_data_path: str | os.PathLike,
) -> ComparisonMetrics:
  """Compares a candidate model against a baseline model on a test dataset.

  Args:
    baseline_model_path: Path to the baseline compiled model JSON file.
    candidate_model_path: Path to the candidate compiled model JSON file.
    test_data_path: Path to the test dataset file (.txt or .tsv).

  Returns:
    ComparisonMetrics containing per-model summaries, metric and byte-size
    deltas, and sentence-level fixed, regressed, and changed-error diffs.
  """
  baseline_path_str = str(baseline_model_path)
  candidate_path_str = str(candidate_model_path)

  with open(baseline_path_str, encoding='utf-8') as f:
    baseline_parser = parser_module.Parser(json.load(f))
  with open(candidate_path_str, encoding='utf-8') as f:
    candidate_parser = parser_module.Parser(json.load(f))

  sentences = _load_test_sentences(test_data_path)
  base_metrics, base_results = _evaluate_sentences(baseline_parser, sentences)
  cand_metrics, cand_results = _evaluate_sentences(candidate_parser, sentences)

  fixed: list[tuple[str, str]] = []
  regressed: list[tuple[str, str]] = []
  changed_errors: list[tuple[str, str, str]] = []

  for (expected, base_pred), (_, cand_pred) in zip(base_results, cand_results):
    base_ok = base_pred == expected
    cand_ok = cand_pred == expected
    if not base_ok and cand_ok:
      fixed.append((expected, base_pred))
    elif base_ok and not cand_ok:
      regressed.append((expected, cand_pred))
    elif not base_ok and not cand_ok and base_pred != cand_pred:
      changed_errors.append((expected, base_pred, cand_pred))

  base_size = os.path.getsize(baseline_path_str)
  cand_size = os.path.getsize(candidate_path_str)

  baseline_summary: ModelSummary = {
    'accuracy': base_metrics['accuracy'],
    'precision': base_metrics['precision'],
    'recall': base_metrics['recall'],
    'fscore': base_metrics['fscore'],
    'error_count': len(base_metrics['errors']),
    'model_size_bytes': base_size,
  }
  candidate_summary: ModelSummary = {
    'accuracy': cand_metrics['accuracy'],
    'precision': cand_metrics['precision'],
    'recall': cand_metrics['recall'],
    'fscore': cand_metrics['fscore'],
    'error_count': len(cand_metrics['errors']),
    'model_size_bytes': cand_size,
  }
  delta: MetricDelta = {
    'accuracy': candidate_summary['accuracy'] - baseline_summary['accuracy'],
    'precision': candidate_summary['precision'] - baseline_summary['precision'],
    'recall': candidate_summary['recall'] - baseline_summary['recall'],
    'fscore': candidate_summary['fscore'] - baseline_summary['fscore'],
    'error_count': candidate_summary['error_count'] - baseline_summary['error_count'],
    'model_size_bytes': cand_size - base_size,
  }

  return {
    'baseline': baseline_summary,
    'candidate': candidate_summary,
    'delta': delta,
    'fixed': fixed,
    'regressed': regressed,
    'changed_errors': changed_errors,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    '-m', '--model', required=True, help='Path to the compiled model JSON file.'
  )
  parser.add_argument(
    '-t',
    '--test-data',
    required=True,
    help=(
      'Path to the test dataset file. Each line must contain one '
      'sentence split by "▁". For .tsv files, lines starting with "#" '
      'are ignored and only the last column after tab splitting is '
      'evaluated.'
    ),
  )
  parser.add_argument(
    '-b',
    '--baseline',
    default=None,
    help=(
      'Optional path to a baseline model JSON file. When provided, outputs a '
      'before/after comparison including metric deltas, file size delta, and '
      'sentence-level fixed/regressed diffs.'
    ),
  )
  args = parser.parse_args()

  if args.baseline:
    comparison = compare(args.baseline, args.model, args.test_data)
    print(json.dumps(comparison, indent=2, ensure_ascii=False))
  else:
    metrics = evaluate(args.model, args.test_data)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == '__main__':
  main()
