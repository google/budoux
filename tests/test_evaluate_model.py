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
"""Tests the model evaluation module."""

import io
import json
import os
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout

from budoux import utils
from budoux.evaluate_model import compare, evaluate, main


class TestEvaluateModel(unittest.TestCase):
  def setUp(self) -> None:
    self.temp_dir = tempfile.TemporaryDirectory()
    self.model_path = os.path.join(self.temp_dir.name, 'model.json')
    self.test_data_path = os.path.join(self.temp_dir.name, 'test_data.txt')

    # A simple model that has UW4:A with positive weight (making it break at A)
    # and all other scores 0.
    # Base score: -1000 * 0.5 = -500.
    # At 'A': -500 + 1000 = 500 > 0 (Break).
    # At 'B': -500 + 0 = -500 <= 0 (No Break).
    self.tiny_model = {'UW4': {'A': 1000}}
    with open(self.model_path, 'w', encoding='utf-8') as f:
      json.dump(self.tiny_model, f)

  def tearDown(self) -> None:
    self.temp_dir.cleanup()

  def test_evaluate_model_happy_path(self) -> None:
    test_content = f'B{utils.SEP}A{utils.SEP}B{utils.SEP}A\n'
    with open(self.test_data_path, 'w', encoding='utf-8') as f:
      f.write(test_content)

    metrics = evaluate(self.model_path, self.test_data_path)

    self.assertAlmostEqual(metrics['accuracy'], 2 / 3)
    self.assertAlmostEqual(metrics['precision'], 1.0)
    self.assertAlmostEqual(metrics['recall'], 2 / 3)
    self.assertAlmostEqual(metrics['fscore'], 0.8)

  def test_evaluate_model_pathlike(self) -> None:
    test_content = f'B{utils.SEP}A{utils.SEP}B{utils.SEP}A\n'
    with open(self.test_data_path, 'w', encoding='utf-8') as f:
      f.write(test_content)

    metrics = evaluate(pathlib.Path(self.model_path), pathlib.Path(self.test_data_path))

    self.assertAlmostEqual(metrics['accuracy'], 2 / 3)

  def test_evaluate_model_literal_slashes(self) -> None:
    test_content = f'B/A{utils.SEP}B/A\n'
    with open(self.test_data_path, 'w', encoding='utf-8') as f:
      f.write(test_content)

    metrics = evaluate(self.model_path, self.test_data_path)

    self.assertAlmostEqual(metrics['accuracy'], 0.4)
    self.assertAlmostEqual(metrics['precision'], 0.0)
    self.assertAlmostEqual(metrics['recall'], 0.0)
    self.assertAlmostEqual(metrics['fscore'], 0.0)

  def test_evaluate_model_edge_cases(self) -> None:
    test_content = '\n\nB\n\nB▁A\n'
    with open(self.test_data_path, 'w', encoding='utf-8') as f:
      f.write(test_content)

    metrics = evaluate(self.model_path, self.test_data_path)

    self.assertEqual(metrics['accuracy'], 1.0)
    self.assertEqual(metrics['precision'], 1.0)
    self.assertEqual(metrics['recall'], 1.0)
    self.assertEqual(metrics['fscore'], 1.0)
    self.assertEqual(len(metrics['errors']), 0)

  def test_evaluate_model_empty_and_comment_only(self) -> None:
    with open(self.test_data_path, 'w', encoding='utf-8') as f:
      f.write('# only comments\n\n')

    metrics = evaluate(self.model_path, self.test_data_path)
    self.assertEqual(metrics['accuracy'], 0.0)
    self.assertEqual(metrics['precision'], 0.0)
    self.assertEqual(metrics['recall'], 0.0)
    self.assertEqual(metrics['fscore'], 0.0)
    self.assertEqual(metrics['errors'], [])

  def test_evaluate_model_unnormalized_separators_consistent(self) -> None:
    test_content = f'{utils.SEP}B{utils.SEP}{utils.SEP}A{utils.SEP}\n'
    with open(self.test_data_path, 'w', encoding='utf-8') as f:
      f.write(test_content)

    metrics = evaluate(self.model_path, self.test_data_path)
    self.assertEqual(metrics['accuracy'], 1.0)
    self.assertEqual(metrics['fscore'], 1.0)
    self.assertEqual(metrics['errors'], [])

  def test_evaluate_model_tsv_format(self) -> None:
    tsv_path = os.path.join(self.temp_dir.name, 'test_data.tsv')
    test_content = (
      '# comment line\n'
      'gh_empty\t\n'
      'gh_no_tab\n'
      f'gh123\tB{utils.SEP}A{utils.SEP}B{utils.SEP}A\n'
      f'gh124\tmeta_info\tB{utils.SEP}A{utils.SEP}B{utils.SEP}A\n'
    )
    with open(tsv_path, 'w', encoding='utf-8') as f:
      f.write(test_content)

    metrics = evaluate(self.model_path, tsv_path)
    self.assertAlmostEqual(metrics['accuracy'], 2 / 3)
    self.assertEqual(metrics['precision'], 1.0)
    self.assertAlmostEqual(metrics['recall'], 2 / 3)
    self.assertAlmostEqual(metrics['fscore'], 0.8)
    self.assertEqual(len(metrics['errors']), 2)

  def test_compare_models_fixed_regressed_and_deltas(self) -> None:
    # Baseline breaks before 'A' (UW4:A = 1000).
    # Candidate breaks before 'B' (UW4:B = 1000).
    candidate_path = os.path.join(self.temp_dir.name, 'candidate.json')
    candidate_model = {'UW4': {'B': 1000, 'C': 500}}
    with open(candidate_path, 'w', encoding='utf-8') as f:
      json.dump(candidate_model, f)

    # Sentence 1: 'B▁A' -> baseline passes ('B▁A'), candidate fails ('BA') => regressed.
    # Sentence 2: 'A▁B' -> baseline fails ('AB'), candidate passes ('A▁B') => fixed.
    # Sentence 3: 'A▁B▁A' -> baseline ('AB▁A'), candidate ('A▁BA') => changed_errors.
    # Sentence 4: 'C▁D' -> both predict 'CD' (identical error, excluded from changed_errors).
    test_content = (
      f'B{utils.SEP}A\nA{utils.SEP}B\nA{utils.SEP}B{utils.SEP}A\nC{utils.SEP}D\n'
    )
    with open(self.test_data_path, 'w', encoding='utf-8') as f:
      f.write(test_content)

    result = compare(self.model_path, candidate_path, self.test_data_path)
    base_eval = evaluate(self.model_path, self.test_data_path)
    cand_eval = evaluate(candidate_path, self.test_data_path)

    for key in ('accuracy', 'precision', 'recall', 'fscore'):
      self.assertAlmostEqual(result['baseline'][key], base_eval[key])
      self.assertAlmostEqual(result['candidate'][key], cand_eval[key])
      self.assertAlmostEqual(result['delta'][key], cand_eval[key] - base_eval[key])
    self.assertEqual(result['baseline']['error_count'], 3)
    self.assertEqual(result['candidate']['error_count'], 3)
    self.assertEqual(result['delta']['error_count'], 0)
    self.assertEqual(
      result['delta']['model_size_bytes'],
      os.path.getsize(candidate_path) - os.path.getsize(self.model_path),
    )
    self.assertEqual(result['fixed'], [(f'A{utils.SEP}B', 'AB')])
    self.assertEqual(result['regressed'], [(f'B{utils.SEP}A', 'BA')])
    self.assertEqual(
      result['changed_errors'],
      [(f'A{utils.SEP}B{utils.SEP}A', f'AB{utils.SEP}A', f'A{utils.SEP}BA')],
    )

  def test_main_cli_single_and_baseline(self) -> None:
    with open(self.test_data_path, 'w', encoding='utf-8') as f:
      f.write(f'B{utils.SEP}A\n')

    buf_single = io.StringIO()
    with redirect_stdout(buf_single):
      main(['-m', self.model_path, '-t', self.test_data_path])
    single_out = json.loads(buf_single.getvalue())
    self.assertEqual(single_out['fscore'], 1.0)
    self.assertEqual(single_out['errors'], [])

    buf_cmp = io.StringIO()
    with redirect_stdout(buf_cmp):
      main(
        [
          '-m',
          self.model_path,
          '-t',
          self.test_data_path,
          '--baseline',
          self.model_path,
        ]
      )
    cmp_out = json.loads(buf_cmp.getvalue())
    self.assertEqual(cmp_out['delta']['fscore'], 0.0)
    self.assertEqual(cmp_out['fixed'], [])
    self.assertEqual(cmp_out['regressed'], [])
