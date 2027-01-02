# Copyright 2023 Google LLC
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
"""Quality regression test."""

import os
import unittest

import budoux
from budoux.evaluate_model import evaluate


class TestQuality(unittest.TestCase):
  def test_ja(self) -> None:
    self._check_quality('ja')

  def test_zh_hant(self) -> None:
    self._check_quality('zh-hant')

  def _check_quality(self, lang: str) -> None:
    model_path = os.path.join(
      os.path.dirname(budoux.__file__), 'models', f'{lang}.json'
    )
    quality_path = os.path.join(os.path.dirname(__file__), 'quality', f'{lang}.tsv')
    res = evaluate(model_path, quality_path)
    errors = res['errors']
    self.assertEqual(
      len(errors),
      0,
      'Failing sentences:\n{}'.format(
        '\n'.join([f'expected:{err[0]}\tactual:{err[1]}' for err in errors])
      ),
    )
