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
"""Tests the model translator script."""

import unittest

from scripts import translate_model


class TestNormalize(unittest.TestCase):
  def test_old_format_input(self) -> None:
    model = {'a:x': 48, 'a:y': 21, 'b:x': 2, 'b:z': 89}
    expect = {'a': {'x': 48, 'y': 21}, 'b': {'x': 2, 'z': 89}}
    result = translate_model.normalize(model)
    self.assertDictEqual(result, expect)

  def test_new_format_input(self) -> None:
    model = {'a': {'x': 48, 'y': 21}, 'b': {'x': 2, 'z': 89}}
    result = translate_model.normalize(model)
    self.assertDictEqual(result, model)

  def test_broken_input1(self) -> None:
    model = {'a:x': 23, 'b': {'x': 37, 'y': 18}}
    with self.assertRaises(ValueError) as cm:
      translate_model.normalize(model)
    self.assertTrue('Unsupported model format' in str(cm.exception))

  def test_broken_input2(self) -> None:
    model = {'b': {'x': 37, 'y': {'z': 123}}}
    with self.assertRaises(ValueError) as cm:
      translate_model.normalize(model)
    self.assertTrue('Unsupported model format' in str(cm.exception))

  def test_broken_input_attribute_error(self) -> None:
    # A list does not have a .values() method, which should trigger an AttributeError.
    model = {'b': ['x', 37]}
    with self.assertRaises(ValueError) as cm:
      translate_model.normalize(model)
    self.assertTrue('Unsupported model format' in str(cm.exception))


class TestTranslateICU(unittest.TestCase):
  def test_standard(self) -> None:
    model = {}
    model['b'] = {'x': 47, 'z': 13}
    model['a'] = {'x': 12, 'y': 88}
    expect = '''
jaml {
    aKeys {
        "x",
        "y",
    }
    aValues:intvector {
        12,
        88,
    }
    bKeys {
        "x",
        "z",
    }
    bValues:intvector {
        47,
        13,
    }
}
'''.strip()
    result = translate_model.translate_icu(model)
    self.assertEqual(result, expect)

  def test_escapes_quotes_and_backslashes(self) -> None:
    result = translate_model.translate_icu({'a': {'"': 1, 'x\\': 2, '本': 3}})
    self.assertIn('        "\\"",\n        "x\\\\",\n        "本",\n', result)
