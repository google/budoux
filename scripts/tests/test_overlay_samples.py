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
"""Test suite for deterministic Base-Parser Overlay utility."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

import budoux
from budoux import utils
from scripts import overlay_samples

SEP = utils.SEP


class TestParseRule(unittest.TestCase):
  def test_parse_rule_with_slash(self) -> None:
    rule = overlay_samples.parse_rule("いよいよ/はじまる")
    self.assertEqual(rule.raw_phrase, "いよいよはじまる")
    self.assertEqual(rule.expected_split, f"いよいよ{SEP}はじまる")
    self.assertEqual(rule.expected_inner, f"いよいよ{SEP}はじまる")

  def test_parse_rule_with_spaced_and_asymmetric_slash(self) -> None:
    for raw in ("いよいよ / はじまる", "いよいよ /はじまる", "いよいよ/ はじまる"):
      rule = overlay_samples.parse_rule(raw)
      self.assertEqual(rule.raw_phrase, "いよいよはじまる")
      self.assertEqual(rule.expected_split, f"いよいよ{SEP}はじまる")

  def test_parse_rule_with_sep_marker(self) -> None:
    rule = overlay_samples.parse_rule(f"いよいよ{SEP}はじまる")
    self.assertEqual(rule.raw_phrase, "いよいよはじまる")
    self.assertEqual(rule.expected_split, f"いよいよ{SEP}はじまる")

  def test_parse_rule_unbroken(self) -> None:
    rule = overlay_samples.parse_rule("もはや")
    self.assertEqual(rule.raw_phrase, "もはや")
    self.assertEqual(rule.expected_split, "もはや")

  def test_parse_rule_with_outer_boundaries(self) -> None:
    rule = overlay_samples.parse_rule("/もはや/")
    self.assertEqual(rule.raw_phrase, "もはや")
    self.assertEqual(rule.expected_split, f"{SEP}もはや{SEP}")
    self.assertEqual(rule.expected_inner, "もはや")
    self.assertTrue(rule.leading_break)
    self.assertTrue(rule.trailing_break)

  def test_parse_rule_empty_raises(self) -> None:
    for invalid in ("", "   ", "/", f"{SEP}{SEP}"):
      with self.assertRaises(ValueError):
        overlay_samples.parse_rule(invalid)


class TestVerifyBugReproduction(unittest.TestCase):
  def test_detects_bug(self) -> None:
    rule = overlay_samples.parse_rule("いよいよ/はじまる")
    mock_parser = MagicMock(spec=budoux.Parser)
    mock_parser.parse.return_value = ["いよいよは", "じまる"]

    reproduced, actual = overlay_samples.verify_bug_reproduction(rule, mock_parser)
    self.assertTrue(reproduced)
    self.assertEqual(actual, f"いよいよは{SEP}じまる")
    mock_parser.parse.assert_called_once_with("いよいよはじまる")

  def test_no_bug(self) -> None:
    rule = overlay_samples.parse_rule("もはや")
    mock_parser = MagicMock(spec=budoux.Parser)
    mock_parser.parse.return_value = ["もはや"]

    reproduced, actual = overlay_samples.verify_bug_reproduction(rule, mock_parser)
    self.assertFalse(reproduced)
    self.assertEqual(actual, "もはや")


class TestOverlaySentences(unittest.TestCase):
  def test_overlay_negative_phrase_from_plain_sentence(self) -> None:
    rules = [overlay_samples.parse_rule("もはや")]
    mock_parser = MagicMock(spec=budoux.Parser)
    mock_parser.parse.return_value = [
      "彼の",
      "才能は",
      "もは",
      "や",
      "誰にも",
      "超えられない。",
    ]

    result = overlay_samples.overlay_sentences(
      ["彼の才能はもはや誰にも超えられない。"], rules, mock_parser
    )
    self.assertEqual(
      result, [f"彼の{SEP}才能は{SEP}もはや{SEP}誰にも{SEP}超えられない。"]
    )

  def test_overlay_positive_phrase_from_plain_sentence(self) -> None:
    rules = [overlay_samples.parse_rule("いよいよ/はじまる")]
    mock_parser = MagicMock(spec=budoux.Parser)
    mock_parser.parse.return_value = ["いよいよは", "じまる", "決戦だ。"]

    result = overlay_samples.overlay_sentences(
      ["いよいよはじまる決戦だ。"], rules, mock_parser
    )
    self.assertEqual(result, [f"いよいよ{SEP}はじまる{SEP}決戦だ。"])

  def test_overlay_presegmented_input_realigns_to_base_parser(self) -> None:
    rules = [overlay_samples.parse_rule("もはや")]
    mock_parser = MagicMock(spec=budoux.Parser)
    mock_parser.parse.return_value = ["彼の", "才能は", "もは", "や", "無敵。"]

    result = overlay_samples.overlay_sentences(
      [f"彼{SEP}の才能は{SEP}もはや無敵。"], rules, mock_parser
    )
    self.assertEqual(result, [f"彼の{SEP}才能は{SEP}もはや{SEP}無敵。"])

  def test_overlay_repeated_occurrences(self) -> None:
    rules = [overlay_samples.parse_rule("もはや")]
    mock_parser = MagicMock(spec=budoux.Parser)
    mock_parser.parse.return_value = ["もは", "や", "今も", "もは", "や", "昔。"]

    result = overlay_samples.overlay_sentences(
      ["もはや今も、もはや昔。".replace("、", "")], rules, mock_parser
    )
    self.assertEqual(result, [f"もはや{SEP}今も{SEP}もはや{SEP}昔。"])

  def test_overlay_outer_boundaries_normalized(self) -> None:
    rules = [overlay_samples.parse_rule("/もはや/")]
    mock_parser = MagicMock(spec=budoux.Parser)
    mock_parser.parse.return_value = ["もは", "や", "誰にも"]

    result = overlay_samples.overlay_sentences(["もはや誰にも"], rules, mock_parser)
    self.assertEqual(result, [f"もはや{SEP}誰にも"])

  def test_overlay_longest_rule_precedence_with_conflicting_shorter_rule(self) -> None:
    rules = [
      overlay_samples.parse_rule("おはよう"),
      overlay_samples.parse_rule("おは/ようございます"),
    ]
    mock_parser = MagicMock(spec=budoux.Parser)
    mock_parser.parse.return_value = ["お", "はようござ", "います。"]

    result = overlay_samples.overlay_sentences(
      ["おはようございます。"], rules, mock_parser
    )
    self.assertEqual(result, [f"おは{SEP}ようございます。"])

  def test_require_match_filters_unmatched(self) -> None:
    rules = [overlay_samples.parse_rule("もはや")]
    mock_parser = MagicMock(spec=budoux.Parser)
    mock_parser.parse.return_value = ["関係のない", "文章です。"]

    kept = overlay_samples.overlay_sentences(
      ["関係のない文章です。"], rules, mock_parser, require_match=False
    )
    self.assertEqual(kept, [f"関係のない{SEP}文章です。"])

    dropped = overlay_samples.overlay_sentences(
      ["関係のない文章です。"], rules, mock_parser, require_match=True
    )
    self.assertEqual(dropped, [])

  def test_skips_comments_and_blank_lines(self) -> None:
    mock_parser = MagicMock(spec=budoux.Parser)
    mock_parser.parse.return_value = ["今日は", "晴れ。"]

    result = overlay_samples.overlay_sentences(
      ["", "  # comment", "今日は晴れ。\n"], [], mock_parser
    )
    self.assertEqual(result, [f"今日は{SEP}晴れ。"])


class TestOverlayCLI(unittest.TestCase):
  def setUp(self) -> None:
    self.temp_dir = tempfile.TemporaryDirectory()
    self.model_path = os.path.join(self.temp_dir.name, "model.json")
    # Breaks before 'A'.
    with open(self.model_path, "w", encoding="utf-8") as f:
      json.dump({"UW4": {"A": 1000}}, f)

  def tearDown(self) -> None:
    self.temp_dir.cleanup()

  def test_cli_check_reproduced_and_ok(self) -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
      overlay_samples.main(
        ["--model", self.model_path, "--target", "BA", "--target", "B/A", "--check"]
      )
    lines = buf.getvalue().strip().splitlines()
    self.assertEqual(len(lines), 2)
    self.assertTrue(lines[0].startswith("[REPRODUCED] 'BA':"))
    self.assertTrue(lines[1].startswith("[OK] 'BA':"))

  def test_cli_check_without_target_exits(self) -> None:
    with self.assertRaises(SystemExit):
      overlay_samples.main(["--model", self.model_path, "--check"])

  def test_cli_require_match_without_target_exits(self) -> None:
    with self.assertRaises(SystemExit):
      overlay_samples.main(["--model", self.model_path, "--require-match"])

  def test_cli_stdin_to_output_file(self) -> None:
    out_path = os.path.join(self.temp_dir.name, "out.txt")
    with patch("sys.stdin", io.StringIO("BABA\n")):
      overlay_samples.main(
        ["--model", self.model_path, "--target", "BA", "-o", out_path]
      )
    with open(out_path, encoding="utf-8") as f:
      self.assertEqual(f.read(), "BABA\n")
