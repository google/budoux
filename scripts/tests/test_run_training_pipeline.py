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
"""Tests for the training pipeline runner script."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import pytest

from scripts import run_training_pipeline


class TestRunTrainingPipeline(unittest.TestCase):
  @patch("glob.glob", return_value=[])
  @patch("subprocess.run")
  def test_run_retraining_pipeline_subprocess(
    self, mock_run: MagicMock, _mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      os.makedirs(split_dir, exist_ok=True)
      with open(os.path.join(split_dir, "knbc_train.txt"), "w") as f:
        f.write("test sentence\n")

      out_model = os.path.join(tmp_dir, "nested", "dir", "model.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="ja", iterations=10, split_dir=split_dir, out_model=out_model
      )

      self.assertTrue(os.path.isdir(os.path.dirname(out_model)))
      self.assertGreaterEqual(mock_run.call_count, 4)

  @patch("glob.glob", return_value=[])
  @patch("subprocess.run")
  def test_run_retraining_pipeline_learning_rate_forwarding(
    self, mock_run: MagicMock, _mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      os.makedirs(split_dir, exist_ok=True)
      with open(os.path.join(split_dir, "knbc_train.txt"), "w") as f:
        f.write("test sentence\n")

      out_model = os.path.join(tmp_dir, "model.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="ja",
        iterations=10,
        split_dir=split_dir,
        out_model=out_model,
        learning_rate=0.5,
      )

      train_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/train.py" in call[0][0]
      ]
      self.assertEqual(len(train_calls), 1)
      self.assertIn("--learning-rate", train_calls[0])
      lr_idx = train_calls[0].index("--learning-rate")
      self.assertEqual(train_calls[0][lr_idx + 1], "0.5")

  def test_build_train_cmd_required_args(self) -> None:
    cmd = run_training_pipeline._build_train_cmd(
      train_data="cleaned.txt",
      weights_path="weights.txt",
      log_path="train.log",
      iterations=100,
      feature_thres=2,
      algorithm="logitboost",
    )
    self.assertEqual(
      cmd,
      [
        sys.executable,
        "scripts/train.py",
        "cleaned.txt",
        "-o",
        "weights.txt",
        "--log",
        "train.log",
        "--iter",
        "100",
        "--feature-thres",
        "2",
        "--algorithm",
        "logitboost",
      ],
    )

  def test_build_train_cmd_optional_args(self) -> None:
    cmd = run_training_pipeline._build_train_cmd(
      train_data="cleaned.txt",
      weights_path="weights.txt",
      log_path="train.log",
      iterations=100,
      feature_thres=2,
      algorithm="logitboost",
      val_data="val.txt",
      patience=5,
      learning_rate=0.3,
    )
    self.assertEqual(
      cmd[-6:], ["--val-data", "val.txt", "--patience", "5", "--learning-rate", "0.3"]
    )

  @patch("glob.glob", return_value=[])
  def test_run_retraining_pipeline_generates_valid_json(
    self, _mock_glob: MagicMock
  ) -> None:
    pytest.importorskip("jax")
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      os.makedirs(split_dir, exist_ok=True)
      with open(os.path.join(split_dir, "knbc_train.txt"), "w", encoding="utf-8") as f:
        f.write("今日▁は▁良い▁天気▁です。\n今日▁は▁良い▁日▁です。\n")
      with open(os.path.join(split_dir, "knbc_val.txt"), "w", encoding="utf-8") as f:
        f.write("明日▁も▁晴れ▁です。\n")

      out_model = os.path.join(tmp_dir, "model.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="ja",
        iterations=5,
        split_dir=split_dir,
        out_model=out_model,
        weight_factor=1,
      )

      self.assertTrue(os.path.exists(out_model))
      with open(out_model, encoding="utf-8") as f:
        model_data = json.load(f)
      self.assertIsInstance(model_data, dict)

  @patch("glob.glob")
  @patch("subprocess.run")
  def test_auto_lint_runs_and_can_be_skipped(
    self, mock_run: MagicMock, mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      os.makedirs(split_dir, exist_ok=True)
      with open(os.path.join(split_dir, "knbc_train.txt"), "w", encoding="utf-8") as f:
        f.write("今日▁は▁晴れ。\n")
      ft_file = os.path.join(tmp_dir, "issue_1.txt")
      with open(ft_file, "w", encoding="utf-8") as f:
        f.write("明日▁も▁晴れ。\n")
      mock_glob.return_value = [ft_file]

      out_model = os.path.join(tmp_dir, "model.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="ja",
        iterations=10,
        split_dir=split_dir,
        out_model=out_model,
        skip_lint=False,
      )
      lint_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/lint_data.py" in call[0][0]
      ]
      self.assertEqual(len(lint_calls), 1)
      self.assertIn(ft_file, lint_calls[0])

      mock_run.reset_mock()
      run_training_pipeline.run_retraining_pipeline(
        lang="ja",
        iterations=10,
        split_dir=split_dir,
        out_model=out_model,
        skip_lint=True,
      )
      lint_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/lint_data.py" in call[0][0]
      ]
      self.assertEqual(lint_calls, [])

  @patch("glob.glob", return_value=[])
  @patch("subprocess.run")
  def test_auto_lint_not_called_without_ft_files(
    self, mock_run: MagicMock, _mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      os.makedirs(split_dir, exist_ok=True)
      with open(os.path.join(split_dir, "knbc_train.txt"), "w", encoding="utf-8") as f:
        f.write("今日▁は▁晴れ。\n")

      out_model = os.path.join(tmp_dir, "model.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="ja",
        iterations=10,
        split_dir=split_dir,
        out_model=out_model,
        skip_lint=False,
      )
      lint_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/lint_data.py" in call[0][0]
      ]
      self.assertEqual(lint_calls, [])

  @patch("urllib.request.urlretrieve")
  @patch("glob.glob")
  @patch("subprocess.run")
  def test_auto_lint_failure_aborts_before_dataset_download(
    self, mock_run: MagicMock, mock_glob: MagicMock, mock_urlretrieve: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      ft_file = os.path.join(tmp_dir, "issue_bad.txt")
      with open(ft_file, "w", encoding="utf-8") as f:
        f.write("bad▁▁line\n")
      mock_glob.return_value = [ft_file]
      mock_run.side_effect = subprocess.CalledProcessError(1, ["lint_data.py"])

      with self.assertRaises(subprocess.CalledProcessError):
        run_training_pipeline.run_retraining_pipeline(
          lang="ja",
          iterations=10,
          split_dir=os.path.join(tmp_dir, "missing_splits"),
          out_model=os.path.join(tmp_dir, "model.json"),
        )

      mock_urlretrieve.assert_not_called()
      self.assertEqual(mock_run.call_count, 1)
      self.assertIn("scripts/lint_data.py", mock_run.call_args[0][0])

  @patch("glob.glob")
  @patch("subprocess.run")
  def test_ft_files_strip_comments_and_preserve_line_breaks(
    self, mock_run: MagicMock, mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      work_dir = os.path.join(tmp_dir, "work")
      os.makedirs(split_dir, exist_ok=True)
      with open(os.path.join(split_dir, "knbc_train.txt"), "w", encoding="utf-8") as f:
        f.write("今日▁は▁晴れ。\n")
      ft1 = os.path.join(tmp_dir, "issue_1.txt")
      ft2 = os.path.join(tmp_dir, "issue_2.txt")
      # ft1 intentionally omits trailing newline and includes a comment + blank line.
      with open(ft1, "w", encoding="utf-8") as f:
        f.write("# comment line\n\n最初▁の▁文。")
      with open(ft2, "w", encoding="utf-8") as f:
        f.write("次▁の▁文。\n")
      mock_glob.return_value = [ft1, ft2]

      run_training_pipeline.run_retraining_pipeline(
        lang="ja",
        iterations=10,
        split_dir=split_dir,
        out_model=os.path.join(tmp_dir, "model.json"),
        work_dir=work_dir,
        skip_lint=True,
      )

      with open(os.path.join(work_dir, "ft_raw.txt"), encoding="utf-8") as f:
        self.assertEqual(f.read(), "最初▁の▁文。\n次▁の▁文。\n")

  @patch("glob.glob", return_value=[])
  @patch("subprocess.run")
  def test_work_dir_retains_intermediate_paths(
    self, mock_run: MagicMock, _mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      work_dir = os.path.join(tmp_dir, "work")
      os.makedirs(split_dir, exist_ok=True)
      with open(os.path.join(split_dir, "knbc_train.txt"), "w", encoding="utf-8") as f:
        f.write("今日▁は▁晴れ。\n")

      out_model = os.path.join(tmp_dir, "model.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="ja",
        iterations=10,
        split_dir=split_dir,
        out_model=out_model,
        work_dir=work_dir,
      )

      self.assertTrue(os.path.isdir(work_dir))
      self.assertTrue(os.path.exists(os.path.join(work_dir, "encoded.txt")))
      train_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/train.py" in call[0][0]
      ]
      self.assertEqual(len(train_calls), 1)
      self.assertIn(os.path.join(work_dir, "cleaned.txt"), train_calls[0])
      self.assertIn(os.path.join(work_dir, "weights.txt"), train_calls[0])

  @patch("glob.glob", return_value=[])
  @patch("subprocess.run")
  def test_work_dir_cleans_stale_artifacts_and_empty_string_uses_tempdir(
    self, mock_run: MagicMock, _mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      work_dir = os.path.join(tmp_dir, "work")
      os.makedirs(split_dir, exist_ok=True)
      os.makedirs(work_dir, exist_ok=True)
      with open(os.path.join(split_dir, "knbc_train.txt"), "w", encoding="utf-8") as f:
        f.write("今日▁は▁晴れ。\n")
      for stale in ("ft_encoded.txt", "val_encoded.txt"):
        with open(os.path.join(work_dir, stale), "w", encoding="utf-8") as f:
          f.write("STALE\n")

      out_model = os.path.join(tmp_dir, "model.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="ja",
        iterations=10,
        split_dir=split_dir,
        out_model=out_model,
        work_dir=work_dir,
      )

      for stale in ("ft_encoded.txt", "val_encoded.txt"):
        self.assertFalse(os.path.exists(os.path.join(work_dir, stale)))
      train_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/train.py" in call[0][0]
      ]
      self.assertEqual(len(train_calls), 1)
      self.assertNotIn("--val-data", train_calls[0])

      # Empty string work_dir should fall back to TemporaryDirectory cleanly.
      run_training_pipeline.run_retraining_pipeline(
        lang="ja", iterations=10, split_dir=split_dir, out_model=out_model, work_dir=""
      )

  @patch("scripts.run_training_pipeline.run_retraining_pipeline")
  def test_main_forwards_work_dir_and_skip_lint(self, mock_pipeline: MagicMock) -> None:
    run_training_pipeline.main(
      ["--lang", "ja", "--iter", "100", "--work-dir", "/tmp/w", "--skip-lint"]
    )
    mock_pipeline.assert_called_once()
    kwargs = mock_pipeline.call_args.kwargs
    self.assertEqual(kwargs["work_dir"], "/tmp/w")
    self.assertTrue(kwargs["skip_lint"])

  @patch("glob.glob")
  @patch("subprocess.run")
  def test_run_retraining_pipeline_auto_balance(
    self, mock_run: MagicMock, mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      os.makedirs(split_dir, exist_ok=True)
      # Base corpus = 50 chars, fine-tuning = 10 chars => expected scale = 5.
      with open(os.path.join(split_dir, "knbc_train.txt"), "w", encoding="utf-8") as f:
        f.write("あ▁" * 50 + "\n")
      ft_file = os.path.join(tmp_dir, "issue_1.txt")
      with open(ft_file, "w", encoding="utf-8") as f:
        f.write("# comment ignored in n_ft\n" + "い▁" * 10 + "\n")
      mock_glob.return_value = [ft_file]

      out_model = os.path.join(tmp_dir, "model.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="ja",
        iterations=10,
        split_dir=split_dir,
        out_model=out_model,
        weight_factor=None,
      )

      encode_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/encode_data.py" in call[0][0]
      ]
      ft_calls = [
        call for call in encode_calls if any("ft_raw.txt" in str(arg) for arg in call)
      ]
      self.assertEqual(len(ft_calls), 1)
      scale_idx = ft_calls[0].index("--scale") + 1
      self.assertEqual(ft_calls[0][scale_idx], "5")

  @patch("glob.glob")
  @patch("subprocess.run")
  def test_run_retraining_pipeline_auto_balance_capped(
    self, mock_run: MagicMock, mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      os.makedirs(split_dir, exist_ok=True)
      # Base corpus is 10,000 chars, fine-tuning is 10 chars (ratio 1000x > MAX_AUTO_WEIGHT_SCALE).
      with open(
        os.path.join(split_dir, "unicode_zh-hans_train.txt"), "w", encoding="utf-8"
      ) as f:
        f.write("一▁" * 10000 + "\n")
      ft_file = os.path.join(tmp_dir, "issue_1.txt")
      with open(ft_file, "w", encoding="utf-8") as f:
        f.write("一▁" * 10 + "\n")
      mock_glob.return_value = [ft_file]

      out_model = os.path.join(tmp_dir, "zh-hans.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="zh-hans",
        iterations=10,
        split_dir=split_dir,
        out_model=out_model,
        weight_factor=None,
      )

      encode_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/encode_data.py" in call[0][0]
      ]
      ft_calls = [
        call for call in encode_calls if any("ft_raw.txt" in str(arg) for arg in call)
      ]
      self.assertEqual(len(ft_calls), 1)
      scale_idx = ft_calls[0].index("--scale") + 1
      self.assertEqual(
        ft_calls[0][scale_idx], str(run_training_pipeline.MAX_AUTO_WEIGHT_SCALE)
      )

  @patch("glob.glob", return_value=[])
  @patch("subprocess.run")
  def test_run_retraining_pipeline_unicode_lang(
    self, mock_run: MagicMock, _mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      out_model = os.path.join(tmp_dir, "zh-hans.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="zh-hans", iterations=10, split_dir=split_dir, out_model=out_model
      )

      prep_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/prepare_unicode.py" in call[0][0]
      ]
      self.assertEqual(len(prep_calls), 1)
      self.assertIn("zh-hans", prep_calls[0])
      self.assertIn("--line-break", prep_calls[0])
      self.assertIn("--split-dir", prep_calls[0])

  @patch("glob.glob", return_value=[])
  @patch("subprocess.run")
  def test_run_retraining_pipeline_word_flavor_omits_line_break(
    self, mock_run: MagicMock, _mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      out_model = os.path.join(tmp_dir, "ja_word.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="ja_word", iterations=10, split_dir=split_dir, out_model=out_model
      )

      prep_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/prepare_unicode.py" in call[0][0]
      ]
      self.assertEqual(len(prep_calls), 1)
      self.assertIn("ja_word", prep_calls[0])
      self.assertNotIn("--line-break", prep_calls[0])
      self.assertIn("--split-dir", prep_calls[0])

  @patch("glob.glob", return_value=[])
  @patch("urllib.request.urlretrieve")
  @patch("subprocess.run")
  def test_run_retraining_pipeline_wisesight_lang(
    self, mock_run: MagicMock, mock_urlretrieve: MagicMock, _mock_glob: MagicMock
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      split_dir = os.path.join(tmp_dir, "splits")
      out_model = os.path.join(tmp_dir, "th.json")
      run_training_pipeline.run_retraining_pipeline(
        lang="th", iterations=10, split_dir=split_dir, out_model=out_model
      )

      mock_urlretrieve.assert_called_once()
      self.assertEqual(
        mock_urlretrieve.call_args[0][0], run_training_pipeline.WISESIGHT_URL
      )
      prep_calls = [
        call[0][0]
        for call in mock_run.call_args_list
        if "scripts/prepare_wisesight.py" in call[0][0]
      ]
      self.assertEqual(len(prep_calls), 1)
      self.assertIn("--split-dir", prep_calls[0])
      self.assertIn(split_dir, prep_calls[0])

  def test_get_split_prefix(self) -> None:
    self.assertEqual(run_training_pipeline.get_split_prefix("ja"), "knbc")
    self.assertEqual(
      run_training_pipeline.get_split_prefix("ja_word"), "unicode_ja_word"
    )
    self.assertEqual(run_training_pipeline.get_split_prefix("th"), "wisesight")
    self.assertEqual(
      run_training_pipeline.get_split_prefix("th_word"), "unicode_th_word"
    )
    self.assertEqual(
      run_training_pipeline.get_split_prefix("zh-hans"), "unicode_zh-hans"
    )

  def test_parse_model_id(self) -> None:
    self.assertEqual(run_training_pipeline.parse_model_id("ja"), ("ja", ""))
    self.assertEqual(run_training_pipeline.parse_model_id("ja_word"), ("ja", "word"))
    self.assertEqual(run_training_pipeline.parse_model_id("zh-hans"), ("zh-hans", ""))
    self.assertEqual(
      run_training_pipeline.parse_model_id("zh-hans_word"), ("zh-hans", "word")
    )
