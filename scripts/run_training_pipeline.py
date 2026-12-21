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
"""Streamlined retraining meta-pipeline for BudouX models."""

import argparse
import contextlib
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Sequence

LIB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, LIB_PATH)

from scripts import encode_data

KNBC_URL = "https://nlp.ist.i.kyoto-u.ac.jp/kuntt/KNBC_v1.0_090925_utf8.tar.bz2"
WISESIGHT_URL = (
  "https://raw.githubusercontent.com/PyThaiNLP/wisesight-sentiment/"
  "master/word-tokenization/wisesight-1000-samples-tokenised.label"
)
MAX_AUTO_WEIGHT_SCALE = 30


def parse_model_id(model_id: str) -> tuple[str, str]:
  """Splits a model identifier into its BCP-47 language tag and optional flavor.

  Model identifiers follow the `<bcp47_lang>` or `<bcp47_lang>_<flavor>`
  convention (e.g. 'ja' -> ('ja', ''), 'ja_word' -> ('ja', 'word'),
  'zh-hans' -> ('zh-hans', ''), 'zh-hans_word' -> ('zh-hans', 'word')).

  Args:
    model_id: Model identifier string.

  Returns:
    A tuple of (base_lang, flavor).
  """
  base_lang, _, flavor = model_id.partition("_")
  return base_lang, flavor


def get_split_prefix(lang: str) -> str:
  """Returns the dataset file prefix for a given model identifier."""
  base_lang, flavor = parse_model_id(lang)
  # The default Japanese phrase model ('ja') is trained on the KNBC corpus
  # and the default Thai model ('th') is trained on the Wisesight corpus,
  # whereas word-level ('ja_word', 'th_word') and other models ('zh-hans',
  # 'zh-hant', etc.) use the Unicode Test Corpora.
  if base_lang == "ja" and not flavor:
    return "knbc"
  if base_lang == "th" and not flavor:
    return "wisesight"
  return f"unicode_{lang}"


def _read_finetuning_lines(ft_files: Sequence[str]) -> list[str]:
  """Reads non-empty, non-comment sentences across fine-tuning files."""
  lines: list[str] = []
  for ft_file in ft_files:
    with open(ft_file, encoding="utf-8") as in_f:
      for raw_line in in_f:
        line = raw_line.strip()
        if not line or line.startswith("#"):
          continue
        lines.append(line)
  return lines


def _build_train_cmd(
  *,
  train_data: str,
  weights_path: str,
  log_path: str,
  iterations: int,
  feature_thres: int,
  algorithm: str,
  val_data: str | None = None,
  patience: int | None = None,
  learning_rate: float | None = None,
) -> list[str]:
  """Builds the CLI command list to invoke `scripts/train.py`."""
  cmd = [
    sys.executable,
    "scripts/train.py",
    train_data,
    "-o",
    weights_path,
    "--log",
    log_path,
    "--iter",
    str(iterations),
    "--feature-thres",
    str(feature_thres),
    "--algorithm",
    algorithm,
  ]
  if val_data is not None:
    cmd.extend(["--val-data", val_data])
  if patience is not None:
    cmd.extend(["--patience", str(patience)])
  if learning_rate is not None:
    cmd.extend(["--learning-rate", str(learning_rate)])
  return cmd


def run_retraining_pipeline(
  lang: str = "ja",
  iterations: int = 10000,
  feature_thres: int = 2,
  split_dir: str = "tmp/splits",
  out_model: str = "",
  weight_factor: int | None = None,
  patience: int | None = None,
  algorithm: str = "logitboost",
  learning_rate: float | None = None,
  work_dir: str | None = None,
  skip_lint: bool = False,
) -> None:
  """Executes end-to-end dataset preparation, JAX fitting, and validation."""

  if not out_model:
    out_model = os.path.join("budoux", "models", f"{lang}.json")
  out_dir = os.path.dirname(out_model)
  if out_dir:
    os.makedirs(out_dir, exist_ok=True)

  # Fail fast on fine-tuning dataset issues before downloading corpora or training.
  finetuning_pattern = os.path.join("data", "finetuning", lang, "*.txt")
  ft_files = sorted(glob.glob(finetuning_pattern))
  if ft_files and not skip_lint:
    print(f"[Lint] Checking {len(ft_files)} fine-tuning dataset file(s)...")
    subprocess.run([sys.executable, "scripts/lint_data.py", *ft_files], check=True)

  base_lang, flavor = parse_model_id(lang)
  prefix = get_split_prefix(lang)
  train_file = os.path.join(split_dir, f"{prefix}_train.txt")
  val_split = os.path.join(split_dir, f"{prefix}_val.txt")
  test_split = os.path.join(split_dir, f"{prefix}_test.txt")

  if os.path.exists(train_file):
    print(f"[Dataset] Using existing {prefix} dataset splits in {split_dir}.")
  elif base_lang == "ja" and not flavor:
    print(f"[Dataset] Fetching KNBC corpus from {KNBC_URL}...")
    with tempfile.TemporaryDirectory() as tmp_knbc:
      tar_path = os.path.join(tmp_knbc, "knbc.tar.bz2")
      urllib.request.urlretrieve(KNBC_URL, tar_path)
      with tarfile.open(tar_path, "r:bz2") as tar:
        tar.extractall(path=tmp_knbc, filter="data")
      source_dir = os.path.join(tmp_knbc, "KNBC_v1.0_090925_utf8")
      outfile = os.path.join(tmp_knbc, "source_knbc.txt")
      subprocess.run(
        [
          sys.executable,
          "scripts/prepare_knbc.py",
          source_dir,
          "-o",
          outfile,
          "--split-dir",
          split_dir,
        ],
        check=True,
      )
  elif base_lang == "th" and not flavor:
    print(f"[Dataset] Fetching Wisesight corpus from {WISESIGHT_URL}...")
    with tempfile.TemporaryDirectory() as tmp_wisesight:
      label_path = os.path.join(tmp_wisesight, "wisesight-1000-samples-tokenised.label")
      urllib.request.urlretrieve(WISESIGHT_URL, label_path)
      outfile = os.path.join(tmp_wisesight, "source_wisesight.txt")
      subprocess.run(
        [
          sys.executable,
          "scripts/prepare_wisesight.py",
          label_path,
          "-o",
          outfile,
          "--split-dir",
          split_dir,
        ],
        check=True,
      )
  else:
    print(f"[Dataset] Preparing Unicode corpus splits for '{lang}' in {split_dir}...")
    with tempfile.TemporaryDirectory() as tmp_unicode:
      outfile = os.path.join(tmp_unicode, f"source_{prefix}.txt")
      prep_cmd = [
        sys.executable,
        "scripts/prepare_unicode.py",
        lang,
        "-o",
        outfile,
        "--split-dir",
        split_dir,
      ]
      if flavor != "word":
        prep_cmd.append("--line-break")
      subprocess.run(prep_cmd, check=True)

  if work_dir:
    os.makedirs(work_dir, exist_ok=True)
    work_ctx: contextlib.AbstractContextManager[str] = contextlib.nullcontext(work_dir)
  else:
    work_ctx = tempfile.TemporaryDirectory()

  with work_ctx as tmp:
    encoded_train = os.path.join(tmp, "encoded.txt")
    base_encoded = os.path.join(tmp, "base_encoded.txt")
    ft_raw = os.path.join(tmp, "ft_raw.txt")
    ft_encoded = os.path.join(tmp, "ft_encoded.txt")
    cleaned_train = os.path.join(tmp, "cleaned.txt")
    val_encoded = os.path.join(tmp, "val_encoded.txt")
    weights_path = os.path.join(tmp, "weights.txt")
    log_path = os.path.join(tmp, "train.log")
    for path in (
      encoded_train,
      base_encoded,
      ft_raw,
      ft_encoded,
      cleaned_train,
      val_encoded,
      weights_path,
      log_path,
    ):
      if os.path.exists(path):
        os.remove(path)

    ft_lines = _read_finetuning_lines(ft_files) if ft_files else []
    has_base = os.path.exists(train_file)
    has_ft = bool(ft_lines)

    scale = 1
    if weight_factor is not None:
      scale = weight_factor
      print(f"[Scale] Using specified fine-tuning scale: {scale}x")
    elif has_ft and has_base:
      with open(train_file, encoding="utf-8") as in_f:
        base_s, _ = encode_data.normalize_input(in_f.read())
      ft_s, _ = encode_data.normalize_input("\n".join(ft_lines))
      n_base = len(base_s)
      n_ft = len(ft_s)
      # Equalize total sample weight mass between the large base corpus
      # (n_base * 1) and the small fine-tuning corpus (n_ft * scale) so that
      # targeted fine-tuning boundaries are not drowned out during conflict
      # filtering and boosting, while capping at MAX_AUTO_WEIGHT_SCALE so tiny
      # initial fine-tuning files do not overpower general corpus statistics.
      scale = (
        min(MAX_AUTO_WEIGHT_SCALE, max(1, round(n_base / n_ft))) if n_ft > 0 else 1
      )
      print(
        f"[Scale] Auto-balanced fine-tuning scale: {scale}x (base={n_base}, ft={n_ft})"
      )

    print("[Encode] Encoding feature boundaries...")
    if has_base:
      subprocess.run(
        [
          sys.executable,
          "scripts/encode_data.py",
          train_file,
          "-o",
          base_encoded,
          "--scale",
          "1",
        ],
        check=True,
      )

    if has_ft:
      with open(ft_raw, "w", encoding="utf-8") as out_f:
        out_f.write("\n".join(ft_lines) + "\n")
      subprocess.run(
        [
          sys.executable,
          "scripts/encode_data.py",
          ft_raw,
          "-o",
          ft_encoded,
          "--scale",
          str(scale),
        ],
        check=True,
      )

    with open(encoded_train, "w", encoding="utf-8") as out_f:
      if has_base and os.path.exists(base_encoded):
        with open(base_encoded, encoding="utf-8") as in_f:
          shutil.copyfileobj(in_f, out_f)
      if has_ft and os.path.exists(ft_encoded):
        with open(ft_encoded, encoding="utf-8") as in_f:
          shutil.copyfileobj(in_f, out_f)

    print("[Filter] Resolving conflict boundaries...")
    subprocess.run(
      [
        sys.executable,
        "scripts/find_conflicts.py",
        encoded_train,
        "-o",
        cleaned_train,
        "-t",
        "0.8",
      ],
      check=True,
    )

    has_val_split = os.path.exists(val_split)
    if has_val_split:
      subprocess.run(
        [sys.executable, "scripts/encode_data.py", val_split, "-o", val_encoded],
        check=True,
      )

    has_val = has_val_split and os.path.exists(val_encoded)

    print(f"[Train] Fitting JAX model ({iterations} iterations)...")
    train_cmd = _build_train_cmd(
      train_data=cleaned_train,
      weights_path=weights_path,
      log_path=log_path,
      iterations=iterations,
      feature_thres=feature_thres,
      algorithm=algorithm,
      val_data=val_encoded if has_val else None,
      patience=patience,
      learning_rate=learning_rate,
    )
    subprocess.run(train_cmd, check=True)

    print(f"[Export] Exporting compact JSON model to {out_model}...")
    build_cmd = [
      sys.executable,
      "scripts/build_model.py",
      weights_path,
      "-o",
      out_model,
    ]
    subprocess.run(build_cmd, check=True)

    print("[Evaluation] Evaluating quality suite benchmark...")
    quality_file = os.path.join("tests", "quality", f"{lang}.tsv")
    if os.path.exists(quality_file):
      subprocess.run(
        [
          sys.executable,
          "-m",
          "budoux.evaluate_model",
          "-m",
          out_model,
          "-t",
          quality_file,
        ],
        check=True,
      )

    if os.path.exists(test_split):
      print("[Evaluation] Evaluating test split benchmark...")
      subprocess.run(
        [
          sys.executable,
          "-m",
          "budoux.evaluate_model",
          "-m",
          out_model,
          "-t",
          test_split,
        ],
        check=True,
      )


def build_parser() -> argparse.ArgumentParser:
  """Builds the CLI argument parser for run_training_pipeline."""
  parser = argparse.ArgumentParser(
    description="Streamlined retraining meta-pipeline for BudouX models."
  )
  parser.add_argument(
    "--lang", type=str, default="ja", help="Language code (default: ja)"
  )
  parser.add_argument(
    "--iter",
    type=int,
    default=10000,
    help="Number of training iterations (default: 10000)",
  )
  parser.add_argument(
    "--feature-thres",
    type=int,
    default=2,
    help="Threshold value of minimum feature frequency (default: 2)",
  )
  parser.add_argument(
    "--split-dir",
    type=str,
    default="tmp/splits",
    help="Directory containing or receiving dataset splits",
  )
  parser.add_argument(
    "--out-model",
    type=str,
    default="",
    help="Output model JSON path (default: budoux/models/<lang>.json)",
  )
  parser.add_argument(
    "--weight-factor",
    type=int,
    default=None,
    help="Oversampling weight scale for fine-tuning datasets (default: auto-balanced based on corpus size ratio)",
  )
  parser.add_argument(
    "--patience",
    type=int,
    default=None,
    help="Number of evaluation spans without improvement before early stopping.",
  )
  parser.add_argument(
    "--algorithm",
    type=str,
    default="logitboost",
    choices=["adaboost", "logitboost"],
    help="Boosting algorithm to use (adaboost or logitboost, default: logitboost)",
  )
  parser.add_argument(
    "--learning-rate",
    "-lr",
    dest="learning_rate",
    type=float,
    default=None,
    help="Learning rate (shrinkage factor) for LogitBoost training.",
  )
  parser.add_argument(
    "--work-dir",
    type=str,
    default=None,
    help=(
      "Optional directory to retain intermediate encoded/cleaned datasets, "
      "weights, and training logs instead of deleting them in a temp dir."
    ),
  )
  parser.add_argument(
    "--skip-lint",
    action="store_true",
    help="Skip running scripts/lint_data.py on fine-tuning datasets before encoding.",
  )
  return parser


def main(argv: Sequence[str] | None = None) -> None:
  args = build_parser().parse_args(argv)
  run_retraining_pipeline(
    lang=args.lang,
    iterations=args.iter,
    feature_thres=args.feature_thres,
    split_dir=args.split_dir,
    out_model=args.out_model,
    weight_factor=args.weight_factor,
    patience=args.patience,
    algorithm=args.algorithm,
    learning_rate=args.learning_rate,
    work_dir=args.work_dir,
    skip_lint=args.skip_lint,
  )


if __name__ == "__main__":
  main()
