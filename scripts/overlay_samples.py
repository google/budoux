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
"""Deterministic Base-Parser Overlay and bug reproduction check utility.

Applies production BudouX model segmentations to plain (or pre-segmented)
sentences and overlays only the targeted phrase boundaries. This keeps
unrelated sentence regions aligned with the base model while guaranteeing
canonical '▁' (U+2581) splits inside target phrases, without relying on any
external LLM API.
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass

# Allow importing budoux from repository root when invoked directly from CLI.
LIB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, LIB_PATH)

import budoux
from budoux import utils

SEP = utils.SEP
_MULTI_SEP_RE = re.compile(f"{re.escape(SEP)}+")


@dataclass(frozen=True)
class OverlayRule:
  """Canonical target phrase and its desired '▁'-separated segmentation."""

  raw_phrase: str
  expected_split: str


def parse_rule(rule_str: str) -> OverlayRule:
  """Parses a target rule string such as 'いよいよ/はじまる' or 'もはや'.

  Both '/' (with optional surrounding spaces) and '▁' are accepted as boundary
  markers. Leading or trailing boundary markers are preserved in
  `expected_split` so callers can enforce outer boundaries when needed.
  """
  normalized = rule_str.strip().replace(" / ", SEP).replace("/", SEP)
  normalized = _MULTI_SEP_RE.sub(SEP, normalized)
  raw = normalized.replace(SEP, "")
  if not raw:
    raise ValueError(f"Target rule must contain at least one character: {rule_str!r}")
  return OverlayRule(raw_phrase=raw, expected_split=normalized)


def verify_bug_reproduction(
  rule: OverlayRule, parser: budoux.Parser
) -> tuple[bool, str]:
  """Checks whether the current parser reproduces a segmentation defect.

  Args:
    rule: OverlayRule specifying the raw phrase and expected split.
    parser: Loaded `budoux.Parser` instance.

  Returns:
    A tuple of `(is_reproduced, actual_output)` where `is_reproduced` is True
    when the parser output differs from `rule.expected_split.strip(SEP)`.
  """
  actual_output = SEP.join(parser.parse(rule.raw_phrase))
  expected_inner = rule.expected_split.strip(SEP)
  return actual_output != expected_inner, actual_output


def overlay_sentence(
  sentence: str, rules: list[OverlayRule], parser: budoux.Parser
) -> tuple[str, bool]:
  """Parses a sentence with the base model and overlays matching target rules.

  Args:
    sentence: Plain or '▁'-annotated sentence.
    rules: Ordered list of OverlayRule objects to overlay. Rules are applied
      longest `raw_phrase` first so longer expressions are not shadowed by
      shorter substrings.
    parser: Loaded `budoux.Parser` instance.

  Returns:
    A tuple of `(aligned_sentence, matched)` where `matched` is True if at
    least one rule matched the sentence.
  """
  clean_sentence = sentence.strip().replace(SEP, "")
  if not clean_sentence:
    return "", False

  aligned = SEP.join(parser.parse(clean_sentence))
  matched = False

  # Apply longest phrases first so e.g. 'おはようございます' is matched before
  # 'おはよう' when both rules are supplied.
  ordered_rules = sorted(rules, key=lambda r: len(r.raw_phrase), reverse=True)
  for rule in ordered_rules:
    if rule.raw_phrase not in clean_sentence:
      continue
    char_patterns = [re.escape(ch) for ch in rule.raw_phrase]
    target_pattern = re.compile(f"[{re.escape(SEP)}]*".join(char_patterns))
    aligned, count = target_pattern.subn(lambda _m, r=rule: r.expected_split, aligned)
    if count > 0:
      matched = True

  aligned = _MULTI_SEP_RE.sub(SEP, aligned).strip(SEP)
  return aligned, matched


def overlay_sentences(
  sentences: list[str],
  rules: list[OverlayRule],
  parser: budoux.Parser,
  *,
  require_match: bool = False,
) -> list[str]:
  """Applies Base-Parser Overlay across a list of sentences.

  Blank lines and lines starting with '#' are skipped.

  Args:
    sentences: Input sentence strings.
    rules: OverlayRule list to apply.
    parser: Loaded `budoux.Parser` instance.
    require_match: If True and `rules` is non-empty, discard sentences that do
      not match any target rule.

  Returns:
    List of '▁'-segmented sentences aligned to the base parser.
  """
  results: list[str] = []
  for raw_line in sentences:
    line = raw_line.strip()
    if not line or line.startswith("#"):
      continue
    aligned, matched = overlay_sentence(line, rules, parser)
    if not aligned:
      continue
    if require_match and rules and not matched:
      continue
    results.append(aligned)
  return results


def load_parser(lang: str = "ja", model_path: str | None = None) -> budoux.Parser:
  """Loads a BudouX parser from an explicit model path or language code."""
  path = model_path or os.path.join(LIB_PATH, "budoux", "models", f"{lang}.json")
  with open(path, encoding="utf-8") as f:
    return budoux.Parser(json.load(f))


def build_parser() -> argparse.ArgumentParser:
  """Builds the CLI argument parser for overlay_samples."""
  p = argparse.ArgumentParser(
    description=(
      "Apply deterministic Base-Parser Overlay to plain or pre-segmented "
      "sentences using the current BudouX model."
    )
  )
  p.add_argument(
    "inputs",
    nargs="*",
    help="Input text files (one sentence per line). Reads from stdin if omitted.",
  )
  p.add_argument(
    "-t",
    "--target",
    action="append",
    default=[],
    help=(
      "Target phrase with desired split using '/' or '▁' "
      "(e.g. 'いよいよ/はじまる' or 'もはや'). Repeatable."
    ),
  )
  p.add_argument(
    "--lang",
    type=str,
    default="ja",
    help="Target model language code under budoux/models/<lang>.json (default: ja).",
  )
  p.add_argument(
    "-m",
    "--model",
    type=str,
    default=None,
    help="Explicit path to a model JSON file (overrides --lang).",
  )
  p.add_argument(
    "-o",
    "--output",
    type=str,
    default=None,
    help="Output file path. Writes to stdout if omitted.",
  )
  p.add_argument(
    "--require-match",
    action="store_true",
    help="Discard input sentences that do not contain any --target phrase.",
  )
  p.add_argument(
    "--check",
    action="store_true",
    help="Check whether the current model reproduces the --target split defect(s).",
  )
  return p


def main() -> None:
  args = build_parser().parse_args()
  rules = [parse_rule(t) for t in args.target]
  parser = load_parser(lang=args.lang, model_path=args.model)

  if args.check:
    if not rules:
      raise SystemExit("--check requires at least one --target rule.")
    for rule in rules:
      reproduced, actual = verify_bug_reproduction(rule, parser)
      status = "REPRODUCED" if reproduced else "OK"
      op = "!=" if reproduced else "=="
      print(
        f"[{status}] {rule.raw_phrase!r}: "
        f"actual={actual!r} {op} expected={rule.expected_split.strip(SEP)!r}"
      )
    return

  input_lines: list[str] = []
  if args.inputs:
    for path in args.inputs:
      with open(path, encoding="utf-8") as f:
        input_lines.extend(f.readlines())
  else:
    input_lines = sys.stdin.readlines()

  output_lines = overlay_sentences(
    input_lines, rules, parser, require_match=args.require_match
  )
  rendered = ("\n".join(output_lines) + "\n") if output_lines else ""

  if args.output:
    out_dir = os.path.dirname(args.output)
    if out_dir:
      os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
      f.write(rendered)
  else:
    sys.stdout.write(rendered)


if __name__ == "__main__":
  main()
