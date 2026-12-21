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
from collections.abc import Sequence
from dataclasses import dataclass

# Allow importing budoux from repository root when invoked directly from CLI.
LIB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, LIB_PATH)

import budoux
from budoux import utils

SEP = utils.SEP
_SLASH_SEP_RE = re.compile(r"\s*/\s*")
_MULTI_SEP_RE = re.compile(f"{re.escape(SEP)}+")


@dataclass(frozen=True)
class OverlayRule:
  """Canonical target phrase and its desired '▁'-separated segmentation."""

  raw_phrase: str
  expected_split: str
  leading_break: bool
  trailing_break: bool
  internal_breaks: tuple[bool, ...]

  @property
  def expected_inner(self) -> str:
    """Returns `expected_split` without optional leading/trailing separators."""
    return self.expected_split.strip(SEP)


def parse_rule(rule_str: str) -> OverlayRule:
  """Parses a target rule string such as 'いよいよ/はじまる' or 'もはや'.

  Both '/' (with optional surrounding whitespace) and '▁' are accepted as
  boundary markers. Leading or trailing boundary markers are preserved in
  `expected_split` so callers can enforce outer boundaries when needed.
  """
  normalized = _SLASH_SEP_RE.sub(SEP, rule_str.strip())
  normalized = _MULTI_SEP_RE.sub(SEP, normalized)
  leading_break = normalized.startswith(SEP)
  trailing_break = normalized.endswith(SEP)
  inner = normalized.strip(SEP)

  raw_chars: list[str] = []
  internal_breaks: list[bool] = []
  next_is_break = False
  for ch in inner:
    if ch == SEP:
      next_is_break = True
    else:
      if raw_chars:
        internal_breaks.append(next_is_break)
      next_is_break = False
      raw_chars.append(ch)

  raw = "".join(raw_chars)
  if not raw:
    raise ValueError(f"Target rule must contain at least one character: {rule_str!r}")
  return OverlayRule(
    raw_phrase=raw,
    expected_split=normalized,
    leading_break=leading_break,
    trailing_break=trailing_break,
    internal_breaks=tuple(internal_breaks),
  )


def verify_bug_reproduction(
  rule: OverlayRule, parser: budoux.Parser
) -> tuple[bool, str]:
  """Checks whether the current parser reproduces a segmentation defect.

  Args:
    rule: OverlayRule specifying the raw phrase and expected split.
    parser: Loaded `budoux.Parser` instance.

  Returns:
    A tuple of `(is_reproduced, actual_output)` where `is_reproduced` is True
    when the parser output differs from `rule.expected_inner`.
  """
  actual_output = SEP.join(parser.parse(rule.raw_phrase))
  return actual_output != rule.expected_inner, actual_output


def _overlay_with_ordered_rules(
  sentence: str, ordered_rules: Sequence[OverlayRule], parser: budoux.Parser
) -> tuple[str, bool]:
  """Applies pre-sorted (longest-first) overlay rules to a single sentence."""
  clean_sentence = sentence.strip().replace(SEP, "")
  if not clean_sentence:
    return "", False

  n_chars = len(clean_sentence)
  breaks = [False] * (n_chars - 1)
  curr_idx = 0
  for chunk in parser.parse(clean_sentence):
    if curr_idx > 0 and curr_idx < n_chars:
      breaks[curr_idx - 1] = True
    curr_idx += len(chunk)

  claimed_chars = [False] * n_chars
  locked_boundaries = [False] * (n_chars - 1)
  matched = False

  for rule in ordered_rules:
    phrase = rule.raw_phrase
    phrase_len = len(phrase)
    search_pos = 0
    while True:
      start = clean_sentence.find(phrase, search_pos)
      if start == -1:
        break
      end = start + phrase_len
      if any(claimed_chars[start:end]):
        search_pos = start + 1
        continue

      for offset, is_break in enumerate(rule.internal_breaks):
        boundary_idx = start + offset
        breaks[boundary_idx] = is_break
        locked_boundaries[boundary_idx] = True

      if rule.leading_break and start > 0 and not locked_boundaries[start - 1]:
        breaks[start - 1] = True
        locked_boundaries[start - 1] = True

      if rule.trailing_break and end < n_chars and not locked_boundaries[end - 1]:
        breaks[end - 1] = True
        locked_boundaries[end - 1] = True

      for idx in range(start, end):
        claimed_chars[idx] = True

      matched = True
      search_pos = end

  parts = [clean_sentence[0]]
  for i in range(1, n_chars):
    if breaks[i - 1]:
      parts.append(SEP)
    parts.append(clean_sentence[i])
  return "".join(parts), matched


def overlay_sentence(
  sentence: str, rules: Sequence[OverlayRule], parser: budoux.Parser
) -> tuple[str, bool]:
  """Parses a sentence with the base model and overlays matching target rules.

  Args:
    sentence: Plain or '▁'-annotated sentence.
    rules: Sequence of OverlayRule objects to overlay. Rules are applied
      longest `raw_phrase` first so longer expressions are never overwritten by
      shorter substring rules.
    parser: Loaded `budoux.Parser` instance.

  Returns:
    A tuple of `(aligned_sentence, matched)` where `matched` is True if at
    least one rule matched the sentence.
  """
  ordered_rules = sorted(rules, key=lambda r: len(r.raw_phrase), reverse=True)
  return _overlay_with_ordered_rules(sentence, ordered_rules, parser)


def overlay_sentences(
  sentences: Sequence[str],
  rules: Sequence[OverlayRule],
  parser: budoux.Parser,
  *,
  require_match: bool = False,
) -> list[str]:
  """Applies Base-Parser Overlay across a sequence of sentences.

  Blank lines and lines starting with '#' are skipped.

  Args:
    sentences: Input sentence strings.
    rules: OverlayRule sequence to apply.
    parser: Loaded `budoux.Parser` instance.
    require_match: If True and `rules` is non-empty, discard sentences that do
      not match any target rule.

  Returns:
    List of '▁'-segmented sentences aligned to the base parser.
  """
  ordered_rules = sorted(rules, key=lambda r: len(r.raw_phrase), reverse=True)
  results: list[str] = []
  for raw_line in sentences:
    line = raw_line.strip()
    if not line or line.startswith("#"):
      continue
    aligned, matched = _overlay_with_ordered_rules(line, ordered_rules, parser)
    if not aligned:
      continue
    if require_match and ordered_rules and not matched:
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


def main(argv: Sequence[str] | None = None) -> None:
  args = build_parser().parse_args(argv)
  rules = [parse_rule(t) for t in args.target]

  if args.check and not rules:
    raise SystemExit("--check requires at least one --target rule.")
  if args.require_match and not rules:
    raise SystemExit("--require-match requires at least one --target rule.")

  parser = load_parser(lang=args.lang, model_path=args.model)

  if args.check:
    for rule in rules:
      reproduced, actual = verify_bug_reproduction(rule, parser)
      status = "REPRODUCED" if reproduced else "OK"
      op = "!=" if reproduced else "=="
      print(
        f"[{status}] {rule.raw_phrase!r}: "
        f"actual={actual!r} {op} expected={rule.expected_inner!r}"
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
