#!/usr/bin/env python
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
"""BudouX Script to provide CLI for user."""

import argparse
import io
import json
import os
import shutil
import sys
import textwrap
import typing
from importlib import resources

import budoux

ArgList = list[str] | None
# Using typing.Any for resource related objects to avoid complex conditional
# imports for Traversable which varies across Python versions.
models: typing.Any = resources.files('budoux') / "models"
# Only expose default BCP 47 language models (filenames without '_') via `-l`;
# flavor/experimental models (e.g. `ja_word.json`) should be passed via `-m`.
langs: dict[str, typing.Any] = dict(
  sorted(
    (model.name[:-5], model)
    for model in models.iterdir()
    if model.name.endswith(".json") and "_" not in model.name[:-5]
  )
)


class BudouxHelpFormatter(
  argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter
):
  pass


def check_file(path: str) -> str:
  """Check if a given filepath exists or not.

  Args:
      path (str): Model path

  Raises:
      FileNotFoundError: Raise if given path does not exist.

  Returns:
      str: A model path.
  """
  if os.path.isfile(path):
    return path
  else:
    raise argparse.ArgumentTypeError(f"'{path}' is not found.")


def check_lang(lang: str) -> typing.Any:
  """Check if given language exists or not.

  Args:
      lang (str): language code (e.g.: 'ja')

  Raises:
      argparse.ArgumentTypeError: Raise if no model for given language exists.

  Returns:
      The model path.
  """
  if lang in langs:
    return langs[lang]
  else:
    raise argparse.ArgumentTypeError(
      f"'{lang}' does not exist in builtin models. (supported languages: {list(langs.keys())})"
    )


def parse_args(test: ArgList = None) -> argparse.Namespace:
  """Parse commandline arguments.

  Args:
      test (typing.Optional[typing.List[str]], optional): Commandline args for testing. Defaults to None.

  Returns:
      argparse.Namespace: Parsed data of args.
  """
  parser = argparse.ArgumentParser(
    prog="budoux",
    formatter_class=(
      lambda prog: BudouxHelpFormatter(
        prog,
        width=shutil.get_terminal_size(fallback=(120, 50)).columns,
        max_help_position=30,
      )
    ),
    description=textwrap.dedent("""\
        BudouX is the successor to Budou,
        the machine learning powered line break organizer tool."""),
    epilog="\n- ".join(["supported languages of `-l`, `--lang`:", *langs.keys()]),
  )

  parser.add_argument("text", metavar="TXT", nargs="?", type=str, help="text")
  output_mode_group = parser.add_mutually_exclusive_group()
  output_mode_group.add_argument("-H", "--html", action="store_true", help="HTML mode")
  output_mode_group.add_argument(
    "--json", action="store_true", help="JSON mode (2D array of sentence phrases)"
  )
  parser.add_argument(
    "--no-style",
    dest="apply_style",
    action="store_false",
    default=True,
    help="do not apply inline wrapping styles in HTML mode",
  )
  model_select_group = parser.add_mutually_exclusive_group()
  model_select_group.add_argument(
    "-m",
    "--model",
    metavar="JSON",
    type=check_file,
    default=check_lang('ja'),
    help="custom model file path",
  )
  model_select_group.add_argument(
    "-l", "--lang", metavar="LANG", type=check_lang, help="language of custom model"
  )
  parser.add_argument(
    "-s",
    "--sep",
    metavar="STR",
    type=str,
    default="\n",
    help="output phrase separator in TEXT mode",
  )
  parser.add_argument(
    "-d",
    "--delim",
    metavar="STR",
    type=str,
    default="---",
    help="output sentence delimiter in TEXT mode",
  )
  parser.add_argument(
    "-V", "--version", action="version", version=f"%(prog)s {budoux.__version__}"
  )
  if test is not None:
    return parser.parse_args(test)
  else:
    return parser.parse_args()


def _main(test: ArgList = None) -> str:
  args = parse_args(test=test)
  model_path = args.lang or args.model
  # Using open() directly assuming model_path is a path-like object.
  with open(model_path, encoding='utf-8') as f:
    model = json.load(f)

  parser = budoux.Parser(model)
  if args.json:
    if args.text is None:
      inputs = [v.rstrip() for v in sys.stdin.read().splitlines()]
    else:
      inputs = [v.rstrip() for v in args.text.splitlines()]
    outputs = [parser.parse(sentence) for sentence in inputs]
    res = (
      "[\n"
      + ",\n".join(f"  {json.dumps(output, ensure_ascii=False)}" for output in outputs)
      + "\n]"
      if outputs
      else "[]"
    )
  elif args.html:
    inputs_html = sys.stdin.read() if args.text is None else args.text
    res = parser.translate_html_string(inputs_html, apply_style=args.apply_style)
  else:
    if args.text is None:
      inputs = [v.rstrip() for v in sys.stdin.read().splitlines()]
    else:
      inputs = [v.rstrip() for v in args.text.splitlines()]
    outputs = [parser.parse(sentence) for sentence in inputs]
    combined_output = [args.sep.join(output) for output in outputs]
    ors = "\n" + args.delim + "\n"
    res = ors.join(combined_output)

  return res


def _use_utf8_streams() -> None:
  """Makes the redirected stdin and stdout use UTF-8 on Windows.

  Before Python 3.15 they use the legacy code page of the system by default,
  which can't encode U+200B or, depending on the system, any Japanese text.
  An encoding set with `PYTHONIOENCODING` is kept.
  """
  if sys.platform != 'win32' or os.environ.get('PYTHONIOENCODING'):
    return
  for stream in (sys.stdin, sys.stdout):
    if isinstance(stream, io.TextIOWrapper):
      stream.reconfigure(encoding='utf-8')


def main(test: ArgList = None) -> None:
  _use_utf8_streams()
  try:
    print(_main(test))
  except KeyboardInterrupt:
    sys.exit(0)


if __name__ == "__main__":
  main()
