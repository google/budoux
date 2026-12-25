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
"""Tests the BudouX CLI."""

import io
import json
import os
import subprocess
import sys
import unittest
from os.path import abspath, dirname, join
from unittest.mock import patch

from budoux import main

if isinstance(sys.stdin, io.TextIOWrapper):
  sys.stdin.reconfigure(encoding='utf-8')

if isinstance(sys.stdout, io.TextIOWrapper):
  sys.stdout.reconfigure(encoding='utf-8')


class TestCommonOption(unittest.TestCase):
  def test_cmdargs_invalid_option(self) -> None:
    cmdargs = ['-v']
    with self.assertRaises(SystemExit) as cm:
      main.parse_args(cmdargs)

    self.assertEqual(cm.exception.code, 2)

  def test_cmdargs_help(self) -> None:
    cmdargs = ['-h']
    with self.assertRaises(SystemExit) as cm:
      main.parse_args(cmdargs)

    self.assertEqual(cm.exception.code, 0)

  def test_cmdargs_version(self) -> None:
    cmdargs = ['-V']
    with self.assertRaises(SystemExit) as cm:
      main.parse_args(cmdargs)

    self.assertEqual(cm.exception.code, 0)


class TestModelOption(unittest.TestCase):
  def test_cmdargs_invalid_json(self) -> None:
    cmdargs = ['-m', '404.json']
    with self.assertRaises(SystemExit) as cm:
      main.parse_args(cmdargs)

    self.assertEqual(cm.exception.code, 2)

  def test_cmdargs_invalid_lang_1(self) -> None:
    cmdargs = ['-l', 'aa']
    with self.assertRaises(SystemExit) as cm:
      main.parse_args(cmdargs)

    self.assertEqual(cm.exception.code, 2)

  def test_cmdargs_invalid_lang_2(self) -> None:
    cmdargs = ['-l', 'ja-abc']
    with self.assertRaises(SystemExit) as cm:
      main.parse_args(cmdargs)

    self.assertEqual(cm.exception.code, 2)

  def test_cmdargs_flavor_model_rejected_in_lang(self) -> None:
    self.assertEqual(list(main.langs.keys()), ['ja', 'th', 'zh-hans', 'zh-hant'])
    cmdargs = ['-l', 'ja_word']
    with self.assertRaises(SystemExit) as cm:
      main.parse_args(cmdargs)

    self.assertEqual(cm.exception.code, 2)

  def test_cmdargs_flavor_model_via_model_option(self) -> None:
    model_path = join(dirname(abspath(main.__file__)), 'models', 'ja_word.json')
    cmdargs = ['-m', model_path, '今日は天気です。']
    output = main._main(cmdargs)

    self.assertEqual(output, '今日\nは\n天気\nです\n。')

  def test_cmdargs_lang_ja(self) -> None:
    cmdargs = ['-l', 'ja', '今日は良い天気ですね。']
    output = main._main(cmdargs)

    self.assertEqual(output, '今日は\n良い\n天気ですね。')

  def test_cmdargs_lang_zh_hans(self) -> None:
    cmdargs = ['-l', 'zh-hans', '今天天气晴朗。']
    output = main._main(cmdargs)

    self.assertEqual(output, '今天\n天气\n晴朗。')


class TestTextArguments(unittest.TestCase):
  def test_json_ignores_text_formatting_options(self) -> None:
    text = '今日は晴天です。\n明日は雨です。'
    expected = json.loads(main._main(['--json', text]))
    output = main._main(['--json', '--sep', '|', '--delim', '@', '--no-style', text])

    self.assertEqual(json.loads(output), expected)
    self.assertEqual(expected, [['今日は', '晴天です。'], ['明日は', '雨です。']])

  def test_cmdargs_single_text(self) -> None:
    cmdargs = ['これはテストです。']
    output = main._main(cmdargs)

    self.assertEqual(output, "これは\nテストです。")

  def test_cmdargs_single_multiline_text(self) -> None:
    cmdargs = ["これはテストです。\n今日は晴天です。"]
    output = main._main(cmdargs)

    self.assertEqual(output, "これは\nテストです。\n---\n今日は\n晴天です。")

  def test_cmdargs_single_multiline_text_with_delimiter(self) -> None:
    cmdargs = ["これはテストです。\n今日は晴天です。", "-d", "@"]
    output = main._main(cmdargs)

    self.assertEqual(output, "これは\nテストです。\n@\n今日は\n晴天です。")

  def test_cmdargs_single_multiline_text_with_empty_delimiter(self) -> None:
    cmdargs = ["これはテストです。\n今日は晴天です。", "-d", ""]
    output = main._main(cmdargs)

    self.assertEqual(output, "これは\nテストです。\n\n今日は\n晴天です。")

  def test_cmdargs_multi_text(self) -> None:
    cmdargs = ['これはテストです。', '今日は晴天です。']
    with self.assertRaises(SystemExit) as cm:
      main.main(cmdargs)

    self.assertEqual(cm.exception.code, 2)

  def test_cmdargs_single_html(self) -> None:
    cmdargs = ['-H', '今日は<b>とても天気</b>です。']
    output = main._main(cmdargs)

    self.assertEqual(
      output,
      '<span style="word-break: keep-all; overflow-wrap: anywhere;">'
      '今日は<b>\u200bとても\u200b天気</b>です。</span>',
    )

  def test_cmdargs_single_html_no_style(self) -> None:
    self.assertTrue(main.parse_args(['-H', '今日は天気です。']).apply_style)
    self.assertFalse(
      main.parse_args(['-H', '--no-style', '今日は天気です。']).apply_style
    )
    output = main._main(['-H', '--no-style', '今日は<b>とても天気</b>です。'])
    self.assertEqual(output, '今日は<b>\u200bとても\u200b天気</b>です。')

    block_styled = main._main(['-H', '<p>今日はとても天気です。</p>'])
    self.assertEqual(
      block_styled,
      '<p style="word-break: keep-all; overflow-wrap: anywhere;">'
      '今日は\u200bとても\u200b天気です。</p>',
    )
    block_unstyled = main._main(['-H', '--no-style', '<p>今日はとても天気です。</p>'])
    self.assertEqual(block_unstyled, '<p>今日は\u200bとても\u200b天気です。</p>')

  def test_cmdargs_json_multiline(self) -> None:
    output = main._main(['--json', '今日は晴天です。\n\n明日は雨です。'])

    self.assertEqual(
      output, '[\n  ["今日は", "晴天です。"],\n  [],\n  ["明日は", "雨です。"]\n]'
    )

  def test_cmdargs_json_empty_input(self) -> None:
    self.assertEqual(main._main(['--json', '']), '[]')

  def test_cmdargs_json_html_conflict(self) -> None:
    with self.assertRaises(SystemExit) as cm:
      main.parse_args(['--json', '--html'])

    self.assertEqual(cm.exception.code, 2)

  def test_cmdargs_multi_html(self) -> None:
    cmdargs = ['-H', '今日は<b>とても天気</b>です。', 'これは<b>テスト</b>です。']
    with self.assertRaises(SystemExit) as cm:
      main._main(cmdargs)

    self.assertEqual(cm.exception.code, 2)


class TestStdin(unittest.TestCase):
  def test_json_stdin(self) -> None:
    for text, expected in (
      ('', []),
      (
        '今日は晴天です。\n\n明日は雨です。\n',
        [['今日は', '晴天です。'], [], ['明日は', '雨です。']],
      ),
    ):
      with (
        self.subTest(text=text),
        patch('sys.stdin', io.StringIO(text)),
        patch('sys.stdout', new_callable=io.StringIO) as stdout,
      ):
        main.main(['--json'])
        self.assertEqual(json.loads(stdout.getvalue()), expected)

  def test_json_stdin_matches_argv_for_line_separators(self) -> None:
    for sep in ('\n', '\r\n', '\u2028', '\u2029'):
      text = f'今日は晴天です。{sep}明日は雨です。'
      with self.subTest(sep=repr(sep)):
        # Patch stdin too: main() reconfigures the real stdin on Windows, and an earlier test
        # leaves it pointing at a closed file.
        with (
          patch('sys.stdin', io.StringIO('')),
          patch('sys.stdout', new_callable=io.StringIO) as stdout,
        ):
          main.main(['--json', text])
        from_argv = json.loads(stdout.getvalue())
        with (
          patch('sys.stdin', io.StringIO(text)),
          patch('sys.stdout', new_callable=io.StringIO) as stdout,
        ):
          main.main(['--json'])
        self.assertEqual(json.loads(stdout.getvalue()), from_argv)
        self.assertEqual(len(from_argv), 2)

  def test_cmdargs_blank_stdin(self) -> None:
    with open(
      join(abspath(dirname(__file__)), "in/1.in"), encoding=sys.getdefaultencoding()
    ) as f:
      sys.stdin = f
      output = main._main([])

    self.assertEqual(output, "")

  def test_cmdargs_text_stdin(self) -> None:
    with open(
      join(abspath(dirname(__file__)), "in/2.in"), encoding=sys.getdefaultencoding()
    ) as f:
      sys.stdin = f
      output = main._main([])

    self.assertEqual(output, "これは\nテストです。")

  def test_cmdargs_html_stdin(self) -> None:
    with open(
      join(abspath(dirname(__file__)), "in/3.in"), encoding=sys.getdefaultencoding()
    ) as f:
      sys.stdin = f
      output = main._main(["-H"])

    self.assertEqual(
      output,
      '<span style="word-break: keep-all; overflow-wrap: anywhere;">'
      'これは<b>\u200bテスト</b>です。\n'
      '</span>',
    )


class TestRedirectedStreams(unittest.TestCase):
  def run_cli(self, args: list[str], stdin: bytes = b'', encoding: str = '') -> bytes:
    env = {**os.environ, 'PYTHONUTF8': '0', 'PYTHONIOENCODING': encoding}
    result = subprocess.run(
      [sys.executable, '-m', 'budoux.main', *args],
      check=False,
      input=stdin,
      capture_output=True,
      cwd=dirname(dirname(abspath(__file__))),
      env=env,
    )
    self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
    return result.stdout.replace(b'\r\n', b'\n')

  def test_stdout_is_utf8(self) -> None:
    for args, expected in (
      (['今日は晴天です。'], '今日は\n晴天です。\n'),
      (['--json', '今日は晴天です。'], '[\n  ["今日は", "晴天です。"]\n]\n'),
      (['-H', '--no-style', '今日は晴天です。'], '今日は\u200b晴天です。\n'),
    ):
      with self.subTest(args=args):
        self.assertEqual(self.run_cli(args).decode('utf-8'), expected)

  def test_stdin_is_utf8(self) -> None:
    output = self.run_cli([], stdin='今日は晴天です。\n明日は雨です。\n'.encode())

    self.assertEqual(
      output.decode('utf-8'), '今日は\n晴天です。\n---\n明日は\n雨です。\n'
    )

  def test_pythonioencoding_is_kept(self) -> None:
    output = self.run_cli(
      [], stdin='今日は晴天です。'.encode('cp932'), encoding='cp932'
    )

    self.assertEqual(output.decode('cp932'), '今日は\n晴天です。\n')
