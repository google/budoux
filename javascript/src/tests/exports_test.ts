/**
 * @license
 * Copyright 2026 Google LLC
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import fs from 'fs';
import {createRequire} from 'module';
import path from 'path';
import {describe, expect, it} from 'vitest';
import {
  loadDefaultJapaneseParser,
  loadDefaultSimplifiedChineseParser,
  loadDefaultThaiParser,
  loadDefaultTraditionalChineseParser,
} from '../index.js';

const PKG_ROOT = path.resolve(__dirname, '..', '..');
const cjsRequire = createRequire(path.join(PKG_ROOT, 'package.json'));

describe('package subpath exports', () => {
  it('points every export entry to an existing built file', () => {
    const pkg = JSON.parse(
      fs.readFileSync(path.join(PKG_ROOT, 'package.json'), 'utf-8')
    );
    for (const [, target] of Object.entries(pkg.exports)) {
      const entry = target as {
        import: {types: string; default: string};
        require: {types: string; default: string};
      };
      for (const relPath of [
        entry.import.types,
        entry.import.default,
        entry.require.types,
        entry.require.default,
      ]) {
        expect(fs.existsSync(path.join(PKG_ROOT, relPath))).toBe(true);
      }
    }
  });

  it('resolves budoux/parser and budoux/models/* via ESM import', async () => {
    const {Parser} = await import('budoux/parser');
    const {model: jaModel} = await import('budoux/models/ja');
    const {model: jaWordModel} = await import('budoux/models/ja_word');
    const {model: zhHansModel} = await import('budoux/models/zh-hans');
    const {model: zhHantModel} = await import('budoux/models/zh-hant');
    const {model: thModel} = await import('budoux/models/th');

    expect(new Parser(jaModel).parse('今日は天気です。')).toEqual(
      loadDefaultJapaneseParser().parse('今日は天気です。')
    );
    expect(new Parser(jaWordModel).parse('今日は天気です。').join('')).toBe(
      '今日は天気です。'
    );
    expect(new Parser(zhHansModel).parse('是今天的天气。')).toEqual(
      loadDefaultSimplifiedChineseParser().parse('是今天的天气。')
    );
    expect(new Parser(zhHantModel).parse('是今天的天氣。')).toEqual(
      loadDefaultTraditionalChineseParser().parse('是今天的天氣。')
    );
    expect(new Parser(thModel).parse('วันนี้อากาศดี')).toEqual(
      loadDefaultThaiParser().parse('วันนี้อากาศดี')
    );
  });

  it('resolves budoux/parser and budoux/models/* via CommonJS require', () => {
    const {Parser} = cjsRequire('budoux/parser');
    const {model: jaModel} = cjsRequire('budoux/models/ja');
    const {model: jaWordModel} = cjsRequire('budoux/models/ja_word');
    const {model: zhHansModel} = cjsRequire('budoux/models/zh-hans');
    const {model: zhHantModel} = cjsRequire('budoux/models/zh-hant');
    const {model: thModel} = cjsRequire('budoux/models/th');

    expect(new Parser(jaModel).parse('今日は天気です。')).toEqual(
      loadDefaultJapaneseParser().parse('今日は天気です。')
    );
    expect(new Parser(jaWordModel).parse('今日は天気です。').join('')).toBe(
      '今日は天気です。'
    );
    expect(new Parser(zhHansModel).parse('是今天的天气。')).toEqual(
      loadDefaultSimplifiedChineseParser().parse('是今天的天气。')
    );
    expect(new Parser(zhHantModel).parse('是今天的天氣。')).toEqual(
      loadDefaultTraditionalChineseParser().parse('是今天的天氣。')
    );
    expect(new Parser(thModel).parse('วันนี้อากาศดี')).toEqual(
      loadDefaultThaiParser().parse('วันนี้อากาศดี')
    );
  });
});
