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

const PKG_ROOT = path.resolve(__dirname, '..', '..');
const cjsRequire = createRequire(path.join(PKG_ROOT, 'package.json'));
const MODEL_SUBPATHS = [
  'budoux/models/ja',
  'budoux/models/ja_word',
  'budoux/models/zh-hans',
  'budoux/models/zh-hant',
  'budoux/models/th',
];

describe('package subpath exports', () => {
  it('points every export entry to an existing built file', () => {
    const pkg = JSON.parse(
      fs.readFileSync(path.join(PKG_ROOT, 'package.json'), 'utf-8')
    );
    for (const target of Object.values(pkg.exports)) {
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

  it('resolves budoux/parser and budoux/models/* via ESM and CJS', async () => {
    const {Parser: EsmParser} = await import('budoux/parser');
    const {Parser: CjsParser} = cjsRequire('budoux/parser');

    for (const subpath of MODEL_SUBPATHS) {
      const {model: esmModel} = await import(subpath);
      const {model: cjsModel} = cjsRequire(subpath);
      expect(new EsmParser(esmModel).parse('今日は天気です。')).toEqual(
        new CjsParser(cjsModel).parse('今日は天気です。')
      );
    }
  });
});
