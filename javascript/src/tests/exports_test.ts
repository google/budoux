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

import {build as esbuild} from 'esbuild';
import fs from 'fs';
import {createRequire} from 'module';
import path from 'path';
import {build} from 'vite';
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

describe('ES modules bundled for browsers', () => {
  const bundledFiles = async (entry: string) => {
    const result = await build({
      root: PKG_ROOT,
      configFile: false,
      logLevel: 'silent',
      build: {write: false, lib: {entry, formats: ['es']}},
    });
    return [result]
      .flat()
      .flatMap(bundle => ('output' in bundle ? bundle.output : []))
      .flatMap(file => (file.type === 'chunk' ? file.moduleIds : []))
      .map(id => path.relative(PKG_ROOT, id).split(path.sep).join('/'));
  };

  it.each(['module/index.js', 'module/webcomponents/budoux-ja.js'])(
    'uses the DOMParser of the browser instead of linkedom in %s',
    async entry => {
      const files = await bundledFiles(entry);
      expect(files).toContain(entry);
      expect(files).toContain('module/dom-browser.js');
      expect(files).not.toContain('module/dom.js');
      expect(files.filter(file => file.includes('linkedom'))).toEqual([]);
    }
  );

  it('drops the HTML processor when only Parser is imported', async () => {
    const {metafile} = await esbuild({
      stdin: {
        contents: "export {Parser} from './module/index.js';",
        resolveDir: PKG_ROOT,
      },
      absWorkingDir: PKG_ROOT,
      bundle: true,
      format: 'esm',
      metafile: true,
      outfile: 'out.js',
      write: false,
    });
    const files = Object.keys(metafile.outputs['out.js'].inputs);
    expect(files).toContain('module/parser.js');
    expect(files).not.toContain('module/html_processor.js');
  });
});
