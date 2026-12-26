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

// Writes module/package.json, which marks the files in module/ as ES modules.
// Bundlers such as webpack and Vite read `browser` and `sideEffects` only from
// the package.json nearest to a file, so the entries for module/ in the root
// package.json have to be repeated there with paths relative to module/.

const fs = require('fs');
const path = require('path');
const {browser, sideEffects} = require('../package.json');

const PREFIX = './module/';
const inModule = file => file.startsWith(PREFIX);
const relative = file => `./${file.slice(PREFIX.length)}`;

const modulePackage = {
  type: 'module',
  browser: Object.fromEntries(
    Object.entries(browser)
      .filter(([source]) => inModule(source))
      .map(([source, target]) => [relative(source), relative(target)])
  ),
  sideEffects: sideEffects.filter(inModule).map(relative),
};

fs.writeFileSync(
  path.join(__dirname, '..', 'module', 'package.json'),
  JSON.stringify(modulePackage, null, 2) + '\n'
);
