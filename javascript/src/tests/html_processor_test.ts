/**
 * @license
 * Copyright 2021 Google LLC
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

import {describe, expect, it} from 'vitest';
import {parseFromString} from '../dom.js';
import {
  HTMLProcessingParser,
  HTMLProcessor,
  type HTMLProcessorOptions,
  NodeOrTextForTesting,
  PARENT_CSS_STYLE,
  type ParagraphForTesting,
} from '../html_processor.js';
import {
  jaModel,
  loadDefaultJapaneseParser,
  PARENT_CSS_STYLE as PARENT_CSS_STYLE_FROM_INDEX,
} from '../index.js';
import {createDocument, isBrowser, setInnerHtml} from './testutils.js';

const parser = loadDefaultJapaneseParser();

class MockHTMLProcessorBase extends HTMLProcessor {
  constructor(options?: HTMLProcessorOptions) {
    super(parser, options);
  }
}

function isEqualNodeWithStyleNormalized(a: HTMLElement, b: HTMLElement) {
  if (a.nodeType !== b.nodeType) return false;
  if (a.nodeType === 3 || a.nodeType === 8) {
    // is a text or comment node
    return a.nodeValue === b.nodeValue;
  }
  if (a.nodeName !== b.nodeName) return false;
  if (a.attributes.length !== b.attributes.length) return false;
  for (let i = 0; i < a.attributes.length; i++) {
    const attribName = a.attributes[i].name;
    const aAttribValue = a.getAttribute(attribName);
    const bAttribValue = b.getAttribute(attribName);
    if (attribName === 'style') {
      const aNormalizedStyle = aAttribValue
        ?.replace(/\s+/g, '')
        .replace(/;$/, '');
      const bNormalizedStyle = bAttribValue
        ?.replace(/\s+/g, '')
        .replace(/;$/, '');
      if (aNormalizedStyle !== bNormalizedStyle) return false;
    } else {
      if (aAttribValue !== bAttribValue) return false;
    }
  }
  if (a.childNodes.length !== b.childNodes.length) return false;
  for (let i = 0; i < a.childNodes.length; i++) {
    if (
      !isEqualNodeWithStyleNormalized(
        a.childNodes[i] as HTMLElement,
        b.childNodes[i] as HTMLElement
      )
    ) {
      return false;
    }
  }
  return true;
}

function getBlocks(html: string): IterableIterator<ParagraphForTesting> {
  const document = createDocument();
  setInnerHtml(document.body, html);
  const processor = new MockHTMLProcessorBase();
  return processor.getBlocks(document.body);
}

describe('HTMLProcessor.applyToElement', () => {
  const document = createDocument();
  const wbr = document.createElement('wbr');
  function apply(html: string, separator: string | Node) {
    setInnerHtml(document.body, html);
    const processor = new MockHTMLProcessorBase({
      separator: separator,
      className: 'applied',
    });
    processor.applyToElement(document.body);
    return document.body.innerHTML;
  }

  for (const test of [
    {
      in: '<div>晴れ</div>',
      out: '<div>晴れ</div>',
      browserOnly: false,
    },
    {
      in: '<div>今日は晴れです</div>',
      out: '<div class="applied">今日は|晴れです</div>',
      browserOnly: false,
    },
    {
      in: '<div><span>今日は</span>晴れです</div>',
      out: '<div class="applied"><span>今日は</span>|晴れです</div>',
      browserOnly: false,
    },
    {
      in: '<div><span>今日は晴れ</span>です</div>',
      out: '<div class="applied"><span>今日は|晴れ</span>です</div>',
      browserOnly: false,
    },
    {
      in: '<code>今日は晴れです</code>',
      out: '<code>今日は晴れです</code>',
      browserOnly: false,
    },
    {
      in: '<div>今日は<code>code</code>晴れです</div>',
      out: '<div class="applied">今日は|<code>code</code>晴れです</div>',
      browserOnly: false,
    },
    {
      in: '<div>今日は晴れ、今日は晴れ</div>',
      out: '<div class="applied">今日は|晴れ、|今日は|晴れ</div>',
      browserOnly: false,
    },
    {
      in: '<div>今日は<nobr>晴れ、今日は</nobr>晴れ</div>',
      out: '<div class="applied">今日は|<nobr>晴れ、今日は</nobr>|晴れ</div>',
      browserOnly: true,
    },
    {
      in: '<div>今日は<span style="white-space: nowrap">晴れ、今日は</span>晴れ</div>',
      out: '<div class="applied">今日は|<span style="white-space: nowrap">晴れ、今日は</span>|晴れ</div>',
      browserOnly: true,
    },
  ]) {
    // Test when the separator is an `Element`.
    it(test.in, () => {
      const out = test.out.replace(/\|/g, '<wbr>');
      if (test.browserOnly && !isBrowser) return;
      const result = apply(test.in, wbr);
      const isEqual = isEqualNodeWithStyleNormalized(
        parseFromString(result).body,
        parseFromString(out).body
      );
      if (!isEqual) {
        console.log('actual:', result);
        console.log('expected:', out);
      }
      expect(isEqual).toBe(true);
    });
    // Test when the separator is a `string`.
    it(test.in, () => {
      const out = test.out.replace(/\|/g, '/');
      if (test.browserOnly && !isBrowser) return;
      const result = apply(test.in, '/');
      const isEqual = isEqualNodeWithStyleNormalized(
        parseFromString(result).body,
        parseFromString(out).body
      );
      if (!isEqual) {
        console.log('actual:', result);
        console.log('expected:', out);
      }
      expect(isEqual).toBe(true);
    });
  }
});

describe('HTMLProcessor.applyToElement.separator.node', () => {
  it('should clone separator element deeply', () => {
    const doc = createDocument();
    setInnerHtml(doc.body, '<div>今日は良い天気です</div>');
    const separator = doc.createElement('span');
    separator.style.whiteSpace = 'normal';
    separator.textContent = '\u200B';
    const processor = new MockHTMLProcessorBase({
      separator: separator,
      className: 'applied',
    });
    processor.applyToElement(doc.body);
    const expected =
      '<div class="applied">今日は' +
      '<span style="white-space: normal;">\u200B</span>良い' +
      '<span style="white-space: normal;">\u200B</span>天気です</div>';
    const isEqual = isEqualNodeWithStyleNormalized(
      doc.body,
      parseFromString(expected).body
    );
    if (!isEqual) {
      console.log('actual:', doc.body.innerHTML);
      console.log('expected:', expected);
    }
    expect(isEqual).toBe(true);
  });

  it('should skip element if className is already applied', () => {
    const doc = createDocument();
    setInnerHtml(
      doc.body,
      '<div class="applied">今日は良い天気です</div><div>今日は良い天気です</div>'
    );
    const processor = new MockHTMLProcessorBase({
      separator: '/',
      className: 'applied',
    });
    processor.applyToElement(doc.body);
    const expected =
      '<div class="applied">今日は良い天気です</div>' +
      '<div class="applied">今日は/良い/天気です</div>';
    const isEqual = isEqualNodeWithStyleNormalized(
      doc.body,
      parseFromString(expected).body
    );
    if (!isEqual) {
      console.log('actual:', doc.body.innerHTML);
      console.log('expected:', expected);
    }
    expect(isEqual).toBe(true);
  });
});

describe('HTMLProcessor.getBlocks', () => {
  function getText(html: string): string[] {
    const blocks = getBlocks(html);
    return Array.from(
      (function* (blocks) {
        for (const block of blocks) yield block.text;
      })(blocks)
    );
  }

  it('should collect all text of a simple block', () => {
    expect(getText('<div>123</div>')).toEqual(['123']);
  });

  it('should collect two blocks separately', () => {
    expect(getText('<div>123</div><div>456</div>')).toEqual(['123', '456']);
  });

  it('should break at <br> elements', () => {
    expect(getText('<div>123<br>456</div>')).toEqual(['123', '456']);
  });

  it('should break at <br> elements inside a span', () => {
    expect(getText('<div>1<span>23<br>45</span>6</div>')).toEqual([
      '123',
      '456',
    ]);
  });

  it('should collect inline boxes as part of the block', () => {
    expect(getText('<div>123<span>456</span>789</div>')).toEqual(['123456789']);
  });

  it('should collect nested blocks separately from the parent block', () => {
    expect(getText('<div>123<div>456</div>789</div>')).toEqual([
      '123',
      '456',
      '789',
    ]);
  });

  it('should collect inline-blocks separately from the parent block', () => {
    expect(
      getText('<div>123<div style="display: inline-block">456</div>789</div>')
    ).toEqual(['123', '456', '789']);
    if (isBrowser) {
      expect(
        getText(
          '<div>123<span style="display: inline-block">456</span>789</div>'
        )
      ).toEqual(['123', '456', '789']);
    }
  });

  it('should retain paragraph nodes when collecting getBlocks eagerly across <br>', () => {
    const paragraphs = [...getBlocks('<div>123<br>456</div>')];
    expect(paragraphs.length).toBe(2);
    expect(paragraphs[0]).not.toBe(paragraphs[1]);
    expect(paragraphs.map(p => p.text)).toEqual(['123', '456']);
    expect(paragraphs[0].nodes.length).toBe(1);
    expect(paragraphs[1].nodes.length).toBe(1);
    expect(paragraphs[0].nodes[0].hasBreakOpportunityAfter).toBe(false);
  });

  it('should flush surrounding paragraph across block-level skip elements', () => {
    expect(getText('<div>123<pre>456</pre>789</div>')).toEqual(['123', '789']);
  });

  it('should skip <svg>, <math>, and <select>/<optgroup>/<option> elements', () => {
    expect(getText('<div>123<svg><text>456</text></svg>789</div>')).toEqual([
      '123789',
    ]);
    expect(getText('<div>123<math><mi>x</mi></math>789</div>')).toEqual([
      '123789',
    ]);
    expect(
      getText(
        '<div>123<select><optgroup label="g"><option>456</option></optgroup></select>789</div>'
      )
    ).toEqual(['123789']);
  });

  it('should treat display: none as Skip and display: contents as Inline', () => {
    if (isBrowser) {
      expect(
        getText('<div>123<span style="display: none">456</span>789</div>')
      ).toEqual(['123789']);
      expect(
        getText('<div>123<div style="display: none">456</div>789</div>')
      ).toEqual(['123789']);
      expect(
        getText('<div>123<div style="display: contents">456</div>789</div>')
      ).toEqual(['123456789']);
    } else {
      const origGetComputedStyle = globalThis.getComputedStyle;
      try {
        globalThis.getComputedStyle = ((el: Element) => {
          const styleAttr = el.getAttribute('style') ?? '';
          if (styleAttr.includes('display: none')) {
            return {
              display: 'none',
              whiteSpace: 'normal',
            } as CSSStyleDeclaration;
          }
          if (styleAttr.includes('display: contents')) {
            return {
              display: 'contents',
              whiteSpace: 'normal',
            } as CSSStyleDeclaration;
          }
          return {display: '', whiteSpace: ''} as CSSStyleDeclaration;
        }) as typeof globalThis.getComputedStyle;
        expect(
          getText('<div>123<span style="display: none">456</span>789</div>')
        ).toEqual(['123789']);
        expect(
          getText('<div>123<div style="display: contents">456</div>789</div>')
        ).toEqual(['123456789']);
      } finally {
        globalThis.getComputedStyle = origGetComputedStyle;
      }
    }
  });

  it('should skip textarea elements', () => {
    expect(getText('<textarea>123</textarea>')).toEqual([]);
  });

  it('should skip <rt> and <rp> elements for <ruby>', () => {
    expect(
      getText('before<ruby>b1<rp>(</rp><rt>r1</rt>b2<rt>r2</rt></ruby>after')
    ).toEqual(['beforeb1b2after']);
  });

  it('should use the built-in rules if the `display` property is empty', () => {
    expect(getText('<div>123<span>456</span></div>')).toEqual(['123456']);
    expect(getText('<div>123<div>456</div></div>')).toEqual(['123', '456']);
    expect(getText('<div><h1>123</h1><li>456</li></div>')).toEqual([
      '123',
      '456',
    ]);
  });
});

describe('HTMLProcessor.forcedOpportunities', () => {
  function forcedOpportunities(html: string) {
    const blocks = getBlocks(html);
    return Array.from(
      (function* (blocks) {
        for (const block of blocks) {
          yield {
            indices: block.getForcedOpportunities(),
            after: block.nodes.map(block => block.hasBreakOpportunityAfter),
          };
        }
      })(blocks)
    );
  }

  it('<wbr> should set has_break_opportunity_after', () => {
    expect(forcedOpportunities('123<wbr>456')).toEqual([
      {indices: [3], after: [true, false]},
    ]);
  });
  it('Nested <wbr> should set has_break_opportunity_after', () => {
    expect(forcedOpportunities('123<span><wbr></span>456')).toEqual([
      {indices: [3], after: [true, false]},
    ]);
  });
  it('ZWSP should be in forcedOpportunities', () => {
    expect(forcedOpportunities('123<span>\u200B456</span>')).toEqual([
      {indices: [4], after: [false, false]},
    ]);
  });
  it('ZWSP inside NoBreak elements should be in forcedOpportunities', () => {
    expect(forcedOpportunities('<nobr>123\u200B</nobr>456')).toEqual([
      {indices: [4], after: [false, false]},
    ]);
  });
});

describe('HTMLProcessor.splitNodes', () => {
  class MockNode extends NodeOrTextForTesting {
    constructor(text: string) {
      super(text);
    }

    clear() {
      this.chunks = [];
    }

    override get canSplit(): boolean {
      return true;
    }

    override split() {}
  }
  const node123 = new MockNode('123');
  const node456 = new MockNode('456');

  function split(nodes: MockNode[], boundaries: number[]): string[][] {
    for (const node of nodes) {
      node.clear();
    }
    const processor = new MockHTMLProcessorBase();
    processor.splitNodes(nodes, boundaries);
    const result = nodes.map(node => node.chunks);
    return result;
  }

  it('should not split nodes', () => {
    expect(split([node123], [4])).toEqual([[]]);
  });

  it('should not split single node at the end', () => {
    expect(split([node123], [3, 4])).toEqual([[]]);
  });

  it('should not split two nodes at the end', () => {
    expect(split([node123, node456], [6, 7])).toEqual([[], []]);
  });

  it('should split single node at the middle', () => {
    expect(split([node123], [2, 4])).toEqual([['12', '3']]);
  });

  it('should split single node twice', () => {
    expect(split([node123], [1, 2, 4])).toEqual([['1', '2', '3']]);
  });

  it('should split the first node at the middle', () => {
    expect(split([node123, node456], [2, 7])).toEqual([['12', '3'], []]);
  });

  it('should split the first node twice', () => {
    expect(split([node123, node456], [1, 2, 7])).toEqual([['1', '2', '3'], []]);
  });

  it('should split the second node at the start', () => {
    expect(split([node123, node456], [3, 7])).toEqual([[], ['', '456']]);
  });

  it('should split the second node at the middle', () => {
    expect(split([node123, node456], [5, 7])).toEqual([[], ['45', '6']]);
  });

  it('should split the second node twice', () => {
    expect(split([node123, node456], [4, 5, 7])).toEqual([[], ['4', '5', '6']]);
  });

  it('should split both nodes at the middle', () => {
    expect(split([node123, node456], [2, 5, 7])).toEqual([
      ['12', '3'],
      ['45', '6'],
    ]);
  });

  it('should split both nodes twice', () => {
    expect(split([node123, node456], [1, 2, 4, 5, 7])).toEqual([
      ['1', '2', '3'],
      ['4', '5', '6'],
    ]);
  });

  it('should split at every character', () => {
    expect(split([node123, node456], [1, 2, 3, 4, 5, 7])).toEqual([
      ['1', '2', '3'],
      ['', '4', '5', '6'],
    ]);
  });
});

describe('HTMLProcessingParser.applyToElement', () => {
  const checkEqual = (
    model: {[key: string]: {[key: string]: number}},
    inputHTML: string,
    expectedHTML: string
  ) => {
    const inputDOM = parseFromString(inputHTML);
    const inputDocument = inputDOM.querySelector('p') as unknown as HTMLElement;
    const parser = new HTMLProcessingParser(model);
    parser.applyToElement(inputDocument);
    const expectedDocument = parseFromString(expectedHTML);
    const expectedElement = expectedDocument.querySelector(
      'p'
    ) as unknown as HTMLElement;
    const isEqual = isEqualNodeWithStyleNormalized(
      inputDocument,
      expectedElement
    );
    if (!isEqual) {
      console.log('actual:', inputDocument.outerHTML);
      console.log('expected:', expectedElement.outerHTML);
    }
    expect(isEqual).toBe(true);
  };
  const style = 'word-break: keep-all; overflow-wrap: anywhere;';

  it('should insert ZWSPs where the sentence should break.', () => {
    const inputHTML = '<p>xyzabcabc</p>';
    const expectedHTML = `<p style="${style}">xyz\u200Babc\u200Babc</p>`;
    const model = {
      UW4: {a: 1001}, // means "should separate right before 'a'".
    };
    checkEqual(model, inputHTML, expectedHTML);
  });

  it('should insert ZWSPs even it overlaps with other HTML tags.', () => {
    const inputHTML = '<p>xy<a href="#">zabca</a>bc</p>';
    const expectedHTML = `<p style="${style}">xy<a href="#">z\u200Babc\u200Ba</a>bc</p>`;
    const model = {
      UW4: {a: 1001}, // means "should separate right before 'a'".
    };
    checkEqual(model, inputHTML, expectedHTML);
  });

  it('should not insert ZWSPs to where input has WBR tags already.', () => {
    const inputHTML = '<p>xyz<wbr>abcabc</p>';
    const expectedHTML = `<p style="${style}">xyz<wbr>abc\u200Babc</p>`;
    const model = {
      UW4: {a: 1001}, // means "should separate right before 'a'".
    };
    checkEqual(model, inputHTML, expectedHTML);
  });
  it('should not insert ZWSPs to where input has ZWSPs.', () => {
    const inputHTML = '<p>xyz\u200Babcabc</p>';
    const expectedHTML = `<p style="${style}">xyz\u200babc\u200Babc</p>`;
    const model = {
      UW4: {a: 1001}, // means "should separate right before 'a'".
    };
    checkEqual(model, inputHTML, expectedHTML);
  });
  it('should not insert ZWSPs right before existing ZWSPs.', () => {
    const inputHTML = '<p>xyz\u200Babc</p>';
    const expectedHTML = `<p style="${style}">xyz\u200Babc</p>`;
    checkEqual({UW3: {z: 1001}}, inputHTML, expectedHTML);
    // The output for '今日は天気です。', so applying it again is a no-op.
    const html = '<p>今日は\u200B天気です。</p>';
    checkEqual(jaModel, html, html.replace('<p>', `<p style="${style}">`));
  });
  it('should not insert ZWSPs before or after whitespace.', () => {
    const inputHTML = '<p>xyza\nabca</p>';
    // Separate right before 'a', except after the '\n'.
    let expectedHTML = `<p style="${style}">xyz\u200Ba\nabc\u200Ba</p>`;
    checkEqual({UW4: {a: 1001}}, inputHTML, expectedHTML);
    // Separate right after 'a', except before the '\n'.
    expectedHTML = `<p style="${style}">xyza\na\u200Bbca</p>`;
    checkEqual({UW3: {a: 1001}}, inputHTML, expectedHTML);
    // Keep the style even if all boundaries are next to whitespace.
    expectedHTML = `<p style="${style}">xyz\nabc</p>`;
    checkEqual({UW4: {a: 1001}}, '<p>xyz\nabc</p>', expectedHTML);
    // The HTML from #659.
    const html = '<p>\n  これは\n  <b>テスト</b>\n  です。\n</p>';
    checkEqual(jaModel, html, html.replace('<p>', `<p style="${style}">`));
  });
});

describe('HTMLProcessingParser.translateHTMLString', () => {
  const defaultModel = {
    UW4: {a: 1001}, // means "should separate right before 'a'".
  };
  const checkEqual = (
    model: {[key: string]: {[key: string]: number}},
    inputHTML: string,
    expectedHTML: string
  ) => {
    const parser = new HTMLProcessingParser(model);
    const result = parser.translateHTMLString(inputHTML);
    const resultDocument = parseFromString(result);
    const expectedDocument = parseFromString(expectedHTML);
    const isEqual = isEqualNodeWithStyleNormalized(
      resultDocument.body,
      expectedDocument.body
    );
    if (!isEqual) {
      console.log('actual', result);
      console.log('expected', expectedHTML);
    }
    expect(isEqual).toBe(true);
  };

  it('should output a html string with a SPAN parent with proper style attributes.', () => {
    const inputHTML = 'xyzabcd';
    const expectedHTML = `<span
    style="word-break: keep-all; overflow-wrap: anywhere;">xyz\u200Babcd</span>`;
    checkEqual(defaultModel, inputHTML, expectedHTML);
  });

  it('should not add a SPAN parent if the input already has one single parent.', () => {
    const inputHTML = '<p class="foo" style="color: red">xyzabcd</p>';
    const expectedHTML = `<p class="foo"
       style="color: red; word-break: keep-all; overflow-wrap: anywhere;"
    >xyz\u200Babcd</p>`;
    checkEqual(defaultModel, inputHTML, expectedHTML);
  });

  it('should not add a SPAN parent if the input has one single parent surrounded by whitespace.', () => {
    const inputHTML = '\n  <p class="foo" style="color: red">xyzabcd</p>\n';
    const expectedHTML = `\n  <p class="foo"
       style="color: red; word-break: keep-all; overflow-wrap: anywhere;"
    >xyz\u200Babcd</p>\n`;
    checkEqual(defaultModel, inputHTML, expectedHTML);
  });

  it('should add a SPAN parent if the input has multiple parents.', () => {
    const inputHTML = '<b>xyzabc</b><b>xyzabc</b>';
    const expectedHTML = `<span
    style="word-break: keep-all; overflow-wrap: anywhere;"
    ><b>xyz\u200Babc</b><b>xyz\u200Babc</b></span>`;
    checkEqual(defaultModel, inputHTML, expectedHTML);
  });

  it('should return a blank string if the input is blank.', () => {
    const inputHTML = '';
    const expectedHTML = '';
    checkEqual({}, inputHTML, expectedHTML);
  });

  it('should pass script tags as-is.', () => {
    const inputHTML = 'xyz<script>alert(1);</script>xyzabc';
    const expectedHTML = `<span
    style="word-break: keep-all; overflow-wrap: anywhere;"
    >xyz<script>alert(1);</script>xyz\u200Babc</span>`;
    checkEqual(defaultModel, inputHTML, expectedHTML);
  });

  it('should treat NoBreak tags as unbreakable context and skip Skip tags.', () => {
    const inputHTML = 'xyz<code>abc</code>abc';
    const expectedHTML = `<span
    style="word-break: keep-all; overflow-wrap: anywhere;"
    >xyz\u200B<code>abc</code>\u200Babc</span>`;
    checkEqual(defaultModel, inputHTML, expectedHTML);

    const nestedNoBreakHTML = 'xyz<nobr><b>abca</b></nobr>abc';
    const expectedNestedNoBreakHTML = `<span
    style="word-break: keep-all; overflow-wrap: anywhere;"
    >xyz\u200B<nobr><b>abca</b></nobr>\u200Babc</span>`;
    checkEqual(defaultModel, nestedNoBreakHTML, expectedNestedNoBreakHTML);

    const skipButtonHTML = 'xyz<button>abc</button>abc';
    const expectedSkipButtonHTML = `<span
    style="word-break: keep-all; overflow-wrap: anywhere;"
    >xyz<button>abc</button>\u200Babc</span>`;
    checkEqual(defaultModel, skipButtonHTML, expectedSkipButtonHTML);
  });

  it('should suppress breaks adjacent to html_spec space_chars and ZWSP inside NoBreak.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    const nbspResult = parseFromString(
      parser.translateHTMLString('xyz\u00a0abc', false)
    );
    expect(nbspResult.body.textContent).toBe('xyz\u00a0abc');
    expect(parser.translateHTMLString('xyz\u2007abc', false)).toBe(
      'xyz\u2007abc'
    );
    expect(parser.translateHTMLString('xyz\u202fabc', false)).toBe(
      'xyz\u202fabc'
    );
    expect(parser.translateHTMLString('xyz\u0085abc', false)).toBe(
      'xyz\u0085abc'
    );
    expect(parser.translateHTMLString('<nobr>xyz\u200B</nobr>abc', false)).toBe(
      '<nobr>xyz\u200B</nobr>abc'
    );
  });

  it('should split multiple paragraphs cleanly when separator is an Element.', () => {
    const doc = createDocument();
    setInnerHtml(
      doc.body,
      '<div>xyzabc<br>xyzabc<div>xyzabc</div>xyzabc</div>'
    );
    const wbrSeparator = doc.createElement('wbr');
    const customParser = new HTMLProcessingParser(defaultModel, {
      separator: wbrSeparator,
      className: 'applied',
    });
    customParser.applyToElement(doc.body);
    expect(doc.body.innerHTML).toBe(
      '<div class="applied">xyz<wbr>abc<br>xyz<wbr>abc<div class="applied">xyz<wbr>abc</div>xyz<wbr>abc</div>'
    );
  });

  it('should not ruin attributes of child elements.', () => {
    const inputHTML = 'xyza<a href="#" hidden>bc</a>abc';
    const expectedHTML = `<span
    style="word-break: keep-all; overflow-wrap: anywhere;"
    >xyz\u200Ba<a href="#" hidden>bc</a>\u200Babc</span>`;
    checkEqual(defaultModel, inputHTML, expectedHTML);
  });

  it('should work with emojis.', () => {
    const inputHTML = 'xyza🇯🇵🇵🇹abc';
    const expectedHTML = `<span
    style="word-break: keep-all; overflow-wrap: anywhere;"
    >xyz\u200Ba🇯🇵🇵🇹\u200Babc</span>`;
    checkEqual(defaultModel, inputHTML, expectedHTML);
  });

  it('should output an unwrapped html string when applyStyle=false.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    const inputHTML = 'xyza<a href="http://example.com">bc</a>abc';
    const result = parser.translateHTMLString(inputHTML, false);
    expect(result).toBe(
      'xyz\u200ba<a href="http://example.com">bc</a>\u200babc'
    );
  });

  it('should not wrap in a SPAN when applyStyle=false for text-only inputs.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    const inputHTML = 'xyzabcd';
    const result = parser.translateHTMLString(inputHTML, false);
    expect(result).toBe('xyz\u200Babcd');
  });

  it('should not modify attributes or add style to existing parent when applyStyle=false.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    const inputHTML = '<p class="foo" style="color: red">xyzabcd</p>';
    const result = parser.translateHTMLString(inputHTML, false);
    expect(result).toBe('<p class="foo" style="color: red">xyz\u200Babcd</p>');
  });

  it('should not wrap in a SPAN or apply styles for multi-element inputs when applyStyle=false.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    const inputHTML = '<p>xyzabcd</p><p>xyzabcd</p>';
    const result = parser.translateHTMLString(inputHTML, false);
    expect(result).toBe('<p>xyz\u200Babcd</p><p>xyz\u200Babcd</p>');
  });

  it('should not add bare SPAN or style for whitespace, comments, or single-phrase inputs when applyStyle=true.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    expect(parser.translateHTMLString('   ', true)).toBe('   ');
    expect(parser.translateHTMLString('<!-- note -->', true)).toBe(
      '<!-- note -->'
    );
    expect(parser.translateHTMLString('晴れ', true)).toBe('晴れ');
    expect(parser.translateHTMLString('xyz', true)).toBe('xyz');
    expect(parser.translateHTMLString('xyz<br>', true)).toBe('xyz<br>');
    expect(parser.translateHTMLString('<p>xyz</p>', true)).toBe('<p>xyz</p>');
    expect(parser.translateHTMLString('<p>xyz<br></p>', true)).toBe(
      '<p>xyz<br></p>'
    );
  });

  it('should style each block directly without an outer SPAN for multi-block and nested-block inputs.', () => {
    checkEqual(
      defaultModel,
      '<p>xyzabcd</p><p>xyzabcd</p>',
      '<p style="word-break: keep-all; overflow-wrap: anywhere;">xyz\u200Babcd</p><p style="word-break: keep-all; overflow-wrap: anywhere;">xyz\u200Babcd</p>'
    );
    checkEqual(
      defaultModel,
      '<div><p>xyzabcd</p></div>',
      '<div><p style="word-break: keep-all; overflow-wrap: anywhere;">xyz\u200Babcd</p></div>'
    );
  });

  it('should wrap only segmented top-level inline runs in mixed inline and block inputs.', () => {
    const style = 'word-break: keep-all; overflow-wrap: anywhere;';
    checkEqual(
      defaultModel,
      'xyzabcd<p>xyzabcd</p>xyzabcd',
      `<span style="${style}">xyz\u200Babcd</span><p style="${style}">xyz\u200Babcd</p><span style="${style}">xyz\u200Babcd</span>`
    );
    checkEqual(
      defaultModel,
      'xyz<p>xyzabcd</p>xyzabcd',
      `xyz<p style="${style}">xyz\u200Babcd</p><span style="${style}">xyz\u200Babcd</span>`
    );
    checkEqual(
      defaultModel,
      '<!-- head -->xyzabcd<!-- tail --><p>xyzabcd</p>',
      `<!-- head --><span style="${style}">xyz\u200Babcd</span><!-- tail --><p style="${style}">xyz\u200Babcd</p>`
    );
    checkEqual(
      defaultModel,
      '\n  <b>xyzabcd</b>\n  <p>xyzabcd</p>\n',
      `\n  <span style="${style}"><b>xyz\u200Babcd</b></span>\n  <p style="${style}">xyz\u200Babcd</p>\n`
    );
  });

  it('should retain block style on whitespace-suppressed boundaries (#659) and remain idempotent.', () => {
    const style = 'word-break: keep-all; overflow-wrap: anywhere;';
    checkEqual(
      defaultModel,
      '<p>\n  xyz\n  <b>abc</b>\n</p>',
      `<p style="${style}">\n  xyz\n  <b>abc</b>\n</p>`
    );
    checkEqual(
      defaultModel,
      '<p>xyz<wbr>abcd</p>',
      `<p style="${style}">xyz<wbr>abcd</p>`
    );
    checkEqual(
      defaultModel,
      '<p>xyz\u200Babcd</p>',
      `<p style="${style}">xyz\u200Babcd</p>`
    );

    const parser = new HTMLProcessingParser(defaultModel);
    const blockOnce = parser.translateHTMLString(
      '<p class="foo" style="color: red;">xyzabcd</p>',
      true
    );
    expect(parser.translateHTMLString(blockOnce, true)).toBe(blockOnce);

    const inlineOnce = parser.translateHTMLString('xyzabcd', true);
    expect(parser.translateHTMLString(inlineOnce, true)).toBe(inlineOnce);
  });
});

describe('PARENT_CSS_STYLE', () => {
  it('should define the recommended CSS style declarations.', () => {
    expect(PARENT_CSS_STYLE).toBe(
      'word-break: keep-all; overflow-wrap: anywhere;'
    );
    expect(PARENT_CSS_STYLE_FROM_INDEX).toBe(PARENT_CSS_STYLE);
  });
});

describe('HTMLProcessingParser.applyToElement with DocumentFragment', () => {
  const defaultModel = {
    UW4: {a: 1001},
  };

  it('should support applyToElement with a DocumentFragment containing elements.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    const doc = createDocument();
    const fragment = doc.createDocumentFragment();
    const p = doc.createElement('p');
    p.textContent = 'xyzabcd';
    fragment.appendChild(p);
    parser.applyToElement(fragment);
    expect(fragment.childNodes.length).toBe(1);
    expect(fragment.firstElementChild).toBe(p);
    expect(p.style.wordBreak).toBe('keep-all');
    expect(p.innerHTML).toBe('xyz\u200Babcd');
  });

  it('should handle multiple block elements without wrapping the fragment in a span.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    const doc = createDocument();
    const fragment = doc.createDocumentFragment();
    const p1 = doc.createElement('p');
    p1.textContent = 'xyzabcd';
    const p2 = doc.createElement('p');
    p2.textContent = 'xyzabcd';
    fragment.appendChild(p1);
    fragment.appendChild(p2);
    parser.applyToElement(fragment);
    expect(fragment.childNodes.length).toBe(2);
    expect(fragment.childNodes[0]).toBe(p1);
    expect(fragment.childNodes[1]).toBe(p2);
    expect(p1.style.wordBreak).toBe('keep-all');
    expect(p1.innerHTML).toBe('xyz\u200Babcd');
    expect(p2.style.wordBreak).toBe('keep-all');
    expect(p2.innerHTML).toBe('xyz\u200Babcd');
  });

  it('should wrap top-level text nodes in a span when applied to a DocumentFragment.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    const doc = createDocument();
    const fragment = doc.createDocumentFragment();
    fragment.appendChild(doc.createTextNode('xyzabcd'));
    parser.applyToElement(fragment);
    expect(fragment.childNodes.length).toBe(1);
    const span = fragment.firstElementChild as HTMLElement;
    expect(span.tagName.toLowerCase()).toBe('span');
    expect(span.style.wordBreak).toBe('keep-all');
    expect(span.innerHTML).toBe('xyz\u200Babcd');
  });

  it('should wrap mixed top-level text and elements in a span.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    const doc = createDocument();
    const fragment = doc.createDocumentFragment();
    fragment.appendChild(doc.createTextNode('xyz'));
    const strong = doc.createElement('strong');
    strong.textContent = 'abcd';
    fragment.appendChild(strong);
    parser.applyToElement(fragment);
    expect(fragment.childNodes.length).toBe(1);
    const span = fragment.firstElementChild as HTMLElement;
    expect(span.tagName.toLowerCase()).toBe('span');
    expect(span.style.wordBreak).toBe('keep-all');
    expect(span.innerHTML).toBe('xyz<strong>\u200Babcd</strong>');
  });

  it('should handle an empty DocumentFragment gracefully.', () => {
    const parser = new HTMLProcessingParser(defaultModel);
    const doc = createDocument();
    const fragment = doc.createDocumentFragment();
    parser.applyToElement(fragment);
    expect(fragment.childNodes.length).toBe(0);
  });

  it('should apply className instead of inline style when configured.', () => {
    const parser = new HTMLProcessingParser(defaultModel, {
      className: 'budoux-applied',
    });
    const doc = createDocument();
    const fragment = doc.createDocumentFragment();
    const p = doc.createElement('p');
    p.textContent = 'xyzabcd';
    fragment.appendChild(p);
    parser.applyToElement(fragment);
    expect(p.classList.contains('budoux-applied')).toBe(true);
    expect(p.getAttribute('style')).toBeNull();
    expect(p.innerHTML).toBe('xyz\u200Babcd');
  });

  it('should not re-process elements with className when applyToElement is called twice.', () => {
    const parser = new HTMLProcessingParser(defaultModel, {
      className: 'budoux-applied',
    });
    const doc = createDocument();
    const fragment = doc.createDocumentFragment();
    const p = doc.createElement('p');
    p.textContent = 'xyzabcd';
    fragment.appendChild(p);
    parser.applyToElement(fragment);
    expect(p.innerHTML).toBe('xyz\u200Babcd');

    // Second call should skip already processed elements.
    parser.applyToElement(fragment);
    expect(p.innerHTML).toBe('xyz\u200Babcd');
  });

  it('should skip child element with className while processing unannotated sibling in DocumentFragment.', () => {
    const parser = new HTMLProcessingParser(defaultModel, {
      className: 'budoux-applied',
    });
    const doc = createDocument();
    const fragment = doc.createDocumentFragment();
    const p1 = doc.createElement('p');
    p1.className = 'budoux-applied';
    p1.textContent = 'xyzabcd';
    const p2 = doc.createElement('p');
    p2.textContent = 'xyzabcd';
    fragment.appendChild(p1);
    fragment.appendChild(p2);

    parser.applyToElement(fragment);
    expect(p1.innerHTML).toBe('xyzabcd');
    expect(p2.innerHTML).toBe('xyz\u200Babcd');
  });
});
