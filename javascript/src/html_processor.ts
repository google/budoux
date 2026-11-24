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

import {htmlSpec} from './data/html_spec.js';
import {parseFromString} from './dom.js';
import {Parser} from './parser.js';

const assert = console.assert;

const ZWSP_CODEPOINT = 0x200b; // U+200B ZERO WIDTH SPACE
const ZWSP = String.fromCharCode(ZWSP_CODEPOINT);

// We could use `Node.TEXT_NODE` and `Node.ELEMENT_NODE` in a browser context,
// but we define the same here for Node.js environments.
const NodeType = {
  ELEMENT_NODE: 1,
  TEXT_NODE: 3,
  PROCESSING_INSTRUCTION_NODE: 7,
  COMMENT_NODE: 8,
  DOCUMENT_TYPE_NODE: 10,
  DOCUMENT_FRAGMENT_NODE: 11,
};

const DomAction = {
  Inline: 0, // An inline content, becomes a part of a paragraph.
  Block: 1, // A nested paragraph.
  Skip: 2, // Skip the content. The content before and after are connected.
  Break: 3, // A forced break. The content before and after become paragraphs.
  NoBreak: 4, // The content provides context, but it's not breakable.
  BreakOpportunity: 5, // Force a break opportunity.
} as const;
type DomAction = (typeof DomAction)[keyof typeof DomAction];

/**
 * Determines the action from an element name, derived from the shared
 * `html_spec.json` specification.
 * See also {@link actionForElement}.
 */
const domActions: {[name: string]: DomAction} = {};
for (const tag of htmlSpec.element_actions.skip) {
  domActions[tag] = DomAction.Skip;
}
for (const tag of htmlSpec.element_actions.nobreak) {
  domActions[tag] = DomAction.NoBreak;
}
for (const tag of htmlSpec.element_actions.break) {
  domActions[tag] = DomAction.Break;
}
for (const tag of htmlSpec.element_actions.break_opportunity) {
  domActions[tag] = DomAction.BreakOpportunity;
}

const defaultBlockElements = new Set(htmlSpec.element_actions.block);
const blockSkipElements = new Set(htmlSpec.element_actions.block_skip);
const spaceCodePoints = new Set(
  htmlSpec.space_chars.map(ch => ch.codePointAt(0)!)
);

function isSpace(codePoint: number): boolean {
  return spaceCodePoints.has(codePoint);
}

function codePointBefore(text: string, index: number): number {
  const prev = text.charCodeAt(index - 1);
  if (prev >= 0xdc00 && prev <= 0xdfff && index >= 2) {
    const high = text.charCodeAt(index - 2);
    if (high >= 0xd800 && high <= 0xdbff) {
      return ((high - 0xd800) << 10) + (prev - 0xdc00) + 0x10000;
    }
  }
  return prev;
}

function isAllSpaces(text: string): boolean {
  for (let i = 0; i < text.length; ) {
    const cp = text.codePointAt(i)!;
    if (!isSpace(cp)) return false;
    i += cp > 0xffff ? 2 : 1;
  }
  return true;
}

function isBlockBoundaryElement(element: Element): boolean {
  const tag = element.nodeName.toUpperCase();
  return defaultBlockElements.has(tag) || blockSkipElements.has(tag);
}

function isIgnorableBoundaryNode(node: ChildNode): boolean {
  if (node.nodeType === NodeType.TEXT_NODE) {
    return isAllSpaces(node.nodeValue ?? '');
  }
  return (
    node.nodeType === NodeType.COMMENT_NODE ||
    node.nodeType === NodeType.DOCUMENT_TYPE_NODE ||
    node.nodeType === NodeType.PROCESSING_INSTRUCTION_NODE
  );
}

function hasWrapStyle(element: HTMLElement, className?: string): boolean {
  if (className) {
    return element.classList.contains(className);
  }
  const style = (element.getAttribute('style') ?? '').toLowerCase();
  return style.includes('word-break') && style.includes('overflow-wrap');
}

/**
 * Determine the action for a CSS `display` property value.
 * @param display The value of the CSS `display` property.
 * @return The {@link domActions} for the value.
 */
function actionForDisplay(display: string): DomAction {
  // Handle common cases first.
  if (display === 'inline' || display === 'contents') return DomAction.Inline;
  if (display === 'block') return DomAction.Block;
  if (display === 'none') return DomAction.Skip;

  // Handle Ruby base as in-flow.
  if (display.startsWith('ruby')) {
    if (display === 'ruby-text') return DomAction.Skip;
    return DomAction.Inline;
  }

  // Handle other values including multi-value syntax as blocks.
  // https://drafts.csswg.org/css-display/#the-display-properties
  return DomAction.Block;
}

/**
 * Determine the action for an element or document fragment.
 * @param element An element or document fragment to determine the action for.
 * @return The {@link domActions} for the element.
 */
function actionForElement(element: Element | DocumentFragment): DomAction {
  if (isDocumentFragment(element)) {
    return DomAction.Block;
  }

  const nodeName = element.nodeName.toUpperCase();
  const action = domActions[nodeName];
  if (action !== undefined) return action;

  if (typeof globalThis.getComputedStyle === 'function') {
    const style = globalThis.getComputedStyle(element);
    if (style.display === 'none') return DomAction.Skip;
    switch (style.whiteSpace) {
      case 'nowrap':
      case 'pre':
        return DomAction.NoBreak;
    }

    const display = style.display;
    if (display) return actionForDisplay(display);
    // `display` is an empty string if the element is not connected.
  }

  // Use the built-in rules if the `display` property is empty, or if
  // `getComputedStyle` is missing (e.g., linkedom.)
  return defaultBlockElements.has(nodeName)
    ? DomAction.Block
    : DomAction.Inline;
}

/**
 * Recommended CSS style declarations for parent elements containing BudouX-segmented text.
 */
const WORD_BREAK = 'keep-all';
const OVERFLOW_WRAP = 'anywhere';

export const PARENT_CSS_STYLE = `word-break: ${WORD_BREAK}; overflow-wrap: ${OVERFLOW_WRAP};`;

/**
 * Applies wrapping styles to make linebreak controls work in children.
 * @param element A parent element to apply the styles.
 */
export const applyWrapStyle = (element: HTMLElement) => {
  element.style.wordBreak = WORD_BREAK;
  element.style.overflowWrap = OVERFLOW_WRAP;
};

/**
 * Represents a node in {@link Paragraph}.
 *
 * It wraps a {@link Text} or a {@link string}.
 *
 * A {@link string} provides the context for the parser, but it can't be split.
 */
class NodeOrText {
  nodeOrText: Text | string;
  chunks: string[] = [];
  hasBreakOpportunityAfter = false;

  constructor(nodeOrText: Text | string) {
    this.nodeOrText = nodeOrText;
  }

  private static isString(value: Text | string): value is string {
    return typeof value === 'string';
  }

  get canSplit(): boolean {
    return !NodeOrText.isString(this.nodeOrText);
  }

  get text(): string | null {
    return NodeOrText.isString(this.nodeOrText)
      ? this.nodeOrText
      : this.nodeOrText.nodeValue;
  }

  get length(): number {
    return this.text?.length ?? 0;
  }

  /**
   * Split the {@link Text} in the same way as the {@link chunks}.
   * Joining all {@link chunks} must be equal to {@link text}.
   */
  split(separator: string | Node) {
    const chunks = this.chunks;
    assert(chunks.length === 0 || chunks.join('') === this.text);
    if (chunks.length <= 1) return;
    if (NodeOrText.isString(this.nodeOrText)) return;
    const node = this.nodeOrText;
    if (typeof separator === 'string') {
      // If the `separator` is a string, insert it at each boundary.
      node.nodeValue = chunks.join(separator);
      return;
    }

    // Otherwise create a `Text` node for each chunk, with the separator node
    // between them, and replace the `node` with them.
    const document = node.ownerDocument;
    let nodes = [];
    for (const chunk of chunks) {
      if (chunk) nodes.push(document.createTextNode(chunk));
      // Add a separator between chunks. To simplify the logic, add a separator
      // after each chunk, then remove the last one.
      // To avoid `cloneNode` for the temporary one that is going to be removed,
      // add `null` as a marker, then replace them with `cloneNode` later.
      nodes.push(null);
    }
    nodes.pop();
    nodes = nodes.map(n => (n ? n : separator.cloneNode(true)));
    node.replaceWith(...nodes);
  }
}
export class NodeOrTextForTesting extends NodeOrText {}

function isDocumentFragment(
  node: Element | DocumentFragment
): node is DocumentFragment {
  return node.nodeType === NodeType.DOCUMENT_FRAGMENT_NODE;
}

/**
 * Tracks a contiguous run of non-block top-level child nodes directly under `<body>`.
 */
class TopLevelInlineGroup {
  prevBlockSibling: ChildNode | null;
  nextBlockSibling: ChildNode | null = null;
  needsSpanWrapper = false;

  constructor(prevBlockSibling: ChildNode | null) {
    this.prevBlockSibling = prevBlockSibling;
  }
}

/**
 * Represents a "paragraph", broken by block boundaries or forced breaks.
 *
 * A CSS
 * {@link https://drafts.csswg.org/css2/#inline-formatting inline formatting context}
 * is usually a "paragraph", but it can be broken into multiple paragraphs by
 * forced breaks such as `<br>`.
 */
class Paragraph {
  element: HTMLElement | DocumentFragment;
  topLevelGroup: TopLevelInlineGroup | null;
  nodes: NodeOrText[] = [];

  constructor(
    element: HTMLElement | DocumentFragment,
    topLevelGroup: TopLevelInlineGroup | null = null
  ) {
    this.element = element;
    this.topLevelGroup = topLevelGroup;
  }

  isEmpty(): boolean {
    return this.nodes.length === 0;
  }
  get text(): string {
    return this.nodes.map(node => node.text).join('');
  }

  get lastNode(): NodeOrText | undefined {
    return this.nodes.length ? this.nodes[this.nodes.length - 1] : undefined;
  }
  setHasBreakOpportunityAfter() {
    const lastNode = this.lastNode;
    if (lastNode) lastNode.hasBreakOpportunityAfter = true;
  }

  /**
   * @return Indices of forced break opportunities in the source.
   * They can be created by `<wbr>` tag or `&ZeroWidthSpace;`.
   */
  getForcedOpportunities(): number[] {
    const opportunities: number[] = [];
    let len = 0;
    for (const node of this.nodes) {
      const text = node.text;
      if (text) {
        for (let i = 0; i < text.length; ++i) {
          if (text.charCodeAt(i) === ZWSP_CODEPOINT) {
            opportunities.push(len + i + 1);
          }
        }
      }
      len += node.length;
      if (node.hasBreakOpportunityAfter) {
        opportunities.push(len);
      }
    }
    return opportunities;
  }

  /**
   * @return Filtered {@param boundaries} by excluding
   * {@link getForcedOpportunities} if it's not empty.
   * Otherwise {@param boundaries}.
   */
  excludeForcedOpportunities(boundaries: number[]): number[] {
    const forcedOpportunities = this.getForcedOpportunities();
    if (!forcedOpportunities.length) return boundaries;
    const set = new Set<number>(forcedOpportunities);
    return boundaries.filter(i => !set.has(i));
  }
}
export class ParagraphForTesting extends Paragraph {}

/**
 * Mutable pointer to the active {@link Paragraph} within a block formatting context.
 */
class ParagraphContext {
  element: HTMLElement | DocumentFragment;
  topLevelGroup: TopLevelInlineGroup | null;
  current: Paragraph;

  constructor(
    element: HTMLElement | DocumentFragment,
    topLevelGroup: TopLevelInlineGroup | null = null
  ) {
    this.element = element;
    this.topLevelGroup = topLevelGroup;
    this.current = new Paragraph(element, topLevelGroup);
  }

  *flush(): IterableIterator<Paragraph> {
    if (!this.current.isEmpty()) {
      yield this.current;
      this.current = new Paragraph(this.element, this.topLevelGroup);
    }
  }
}

/**
 * Options for {@link HTMLProcessor}.
 */
export interface HTMLProcessorOptions {
  /**
   * This class name is added to the containing block when the BudouX is applied.
   * The containing block should have following CSS properties to make it work.
   * `{ word-break: keep-all; overflow-wrap: anywhere; }`
   *
   * When falsy, an inline style is set instead.
   */
  className?: string;
  /**
   * The separator to insert at each semantics boundary.
   *
   * When it's a {@link Node}, a clone of the {@link Node} will be inserted.
   *
   * The default value is U+200B ZERO WIDTH SPACE.
   */
  separator?: string | Node;
}

/**
 * Adds HTML processing support to a BudouX {@link Parser}.
 */
export class HTMLProcessor {
  private parser_: Parser;
  /** See {@link HTMLProcessorOptions.className}. */
  className?: string;
  /** See {@link HTMLProcessorOptions.separator}. */
  separator: string | Node = ZWSP;

  /**
   * @param parser A BudouX {@link Parser} to compute semantic line breaks.
   */
  constructor(parser: Parser, options?: HTMLProcessorOptions) {
    this.parser_ = parser;
    if (options !== undefined) {
      if (options.className !== undefined) this.className = options.className;
      if (options.separator !== undefined) this.separator = options.separator;
    }
  }

  /**
   * Checks if the given element has a text node in its children.
   *
   * @param ele An element to be checked.
   * @return Whether the element has a child text node.
   */
  static hasChildTextNode(ele: HTMLElement | DocumentFragment) {
    for (const child of ele.childNodes) {
      if (
        child.nodeType === NodeType.TEXT_NODE &&
        child.nodeValue &&
        !isAllSpaces(child.nodeValue)
      ) {
        return true;
      }
    }
    return false;
  }

  /**
   * Applies markups for semantic line breaks to the given HTML element or document fragment.
   *
   * It breaks descendant nodes into paragraphs,
   * and applies the BudouX to each paragraph.
   * @param element The input element or document fragment.
   */
  applyToElement(element: HTMLElement | DocumentFragment) {
    for (const block of this.getBlocks(element)) {
      assert(!block.isEmpty());
      this.applyToParagraph(block);
    }
  }

  /**
   * Find paragraphs from a given HTML element or document fragment.
   * @param element The root element or document fragment to find paragraphs.
   * @return A list of {@link Paragraph}s.
   */
  *getBlocks(
    element: HTMLElement | DocumentFragment
  ): IterableIterator<Paragraph> {
    yield* this.collectBlocksFromElement(element, null, false);
  }

  private *collectBlocksFromElement(
    element: HTMLElement | DocumentFragment,
    parentContext: ParagraphContext | null,
    inNoBreak: boolean
  ): IterableIterator<Paragraph> {
    assert(
      element.nodeType === NodeType.ELEMENT_NODE ||
        element.nodeType === NodeType.DOCUMENT_FRAGMENT_NODE
    );

    // Skip if it was once applied to this element.
    if (
      !isDocumentFragment(element) &&
      this.className &&
      element.classList.contains(this.className)
    ) {
      if (
        parentContext &&
        (actionForElement(element) === DomAction.Block ||
          blockSkipElements.has(element.nodeName.toUpperCase()))
      ) {
        yield* parentContext.flush();
      }
      return;
    }

    const action = actionForElement(element);
    if (action === DomAction.Skip) {
      if (
        parentContext &&
        !isDocumentFragment(element) &&
        blockSkipElements.has(element.nodeName.toUpperCase())
      ) {
        yield* parentContext.flush();
      }
      return;
    }
    if (action === DomAction.Break) {
      if (parentContext) {
        yield* parentContext.flush();
      }
      assert(!element.firstChild);
      return;
    }
    if (action === DomAction.BreakOpportunity) {
      if (parentContext) {
        parentContext.current.setHasBreakOpportunityAfter();
      }
      return;
    }

    // Determine if this element creates a new inline formatting context, or if
    // this element belongs to the parent inline formatting context.
    assert(
      action === DomAction.Block ||
        action === DomAction.Inline ||
        action === DomAction.NoBreak
    );
    const isNewBlock = !parentContext || action === DomAction.Block;
    if (isNewBlock && parentContext) {
      yield* parentContext.flush();
    }
    const ctx = isNewBlock ? new ParagraphContext(element) : parentContext;
    const childNoBreak = inNoBreak || action === DomAction.NoBreak;

    // Snapshot `childNodes` so DOM mutations by the caller during `yield`
    // (e.g., replacing a `Text` node with chunks and Node separators) never
    // shift iteration over remaining sibling nodes.
    for (const child of Array.from(element.childNodes)) {
      yield* this.collectBlocksFromChildNode(child, ctx, childNoBreak);
    }

    // Apply if this is an inline formatting context.
    if (isNewBlock) {
      yield* ctx.flush();
    }
  }

  private *collectBlocksFromChildNode(
    child: ChildNode,
    ctx: ParagraphContext,
    inNoBreak: boolean
  ): IterableIterator<Paragraph> {
    switch (child.nodeType) {
      case NodeType.ELEMENT_NODE:
        yield* this.collectBlocksFromElement(
          child as HTMLElement,
          ctx,
          inNoBreak
        );
        break;
      case NodeType.TEXT_NODE: {
        const text = child.nodeValue;
        if (!text) break;
        if (inNoBreak) {
          ctx.current.nodes.push(new NodeOrText(text));
        } else {
          ctx.current.nodes.push(new NodeOrText(child as Text));
        }
        break;
      }
    }
  }

  /**
   * Apply the BudouX to the given {@link Paragraph}.
   * @param paragraph The {@link Paragraph} to apply.
   * @param shouldApplyBlockStyle Whether to apply block styles to the paragraph element.
   */
  applyToParagraph(paragraph: Paragraph, shouldApplyBlockStyle = true): void {
    assert(paragraph.nodes.length > 0);
    if (!paragraph.nodes.some(node => node.canSplit)) return;
    const text = paragraph.text;
    // No changes if whitespace-only.
    if (isAllSpaces(text)) return;

    // Compute the phrase boundaries.
    const boundaries = this.parser_.parseBoundaries(text);
    // No changes if single phrase.
    if (boundaries.length <= 0) return;
    // The boundaries should be between 1 and `text.length - 1` in the
    // ascending order.
    assert(boundaries[0] > 0);
    assert(boundaries.every((x, i) => i === 0 || x > boundaries[i - 1]));
    assert(boundaries[boundaries.length - 1] < text.length);

    // Don't insert separators before or after whitespace, as in Python and Java,
    // or adjacent to a ZWSP in the source.
    const adjustedBoundaries = paragraph
      .excludeForcedOpportunities(boundaries)
      .filter(
        i =>
          !isSpace(codePointBefore(text, i)) &&
          !isSpace(text.codePointAt(i)!) &&
          text.charCodeAt(i - 1) !== ZWSP_CODEPOINT &&
          text.charCodeAt(i) !== ZWSP_CODEPOINT
      );

    // Add a sentinel to help iterating.
    adjustedBoundaries.push(text.length + 1);

    this.splitNodes(paragraph.nodes, adjustedBoundaries);
    if (shouldApplyBlockStyle) {
      if (paragraph.topLevelGroup) {
        paragraph.topLevelGroup.needsSpanWrapper = true;
      } else {
        this.applyBlockStyle(paragraph.element);
      }
    }
  }

  /**
   * Split {@link NodeOrText} at the specified boundaries.
   * @param nodes A list of {@link NodeOrText}.
   * @param boundaries A list of indices of the text to split at.
   */
  splitNodes(nodes: NodeOrText[], boundaries: number[]): void {
    assert(boundaries.length > 0);
    assert(boundaries.every((x, i) => i === 0 || x > boundaries[i - 1]));
    const textLen = nodes.reduce((sum, node) => sum + node.length, 0);
    // The last boundary must be a sentinel.
    assert(boundaries[boundaries.length - 1] > textLen);

    // Distribute `boundaries` to `node.chunks`.
    let boundary_index = 0;
    let boundary = boundaries[0];
    assert(boundary > 0);
    let nodeStart = 0; // the start index of the `nodeText` in the whole text.
    let lastNode: NodeOrText | null = null;
    for (const node of nodes) {
      assert(boundary >= nodeStart);
      assert(node.chunks.length === 0);
      const nodeText = node.text;
      if (!nodeText) continue;
      const nodeLength = nodeText.length;
      const nodeEnd = nodeStart + nodeLength;
      assert(!lastNode || lastNode.canSplit);
      if (!node.canSplit) {
        // If there's a boundary between nodes and `lastNode.canSplit`, add a
        // boundary to the end of the `lastNode`.
        if (lastNode && boundary === nodeStart) {
          if (lastNode.chunks.length === 0)
            lastNode.chunks.push(lastNode.text ?? '');
          lastNode.chunks.push('');
        }
        while (boundary < nodeEnd) {
          boundary = boundaries[++boundary_index];
        }
        lastNode = null;
        nodeStart = nodeEnd;
        continue;
      }

      // Check if the next boundary is in this `node`.
      lastNode = node;
      if (boundary >= nodeEnd) {
        nodeStart = nodeEnd;
        continue;
      }

      // Compute the boundary indices in the `node`.
      const chunks = node.chunks;
      let chunkStartInNode = 0;
      while (boundary < nodeEnd) {
        const boundaryInNode = boundary - nodeStart;
        assert(boundaryInNode >= chunkStartInNode);
        chunks.push(nodeText.slice(chunkStartInNode, boundaryInNode));
        chunkStartInNode = boundaryInNode;
        boundary = boundaries[++boundary_index];
      }
      // Add the rest of the `nodeText`.
      assert(chunkStartInNode < nodeLength);
      chunks.push(nodeText.slice(chunkStartInNode));

      nodeStart = nodeEnd;
    }
    // Check if all nodes and boundaries are consumed.
    assert(nodeStart === textLen);
    assert(boundary_index < boundaries.length);
    assert(boundaries[boundary_index] >= textLen);

    // `node.chunks` are finalized. Split them.
    for (const node of nodes) {
      node.split(this.separator);
    }
  }

  /**
   * Applies the block style to the given element or document fragment.
   * @param element The element or document fragment to apply the block style.
   */
  applyBlockStyle(element: HTMLElement | DocumentFragment): void {
    if (isDocumentFragment(element)) {
      if (HTMLProcessor.hasChildTextNode(element)) {
        const doc = element.ownerDocument;
        if (doc) {
          const wrapper = doc.createElement('span') as unknown as HTMLElement;
          wrapper.append(...Array.from(element.childNodes));
          element.append(wrapper);
          this.applyBlockStyle(wrapper);
        }
      }
      return;
    }
    if (this.className) {
      element.classList.add(this.className);
      return;
    }
    applyWrapStyle(element);
  }

  /**
   * Segments `doc.body` in place and optionally applies HTML5-compliant
   * adaptive wrapping/block styling.
   * @param doc The parsed HTML document.
   * @param applyStyle Whether to apply block styles and wrap top-level inline runs.
   */
  translateDocumentBody(doc: Document, applyStyle: boolean): void {
    const body = doc.body;
    if (!applyStyle) {
      for (const block of this.getBlocks(body)) {
        assert(!block.isEmpty());
        this.applyToParagraph(block, false);
      }
      return;
    }

    const topLevelGroups: TopLevelInlineGroup[] = [];
    let activeGroup: TopLevelInlineGroup | null = null;
    let inlineContext: ParagraphContext | null = null;
    let lastBlockSibling: ChildNode | null = null;

    for (const child of Array.from(body.childNodes)) {
      if (
        child.nodeType === NodeType.ELEMENT_NODE &&
        isBlockBoundaryElement(child as Element)
      ) {
        if (inlineContext && activeGroup) {
          for (const block of inlineContext.flush()) {
            this.applyToParagraph(block, true);
          }
          activeGroup.nextBlockSibling = child;
          inlineContext = null;
          activeGroup = null;
        }
        lastBlockSibling = child;
        for (const block of this.collectBlocksFromElement(
          child as HTMLElement,
          null,
          false
        )) {
          this.applyToParagraph(block, true);
        }
      } else {
        if (!activeGroup || !inlineContext) {
          activeGroup = new TopLevelInlineGroup(lastBlockSibling);
          topLevelGroups.push(activeGroup);
          inlineContext = new ParagraphContext(body, activeGroup);
        }
        for (const block of this.collectBlocksFromChildNode(
          child,
          inlineContext,
          false
        )) {
          this.applyToParagraph(block, true);
        }
      }
    }

    if (inlineContext) {
      for (const block of inlineContext.flush()) {
        this.applyToParagraph(block, true);
      }
    }

    for (const group of topLevelGroups) {
      if (group.needsSpanWrapper) {
        this.wrapTopLevelInlineGroup(doc, body, group);
      }
    }
  }

  private wrapTopLevelInlineGroup(
    doc: Document,
    body: HTMLElement,
    group: TopLevelInlineGroup
  ): void {
    const groupNodes: ChildNode[] = [];
    let collecting = group.prevBlockSibling === null;
    for (const child of Array.from(body.childNodes)) {
      if (!collecting) {
        if (child === group.prevBlockSibling) {
          collecting = true;
        }
        continue;
      }
      if (child === group.nextBlockSibling) {
        break;
      }
      groupNodes.push(child);
    }
    if (groupNodes.length === 0) return;

    let start = 0;
    let end = groupNodes.length - 1;
    while (start <= end && isIgnorableBoundaryNode(groupNodes[start])) {
      start++;
    }
    while (end >= start && isIgnorableBoundaryNode(groupNodes[end])) {
      end--;
    }
    if (start > end) return;

    if (start === end && groupNodes[start].nodeType === NodeType.ELEMENT_NODE) {
      const singleElement = groupNodes[start] as HTMLElement;
      if (
        singleElement.nodeName.toUpperCase() === 'SPAN' &&
        hasWrapStyle(singleElement, this.className)
      ) {
        return;
      }
    }

    const wrapper = doc.createElement('span') as unknown as HTMLElement;
    this.applyBlockStyle(wrapper);
    body.insertBefore(wrapper, groupNodes[start]);
    for (let i = start; i <= end; i++) {
      wrapper.appendChild(groupNodes[i]);
    }
  }
}

/**
 * BudouX {@link Parser} with HTML processing support.
 */
export class HTMLProcessingParser extends Parser {
  htmlProcessor: HTMLProcessor;

  constructor(
    model: {[key: string]: {[key: string]: number}},
    htmlProcessorOptions: HTMLProcessorOptions = {
      separator: ZWSP,
    }
  ) {
    super(model);
    this.htmlProcessor = new HTMLProcessor(this, htmlProcessorOptions);
  }

  /**
   * Applies markups for semantic line breaks to the given HTML element or document fragment.
   * @param parentElement The input element or document fragment.
   */
  applyToElement(parentElement: HTMLElement | DocumentFragment) {
    this.htmlProcessor.applyToElement(parentElement);
  }

  /**
   * Translates the given HTML string to another HTML string with markups
   * for semantic line breaks.
   *
   * When `applyStyle` is `true` (default), block styles (or class name) are
   * applied directly to segmented block elements, and contiguous top-level
   * inline runs are wrapped in a styled `<span>` element when segmented.
   * When `applyStyle` is `false`, the HTML string is segmented without wrapping
   * in a `<span>` or applying block styles.
   *
   * @param html An input html string.
   * @param applyStyle Whether to apply block styles onto segmented blocks and
   * wrap top-level inline runs in a `<span>` element. Defaults to true.
   * @return The translated HTML string.
   */
  translateHTMLString(html: string, applyStyle = true) {
    if (html === '') return html;
    const doc = parseFromString(html);
    this.htmlProcessor.translateDocumentBody(doc, applyStyle);
    return doc.body.innerHTML;
  }
}
