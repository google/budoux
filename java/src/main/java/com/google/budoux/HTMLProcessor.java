/*
 * Copyright 2023 Google LLC
 *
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

package com.google.budoux;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import org.jsoup.Jsoup;
import org.jsoup.nodes.CDataNode;
import org.jsoup.nodes.Comment;
import org.jsoup.nodes.Document;
import org.jsoup.nodes.DocumentType;
import org.jsoup.nodes.Element;
import org.jsoup.nodes.Node;
import org.jsoup.nodes.TextNode;
import org.jsoup.nodes.XmlDeclaration;

/**
 * Processes HTML inputs into semantic line-broken HTML using Jsoup's DOM tree.
 *
 * <p>HTML elements are classified via {@link HtmlSpec} into block, inline, skip, no-break, forced
 * break, and break-opportunity actions, segmented per paragraph, and serialized back via Jsoup
 * without manual tag concatenation.
 */
final class HTMLProcessor {
  static final String STYLE = "word-break: keep-all; overflow-wrap: anywhere;";

  private static final char ZWSP = '\u200b';

  private enum DomAction {
    INLINE,
    BLOCK,
    SKIP,
    NO_BREAK,
    BREAK,
    BREAK_OPPORTUNITY
  }

  private HTMLProcessor() {}

  private static DomAction actionForElement(Element element) {
    String tag = element.normalName().toUpperCase(Locale.ENGLISH);
    HtmlSpec spec = HtmlSpec.INSTANCE;
    if (spec.skipNodes.contains(tag)) {
      return DomAction.SKIP;
    }
    if (spec.noBreakNodes.contains(tag)) {
      return DomAction.NO_BREAK;
    }
    if (spec.breakNodes.contains(tag)) {
      return DomAction.BREAK;
    }
    if (spec.breakOpportunityNodes.contains(tag)) {
      return DomAction.BREAK_OPPORTUNITY;
    }
    if (spec.blockNodes.contains(tag)) {
      return DomAction.BLOCK;
    }
    return DomAction.INLINE;
  }

  private static boolean isBlockBoundaryElement(Element element) {
    String tag = element.normalName().toUpperCase(Locale.ENGLISH);
    return HtmlSpec.INSTANCE.blockNodes.contains(tag)
        || HtmlSpec.INSTANCE.blockSkipNodes.contains(tag);
  }

  private static boolean isSpace(int codePoint) {
    return HtmlSpec.INSTANCE.spaceCodePoints.contains(codePoint);
  }

  private static boolean isAllSpaces(String text) {
    for (int offset = 0; offset < text.length(); ) {
      int cp = text.codePointAt(offset);
      if (!isSpace(cp)) {
        return false;
      }
      offset += Character.charCount(cp);
    }
    return true;
  }

  /**
   * Wraps either a mutable {@link TextNode} (`canSplit == true`) or an unbreakable context string
   * (`canSplit == false`, used for {@code NO_BREAK} elements such as {@code <nobr>} and {@code
   * <code>}).
   */
  private static final class NodeOrText {
    final TextNode textNode;
    final String unbreakableText;
    final List<String> chunks = new ArrayList<>();
    boolean hasBreakOpportunityAfter = false;

    NodeOrText(TextNode textNode) {
      this.textNode = textNode;
      this.unbreakableText = null;
    }

    NodeOrText(String unbreakableText) {
      this.textNode = null;
      this.unbreakableText = unbreakableText;
    }

    boolean canSplit() {
      return textNode != null;
    }

    String text() {
      return textNode != null ? textNode.getWholeText() : unbreakableText;
    }

    void split(String textSeparator, List<Node> nodeSeparatorPrototype) {
      if (!canSplit() || chunks.size() <= 1) {
        return;
      }
      if (nodeSeparatorPrototype.isEmpty()) {
        textNode.text(String.join(textSeparator, chunks));
        return;
      }
      for (int i = 0; i < chunks.size(); i++) {
        String chunk = chunks.get(i);
        if (!chunk.isEmpty()) {
          textNode.before(new TextNode(chunk));
        }
        if (i < chunks.size() - 1) {
          for (Node sepNode : nodeSeparatorPrototype) {
            textNode.before(sepNode.clone());
          }
        }
      }
      textNode.remove();
    }
  }

  /** Tracks a contiguous run of non-block top-level child nodes directly under {@code <body>}. */
  private static final class TopLevelInlineGroup {
    final Node prevBlockSibling;
    Node nextBlockSibling;
    boolean needsSpanWrapper = false;

    TopLevelInlineGroup(Node prevBlockSibling) {
      this.prevBlockSibling = prevBlockSibling;
    }
  }

  /** Represents an inline formatting unit (paragraph) collected for phrase segmentation. */
  private static final class Paragraph {
    final Element blockElement;
    final TopLevelInlineGroup topLevelGroup;
    final List<NodeOrText> nodes = new ArrayList<>();

    Paragraph(Element blockElement, TopLevelInlineGroup topLevelGroup) {
      this.blockElement = blockElement;
      this.topLevelGroup = topLevelGroup;
    }

    boolean isEmpty() {
      return nodes.isEmpty();
    }

    boolean hasSplittableNode() {
      for (NodeOrText node : nodes) {
        if (node.canSplit()) {
          return true;
        }
      }
      return false;
    }

    String text() {
      StringBuilder sb = new StringBuilder();
      for (NodeOrText node : nodes) {
        String t = node.text();
        if (t != null) {
          sb.append(t);
        }
      }
      return sb.toString();
    }

    void markBreakOpportunityAfterLastNode() {
      if (!nodes.isEmpty()) {
        nodes.get(nodes.size() - 1).hasBreakOpportunityAfter = true;
      }
    }

    Set<Integer> getForcedOpportunities() {
      Set<Integer> opportunities = new HashSet<>();
      int offset = 0;
      for (NodeOrText node : nodes) {
        String t = node.text();
        if (t != null) {
          for (int i = 0; i < t.length(); i++) {
            if (t.charAt(i) == ZWSP) {
              opportunities.add(offset + i);
              opportunities.add(offset + i + 1);
            }
          }
          offset += t.length();
        }
        if (node.hasBreakOpportunityAfter) {
          opportunities.add(offset);
        }
      }
      return opportunities;
    }
  }

  /** Mutable pointer to the active {@link Paragraph} within a block formatting context. */
  private static final class ParagraphContext {
    final Element blockElement;
    final TopLevelInlineGroup topLevelGroup;
    Paragraph current;

    ParagraphContext(Element blockElement, TopLevelInlineGroup topLevelGroup) {
      this.blockElement = blockElement;
      this.topLevelGroup = topLevelGroup;
      this.current = new Paragraph(blockElement, topLevelGroup);
    }

    void flushInto(List<Paragraph> out) {
      if (!current.isEmpty()) {
        out.add(current);
        current = new Paragraph(blockElement, topLevelGroup);
      }
    }
  }

  /**
   * Translates an HTML fragment string with semantic line-break separators and optional block
   * styling.
   *
   * @param parser the BudouX {@link Parser} instance.
   * @param html the input HTML string.
   * @param separator the separator string (plain text such as {@code "\u200b"} or HTML markup such
   *     as {@code "<wbr>"}).
   * @param applyStyle whether to apply wrapping CSS styles (directly onto block elements or via
   *     {@code <span>} around top-level inline runs).
   * @return the processed HTML string.
   */
  static String translate(Parser parser, String html, String separator, boolean applyStyle) {
    if (html.isEmpty()) {
      return "";
    }
    Document doc = Jsoup.parseBodyFragment(html);
    doc.outputSettings().prettyPrint(false).charset(StandardCharsets.UTF_8);

    Element body = doc.body();
    List<Paragraph> paragraphs = new ArrayList<>();
    List<TopLevelInlineGroup> topLevelGroups = new ArrayList<>();
    collectFromBody(body, paragraphs, topLevelGroups);

    List<Node> nodeSeparatorPrototype = parseSeparatorIfElement(separator, body);
    for (Paragraph paragraph : paragraphs) {
      applyToParagraph(parser, paragraph, separator, nodeSeparatorPrototype, applyStyle);
    }

    if (applyStyle) {
      for (TopLevelInlineGroup group : topLevelGroups) {
        if (group.needsSpanWrapper) {
          wrapTopLevelInlineGroup(doc, body, group);
        }
      }
    }

    return body.html();
  }

  private static List<Node> parseSeparatorIfElement(String separator, Element context) {
    if (separator.indexOf('<') < 0) {
      return Collections.emptyList();
    }
    List<Node> parsed = org.jsoup.parser.Parser.parseFragment(separator, context, "");
    for (Node node : parsed) {
      if (node instanceof Element) {
        return parsed;
      }
    }
    return Collections.emptyList();
  }

  private static void collectFromBody(
      Element body, List<Paragraph> outParagraphs, List<TopLevelInlineGroup> outGroups) {
    TopLevelInlineGroup activeGroup = null;
    ParagraphContext inlineContext = null;
    Node lastBlockSibling = null;

    for (Node child : body.childNodes()) {
      if (child instanceof Element && isBlockBoundaryElement((Element) child)) {
        if (inlineContext != null) {
          inlineContext.flushInto(outParagraphs);
          activeGroup.nextBlockSibling = child;
          inlineContext = null;
          activeGroup = null;
        }
        lastBlockSibling = child;
        collectFromElement((Element) child, null, false, outParagraphs);
      } else {
        if (activeGroup == null) {
          activeGroup = new TopLevelInlineGroup(lastBlockSibling);
          outGroups.add(activeGroup);
          inlineContext = new ParagraphContext(null, activeGroup);
        }
        collectFromChildNode(child, inlineContext, false, outParagraphs);
      }
    }
    if (inlineContext != null) {
      inlineContext.flushInto(outParagraphs);
    }
  }

  private static void collectFromElement(
      Element element,
      ParagraphContext parentContext,
      boolean inNoBreak,
      List<Paragraph> outParagraphs) {
    DomAction action = actionForElement(element);
    if (action == DomAction.SKIP) {
      if (parentContext != null
          && HtmlSpec.INSTANCE.blockSkipNodes.contains(
              element.normalName().toUpperCase(Locale.ENGLISH))) {
        parentContext.flushInto(outParagraphs);
      }
      return;
    }
    if (action == DomAction.BREAK) {
      if (parentContext != null && !parentContext.current.isEmpty()) {
        parentContext.flushInto(outParagraphs);
      }
      return;
    }
    if (action == DomAction.BREAK_OPPORTUNITY) {
      if (parentContext != null) {
        parentContext.current.markBreakOpportunityAfterLastNode();
      }
      return;
    }

    boolean isNewBlock = parentContext == null || action == DomAction.BLOCK;
    if (isNewBlock && parentContext != null) {
      parentContext.flushInto(outParagraphs);
    }

    ParagraphContext ctx = isNewBlock ? new ParagraphContext(element, null) : parentContext;
    boolean childNoBreak = inNoBreak || action == DomAction.NO_BREAK;

    for (Node child : element.childNodes()) {
      collectFromChildNode(child, ctx, childNoBreak, outParagraphs);
    }

    if (isNewBlock) {
      ctx.flushInto(outParagraphs);
    }
  }

  private static void collectFromChildNode(
      Node child, ParagraphContext ctx, boolean inNoBreak, List<Paragraph> outParagraphs) {
    if (child instanceof Element) {
      collectFromElement((Element) child, ctx, inNoBreak, outParagraphs);
    } else if (child instanceof TextNode && !(child instanceof CDataNode)) {
      TextNode textNode = (TextNode) child;
      String wholeText = textNode.getWholeText();
      if (wholeText.isEmpty()) {
        return;
      }
      if (inNoBreak) {
        ctx.current.nodes.add(new NodeOrText(wholeText));
      } else {
        ctx.current.nodes.add(new NodeOrText(textNode));
      }
    }
  }

  private static void applyToParagraph(
      Parser parser,
      Paragraph paragraph,
      String separator,
      List<Node> nodeSeparatorPrototype,
      boolean shouldApplyBlockStyle) {
    if (!paragraph.hasSplittableNode()) {
      return;
    }
    String text = paragraph.text();
    if (text.isEmpty() || isAllSpaces(text)) {
      return;
    }

    int[] boundaries = parser.parseBoundaries(text);
    if (boundaries.length == 0) {
      return;
    }
    Set<Integer> forcedOpportunities = paragraph.getForcedOpportunities();

    List<Integer> adjustedBoundaries = new ArrayList<>(boundaries.length + 1);
    for (int boundary : boundaries) {
      if (boundary <= 0 || boundary >= text.length()) {
        continue;
      }
      if (forcedOpportunities.contains(boundary)) {
        continue;
      }
      int cpBefore = Character.codePointBefore(text, boundary);
      int cpAt = Character.codePointAt(text, boundary);
      if (isSpace(cpBefore) || isSpace(cpAt)) {
        continue;
      }
      adjustedBoundaries.add(boundary);
    }

    if (!adjustedBoundaries.isEmpty()) {
      adjustedBoundaries.add(text.length() + 1);
      splitNodes(paragraph.nodes, adjustedBoundaries, separator, nodeSeparatorPrototype);
    }

    if (shouldApplyBlockStyle) {
      if (paragraph.topLevelGroup != null) {
        paragraph.topLevelGroup.needsSpanWrapper = true;
      } else if (paragraph.blockElement != null) {
        mergeStyle(paragraph.blockElement);
      }
    }
  }

  private static void splitNodes(
      List<NodeOrText> nodes,
      List<Integer> boundaries,
      String textSeparator,
      List<Node> nodeSeparatorPrototype) {
    int boundaryIndex = 0;
    int boundary = boundaries.get(0);
    int nodeStart = 0;
    NodeOrText lastSplittableNode = null;

    for (NodeOrText node : nodes) {
      String nodeText = node.text();
      if (nodeText == null || nodeText.isEmpty()) {
        continue;
      }
      int nodeLength = nodeText.length();
      int nodeEnd = nodeStart + nodeLength;

      if (!node.canSplit()) {
        if (lastSplittableNode != null && boundary == nodeStart) {
          if (lastSplittableNode.chunks.isEmpty()) {
            lastSplittableNode.chunks.add(lastSplittableNode.text());
          }
          lastSplittableNode.chunks.add("");
        }
        while (boundary < nodeEnd) {
          boundary = boundaries.get(++boundaryIndex);
        }
        lastSplittableNode = null;
        nodeStart = nodeEnd;
        continue;
      }

      lastSplittableNode = node;
      if (boundary >= nodeEnd) {
        nodeStart = nodeEnd;
        continue;
      }

      int chunkStartInNode = 0;
      while (boundary < nodeEnd) {
        int boundaryInNode = boundary - nodeStart;
        node.chunks.add(nodeText.substring(chunkStartInNode, boundaryInNode));
        chunkStartInNode = boundaryInNode;
        boundary = boundaries.get(++boundaryIndex);
      }
      node.chunks.add(nodeText.substring(chunkStartInNode));
      nodeStart = nodeEnd;
    }

    for (NodeOrText node : nodes) {
      node.split(textSeparator, nodeSeparatorPrototype);
    }
  }

  private static boolean hasWrapStyle(String style) {
    String lower = style.toLowerCase(Locale.ENGLISH);
    return lower.contains("word-break") && lower.contains("overflow-wrap");
  }

  private static void mergeStyle(Element element) {
    String existing = element.attr("style").trim();
    if (existing.isEmpty()) {
      element.attr("style", STYLE);
      return;
    }
    if (hasWrapStyle(existing)) {
      return;
    }
    String delimiter = existing.endsWith(";") ? " " : "; ";
    element.attr("style", existing + delimiter + STYLE);
  }

  private static void wrapTopLevelInlineGroup(
      Document doc, Element body, TopLevelInlineGroup group) {
    List<Node> groupNodes = new ArrayList<>();
    boolean collecting = group.prevBlockSibling == null;
    for (Node child : body.childNodes()) {
      if (!collecting) {
        if (child == group.prevBlockSibling) {
          collecting = true;
        }
        continue;
      }
      if (child == group.nextBlockSibling) {
        break;
      }
      groupNodes.add(child);
    }
    if (groupNodes.isEmpty()) {
      return;
    }
    int start = 0;
    int end = groupNodes.size() - 1;
    while (start <= end && isIgnorableBoundaryNode(groupNodes.get(start))) {
      start++;
    }
    while (end >= start && isIgnorableBoundaryNode(groupNodes.get(end))) {
      end--;
    }
    if (start > end) {
      return;
    }
    if (start == end && groupNodes.get(start) instanceof Element) {
      Element singleElement = (Element) groupNodes.get(start);
      if (singleElement.normalName().equals("span") && hasWrapStyle(singleElement.attr("style"))) {
        return;
      }
    }
    Element wrapper = doc.createElement("span");
    wrapper.attr("style", STYLE);
    groupNodes.get(start).before(wrapper);
    for (int i = start; i <= end; i++) {
      wrapper.appendChild(groupNodes.get(i));
    }
  }

  private static boolean isIgnorableBoundaryNode(Node node) {
    if (node instanceof TextNode && !(node instanceof CDataNode)) {
      return isAllSpaces(((TextNode) node).getWholeText());
    }
    return node instanceof Comment
        || node instanceof DocumentType
        || node instanceof XmlDeclaration;
  }
}
