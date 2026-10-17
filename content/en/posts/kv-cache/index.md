---
title: "The KV Cache: Why a Token's Key and Value Live Forever"
summary: "Because of the causal mask, a token's key and value never change once computed, so the model stores them and reuses them for the rest of generation. This post builds that argument from self-attention up, then works out what the cache costs in memory at long context."
categories: ["Post", "Blog"]
tags: ["llm", "inference", "kv-cache", "self-attention", "transformer"]
date: 2026-10-05
draft: false
---

{{< katex >}}

A transformer generates text by processing the tokens it has already seen, over and over. Without optimization, it would recompute the same attention key and value vectors at every step, and the wasted work grows with the sequence.

The KV cache stores those vectors so they can be reused. Because of the causal mask, a token's key and value depend only on the tokens up to and including itself, so once computed they never change. The model reads them back at every later step instead of recomputing them. This post covers what the cache stores, how it grows, and how much memory it takes, which is what makes long-context generation expensive.

## Generation is a loop

A language model produces text one token at a time. Each step takes the whole sequence so far, predicts the next token, appends it, and runs again. The model's own output becomes part of its next input. This is called autoregressive generation.

{{< simulation title="Autoregressive generation: each step reads the full sequence and adds one token" >}}
<svg class="dg" viewBox="0 0 760 286" role="img" aria-label="Three generation steps. Each step feeds the sequence so far into the transformer, which predicts one token that is appended for the next step." xmlns="http://www.w3.org/2000/svg">
<defs>
<marker id="a1" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="ah" d="M 0 0 L 10 5 L 0 10 z"/></marker>
<marker id="a1n" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="ah-new" d="M 0 0 L 10 5 L 0 10 z"/></marker>
</defs>
<text x="240" y="26" class="t-muted" font-size="12" font-weight="700" text-anchor="middle">sequence so far (input)</text>
<text x="510" y="26" class="t-muted" font-size="12" font-weight="700" text-anchor="middle">model</text>
<text x="652" y="26" class="t-muted" font-size="12" font-weight="700" text-anchor="middle">next token</text>
<text x="20" y="67" font-size="12" font-weight="700">step 1</text>
<rect x="80" y="44" width="56" height="36" rx="6" class="b-tok" stroke-width="1.5"/><text x="108" y="66.5" font-size="13" font-weight="600" text-anchor="middle">The</text>
<rect x="144" y="44" width="56" height="36" rx="6" class="b-tok" stroke-width="1.5"/><text x="172" y="66.5" font-size="13" font-weight="600" text-anchor="middle">cat</text>
<rect x="208" y="44" width="56" height="36" rx="6" class="b-tok" stroke-width="1.5"/><text x="236" y="66.5" font-size="13" font-weight="600" text-anchor="middle">sat</text>
<line x1="404" y1="62" x2="448" y2="62" class="l" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="450" y="44" width="120" height="36" rx="6" class="b-op" stroke-width="1.5"/><text x="510" y="66.5" font-size="13" font-weight="600" text-anchor="middle">Transformer</text>
<line x1="570" y1="62" x2="618" y2="62" class="l" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="620" y="44" width="64" height="36" rx="6" class="b-new" stroke-width="2"/><text x="652" y="66.5" class="t-new" font-size="13" font-weight="700" text-anchor="middle">on</text>
<path d="M 652 80 C 652 104, 300 92, 300 114" class="l-new" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#a1n)"/>
<text x="20" y="139" font-size="12" font-weight="700">step 2</text>
<rect x="80" y="116" width="56" height="36" rx="6" class="b-tok" stroke-width="1.5"/><text x="108" y="138.6" font-size="13" font-weight="600" text-anchor="middle">The</text>
<rect x="144" y="116" width="56" height="36" rx="6" class="b-tok" stroke-width="1.5"/><text x="172" y="138.6" font-size="13" font-weight="600" text-anchor="middle">cat</text>
<rect x="208" y="116" width="56" height="36" rx="6" class="b-tok" stroke-width="1.5"/><text x="236" y="138.6" font-size="13" font-weight="600" text-anchor="middle">sat</text>
<rect x="272" y="116" width="56" height="36" rx="6" class="b-new" stroke-width="2"/><text x="300" y="138.6" class="t-new" font-size="13" font-weight="700" text-anchor="middle">on</text>
<line x1="404" y1="134" x2="448" y2="134" class="l" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="450" y="116" width="120" height="36" rx="6" class="b-op" stroke-width="1.5"/><text x="510" y="138.6" font-size="13" font-weight="600" text-anchor="middle">Transformer</text>
<line x1="570" y1="134" x2="618" y2="134" class="l" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="620" y="116" width="64" height="36" rx="6" class="b-new" stroke-width="2"/><text x="652" y="138.6" class="t-new" font-size="13" font-weight="700" text-anchor="middle">the</text>
<path d="M 652 152 C 652 176, 364 164, 364 186" class="l-new" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#a1n)"/>
<text x="20" y="211" font-size="12" font-weight="700">step 3</text>
<rect x="80" y="188" width="56" height="36" rx="6" class="b-tok" stroke-width="1.5"/><text x="108" y="210.6" font-size="13" font-weight="600" text-anchor="middle">The</text>
<rect x="144" y="188" width="56" height="36" rx="6" class="b-tok" stroke-width="1.5"/><text x="172" y="210.6" font-size="13" font-weight="600" text-anchor="middle">cat</text>
<rect x="208" y="188" width="56" height="36" rx="6" class="b-tok" stroke-width="1.5"/><text x="236" y="210.6" font-size="13" font-weight="600" text-anchor="middle">sat</text>
<rect x="272" y="188" width="56" height="36" rx="6" class="b-tok" stroke-width="1.5"/><text x="300" y="210.6" font-size="13" font-weight="600" text-anchor="middle">on</text>
<rect x="336" y="188" width="56" height="36" rx="6" class="b-new" stroke-width="2"/><text x="364" y="210.6" class="t-new" font-size="13" font-weight="700" text-anchor="middle">the</text>
<line x1="404" y1="206" x2="448" y2="206" class="l" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="450" y="188" width="120" height="36" rx="6" class="b-op" stroke-width="1.5"/><text x="510" y="210.6" font-size="13" font-weight="600" text-anchor="middle">Transformer</text>
<line x1="570" y1="206" x2="618" y2="206" class="l" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="620" y="188" width="64" height="36" rx="6" class="b-new" stroke-width="2"/><text x="652" y="210.6" class="t-new" font-size="13" font-weight="700" text-anchor="middle">mat</text>
<text x="380" y="268" class="t-muted" font-size="12" text-anchor="middle">Teal: the token the model just predicted. The dashed arrow feeds it back in as input for the next step.</text>
</svg>
{{< /simulation >}}

Compare step 1 with step 2. The input at step 2 is the input from step 1 plus one new token, and step 3 does the same again. If the model reprocessed the full sequence from scratch each time, generating \(n\) tokens would cost \(1 + 2 + \dots + n\) token forward passes, which grows as \(n^2\). The KV cache removes the repetition. To see how, we have to look inside the model.

## How an LLM is built

An LLM is a stack of transformer layers, from a few dozen to over a hundred depending on the model. Each layer has two halves: a self-attention block and a feed-forward block. The feed-forward block processes each token on its own, so it cannot move information between tokens. Self-attention is the only place one token's representation is mixed with its neighbors'.

Self-attention works with three vectors per token: a query, a key, and a value. The K and V in "KV cache" are the key and the value.

{{< simulation title="Zooming in: model → transformer layer → self-attention → Q, K, V" >}}
<svg class="dg" viewBox="0 0 760 222" role="img" aria-label="An LLM is a stack of L layers. Each layer has self-attention and a feed-forward block. Self-attention uses a query, key and value vector per token." xmlns="http://www.w3.org/2000/svg">
<defs><marker id="a0" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="ah" d="M 0 0 L 10 5 L 0 10 z"/></marker></defs>
<text x="100" y="28" font-size="13" font-weight="700" text-anchor="middle">LLM</text>
<rect x="20" y="40" width="160" height="150" rx="8" class="b-panel" stroke-width="1.5"/>
<rect x="36" y="54" width="128" height="26" rx="5" class="b-op" stroke-width="1.5"/><text x="100" y="71.5" font-size="12" font-weight="600" text-anchor="middle">Layer 1</text>
<rect x="36" y="88" width="128" height="26" rx="5" class="b-op" stroke-width="2.5"/><text x="100" y="105.5" font-size="12" font-weight="700" text-anchor="middle">Layer 2</text>
<text x="100" y="138" class="t-muted" font-size="16" font-weight="700" text-anchor="middle">⋮</text>
<rect x="36" y="150" width="128" height="26" rx="5" class="b-op" stroke-width="1.5"/><text x="100" y="167.5" font-size="12" font-weight="600" text-anchor="middle">Layer L</text>
<line x1="164" y1="101" x2="230" y2="40" class="l-faint" stroke-width="1.2" stroke-dasharray="4 3"/>
<line x1="164" y1="101" x2="230" y2="190" class="l-faint" stroke-width="1.2" stroke-dasharray="4 3"/>
<text x="350" y="28" font-size="13" font-weight="700" text-anchor="middle">one transformer layer</text>
<rect x="230" y="40" width="240" height="150" rx="8" class="b-panel" stroke-width="1.5"/>
<rect x="250" y="56" width="200" height="50" rx="6" class="b-op" stroke-width="2.5"/>
<text x="350" y="77" font-size="13" font-weight="700" text-anchor="middle">Self-attention</text>
<text x="350" y="95" class="t-muted" font-size="11" text-anchor="middle">mixes information across tokens</text>
<line x1="350" y1="106" x2="350" y2="128" class="l" stroke-width="1.5" marker-end="url(#a0)"/>
<rect x="250" y="130" width="200" height="46" rx="6" class="b-op" stroke-width="1.5"/>
<text x="350" y="150" font-size="13" font-weight="700" text-anchor="middle">Feed-forward</text>
<text x="350" y="167" class="t-muted" font-size="11" text-anchor="middle">each token on its own</text>
<line x1="450" y1="81" x2="530" y2="40" class="l-faint" stroke-width="1.2" stroke-dasharray="4 3"/>
<line x1="450" y1="81" x2="530" y2="190" class="l-faint" stroke-width="1.2" stroke-dasharray="4 3"/>
<text x="635" y="28" font-size="13" font-weight="700" text-anchor="middle">self-attention, per token</text>
<rect x="530" y="40" width="210" height="150" rx="8" class="b-panel" stroke-width="1.5"/>
<rect x="550" y="56" width="170" height="34" rx="6" class="b-q" stroke-width="2"/><text x="635" y="77.5" class="t-q" font-size="13" font-weight="700" text-anchor="middle">Q · query</text>
<rect x="550" y="98" width="170" height="34" rx="6" class="b-k" stroke-width="2"/><text x="635" y="119.5" class="t-k" font-size="13" font-weight="700" text-anchor="middle">K · key</text>
<rect x="550" y="140" width="170" height="34" rx="6" class="b-v" stroke-width="2"/><text x="635" y="161.5" class="t-v" font-size="13" font-weight="700" text-anchor="middle">V · value</text>
<text x="100" y="212" class="t-muted" font-size="11" text-anchor="middle">L layers, run in order</text>
<text x="350" y="212" class="t-muted" font-size="11" text-anchor="middle">only attention moves information between tokens</text>
<text x="635" y="212" class="t-muted" font-size="11" text-anchor="middle">K and V are what gets cached</text>
</svg>
{{< /simulation >}}

## A YouTube-search analogy

Inside a layer, self-attention lets each token look up information from the tokens before it. A good mental model for how that lookup works is YouTube search.

- What you type is the query: it says what you are looking for.
- Every video has a title, and the title's whole job is to be matched against queries. The title is the key: it advertises what the video is about.
- Behind the title is the video itself. That content is the value: what you get once the match is decided.
- The match score between query and key decides how much of each video's content ends up in the answer.

{{< simulation title="YouTube search as an analogy for query, key, value" >}}
<svg class="dg" viewBox="0 0 760 310" role="img" aria-label="A search query is scored against four video titles, the keys. The scores become weights that sum to 1, and the answer is a mix of all four videos' content, the values, in proportion to those weights." xmlns="http://www.w3.org/2000/svg">
<defs><marker id="yt-m" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="ah-q" d="M 0 0 L 10 5 L 0 10 z"/></marker></defs>
<text x="20" y="22" class="t-qs" font-size="12" font-weight="700">1. query</text>
<text x="270" y="22" class="t-ks" font-size="12" font-weight="700">2. match against each title (key)</text>
<text x="512" y="22" class="t-muted" font-size="12" font-weight="700">3. weight</text>
<text x="700" y="22" class="t-vs" font-size="12" font-weight="700" text-anchor="middle">4. answer</text>
<foreignObject x="20" y="104" width="210" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-qs" style="font-size:12px; font-weight:700;">your search is the query \(q\)</div></foreignObject>
<rect x="20" y="128" width="210" height="44" rx="8" class="b-q" stroke-width="2"/>
<text id="yt-q" x="125" y="155" class="t-q" font-size="13" font-weight="700" text-anchor="middle">how to fix a bike chain</text>
<path id="yt-a0" d="M 230 150 C 250 150, 246 53, 266 53" class="l-q" stroke-width="1.30" marker-end="url(#yt-m)"/>
<rect x="270" y="40" width="230" height="26" rx="6" class="b-k" stroke-width="1.5"/>
<foreignObject x="280" y="44" width="216" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-k" style="font-size:12px; font-weight:700;">\(k_1\) “How to fix a flat tire”</div></foreignObject>
<rect x="270" y="70" width="230" height="20" rx="6" class="b-v" stroke-width="1.5"/>
<foreignObject x="280" y="72" width="216" height="18"><div xmlns="http://www.w3.org/1999/xhtml" class="t-v" style="font-size:11px; font-weight:500;">\(v_1\) tire patching steps</div></foreignObject>
<rect x="512" y="48" width="60" height="10" rx="3" class="f-faint"/>
<rect id="yt-b0" x="512" y="48" width="3.0" height="10" rx="3" class="f-w"/>
<text id="yt-w0" x="578" y="57" font-size="12" font-weight="700">0.05</text>
<path id="yt-f0" d="M 502 80 L 600 80 C 628 80, 626 46.0, 650 46.0" class="l-v" stroke-width="1.25" stroke-opacity="0.7"/>
<path id="yt-a1" d="M 230 150 C 250 150, 246 117, 266 117" class="l-q" stroke-width="2.08" marker-end="url(#yt-m)"/>
<rect x="270" y="104" width="230" height="26" rx="6" class="b-k" stroke-width="1.5"/>
<foreignObject x="280" y="108" width="216" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-k" style="font-size:12px; font-weight:700;">\(k_2\) “Road bike maintenance”</div></foreignObject>
<rect x="270" y="134" width="230" height="20" rx="6" class="b-v" stroke-width="1.5"/>
<foreignObject x="280" y="136" width="216" height="18"><div xmlns="http://www.w3.org/1999/xhtml" class="t-v" style="font-size:11px; font-weight:500;">\(v_2\) cassette and brake tips</div></foreignObject>
<rect x="512" y="112" width="60" height="10" rx="3" class="f-faint"/>
<rect id="yt-b1" x="512" y="112" width="10.8" height="10" rx="3" class="f-w"/>
<text id="yt-w1" x="578" y="121" font-size="12" font-weight="700">0.18</text>
<path id="yt-f1" d="M 502 144 L 600 144 C 628 144, 626 73.9, 650 73.9" class="l-v" stroke-width="1.90" stroke-opacity="0.7"/>
<path id="yt-a2" d="M 230 150 C 250 150, 246 181, 266 181" class="l-q" stroke-width="4.72" marker-end="url(#yt-m)"/>
<rect x="270" y="168" width="230" height="26" rx="6" class="b-k" stroke-width="1.5"/>
<foreignObject x="280" y="172" width="216" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-k" style="font-size:12px; font-weight:700;">\(k_3\) “How to fix a bike chain”</div></foreignObject>
<rect x="270" y="198" width="230" height="20" rx="6" class="b-v" stroke-width="1.5"/>
<foreignObject x="280" y="200" width="216" height="18"><div xmlns="http://www.w3.org/1999/xhtml" class="t-v" style="font-size:11px; font-weight:500;">\(v_3\) broken-link repair walkthrough</div></foreignObject>
<rect x="512" y="176" width="60" height="10" rx="3" class="f-faint"/>
<rect id="yt-b2" x="512" y="176" width="37.2" height="10" rx="3" class="f-w"/>
<text id="yt-w2" x="578" y="185" font-size="12" font-weight="700">0.62</text>
<path id="yt-f2" d="M 502 208 L 600 208 C 628 208, 626 170.7, 650 170.7" class="l-v" stroke-width="4.10" stroke-opacity="0.7"/>
<path id="yt-a3" d="M 230 150 C 250 150, 246 245, 266 245" class="l-q" stroke-width="1.90" marker-end="url(#yt-m)"/>
<rect x="270" y="232" width="230" height="26" rx="6" class="b-k" stroke-width="1.5"/>
<foreignObject x="280" y="236" width="216" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-k" style="font-size:12px; font-weight:700;">\(k_4\) “Mountain bike gear review”</div></foreignObject>
<rect x="270" y="262" width="230" height="20" rx="6" class="b-v" stroke-width="1.5"/>
<foreignObject x="280" y="264" width="216" height="18"><div xmlns="http://www.w3.org/1999/xhtml" class="t-v" style="font-size:11px; font-weight:500;">\(v_4\) drivetrain shootout</div></foreignObject>
<rect x="512" y="240" width="60" height="10" rx="3" class="f-faint"/>
<rect id="yt-b3" x="512" y="240" width="9.0" height="10" rx="3" class="f-w"/>
<text id="yt-w3" x="578" y="249" font-size="12" font-weight="700">0.15</text>
<path id="yt-f3" d="M 502 272 L 600 272 C 628 272, 626 263.8, 650 263.8" class="l-v" stroke-width="1.75" stroke-opacity="0.7"/>
<rect id="yt-s0" x="652" y="40.0" width="96" height="12.1" class="b-v" stroke-width="1.5"/>
<text id="yt-t0" x="700" y="50.0" class="t-v" font-size="11" font-weight="700" text-anchor="middle" visibility="hidden">v1 · 5%</text>
<rect id="yt-s1" x="652" y="52.1" width="96" height="43.6" class="b-v" stroke-width="1.5"/>
<text id="yt-t1" x="700" y="77.9" class="t-v" font-size="11" font-weight="700" text-anchor="middle">v2 · 18%</text>
<rect id="yt-s2" x="652" y="95.7" width="96" height="150.0" class="b-v" stroke-width="1.5"/>
<text id="yt-t2" x="700" y="174.7" class="t-v" font-size="11" font-weight="700" text-anchor="middle">v3 · 62%</text>
<rect id="yt-s3" x="652" y="245.7" width="96" height="36.3" class="b-v" stroke-width="1.5"/>
<text id="yt-t3" x="700" y="267.8" class="t-v" font-size="11" font-weight="700" text-anchor="middle">v4 · 15%</text>
<text x="700" y="298" class="t-muted" font-size="11" text-anchor="middle">a mix of every value</text>
</svg>
<div id="yt-ctl">
<style>
#yt-ctl{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:14px;font-size:13px;color:var(--dg-muted)}
#yt-ctl button{padding:6px 12px;font-size:13px;font-weight:600;border-radius:999px;border:1.5px solid var(--dg-faint);background:var(--dg-surface);color:var(--dg-ink);cursor:pointer}
#yt-ctl button.on{background:var(--dg-q-bg);border-color:var(--dg-q);color:var(--dg-q-ink)}
.dg #yt-a0,.dg #yt-a1,.dg #yt-a2,.dg #yt-a3,.dg [id^="yt-f"]{transition:stroke-width .3s}
</style>
<span>Try another search:</span>
</div>
<script>
(function () {
  var Q = [["how to fix a bike chain", [0.05, 0.18, 0.62, 0.15]], ["fix a flat tire", [0.7, 0.12, 0.1, 0.08]], ["best mountain bike gear", [0.03, 0.17, 0.1, 0.7]]];
  var CY = [40, 104, 168, 232], BAR_Y = 40, BAR_H = 242, BAR_X = 652, WB_W = 60;
  var ctl = document.getElementById('yt-ctl');
  function $(id) { return document.getElementById(id); }
  function show(k) {
    var ws = Q[k][1], y = BAR_Y;
    $('yt-q').textContent = Q[k][0];
    for (var i = 0; i < 4; i++) {
      var w = ws[i], h = BAR_H * w, c = y + h / 2, y0 = CY[i];
      $('yt-a' + i).setAttribute('stroke-width', (1 + 6 * w).toFixed(2));
      $('yt-b' + i).setAttribute('width', (WB_W * w).toFixed(1));
      $('yt-w' + i).textContent = w.toFixed(2);
      $('yt-f' + i).setAttribute('stroke-width', (1 + 5 * w).toFixed(2));
      $('yt-f' + i).setAttribute('d', 'M 502 ' + (y0 + 40) + ' L 600 ' + (y0 + 40) + ' C 628 ' + (y0 + 40) + ', 626 ' + c.toFixed(1) + ', ' + (BAR_X - 2) + ' ' + c.toFixed(1));
      $('yt-s' + i).setAttribute('y', y.toFixed(1));
      $('yt-s' + i).setAttribute('height', h.toFixed(1));
      var t = $('yt-t' + i);
      t.setAttribute('y', (c + 4).toFixed(1));
      t.textContent = 'v' + (i + 1) + ' · ' + Math.round(w * 100) + '%';
      t.setAttribute('visibility', h >= 15 ? 'visible' : 'hidden');
      y += h;
    }
    var bs = ctl.querySelectorAll('button');
    for (var j = 0; j < bs.length; j++) bs[j].className = j === k ? 'on' : '';
  }
  Q.forEach(function (q, k) {
    var b = document.createElement('button');
    b.type = 'button'; b.textContent = q[0];
    b.addEventListener('click', function () { show(k); });
    ctl.appendChild(b);
  });
  show(0);
})();
</script>
{{< /simulation >}}

The query (blue) is scored against every title (violet). The thickest arrow goes to the title that matches best, and the weights sum to 1. The answer on the right mixes every video's content (amber) in proportion to its weight. Switch the search to see the weights move.

The analogy breaks in two places. On YouTube you usually click one video, while attention blends every value by its weight: the best match supplies 62% of the answer and the other three supply the rest. And on YouTube you write the query and someone else wrote the titles. In attention, every token in the sequence produces a query, a key, and a value, and the tokens look each other up.

## Three projections per token

To produce those three vectors, each token's hidden state \(\mathbf{x}_i\) is multiplied by three learned matrices:

{{< simulation title="Three learned projections per token: query, key, value" >}}
<svg class="dg" viewBox="0 0 760 190" role="img" aria-label="A token's hidden state x_i is multiplied by W_q, W_k and W_v to give its query, key and value." xmlns="http://www.w3.org/2000/svg">
<defs>
<marker id="a3" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="ah" d="M 0 0 L 10 5 L 0 10 z"/></marker>
</defs>
<rect x="20" y="70" width="110" height="50" rx="6" class="b-tok" stroke-width="2"/><foreignObject x="40" y="84" width="70" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-size:14px; font-weight:700; text-align:center;">\(x_i\)</div></foreignObject>
<text x="75" y="138" class="t-muted" font-size="11" text-anchor="middle">hidden state of token i</text>
<line x1="130" y1="95" x2="188" y2="38" class="l" stroke-width="1.5" marker-end="url(#a3)"/>
<rect x="190" y="20" width="90" height="36" rx="6" class="b-op" stroke-width="1.5"/><foreignObject x="195" y="27" width="80" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-size:13px; font-weight:600; text-align:center;">\(W_Q\)</div></foreignObject>
<line x1="280" y1="38" x2="348" y2="38" class="l" stroke-width="1.5" marker-end="url(#a3)"/>
<rect x="350" y="20" width="130" height="36" rx="6" class="b-q" stroke-width="2"/><foreignObject x="355" y="27" width="120" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-q" style="font-size:13px; font-weight:700; text-align:center;">\(q_i\)  query</div></foreignObject>
<text x="500" y="42" class="t-muted" font-size="12">what am I looking for?</text>
<line x1="130" y1="95" x2="188" y2="95" class="l" stroke-width="1.5" marker-end="url(#a3)"/>
<rect x="190" y="77" width="90" height="36" rx="6" class="b-op" stroke-width="1.5"/><foreignObject x="195" y="84" width="80" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-size:13px; font-weight:600; text-align:center;">\(W_K\)</div></foreignObject>
<line x1="280" y1="95" x2="348" y2="95" class="l" stroke-width="1.5" marker-end="url(#a3)"/>
<rect x="350" y="77" width="130" height="36" rx="6" class="b-k" stroke-width="2"/><foreignObject x="355" y="84" width="120" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-k" style="font-size:13px; font-weight:700; text-align:center;">\(k_i\)  key</div></foreignObject>
<text x="500" y="99" class="t-muted" font-size="12">what do I advertise?</text>
<line x1="130" y1="95" x2="188" y2="152" class="l" stroke-width="1.5" marker-end="url(#a3)"/>
<rect x="190" y="134" width="90" height="36" rx="6" class="b-op" stroke-width="1.5"/><foreignObject x="195" y="141" width="80" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-size:13px; font-weight:600; text-align:center;">\(W_V\)</div></foreignObject>
<line x1="280" y1="152" x2="348" y2="152" class="l" stroke-width="1.5" marker-end="url(#a3)"/>
<rect x="350" y="134" width="130" height="36" rx="6" class="b-v" stroke-width="2"/><foreignObject x="355" y="141" width="120" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-v" style="font-size:13px; font-weight:700; text-align:center;">\(v_i\)  value</div></foreignObject>
<text x="500" y="156" class="t-muted" font-size="12">what do I hand over if picked?</text>
</svg>
{{< /simulation >}}

$$
\begin{aligned}
\mathbf{q}_i &= \mathbf{x}_i \mathbf{W}_Q \\
\mathbf{k}_i &= \mathbf{x}_i \mathbf{W}_K \\
\mathbf{v}_i &= \mathbf{x}_i \mathbf{W}_V
\end{aligned}
$$

Every token plays all three roles. Its query says what it is looking for, its key says what it advertises to other tokens, and its value is what it contributes when another token picks it. The matrices \(\mathbf{W}_Q\), \(\mathbf{W}_K\), and \(\mathbf{W}_V\) are learned in training, so a "good" query or key is whatever turns out to help predict the next token.

## How attention computes its output

Token \(i\) produces its output in three steps:

1. Score: take the dot product of its query with the key of every token it can see, itself included.
2. Normalize: run a softmax over those scores so the weights are positive and sum to 1.
3. Mix: add up the value vectors, each multiplied by its weight.

$$
\begin{aligned}
\text{score}(i, j) &= \frac{\mathbf{q}_i \cdot \mathbf{k}_j}{\sqrt{d_k}} \\
\text{weights}(i, j) &= \text{softmax}_j\big(\text{score}(i, \cdot)\big) \\
\mathbf{out}_i &= \sum_{j \le i} \text{weights}(i, j)\, \mathbf{v}_j
\end{aligned}
$$

The \(\sqrt{d_k}\) keeps dot products from growing with the head dimension, which would push the softmax toward putting all its weight on one token.

Take token 4 ("on") doing this over the sequence "The cat sat on":

{{< simulation title="One token attends to every token up to and including itself" >}}
<svg class="dg" viewBox="0 0 760 304" role="img" aria-label="Query q4 is scored against keys k1 to k4, giving weights 0.05, 0.10, 0.60 and 0.25. The values are mixed with those weights into out4." xmlns="http://www.w3.org/2000/svg">
<defs>
<marker id="a4" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="ah" d="M 0 0 L 10 5 L 0 10 z"/></marker>
<marker id="aq4" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path class="ah-q" d="M 0 0 L 10 5 L 0 10 z"/></marker>
</defs>
<text x="55" y="24" class="t-qs" font-size="12" font-weight="700" text-anchor="middle">query</text>
<text x="198" y="24" class="t-ks" font-size="12" font-weight="700" text-anchor="middle">keys</text>
<text x="350" y="24" font-size="12" font-weight="700" text-anchor="middle">attention weights</text>
<text x="528" y="24" class="t-vs" font-size="12" font-weight="700" text-anchor="middle">values</text>
<text x="704" y="24" font-size="12" font-weight="700" text-anchor="middle">output</text>
<rect x="20" y="135" width="70" height="40" rx="6" class="b-q" stroke-width="2"/><foreignObject x="22" y="143" width="66" height="26"><div xmlns="http://www.w3.org/1999/xhtml" class="t-q" style="font-size:14px; font-weight:700; text-align:center;">\(q_4\)</div></foreignObject>
<text x="55" y="193" class="t-muted" font-size="11" text-anchor="middle">token “on”</text>

<line x1="90" y1="155" x2="148" y2="62" class="l-q" stroke-width="1.2" marker-end="url(#aq4)"/>
<rect x="150" y="44" width="96" height="36" rx="6" class="b-k" stroke-width="2"/><foreignObject x="152" y="50" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-k" style="font-size:13px; font-weight:700; text-align:center;">\(k_1\) · The</div></foreignObject>
<line x1="246" y1="62" x2="288" y2="62" class="l" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="290" y="52" width="120" height="20" rx="4" class="f-faint"/>
<rect x="290" y="52" width="6" height="20" rx="3" class="f-w"/>
<text x="418" y="67" font-size="12" font-weight="700">0.05</text>
<line x1="456" y1="62" x2="478" y2="62" class="l" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="480" y="44" width="96" height="36" rx="6" class="b-v" stroke-width="2"/><foreignObject x="482" y="50" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-v" style="font-size:13px; font-weight:700; text-align:center;">\(v_1\) · The</div></foreignObject>
<line x1="576" y1="62" x2="612" y2="155" class="l-v" stroke-width="1.2"/>

<line x1="90" y1="155" x2="148" y2="124" class="l-q" stroke-width="1.4" marker-end="url(#aq4)"/>
<rect x="150" y="106" width="96" height="36" rx="6" class="b-k" stroke-width="2"/><foreignObject x="152" y="112" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-k" style="font-size:13px; font-weight:700; text-align:center;">\(k_2\) · cat</div></foreignObject>
<line x1="246" y1="124" x2="288" y2="124" class="l" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="290" y="114" width="120" height="20" rx="4" class="f-faint"/>
<rect x="290" y="114" width="12" height="20" rx="3" class="f-w"/>
<text x="418" y="129" font-size="12" font-weight="700">0.10</text>
<line x1="456" y1="124" x2="478" y2="124" class="l" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="480" y="106" width="96" height="36" rx="6" class="b-v" stroke-width="2"/><foreignObject x="482" y="112" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-v" style="font-size:13px; font-weight:700; text-align:center;">\(v_2\) · cat</div></foreignObject>
<line x1="576" y1="124" x2="612" y2="155" class="l-v" stroke-width="1.4"/>

<line x1="90" y1="155" x2="148" y2="186" class="l-q" stroke-width="3.4" marker-end="url(#aq4)"/>
<rect x="150" y="168" width="96" height="36" rx="6" class="b-k" stroke-width="2"/><foreignObject x="152" y="174" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-k" style="font-size:13px; font-weight:700; text-align:center;">\(k_3\) · sat</div></foreignObject>
<line x1="246" y1="186" x2="288" y2="186" class="l" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="290" y="176" width="120" height="20" rx="4" class="f-faint"/>
<rect x="290" y="176" width="72" height="20" rx="3" class="f-w"/>
<text x="418" y="191" font-size="12" font-weight="700">0.60</text>
<line x1="456" y1="186" x2="478" y2="186" class="l" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="480" y="168" width="96" height="36" rx="6" class="b-v" stroke-width="2"/><foreignObject x="482" y="174" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-v" style="font-size:13px; font-weight:700; text-align:center;">\(v_3\) · sat</div></foreignObject>
<line x1="576" y1="186" x2="612" y2="155" class="l-v" stroke-width="3.4"/>

<line x1="90" y1="155" x2="148" y2="248" class="l-q" stroke-width="2" marker-end="url(#aq4)"/>
<rect x="150" y="230" width="96" height="36" rx="6" class="b-k" stroke-width="2"/><foreignObject x="152" y="236" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-k" style="font-size:13px; font-weight:700; text-align:center;">\(k_4\) · on</div></foreignObject>
<line x1="246" y1="248" x2="288" y2="248" class="l" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="290" y="238" width="120" height="20" rx="4" class="f-faint"/>
<rect x="290" y="238" width="30" height="20" rx="3" class="f-w"/>
<text x="418" y="253" font-size="12" font-weight="700">0.25</text>
<line x1="456" y1="248" x2="478" y2="248" class="l" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="480" y="230" width="96" height="36" rx="6" class="b-v" stroke-width="2"/><foreignObject x="482" y="236" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" class="t-v" style="font-size:13px; font-weight:700; text-align:center;">\(v_4\) · on</div></foreignObject>
<line x1="576" y1="248" x2="612" y2="155" class="l-v" stroke-width="2"/>

<circle cx="630" cy="155" r="18" class="b-op" stroke-width="2"/>
<text x="630" y="161" font-size="16" font-weight="700" text-anchor="middle">Σ</text>
<line x1="648" y1="155" x2="676" y2="155" class="l" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="678" y="135" width="72" height="40" rx="6" class="b-tok" stroke-width="2"/><foreignObject x="680" y="143" width="68" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-size:13px; font-weight:700; text-align:center;">\(\mathrm{out}_4\)</div></foreignObject>
<foreignObject x="80" y="278" width="600" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-muted" style="font-size:12px; text-align:center;">weights = softmax(\(q_4 \cdot k_j / \sqrt{d_k}\)). They sum to 1, and token 4 attends to itself too (\(j \le i\)).</div></foreignObject>
</svg>
{{< /simulation >}}

Token 4 puts most of its weight on "sat" and a quarter on itself, so its output is mostly the value of "sat". The keys and values of tokens 1 to 3 were computed on earlier steps. Token 4 computes its own query, key, and value on this step, and uses the query only here.

## The causal mask

At position \(i\), the model may attend only to positions \(j \le i\). A causal mask enforces this: before the softmax, every score with \(j > i\) is set to \(-\infty\), which gives that position exactly zero weight. In practice the mask is an additive bias on the attention scores, applied in every layer.

{{< simulation title="Causal mask: a token can only attend to itself and earlier tokens" >}}
<svg class="dg" viewBox="0 0 760 396" role="img" aria-label="A 5 by 5 grid of attention scores. Cells on and below the diagonal are allowed. Cells above it, where the key comes after the query, are set to minus infinity." xmlns="http://www.w3.org/2000/svg">
<foreignObject x="265" y="14" width="120" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-ks" style="font-size:12px; font-weight:700; text-align:center;">key position \(j\)</div></foreignObject>
<foreignObject x="20" y="203" width="100" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-qs" style="font-size:12px; font-weight:700; text-align:center;">query position \(i\)</div></foreignObject>
<foreignObject x="200" y="54" width="34" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-ks" style="font-size:13px; font-weight:700; text-align:center;">\(k_1\)</div></foreignObject>
<foreignObject x="254" y="54" width="34" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-ks" style="font-size:13px; font-weight:700; text-align:center;">\(k_2\)</div></foreignObject>
<foreignObject x="308" y="54" width="34" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-ks" style="font-size:13px; font-weight:700; text-align:center;">\(k_3\)</div></foreignObject>
<foreignObject x="362" y="54" width="34" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-ks" style="font-size:13px; font-weight:700; text-align:center;">\(k_4\)</div></foreignObject>
<foreignObject x="416" y="54" width="34" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-ks" style="font-size:13px; font-weight:700; text-align:center;">\(k_5\)</div></foreignObject>
<foreignObject x="148" y="96" width="30" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-qs" style="font-size:13px; font-weight:700; text-align:right;">\(q_1\)</div></foreignObject>
<rect x="192" y="78" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="217" y="106.8" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="246" y="78" width="50" height="50" rx="6" class="b-mask" stroke-width="1.5"/><text x="271" y="107.5" class="t-mask" font-size="13" font-weight="600" text-anchor="middle">−∞</text>
<rect x="300" y="78" width="50" height="50" rx="6" class="b-mask" stroke-width="1.5"/><text x="325" y="107.5" class="t-mask" font-size="13" font-weight="600" text-anchor="middle">−∞</text>
<rect x="354" y="78" width="50" height="50" rx="6" class="b-mask" stroke-width="1.5"/><text x="379" y="107.5" class="t-mask" font-size="13" font-weight="600" text-anchor="middle">−∞</text>
<rect x="408" y="78" width="50" height="50" rx="6" class="b-mask" stroke-width="1.5"/><text x="433" y="107.5" class="t-mask" font-size="13" font-weight="600" text-anchor="middle">−∞</text>
<foreignObject x="148" y="150" width="30" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-qs" style="font-size:13px; font-weight:700; text-align:right;">\(q_2\)</div></foreignObject>
<rect x="192" y="132" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="217" y="160.8" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="246" y="132" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="271" y="160.8" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="300" y="132" width="50" height="50" rx="6" class="b-mask" stroke-width="1.5"/><text x="325" y="161.6" class="t-mask" font-size="13" font-weight="600" text-anchor="middle">−∞</text>
<rect x="354" y="132" width="50" height="50" rx="6" class="b-mask" stroke-width="1.5"/><text x="379" y="161.6" class="t-mask" font-size="13" font-weight="600" text-anchor="middle">−∞</text>
<rect x="408" y="132" width="50" height="50" rx="6" class="b-mask" stroke-width="1.5"/><text x="433" y="161.6" class="t-mask" font-size="13" font-weight="600" text-anchor="middle">−∞</text>
<foreignObject x="148" y="204" width="30" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-qs" style="font-size:13px; font-weight:700; text-align:right;">\(q_3\)</div></foreignObject>
<rect x="192" y="186" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="217" y="214.8" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="246" y="186" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="271" y="214.8" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="300" y="186" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="325" y="214.8" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="354" y="186" width="50" height="50" rx="6" class="b-mask" stroke-width="1.5"/><text x="379" y="215.6" class="t-mask" font-size="13" font-weight="600" text-anchor="middle">−∞</text>
<rect x="408" y="186" width="50" height="50" rx="6" class="b-mask" stroke-width="1.5"/><text x="433" y="215.6" class="t-mask" font-size="13" font-weight="600" text-anchor="middle">−∞</text>
<foreignObject x="148" y="258" width="30" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-qs" style="font-size:13px; font-weight:700; text-align:right;">\(q_4\)</div></foreignObject>
<rect x="192" y="240" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="217" y="268.9" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="246" y="240" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="271" y="268.9" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="300" y="240" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="325" y="268.9" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="354" y="240" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="379" y="268.9" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="408" y="240" width="50" height="50" rx="6" class="b-mask" stroke-width="1.5"/><text x="433" y="269.6" class="t-mask" font-size="13" font-weight="600" text-anchor="middle">−∞</text>
<foreignObject x="148" y="312" width="30" height="20"><div xmlns="http://www.w3.org/1999/xhtml" class="t-qs" style="font-size:13px; font-weight:700; text-align:right;">\(q_5\)</div></foreignObject>
<rect x="192" y="294" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="217" y="322.9" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="246" y="294" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="271" y="322.9" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="300" y="294" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="325" y="322.9" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="354" y="294" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="379" y="322.9" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="408" y="294" width="50" height="50" rx="6" class="b-k" stroke-width="1.5"/><text x="433" y="322.9" class="t-k" font-size="11" font-weight="600" text-anchor="middle">score</text>
<rect x="188" y="236" width="274" height="58" rx="8" class="l-q" stroke-width="3"/>
<foreignObject x="490" y="206" width="200" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-size:12px; font-weight:700;">Row \(q_4\) (token 4)</div></foreignObject>
<foreignObject x="490" y="224" width="250" height="18"><div xmlns="http://www.w3.org/1999/xhtml" class="t-muted" style="font-size:12px;">can read \(k_1\) to \(k_4\).</div></foreignObject>
<foreignObject x="490" y="242" width="260" height="18"><div xmlns="http://www.w3.org/1999/xhtml" class="t-muted" style="font-size:12px;">\(k_5\) is a future token, so its</div></foreignObject>
<foreignObject x="490" y="260" width="260" height="18"><div xmlns="http://www.w3.org/1999/xhtml" class="t-muted" style="font-size:12px;">score becomes \(-\infty\) before the</div></foreignObject>
<foreignObject x="490" y="278" width="200" height="18"><div xmlns="http://www.w3.org/1999/xhtml" class="t-muted" style="font-size:12px;">softmax and its weight is 0.</div></foreignObject>
<rect x="190" y="366" width="16" height="16" rx="4" class="b-k" stroke-width="1.5"/>
<foreignObject x="212" y="366" width="170" height="18"><div xmlns="http://www.w3.org/1999/xhtml" class="t-muted" style="font-size:12px;">allowed (\(q_i\) can read \(k_j\))</div></foreignObject>
<rect x="380" y="366" width="16" height="16" rx="4" class="b-mask" stroke-width="1.5"/>
<text x="402" y="378" class="t-muted" font-size="12">masked</text>
</svg>
{{< /simulation >}}

You need the mask even though a generating model has no future tokens to look at. Training processes whole sequences in parallel, and without the mask, position \(i\) could read the very token it is supposed to predict. The mask also makes the model a valid probability distribution over sequences, because the autoregressive factorization \(P(x_1) \cdot P(x_2 \mid x_1) \cdot P(x_3 \mid x_1, x_2) \dots\) only holds if every position uses earlier positions alone. So the mask is part of the architecture, and it applies when the model processes a prompt in prefill too. As a result, nothing a token computes depends on the tokens after it.

## Multi-head attention

Everything above describes one attention head. A real layer runs several heads in parallel, each with its own \(\mathbf{W}_Q\), \(\mathbf{W}_K\), and \(\mathbf{W}_V\). The model dimension is split into \(h\) smaller subspaces, each head attends independently, and the outputs are concatenated at the end.

Different heads learn different things. One might track subject-verb agreement, another might track which noun a pronoun refers to, and a third might just look at the previous few tokens. Nobody assigns these roles; they emerge in training.

For caching, this means the model stores one K and one V per token per head, in every layer. A model with 32 heads and 24 layers keeps 768 K vectors and 768 V vectors for each token. Many current models cut that number by letting several query heads share one K/V head. That is [grouped-query attention](#variations-on-the-cache), and it is why the size formula below counts key/value heads instead of query heads.

## Where the cache comes from

In the first layer, \(\mathbf{x}_i\) is the token's embedding, so \(\mathbf{q}_i\), \(\mathbf{k}_i\), and \(\mathbf{v}_i\) depend only on that token and its position. (Position is either added to the embedding or, with rotary embeddings, applied to \(\mathbf{q}\) and \(\mathbf{k}\) directly. Either way it is fixed per position.) In the second layer, \(\mathbf{x}_i\) is the first layer's output at position \(i\), which has already mixed in tokens \(1\) to \(i\) through attention. So from layer \(2\) on, \(\mathbf{k}_i\) and \(\mathbf{v}_i\) depend on every token up to position \(i\).

Because of the causal mask, they never depend on anything after position \(i\). When token \(i + 1\) arrives, no number computed for tokens \(1\) to \(i\) changes. Their keys and values, in every layer and every head, are fixed at the moment they are computed. Recomputing them at a later step would give identical results.

The query behaves differently. Token \(i\)'s query is used once, at step \(i\), to read the keys and values of the tokens before it. Nothing later needs it. So queries are always fresh, and keys and values stay valid for the rest of the sequence.

The cache stores each token's keys and values when they are computed and reads them back on every later step. Step through the same generation without and with a cache:

{{< simulation title="Old tokens' keys and values: recomputed every step vs read from the cache" >}}
<style>
#kv-step .kv-panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:24px}
#kv-step .kv-h{margin:0 0 8px;font-size:14px;font-weight:700;color:var(--dg-ink)}
#kv-step .kv-grid{display:grid;grid-template-columns:48px repeat(6,minmax(0,1fr));gap:4px;font-size:11px}
#kv-step .kv-hd{color:var(--dg-muted);text-align:center;font-weight:600;overflow:hidden;text-overflow:ellipsis}
#kv-step .kv-rl{color:var(--dg-muted);text-align:right;padding-right:4px;align-self:center;white-space:nowrap}
#kv-step .kv-c{height:26px;border-radius:5px;border:1.5px solid transparent;display:flex;align-items:center;justify-content:center;font-weight:600;box-sizing:border-box;transition:background-color .2s,border-color .2s}
#kv-step .c-new{background:var(--dg-new-bg);border-color:var(--dg-new);color:var(--dg-new-ink)}
#kv-step .c-redo{background:var(--dg-redo-bg);border-color:var(--dg-redo);color:var(--dg-redo-ink)}
#kv-step .c-cache{background:var(--dg-cache-bg);border-color:var(--dg-cache);color:var(--dg-cache-ink)}
#kv-step .c-empty{border:1.5px dashed var(--dg-faint)}
#kv-step .kv-count{margin-top:10px;font-size:13px;color:var(--dg-muted)}
#kv-step .kv-count b{color:var(--dg-ink);font-size:15px}
#kv-step .kv-msg{margin:16px 0 12px;font-size:14px;color:var(--dg-ink);min-height:40px}
#kv-step .kv-legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--dg-muted);margin-bottom:14px}
#kv-step .kv-legend i{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin-right:5px;border:1.5px solid;box-sizing:border-box}
#kv-step button{padding:8px 14px;font-size:14px;font-weight:600;border-radius:8px;border:1px solid var(--dg-faint);background:var(--dg-surface);color:var(--dg-ink);cursor:pointer;margin:0 8px 6px 0}
#kv-step button.kv-primary{background:var(--dg-new);border-color:var(--dg-new);color:var(--dg-on-new)}
#kv-step button:disabled{opacity:.45;cursor:not-allowed}
</style>
<div id="kv-step">
  <div class="kv-legend">
    <span><i class="c-new"></i>new: computed this step</span>
    <span><i class="c-redo"></i>redo: recomputed through every layer</span>
    <span><i class="c-cache"></i>cached: read, not recomputed</span>
  </div>
  <div class="kv-panels">
    <div><div class="kv-h">Without a cache</div><div class="kv-grid" id="kv-g0"></div><div class="kv-count" id="kv-n0"></div></div>
    <div><div class="kv-h">With a KV cache</div><div class="kv-grid" id="kv-g1"></div><div class="kv-count" id="kv-n1"></div></div>
  </div>
  <div class="kv-msg" id="kv-msg"></div>
  <button type="button" id="kv-prev">← Back</button>
  <button type="button" class="kv-primary" id="kv-next">Next token →</button>
  <button type="button" id="kv-reset">Reset</button>
</div>
<script>
(function () {
  var T = ['The', 'cat', 'sat', 'on', 'the', 'mat'];
  var N = T.length, s = 1;
  var g = [document.getElementById('kv-g0'), document.getElementById('kv-g1')];
  var n = [document.getElementById('kv-n0'), document.getElementById('kv-n1')];
  var msg = document.getElementById('kv-msg');
  var prev = document.getElementById('kv-prev'), next = document.getElementById('kv-next');
  function cell(cls, txt) {
    var d = document.createElement('div'); d.className = cls; d.textContent = txt || ''; return d;
  }
  function render() {
    for (var m = 0; m < 2; m++) {
      var grid = g[m]; grid.innerHTML = '';
      grid.appendChild(cell('kv-hd', ''));
      for (var c = 0; c < N; c++) grid.appendChild(cell('kv-hd', T[c]));
      for (var r = 1; r <= N; r++) {
        grid.appendChild(cell('kv-rl', 'step ' + r));
        for (var c2 = 0; c2 < N; c2++) {
          if (r > s || c2 >= r) { grid.appendChild(cell('kv-c c-empty')); continue; }
          if (c2 === r - 1) grid.appendChild(cell('kv-c c-new', 'new'));
          else grid.appendChild(m === 0 ? cell('kv-c c-redo', 'redo') : cell('kv-c c-cache', 'cached'));
        }
      }
    }
    var tri = s * (s + 1) / 2;
    n[0].innerHTML = 'K/V computed so far: <b>' + tri + '</b>';
    n[1].innerHTML = 'K/V computed so far: <b>' + s + '</b> · read from cache: <b>' + (tri - s) + '</b>';
    msg.textContent = s === 1
      ? 'Step 1: “The” is the only token, so both versions compute its keys and values once.'
      : 'Step ' + s + ': “' + T[s - 1] + '” is new. Without a cache, all ' + s + ' tokens run through every layer again. With a cache, only “' + T[s - 1] + '” runs, and it reads the ' + (s - 1) + ' stored entries.';
    prev.disabled = s === 1;
    next.disabled = s === N;
    next.textContent = s === N ? 'Done' : 'Next token →';
  }
  next.addEventListener('click', function () { if (s < N) { s++; render(); } });
  prev.addEventListener('click', function () { if (s > 1) { s--; render(); } });
  document.getElementById('kv-reset').addEventListener('click', function () { s = 1; render(); });
  render();
})();
</script>
{{< /simulation >}}

Without a cache, every step pushes all earlier tokens through the whole network again to rebuild keys and values the previous step already had. With a cache, each step processes only the new token: it projects that token's query, key, and value, appends the key and value to the cache, and reads everything else from it. The old tokens skip the whole network, feed-forward blocks included.

Attention over the old tokens still happens. The new token's query is scored against every cached key and mixes every cached value, so each decode step still does work proportional to the context length \(S\). The cache turns "recompute \(S\) tokens through the whole model" into "run one token through the model and read \(S\) stored entries".

Here is what sits in memory. Every layer has its own K block and V block, one row per key/value head and one column per token so far:

{{< simulation title="What the cache holds: one K and one V block per layer, one column per token" >}}
<svg class="dg" viewBox="0 0 760 262" role="img" aria-label="The KV cache as one K block and one V block per layer, each a grid of heads by tokens, with a new column appended per decode step" xmlns="http://www.w3.org/2000/svg">
<text x="177.5" y="24" class="t-k" font-size="13" font-weight="700" text-anchor="middle">K cache</text>
<text x="357.5" y="24" class="t-v" font-size="13" font-weight="700" text-anchor="middle">V cache</text>
<text x="267.5" y="42" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">rows = heads (H), columns = tokens (S)</text>
<text x="96" y="86" class="t-muted" font-size="12" font-weight="600" text-anchor="end">layer 1</text>
<rect x="110" y="64" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="133" y="64" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="156" y="64" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="179" y="64" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="202" y="64" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="225" y="64" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="110" y="77" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="133" y="77" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="156" y="77" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="179" y="77" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="202" y="77" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="225" y="77" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="110" y="90" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="133" y="90" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="156" y="90" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="179" y="90" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="202" y="90" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="225" y="90" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="290" y="64" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="313" y="64" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="336" y="64" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="359" y="64" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="382" y="64" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="405" y="64" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="290" y="77" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="313" y="77" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="336" y="77" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="359" y="77" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="382" y="77" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="405" y="77" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="290" y="90" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="313" y="90" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="336" y="90" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="359" y="90" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="382" y="90" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="405" y="90" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<text x="96" y="142" class="t-muted" font-size="12" font-weight="600" text-anchor="end">layer 2</text>
<rect x="110" y="120" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="133" y="120" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="156" y="120" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="179" y="120" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="202" y="120" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="225" y="120" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="110" y="133" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="133" y="133" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="156" y="133" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="179" y="133" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="202" y="133" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="225" y="133" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="110" y="146" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="133" y="146" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="156" y="146" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="179" y="146" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="202" y="146" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="225" y="146" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="290" y="120" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="313" y="120" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="336" y="120" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="359" y="120" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="382" y="120" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="405" y="120" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="290" y="133" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="313" y="133" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="336" y="133" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="359" y="133" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="382" y="133" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="405" y="133" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="290" y="146" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="313" y="146" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="336" y="146" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="359" y="146" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="382" y="146" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="405" y="146" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<text x="96" y="208" class="t-muted" font-size="12" font-weight="600" text-anchor="end">layer L</text>
<rect x="110" y="186" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="133" y="186" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="156" y="186" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="179" y="186" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="202" y="186" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="225" y="186" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="110" y="199" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="133" y="199" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="156" y="199" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="179" y="199" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="202" y="199" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="225" y="199" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="110" y="212" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="133" y="212" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="156" y="212" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="179" y="212" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="202" y="212" width="20" height="10" rx="2" class="b-k" stroke-width="1.2"/>
<rect x="225" y="212" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="290" y="186" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="313" y="186" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="336" y="186" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="359" y="186" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="382" y="186" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="405" y="186" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="290" y="199" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="313" y="199" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="336" y="199" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="359" y="199" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="382" y="199" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="405" y="199" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<rect x="290" y="212" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="313" y="212" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="336" y="212" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="359" y="212" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="382" y="212" width="20" height="10" rx="2" class="b-v" stroke-width="1.2"/>
<rect x="405" y="212" width="20" height="10" rx="2" class="b-new" stroke-width="1.2"/>
<text x="177.5" y="170" class="t-muted" font-size="16" font-weight="700" text-anchor="middle">⋮</text>
<text x="120" y="238" class="t-muted" font-size="10" font-weight="400" text-anchor="middle">1</text>
<text x="143" y="238" class="t-muted" font-size="10" font-weight="400" text-anchor="middle">2</text>
<text x="166" y="238" class="t-muted" font-size="10" font-weight="400" text-anchor="middle">3</text>
<text x="189" y="238" class="t-muted" font-size="10" font-weight="400" text-anchor="middle">4</text>
<text x="212" y="238" class="t-muted" font-size="10" font-weight="400" text-anchor="middle">5</text>
<text x="235" y="238" class="t-new" font-size="10" font-weight="700" text-anchor="middle">6</text>
<text x="357.5" y="170" class="t-muted" font-size="16" font-weight="700" text-anchor="middle">⋮</text>
<text x="300" y="238" class="t-muted" font-size="10" font-weight="400" text-anchor="middle">1</text>
<text x="323" y="238" class="t-muted" font-size="10" font-weight="400" text-anchor="middle">2</text>
<text x="346" y="238" class="t-muted" font-size="10" font-weight="400" text-anchor="middle">3</text>
<text x="369" y="238" class="t-muted" font-size="10" font-weight="400" text-anchor="middle">4</text>
<text x="392" y="238" class="t-muted" font-size="10" font-weight="400" text-anchor="middle">5</text>
<text x="415" y="238" class="t-new" font-size="10" font-weight="700" text-anchor="middle">6</text>
<text x="267.5" y="256" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">token position →</text>
<text x="470" y="78" font-size="13" font-weight="700" text-anchor="start">One decode step</text>
<text x="470" y="97" class="t-muted" font-size="12" font-weight="400" text-anchor="start">appends one new column (teal) to</text>
<text x="470" y="116" class="t-muted" font-size="12" font-weight="400" text-anchor="start">every K block and every V block,</text>
<text x="470" y="135" class="t-muted" font-size="12" font-weight="400" text-anchor="start">in every layer.</text>
<text x="470" y="173" font-size="12" font-weight="600" text-anchor="start">Columns already stored never change.</text>
<text x="470" y="211" class="t-muted" font-size="12" font-weight="400" text-anchor="start">Per layer: 2 × H × S × d numbers.</text>
<text x="470" y="230" class="t-muted" font-size="12" font-weight="400" text-anchor="start">Whole cache: L times that.</text>
</svg>
{{< /simulation >}}

During decode the asymmetry shows up in the tensor shapes: Q has one position, because only the new token needs a query. K and V have one entry per token in the context.

| Tensor | Shape during a decode step |
| --- | --- |
| Q | (1, heads, head_dim) |
| K | (seq_len, heads, head_dim), grows by one each step |
| V | (seq_len, heads, head_dim), grows by one each step |

## How big the cache is

For one request, take a model with \(L\) layers, \(H\) key/value heads per layer, head dimension \(d\), and a current sequence length \(S\). The cache holds:

$$
\text{cache size} = 2 \cdot L \cdot H \cdot d \cdot S \cdot \text{bytes per value}
$$

The 2 is for K and V. \(H\) counts key/value heads, which can be fewer than query heads. Bytes per value is 2 for fp16 or bf16, 4 for fp32, and 1 for fp8 or int8. \(S\) counts everything in context: the prompt plus everything generated so far.

Take Llama 3 70B: 80 layers, head dimension 128, bf16. It has 64 query heads but only 8 key/value heads, because it uses grouped-query attention. Per token:

$$
2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 \text{ bytes} = 327{,}680 \text{ bytes} \approx 0.33 \text{ MB}
$$

For comparison, here is the same model if every one of its 64 query heads kept its own K and V:

| Key/value heads | Cache per token | Cache for a 100k-token request |
| --- | --- | --- |
| 64 (one per query head) | ≈ 2.6 MB | ≈ 262 GB |
| 8 (what Llama 3 70B uses) | ≈ 0.33 MB | ≈ 33 GB |

The model weights take about 140 GB in bf16. So a single 100k-token request adds 33 GB on top of that, and a 128k-token request adds about 43 GB. Without grouped-query attention, one 100k-token request would need nearly twice the memory of the weights.

The memory also costs time. Every decode step reads the entire cache from GPU memory. On eight H100s (about 26.8 TB/s of memory bandwidth combined), reading the weights takes about 5 ms per step, and reading one 100k-token cache adds about 1.2 ms. The weights are read once per step and shared by every request in the batch, but each request's cache is read separately. In a batch of long requests, the cache reads take longer than the weight reads.

It also limits how many requests fit on the GPUs. Those eight GPUs have 640 GB. After 140 GB of weights, about 500 GB is left, which fits roughly 15 requests at 100k tokens, or about 1,500 at 1k tokens. Every extra token of context lowers the number of requests the server can run at once.

Try other models and context lengths:

{{< simulation title="KV cache calculator" >}}
<style>
#kv-calc .kc-form{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px 16px;margin-bottom:18px}
#kv-calc label{display:flex;flex-direction:column;gap:4px;font-size:12px;font-weight:600;color:var(--dg-muted)}
#kv-calc .kc-wide{grid-column:1/-1}
#kv-calc input,#kv-calc select{font:inherit;font-size:14px;padding:6px 8px;border-radius:6px;border:1px solid var(--dg-faint);background:var(--dg-surface);color:var(--dg-ink);min-width:0}
#kv-calc input[type=range]{padding:0;border:0;background:transparent;accent-color:var(--dg-new)}
#kv-calc .kc-out{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
#kv-calc .kc-tile{border:1px solid var(--dg-faint);border-radius:8px;padding:10px 12px;background:var(--dg-surface)}
#kv-calc .kc-tile span{display:block;font-size:12px;color:var(--dg-muted)}
#kv-calc .kc-tile b{display:block;font-size:20px;color:var(--dg-ink);margin-top:2px;font-variant-numeric:tabular-nums}
#kv-calc .kc-tile small{display:block;font-size:11px;color:var(--dg-muted);margin-top:2px}
#kv-calc .kc-bar{height:10px;border-radius:5px;background:var(--dg-faint);overflow:hidden;margin:16px 0 6px;display:flex}
#kv-calc .kc-bar i{display:block;height:100%}
#kv-calc .kc-note{font-size:12px;color:var(--dg-muted)}
</style>
<div id="kv-calc">
  <div class="kc-form">
    <label class="kc-wide">Model
      <select id="kc-preset">
        <option value="l3-8b">Llama 3 8B (GQA)</option>
        <option value="l3-70b" selected>Llama 3 70B (GQA)</option>
        <option value="l3-70b-mha">Llama 3 70B if it used MHA (hypothetical)</option>
        <option value="l2-7b">Llama 2 7B (MHA)</option>
        <option value="mistral-7b">Mistral 7B (GQA)</option>
        <option value="qwen-72b">Qwen2.5 72B (GQA)</option>
        <option value="falcon-7b">Falcon 7B (MQA)</option>
        <option value="custom">Custom</option>
      </select>
    </label>
    <label>Layers (L)<input id="kc-L" type="number" min="1" max="512" step="1"></label>
    <label>Key/value heads (H)<input id="kc-H" type="number" min="1" max="256" step="1"></label>
    <label>Head dim (d)<input id="kc-d" type="number" min="1" max="1024" step="1"></label>
    <label>Cache precision
      <select id="kc-b">
        <option value="4">fp32 (4 bytes)</option>
        <option value="2" selected>bf16 / fp16 (2 bytes)</option>
        <option value="1">fp8 / int8 (1 byte)</option>
      </select>
    </label>
    <label class="kc-wide">Context length (S): <span id="kc-Slab"></span><input id="kc-S" type="range" min="0" max="8" step="1" value="6"></label>
    <label>Concurrent requests<input id="kc-B" type="number" min="1" max="4096" step="1" value="1"></label>
  </div>
  <div class="kc-out">
    <div class="kc-tile"><span>Per token</span><b id="kc-tok"></b><small>2 · L · H · d · bytes</small></div>
    <div class="kc-tile"><span>Per request</span><b id="kc-req"></b><small>per token × S</small></div>
    <div class="kc-tile"><span>All requests</span><b id="kc-all"></b><small id="kc-allnote"></small></div>
    <div class="kc-tile"><span>Cache read per decode step</span><b id="kc-ms"></b><small>on one H100 at 3.35 TB/s</small></div>
  </div>
  <div class="kc-bar" aria-hidden="true"><i id="kc-bw" style="background:var(--dg-tok)"></i><i id="kc-bc" style="background:var(--dg-new)"></i></div>
  <div class="kc-note" id="kc-note"></div>
</div>
<script>
(function () {
  var P = {
    'l3-8b':      { L: 32, H: 8,  d: 128, w: 16.1 },
    'l3-70b':     { L: 80, H: 8,  d: 128, w: 141 },
    'l3-70b-mha': { L: 80, H: 64, d: 128, w: 141 },
    'l2-7b':      { L: 32, H: 32, d: 128, w: 13.5 },
    'mistral-7b': { L: 32, H: 8,  d: 128, w: 14.5 },
    'qwen-72b':   { L: 80, H: 8,  d: 128, w: 145 },
    'falcon-7b':  { L: 32, H: 1,  d: 64,  w: 14.4 }
  };
  var S = [1024, 4096, 8192, 16384, 32768, 65536, 100000, 131072, 1000000];
  var SL = ['1k', '4k', '8k', '16k', '32k', '64k', '100k', '128k', '1M'];
  function $(id) { return document.getElementById(id); }
  var preset = $('kc-preset'), iL = $('kc-L'), iH = $('kc-H'), id = $('kc-d');
  var ib = $('kc-b'), iS = $('kc-S'), iB = $('kc-B');
  function fmt(x) {
    var u = ['B', 'KB', 'MB', 'GB', 'TB'], i = 0;
    while (x >= 1000 && i < u.length - 1) { x /= 1000; i++; }
    return (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(2)) + ' ' + u[i];
  }
  function num(el, lo) { var v = parseInt(el.value, 10); return isNaN(v) || v < lo ? lo : v; }
  function load() {
    var p = P[preset.value]; if (!p) return;
    iL.value = p.L; iH.value = p.H; id.value = p.d;
  }
  function render() {
    var L = num(iL, 1), H = num(iH, 1), d = num(id, 1), b = parseFloat(ib.value);
    var s = S[+iS.value], B = num(iB, 1);
    var tok = 2 * L * H * d * b, req = tok * s, all = req * B;
    $('kc-Slab').textContent = SL[+iS.value] + ' tokens (' + s.toLocaleString('en-US') + ')';
    $('kc-tok').textContent = fmt(tok);
    $('kc-req').textContent = fmt(req);
    $('kc-all').textContent = fmt(all);
    $('kc-allnote').textContent = B === 1 ? 'one request' : B + ' requests × per request';
    $('kc-ms').textContent = (all / 3.35e12 * 1000).toFixed(all / 3.35e12 * 1000 >= 10 ? 0 : 1) + ' ms';
    var p = P[preset.value];
    var note = $('kc-note'), bw = $('kc-bw'), bc = $('kc-bc');
    if (p) {
      var w = p.w * 1e9, tot = w + all;
      bw.style.width = (w / tot * 100) + '%';
      bc.style.width = (all / tot * 100) + '%';
      note.textContent = 'Gray: weights in bf16 (≈ ' + fmt(w) + '). Teal: KV cache (' + fmt(all) + ', ' + (all / w).toFixed(all / w >= 10 ? 0 : 2) + '× the weights).';
    } else {
      bw.style.width = '0'; bc.style.width = '100%';
      note.textContent = 'Custom model: pick a preset to compare the cache with the weights.';
    }
  }
  preset.addEventListener('change', function () { load(); render(); });
  [iL, iH, id].forEach(function (el) {
    el.addEventListener('input', function () { preset.value = 'custom'; render(); });
  });
  [ib, iS, iB].forEach(function (el) { el.addEventListener('input', render); });
  load(); render();
})();
</script>
{{< /simulation >}}

The cache grows linearly with sequence length, and the per-token cost comes entirely from the model's architecture and precision. You can compute it from a config file without running a benchmark.

## Variations on the cache

In every variant below, keys and values still don't change once computed. The variants differ in how many there are, how they are stored, and which ones are kept.

{{< simulation title="Multi-head, grouped-query, and multi-query attention: how many K/V heads get cached" >}}
<svg class="dg" viewBox="0 0 760 222" role="img" aria-label="Multi-head, grouped-query and multi-query attention: eight query heads mapped onto eight, two, or one cached K/V heads" xmlns="http://www.w3.org/2000/svg">
<rect x="20" y="8" width="220" height="206" rx="8" class="b-panel" stroke-width="1.5"/>
<text x="130" y="30" font-size="13" font-weight="700" text-anchor="middle">Multi-head (MHA)</text>
<text x="130" y="50" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">query heads</text>
<line x1="39" y1="78" x2="39" y2="122" class="l" stroke-width="1.2"/>
<line x1="65" y1="78" x2="65" y2="122" class="l" stroke-width="1.2"/>
<line x1="91" y1="78" x2="91" y2="122" class="l" stroke-width="1.2"/>
<line x1="117" y1="78" x2="117" y2="122" class="l" stroke-width="1.2"/>
<line x1="143" y1="78" x2="143" y2="122" class="l" stroke-width="1.2"/>
<line x1="169" y1="78" x2="169" y2="122" class="l" stroke-width="1.2"/>
<line x1="195" y1="78" x2="195" y2="122" class="l" stroke-width="1.2"/>
<line x1="221" y1="78" x2="221" y2="122" class="l" stroke-width="1.2"/>
<rect x="29" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="55" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="81" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="107" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="133" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="159" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="185" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="211" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="29" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="39" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<rect x="55" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="65" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<rect x="81" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="91" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<rect x="107" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="117" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<rect x="133" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="143" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<rect x="159" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="169" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<rect x="185" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="195" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<rect x="211" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="221" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<text x="130" y="162" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">K/V heads (cached)</text>
<text x="130" y="186" font-size="13" font-weight="700" text-anchor="middle">8 K/V heads</text>
<text x="130" y="204" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">cache: 8 units</text>
<rect x="270" y="8" width="220" height="206" rx="8" class="b-panel" stroke-width="1.5"/>
<text x="380" y="30" font-size="13" font-weight="700" text-anchor="middle">Grouped-query (GQA)</text>
<text x="380" y="50" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">query heads</text>
<line x1="289" y1="78" x2="328" y2="122" class="l" stroke-width="1.2"/>
<line x1="315" y1="78" x2="328" y2="122" class="l" stroke-width="1.2"/>
<line x1="341" y1="78" x2="328" y2="122" class="l" stroke-width="1.2"/>
<line x1="367" y1="78" x2="328" y2="122" class="l" stroke-width="1.2"/>
<line x1="393" y1="78" x2="432" y2="122" class="l" stroke-width="1.2"/>
<line x1="419" y1="78" x2="432" y2="122" class="l" stroke-width="1.2"/>
<line x1="445" y1="78" x2="432" y2="122" class="l" stroke-width="1.2"/>
<line x1="471" y1="78" x2="432" y2="122" class="l" stroke-width="1.2"/>
<rect x="279" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="305" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="331" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="357" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="383" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="409" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="435" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="461" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="318" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="328" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<rect x="422" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="432" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<text x="380" y="162" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">K/V heads (cached)</text>
<text x="380" y="186" font-size="13" font-weight="700" text-anchor="middle">2 K/V heads</text>
<text x="380" y="204" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">cache: 2 units</text>
<rect x="520" y="8" width="220" height="206" rx="8" class="b-panel" stroke-width="1.5"/>
<text x="630" y="30" font-size="13" font-weight="700" text-anchor="middle">Multi-query (MQA)</text>
<text x="630" y="50" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">query heads</text>
<line x1="539" y1="78" x2="630" y2="122" class="l" stroke-width="1.2"/>
<line x1="565" y1="78" x2="630" y2="122" class="l" stroke-width="1.2"/>
<line x1="591" y1="78" x2="630" y2="122" class="l" stroke-width="1.2"/>
<line x1="617" y1="78" x2="630" y2="122" class="l" stroke-width="1.2"/>
<line x1="643" y1="78" x2="630" y2="122" class="l" stroke-width="1.2"/>
<line x1="669" y1="78" x2="630" y2="122" class="l" stroke-width="1.2"/>
<line x1="695" y1="78" x2="630" y2="122" class="l" stroke-width="1.2"/>
<line x1="721" y1="78" x2="630" y2="122" class="l" stroke-width="1.2"/>
<rect x="529" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="555" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="581" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="607" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="633" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="659" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="685" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="711" y="58" width="20" height="20" rx="4" class="b-q" stroke-width="1.5"/>
<rect x="620" y="122" width="10" height="22" rx="2" class="b-k" stroke-width="1.5"/>
<rect x="630" y="122" width="10" height="22" rx="2" class="b-v" stroke-width="1.5"/>
<text x="630" y="162" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">K/V heads (cached)</text>
<text x="630" y="186" font-size="13" font-weight="700" text-anchor="middle">1 K/V head</text>
<text x="630" y="204" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">cache: 1 unit</text>
</svg>
{{< /simulation >}}

- **Grouped-query attention (GQA)**: several query heads share one K head and one V head. Llama 3 70B has 64 query heads and 8 K/V heads, so each K/V head serves a group of 8 query heads, and the cache is 8× smaller than if every query head kept its own K and V. Quality loss is small, and most current models do this.
- **Multi-query attention (MQA)**: the extreme version, with a single K head and a single V head shared by all query heads. The cache is smaller still, at a somewhat larger quality cost.
- **Multi-head latent attention (MLA)** (DeepSeek-V2 and V3): instead of caching full per-head keys and values, the model caches one compressed latent vector per token per layer and expands it into keys and values during attention. DeepSeek-V3 stores 576 numbers per token per layer, about 70 KB per token across its 61 layers in bf16. Llama 3 70B needs about 330 KB.
- **KV cache quantization**: storing keys and values in fp8 instead of bf16 halves the cache with little quality loss. Serving engines such as vLLM support it as a configuration option.
- **Paged attention** (vLLM and similar servers): the cache is split into fixed-size blocks, like virtual memory pages, instead of one contiguous tensor per request. Blocks are allocated and freed as needed, which avoids fragmentation when many requests are in flight.
- **Sliding window attention** (the original Mistral 7B): each token attends only to the last N tokens, so older keys and values are evicted as new ones arrive. Memory stays bounded, and long-range context is lost.
- **Prompt caching**: when two requests share a long prefix, such as a system prompt, the second can start with the first one's cached keys and values for that prefix and skip most of its prefill.
- **Eviction**: some methods drop entries to keep the cache bounded. StreamingLLM keeps the first few tokens (which attract a lot of attention, the "attention sinks") plus a recent window. H2O keeps the "heavy hitter" tokens that receive the most attention. These trade some accuracy for memory. Production servers usually don't silently drop context: when memory runs out, vLLM preempts a request and later recomputes or swaps back its cache.

## Estimating the cache for your model

To estimate the cache for a model you plan to serve, open its `config.json`. Here are the relevant fields for Llama 3 8B:

```json
{
  "hidden_size": 4096,
  "num_attention_heads": 32,
  "num_hidden_layers": 32,
  "num_key_value_heads": 8,
  "torch_dtype": "bfloat16"
}
```

The head dimension is `hidden_size / num_attention_heads` = 128, unless the config sets `head_dim` explicitly. Plug in the numbers:

$$
2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 \text{ bytes} = 131{,}072 \text{ bytes} \approx 0.13 \text{ MB per token}
$$

An 8k-token request needs about 1.1 GB of cache. A full 128k-token request needs about 17 GB, more than the model's own 16 GB of weights.

Because of the causal mask, a token's key and value never change once computed, so the model computes them once and keeps them. Each step then runs one new token through the model instead of recomputing the whole sequence, and the price is memory that grows with every token of context. For how the cache is filled and consumed at serving time, see [the prefill and decode post](/posts/prefil-and-decode/).
