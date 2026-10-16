---
title: "Prefill and Decode: How an LLM Serves a Single Request"
summary: "An LLM request runs in two phases: prefill reads the whole prompt in one parallel pass, and decode writes the reply one token at a time. This post walks through both, why they hit different hardware limits, and how that shapes TTFT, tokens per second, and serving design."
categories: ["Post", "Blog"]
tags: ["llm", "inference", "prefill", "decode", "kv-cache", "autoregressive"]
date: 2026-10-03
draft: false
---

{{< katex >}}

Send `The quick brown fox` to an LLM and two different things happen. First the model reads your prompt. Then it writes the reply one token at a time. These are the **prefill** and **decode** phases. They have different costs and hit different hardware limits, and that explains why long prompts are slow to start, why streaming speed barely depends on prompt length, and why serving systems spend so much effort on KV cache memory.

I'll use one example throughout. The prompt is **The quick brown fox** (four tokens) and the model's reply is **jumps over the lazy dog** (five tokens). Where the KV cache comes from, needs a post of its own and is out of scope here. This post only uses the cache, and I explain what it does as we go.

## Generation is a loop

A language model writes one token at a time. At each step it reads all the text so far, predicts the next token, appends it, and repeats. This is called autoregressive generation: the model's own output becomes part of its next input.

{{< simulation title="Autoregressive generation: each step reads the whole context and predicts one token" >}}
<svg class="dg" viewBox="0 0 760 364" role="img" aria-label="Five steps of generation. The prompt The quick brown fox goes in and jumps comes out; each predicted token is appended to the next step's context." xmlns="http://www.w3.org/2000/svg">
<defs>
<marker id="pd1" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="ah" d="M 0 0 L 10 5 L 0 10 z"/></marker>
<marker id="pd1o" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="ah-out" d="M 0 0 L 10 5 L 0 10 z"/></marker>
</defs>
<text x="270" y="22" class="t-muted" font-size="12" font-weight="700" text-anchor="middle">context fed to the model</text>
<text x="585" y="22" class="t-muted" font-size="12" font-weight="700" text-anchor="middle">model</text>
<text x="704" y="22" class="t-muted" font-size="12" font-weight="700" text-anchor="middle">predicted</text>
<text x="14" y="57" class="t-pres" font-size="12" font-weight="700" text-anchor="start">prefill</text>
<rect x="84" y="36" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="108" y="57.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">The</text>
<rect x="136" y="36" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="160" y="57.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">quick</text>
<rect x="188" y="36" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="212" y="57.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">brown</text>
<rect x="240" y="36" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="264" y="57.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">fox</text>
<line x1="500" y1="53" x2="528" y2="53" class="l" stroke-width="1.5" marker-end="url(#pd1)"/>
<rect x="530" y="36" width="110" height="34" rx="6" class="b-op" stroke-width="1.5"/><text x="585" y="57.68" font-size="13" font-weight="600" text-anchor="middle">Transformer</text>
<line x1="640" y1="53" x2="664" y2="53" class="l" stroke-width="1.5" marker-end="url(#pd1)"/>
<rect x="666" y="36" width="76" height="34" rx="6" class="b-out" stroke-width="2"/><text x="704" y="57.68" class="t-out" font-size="13" font-weight="700" text-anchor="middle">jumps</text>
<path d="M 704 70 C 704 83, 316 79, 316 90" class="l-out" stroke-width="1.4" marker-end="url(#pd1o)" stroke-dasharray="4 3"/>
<text x="14" y="113" class="t-decs" font-size="12" font-weight="700" text-anchor="start">decode 1</text>
<rect x="84" y="92" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="108" y="113.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">The</text>
<rect x="136" y="92" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="160" y="113.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">quick</text>
<rect x="188" y="92" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="212" y="113.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">brown</text>
<rect x="240" y="92" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="264" y="113.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">fox</text>
<rect x="292" y="92" width="48" height="34" rx="6" class="b-dec" stroke-width="2.2"/><text x="316" y="113.32" class="t-dec" font-size="12" font-weight="700" text-anchor="middle">jumps</text>
<line x1="500" y1="109" x2="528" y2="109" class="l" stroke-width="1.5" marker-end="url(#pd1)"/>
<rect x="530" y="92" width="110" height="34" rx="6" class="b-op" stroke-width="1.5"/><text x="585" y="113.68" font-size="13" font-weight="600" text-anchor="middle">Transformer</text>
<line x1="640" y1="109" x2="664" y2="109" class="l" stroke-width="1.5" marker-end="url(#pd1)"/>
<rect x="666" y="92" width="76" height="34" rx="6" class="b-out" stroke-width="2"/><text x="704" y="113.68" class="t-out" font-size="13" font-weight="700" text-anchor="middle">over</text>
<path d="M 704 126 C 704 139, 368 135, 368 146" class="l-out" stroke-width="1.4" marker-end="url(#pd1o)" stroke-dasharray="4 3"/>
<text x="14" y="169" class="t-decs" font-size="12" font-weight="700" text-anchor="start">decode 2</text>
<rect x="84" y="148" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="108" y="169.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">The</text>
<rect x="136" y="148" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="160" y="169.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">quick</text>
<rect x="188" y="148" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="212" y="169.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">brown</text>
<rect x="240" y="148" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="264" y="169.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">fox</text>
<rect x="292" y="148" width="48" height="34" rx="6" class="b-dec" stroke-width="1.5"/><text x="316" y="169.32" class="t-dec" font-size="12" font-weight="600" text-anchor="middle">jumps</text>
<rect x="344" y="148" width="48" height="34" rx="6" class="b-dec" stroke-width="2.2"/><text x="368" y="169.32" class="t-dec" font-size="12" font-weight="700" text-anchor="middle">over</text>
<line x1="500" y1="165" x2="528" y2="165" class="l" stroke-width="1.5" marker-end="url(#pd1)"/>
<rect x="530" y="148" width="110" height="34" rx="6" class="b-op" stroke-width="1.5"/><text x="585" y="169.68" font-size="13" font-weight="600" text-anchor="middle">Transformer</text>
<line x1="640" y1="165" x2="664" y2="165" class="l" stroke-width="1.5" marker-end="url(#pd1)"/>
<rect x="666" y="148" width="76" height="34" rx="6" class="b-out" stroke-width="2"/><text x="704" y="169.68" class="t-out" font-size="13" font-weight="700" text-anchor="middle">the</text>
<path d="M 704 182 C 704 195, 420 191, 420 202" class="l-out" stroke-width="1.4" marker-end="url(#pd1o)" stroke-dasharray="4 3"/>
<text x="14" y="225" class="t-decs" font-size="12" font-weight="700" text-anchor="start">decode 3</text>
<rect x="84" y="204" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="108" y="225.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">The</text>
<rect x="136" y="204" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="160" y="225.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">quick</text>
<rect x="188" y="204" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="212" y="225.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">brown</text>
<rect x="240" y="204" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="264" y="225.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">fox</text>
<rect x="292" y="204" width="48" height="34" rx="6" class="b-dec" stroke-width="1.5"/><text x="316" y="225.32" class="t-dec" font-size="12" font-weight="600" text-anchor="middle">jumps</text>
<rect x="344" y="204" width="48" height="34" rx="6" class="b-dec" stroke-width="1.5"/><text x="368" y="225.32" class="t-dec" font-size="12" font-weight="600" text-anchor="middle">over</text>
<rect x="396" y="204" width="48" height="34" rx="6" class="b-dec" stroke-width="2.2"/><text x="420" y="225.32" class="t-dec" font-size="12" font-weight="700" text-anchor="middle">the</text>
<line x1="500" y1="221" x2="528" y2="221" class="l" stroke-width="1.5" marker-end="url(#pd1)"/>
<rect x="530" y="204" width="110" height="34" rx="6" class="b-op" stroke-width="1.5"/><text x="585" y="225.68" font-size="13" font-weight="600" text-anchor="middle">Transformer</text>
<line x1="640" y1="221" x2="664" y2="221" class="l" stroke-width="1.5" marker-end="url(#pd1)"/>
<rect x="666" y="204" width="76" height="34" rx="6" class="b-out" stroke-width="2"/><text x="704" y="225.68" class="t-out" font-size="13" font-weight="700" text-anchor="middle">lazy</text>
<path d="M 704 238 C 704 251, 472 247, 472 258" class="l-out" stroke-width="1.4" marker-end="url(#pd1o)" stroke-dasharray="4 3"/>
<text x="14" y="281" class="t-decs" font-size="12" font-weight="700" text-anchor="start">decode 4</text>
<rect x="84" y="260" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="108" y="281.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">The</text>
<rect x="136" y="260" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="160" y="281.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">quick</text>
<rect x="188" y="260" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="212" y="281.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">brown</text>
<rect x="240" y="260" width="48" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="264" y="281.32" class="t-pre" font-size="12" font-weight="600" text-anchor="middle">fox</text>
<rect x="292" y="260" width="48" height="34" rx="6" class="b-dec" stroke-width="1.5"/><text x="316" y="281.32" class="t-dec" font-size="12" font-weight="600" text-anchor="middle">jumps</text>
<rect x="344" y="260" width="48" height="34" rx="6" class="b-dec" stroke-width="1.5"/><text x="368" y="281.32" class="t-dec" font-size="12" font-weight="600" text-anchor="middle">over</text>
<rect x="396" y="260" width="48" height="34" rx="6" class="b-dec" stroke-width="1.5"/><text x="420" y="281.32" class="t-dec" font-size="12" font-weight="600" text-anchor="middle">the</text>
<rect x="448" y="260" width="48" height="34" rx="6" class="b-dec" stroke-width="2.2"/><text x="472" y="281.32" class="t-dec" font-size="12" font-weight="700" text-anchor="middle">lazy</text>
<line x1="500" y1="277" x2="528" y2="277" class="l" stroke-width="1.5" marker-end="url(#pd1)"/>
<rect x="530" y="260" width="110" height="34" rx="6" class="b-op" stroke-width="1.5"/><text x="585" y="281.68" font-size="13" font-weight="600" text-anchor="middle">Transformer</text>
<line x1="640" y1="277" x2="664" y2="277" class="l" stroke-width="1.5" marker-end="url(#pd1)"/>
<rect x="666" y="260" width="76" height="34" rx="6" class="b-out" stroke-width="2"/><text x="704" y="281.68" class="t-out" font-size="13" font-weight="700" text-anchor="middle">dog</text>
<rect x="120" y="324" width="14" height="14" rx="3" class="b-pre" stroke-width="1.5"/>
<text x="140" y="335" class="t-muted" font-size="12" font-weight="400" text-anchor="start">prompt</text>
<rect x="200.4" y="324" width="14" height="14" rx="3" class="b-dec" stroke-width="1.5"/>
<text x="220.4" y="335" class="t-muted" font-size="12" font-weight="400" text-anchor="start">written by the model earlier</text>
<rect x="421.6" y="324" width="14" height="14" rx="3" class="b-out" stroke-width="1.5"/>
<text x="441.6" y="335" class="t-muted" font-size="12" font-weight="400" text-anchor="start">predicted from this context</text>
<text x="380" y="354" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">Dashed arrow: each prediction is appended to the next step's context.</text>
</svg>
{{< /simulation >}}

The first row is the prompt going in. The model predicts `jumps`. In the second row, `jumps` has joined the context and the model predicts `over`, and so on. Each row's input is the previous row's input plus one token.

In probability terms, the reply is written as a chain, and each link conditions on everything before it:

$$
\begin{aligned}
P(\text{jumps, over, the, lazy, dog} \mid \text{prompt})
&= P(\text{jumps} \mid \text{prompt}) \\
&\times P(\text{over} \mid \text{prompt, jumps}) \\
&\times P(\text{the} \mid \text{prompt, jumps, over}) \\
&\times \cdots
\end{aligned}
$$
Each factor is a full probability distribution over the model's vocabulary. After `The quick brown`, the model puts most of its probability on words that fit the idiom. A token depends only on the tokens before it, never on tokens after it. That one-directional rule is what makes the rest of this post work.

Taken literally, the diagram describes a wasteful process. Row 5 feeds eight tokens through the model, and seven of them were already processed in row 4. The fix is to remember the intermediate results of the old tokens in a **KV cache**, which stores two vectors per token per layer, a key and a value, that later tokens read when they attend. With a cache, the model has two distinct jobs:

- **Prefill**: process the whole prompt once, fill the cache, and predict the first token. That is row 1.
- **Decode**: for every later token, push only the newest token through the model, reuse the cache for everything older, and add one new entry. That is rows 2 to 5.

## Prefill: the whole prompt at once

The prompt tokens are all known up front, so nothing forces the model to read them one by one. Prefill runs them through the network together.

Suppose the model has 4 layers. Within a layer, all 4 tokens are processed side by side. The layers themselves still run in order, because layer 2 needs the output of layer 1.

{{< simulation title="Prefill: tokens run in parallel inside each layer, layers run in sequence" >}}
<svg class="dg" viewBox="0 0 760 404" role="img" aria-label="Prefill with 4 layers. All four prompt tokens pass through each layer together; layers run one after another. Every layer writes keys and values to the cache, and the last position predicts jumps." xmlns="http://www.w3.org/2000/svg">
<defs>
<marker id="pd2" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="ah" d="M 0 0 L 10 5 L 0 10 z"/></marker>
<marker id="pd2p" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="ah-pre" d="M 0 0 L 10 5 L 0 10 z"/></marker>
<marker id="pd2o" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="ah-out" d="M 0 0 L 10 5 L 0 10 z"/></marker>
</defs>
<text x="343" y="22" class="t-muted" font-size="12" font-weight="700" text-anchor="middle">4 prompt tokens, side by side</text>
<text x="697" y="22" class="t-muted" font-size="12" font-weight="700" text-anchor="middle">cache writes</text>
<text x="112" y="65" font-size="13" font-weight="700" text-anchor="end">Layer 1</text>
<rect x="130" y="40" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="178" y="64.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">The</text>
<line x1="178" y1="82" x2="178" y2="100" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<rect x="240" y="40" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="288" y="64.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">quick</text>
<line x1="288" y1="82" x2="288" y2="100" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<rect x="350" y="40" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="398" y="64.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">brown</text>
<line x1="398" y1="82" x2="398" y2="100" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<rect x="460" y="40" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="508" y="64.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">fox</text>
<line x1="508" y1="82" x2="508" y2="100" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<text x="575" y="65" class="t-pres" font-size="13" font-weight="700" text-anchor="start">round 1</text>
<rect x="652" y="46" width="90" height="28" rx="6" class="b-tok" stroke-width="1.5"/><text x="697" y="64.32" font-size="12" font-weight="600" text-anchor="middle">K, V × 4</text>
<text x="112" y="127" font-size="13" font-weight="700" text-anchor="end">Layer 2</text>
<rect x="130" y="102" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="178" y="126.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">The</text>
<line x1="178" y1="144" x2="178" y2="162" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<rect x="240" y="102" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="288" y="126.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">quick</text>
<line x1="288" y1="144" x2="288" y2="162" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<rect x="350" y="102" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="398" y="126.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">brown</text>
<line x1="398" y1="144" x2="398" y2="162" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<rect x="460" y="102" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="508" y="126.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">fox</text>
<line x1="508" y1="144" x2="508" y2="162" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<text x="575" y="127" class="t-pres" font-size="13" font-weight="700" text-anchor="start">round 2</text>
<rect x="652" y="108" width="90" height="28" rx="6" class="b-tok" stroke-width="1.5"/><text x="697" y="126.32" font-size="12" font-weight="600" text-anchor="middle">K, V × 4</text>
<text x="112" y="189" font-size="13" font-weight="700" text-anchor="end">Layer 3</text>
<rect x="130" y="164" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="178" y="188.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">The</text>
<line x1="178" y1="206" x2="178" y2="224" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<rect x="240" y="164" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="288" y="188.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">quick</text>
<line x1="288" y1="206" x2="288" y2="224" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<rect x="350" y="164" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="398" y="188.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">brown</text>
<line x1="398" y1="206" x2="398" y2="224" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<rect x="460" y="164" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="508" y="188.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">fox</text>
<line x1="508" y1="206" x2="508" y2="224" class="l-pre" stroke-width="1.5" marker-end="url(#pd2p)"/>
<text x="575" y="189" class="t-pres" font-size="13" font-weight="700" text-anchor="start">round 3</text>
<rect x="652" y="170" width="90" height="28" rx="6" class="b-tok" stroke-width="1.5"/><text x="697" y="188.32" font-size="12" font-weight="600" text-anchor="middle">K, V × 4</text>
<text x="112" y="251" font-size="13" font-weight="700" text-anchor="end">Layer 4</text>
<rect x="130" y="226" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="178" y="250.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">The</text>
<rect x="240" y="226" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="288" y="250.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">quick</text>
<rect x="350" y="226" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="398" y="250.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">brown</text>
<rect x="460" y="226" width="96" height="40" rx="6" class="b-pre" stroke-width="1.5"/><text x="508" y="250.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">fox</text>
<text x="575" y="251" class="t-pres" font-size="13" font-weight="700" text-anchor="start">round 4</text>
<rect x="652" y="232" width="90" height="28" rx="6" class="b-tok" stroke-width="1.5"/><text x="697" y="250.32" font-size="12" font-weight="600" text-anchor="middle">K, V × 4</text>
<path d="M 697 262 L 697 314" class="l" stroke-width="1.5" marker-end="url(#pd2)"/>
<line x1="697" y1="74" x2="697" y2="108" class="l-faint" stroke-width="1.2" stroke-dasharray="3 3"/>
<line x1="697" y1="136" x2="697" y2="170" class="l-faint" stroke-width="1.2" stroke-dasharray="3 3"/>
<line x1="697" y1="198" x2="697" y2="232" class="l-faint" stroke-width="1.2" stroke-dasharray="3 3"/>
<rect x="622" y="316" width="120" height="44" rx="6" class="b-tok" stroke-width="1.5"/>
<text x="682" y="334" font-size="13" font-weight="700" text-anchor="middle">KV cache</text>
<text x="682" y="351" class="t-muted" font-size="11" font-weight="400" text-anchor="middle">4 tokens × 4 layers</text>
<line x1="508" y1="272" x2="508" y2="314" class="l-out" stroke-width="1.6" marker-end="url(#pd2o)"/>
<text x="516" y="298" class="t-muted" font-size="11" font-weight="400" text-anchor="start">last position</text>
<rect x="408" y="316" width="200" height="44" rx="6" class="b-out" stroke-width="2"/>
<text x="508" y="343" class="t-out" font-size="13" font-weight="700" text-anchor="middle">first token: “jumps”</text>
<text x="380" y="392" class="t-muted" font-size="12" font-weight="400" text-anchor="middle">Tokens run in parallel within a layer. Layers still run in order, so there are 4 rounds, not 16.</text>
</svg>
{{< /simulation >}}

Two things come out of prefill. One is the KV cache: the keys and values of every prompt token at every layer, ready for decode to read. The other is a prediction for the first output token, taken from the last prompt position.

Prefill time grows with prompt length, because it is a large amount of arithmetic. Very short prompts don't fill the GPU, so a 4-token and a 40-token prompt take about the same time. Once the prompt is big enough to keep the GPU busy, time grows roughly in proportion to its length. A 10,000-token prompt makes you wait noticeably longer than a 100-token one, and the wait happens before any output appears.

## Decode: one token per step

After prefill, the model predicts one token at a time, and each token depends on the one before it, so these steps cannot run in parallel. At each step only the newest token goes through the model. It attends to the cache for everything older, and its own key and value are added to the cache.

Step through the example below. The first step is prefill, and the next four are decode steps.

{{< simulation title="Prefill, then decode: what goes through the model at each step" >}}
<div id="pd-widget">
<style>
#pd-widget{color:var(--dg-ink);font-family:ui-sans-serif,system-ui,sans-serif}
#pd-widget .pd-tabs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:16px}
#pd-widget .pd-tab{padding:4px 10px;font-size:12px;font-weight:700;border-radius:999px;border:1.5px solid var(--dg-faint);background:transparent;color:var(--dg-muted);cursor:pointer}
#pd-widget .pd-tab.t-pre.on{background:var(--dg-pre);border-color:var(--dg-pre);color:var(--dg-on-pre)}
#pd-widget .pd-tab.t-dec.on{background:var(--dg-dec);border-color:var(--dg-dec);color:var(--dg-on-dec)}
#pd-widget .pd-seq{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:14px}
#pd-widget .pd-col{display:flex;flex-direction:column;align-items:center;gap:4px;width:64px}
#pd-widget .pd-pill{width:64px;height:40px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:700;box-sizing:border-box;border:2px solid transparent;transition:background-color .2s,border-color .2s,color .2s}
#pd-widget .pd-cap{font-size:11px;color:var(--dg-muted);height:14px}
#pd-widget .s-proc.k-p{background:var(--dg-pre);border-color:var(--dg-pre);color:var(--dg-on-pre)}
#pd-widget .s-proc.k-g{background:var(--dg-dec);border-color:var(--dg-dec);color:var(--dg-on-dec)}
#pd-widget .s-cache{background:var(--dg-tok-bg);color:var(--dg-muted)}
#pd-widget .s-cache.k-p{border-color:var(--dg-pre)}
#pd-widget .s-cache.k-g{border-color:var(--dg-dec)}
#pd-widget .s-out{background:var(--dg-out-bg);border-color:var(--dg-out);color:var(--dg-out-ink)}
#pd-widget .s-future{background:transparent;border:2px dashed var(--dg-faint);color:var(--dg-muted)}
#pd-widget .pd-legend{display:flex;flex-wrap:wrap;gap:8px 16px;font-size:12px;color:var(--dg-muted);margin-bottom:16px}
#pd-widget .pd-legend i{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin-right:5px;box-sizing:border-box;border:2px solid}
#pd-widget .pd-l1{font-size:15px;font-weight:700;margin-bottom:4px}
#pd-widget .pd-l2{font-size:14px;color:var(--dg-muted);margin-bottom:14px;min-height:20px}
#pd-widget .pd-cache{display:flex;align-items:center;gap:10px;margin-bottom:16px;font-size:12px;color:var(--dg-muted)}
#pd-widget .pd-slots{display:flex;gap:4px}
#pd-widget .pd-slot{width:22px;height:14px;border-radius:3px;border:1.5px dashed var(--dg-faint);box-sizing:border-box;transition:background-color .2s,border-color .2s}
#pd-widget .pd-slot.f-p{background:var(--dg-pre-bg);border:1.5px solid var(--dg-pre)}
#pd-widget .pd-slot.f-g{background:var(--dg-dec-bg);border:1.5px solid var(--dg-dec)}
#pd-widget .pd-slot.f-new{box-shadow:0 0 0 2px var(--dg-out)}
#pd-widget button.pd-btn{padding:8px 14px;font-size:14px;font-weight:600;border-radius:8px;border:1px solid var(--dg-faint);background:var(--dg-surface);color:var(--dg-ink);cursor:pointer;margin:0 8px 6px 0}
#pd-widget button.pd-primary{background:var(--dg-dec);border-color:var(--dg-dec);color:var(--dg-on-dec)}
#pd-widget button:disabled{opacity:.45;cursor:not-allowed}
</style>
<div class="pd-tabs" id="pd-tabs"></div>
<div class="pd-seq" id="pd-seq"></div>
<div class="pd-legend">
<span><i style="background:var(--dg-pre);border-color:var(--dg-pre)"></i>prompt token going through the model</span>
<span><i style="background:var(--dg-dec);border-color:var(--dg-dec)"></i>newest token going through the model</span>
<span><i style="background:var(--dg-tok-bg);border-color:var(--dg-tok)"></i>already in the KV cache</span>
<span><i style="background:var(--dg-out-bg);border-color:var(--dg-out)"></i>predicted this step</span>
</div>
<div class="pd-l1" id="pd-l1"></div>
<div class="pd-l2" id="pd-l2"></div>
<div class="pd-cache"><span>KV cache</span><div class="pd-slots" id="pd-slots"></div><span id="pd-n"></span></div>
<div>
<button type="button" class="pd-btn" id="pd-prev">← Back</button>
<button type="button" class="pd-btn pd-primary" id="pd-next">Next step →</button>
<button type="button" class="pd-btn" id="pd-reset">Reset</button>
</div>
<script>
(function () {
  var T = ['The','quick','brown','fox','jumps','over','the','lazy','dog'];
  var P = 4, MAX = 4, s = 0;
  function $(id) { return document.getElementById(id); }
  var seq = $('pd-seq'), tabs = $('pd-tabs'), slots = $('pd-slots');
  var l1 = $('pd-l1'), l2 = $('pd-l2'), nEl = $('pd-n');
  var prev = $('pd-prev'), next = $('pd-next');
  function state(i) {
    if (i === P + s) return 'out';
    if (i > P + s) return 'future';
    if (s === 0) return 'proc';
    if (i === P + s - 1) return 'proc';
    return 'cache';
  }
  var caps = { proc: 'input', cache: 'cached', out: 'predicted', future: '' };
  for (var k = 0; k <= MAX; k++) {
    var b = document.createElement('button');
    b.type = 'button';
    b.className = 'pd-tab ' + (k === 0 ? 't-pre' : 't-dec');
    b.textContent = k === 0 ? 'Prefill' : 'Decode ' + k;
    b.setAttribute('data-s', k);
    b.addEventListener('click', function () { s = +this.getAttribute('data-s'); render(); });
    tabs.appendChild(b);
  }
  function render() {
    seq.innerHTML = '';
    for (var i = 0; i < T.length; i++) {
      var st = state(i);
      var col = document.createElement('div'); col.className = 'pd-col';
      var pill = document.createElement('div');
      pill.className = 'pd-pill ' + (i < P ? 'k-p' : 'k-g') + ' s-' + st;
      pill.textContent = st === 'future' ? '' : T[i];
      var cap = document.createElement('div'); cap.className = 'pd-cap'; cap.textContent = caps[st];
      col.appendChild(pill); col.appendChild(cap); seq.appendChild(col);
    }
    var filled = P + s;
    slots.innerHTML = '';
    for (var j = 0; j < P + MAX; j++) {
      var sl = document.createElement('div');
      sl.className = 'pd-slot' + (j < filled ? (j < P ? ' f-p' : ' f-g') : '') +
        ((s === 0 ? j < P : j === filled - 1) ? ' f-new' : '');
      slots.appendChild(sl);
    }
    nEl.textContent = filled + ' of ' + (P + MAX) + ' entries';
    if (s === 0) {
      l1.textContent = 'Prefill: all 4 prompt tokens go through the model together.';
      l2.textContent = 'Cache: 0 → 4 entries. Predicted: “' + T[P] + '”.';
    } else {
      l1.textContent = 'Decode step ' + s + ': only “' + T[P + s - 1] + '” goes through the model.';
      l2.textContent = 'It attends to the ' + (P + s - 1) + ' cached entries plus itself. Cache: ' + (P + s - 1) + ' → ' + (P + s) + ' entries. Predicted: “' + T[P + s] + '”.';
    }
    var tb = tabs.children;
    for (var m = 0; m < tb.length; m++) tb[m].className = tb[m].className.replace(' on', '') + (m === s ? ' on' : '');
    prev.disabled = s === 0;
    next.disabled = s === MAX;
    next.textContent = s === MAX ? 'Done' : 'Next step →';
  }
  next.addEventListener('click', function () { if (s < MAX) { s++; render(); } });
  prev.addEventListener('click', function () { if (s > 0) { s--; render(); } });
  $('pd-reset').addEventListener('click', function () { s = 0; render(); });
  render();
})();
</script>
</div>
{{< /simulation >}}

After prefill the cache holds 4 entries, one per prompt token. Each decode step adds one more, so after 4 decode steps it holds 8. The token written last is never in the cache yet, because it only goes through the model, and gets its entry, on the following step.

The work per step is roughly constant: one token through the model, plus attention over a cache that grows by one entry. That is why decode stays cheap per step, and why memory is its main cost. Every step reads the cache, and the cache gets bigger all the time.

## Timeline of one request

Here is a whole request on a time axis. It shows one long prefill step followed by many short decode steps.

{{< simulation title="Wall-clock view of one request: one long prefill step, then many short decode steps" >}}
<svg class="dg" viewBox="0 0 760 236" role="img" aria-label="Timeline of one request. A long prefill bar ends at about 0.5 seconds, when the first token appears, followed by 199 short decode steps ending at about 5.5 seconds." xmlns="http://www.w3.org/2000/svg">
<defs>
<marker id="pd4" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="ah" d="M 0 0 L 10 5 L 0 10 z"/></marker>
</defs>
<line x1="40" y1="170" x2="744" y2="170" class="l" stroke-width="1.5" marker-end="url(#pd4)"/>
<rect x="40" y="70" width="200" height="100" rx="6" class="s-pre" stroke-width="1"/>
<text x="140" y="112" class="t-on-pre" font-size="17" font-weight="700" text-anchor="middle">PREFILL</text>
<text x="140" y="134" class="t-on-pre" font-size="12" font-weight="400" text-anchor="middle">2,000 prompt tokens</text>
<text x="140" y="150" class="t-on-pre" font-size="12" font-weight="400" text-anchor="middle">in one pass</text>
<rect x="250" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="270" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="290" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="310" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="330" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="350" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="370" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="390" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="410" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="430" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="500" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<rect x="520" y="130" width="14" height="40" rx="3" class="b-dec" stroke-width="1.2"/>
<text x="470" y="160" class="t-muted" font-size="18" font-weight="700" text-anchor="middle">…</text>
<path d="M 250 124 L 250 118 L 534 118 L 534 124" class="l-dec" stroke-width="1.5"/>
<text x="392" y="108" class="t-decs" font-size="13" font-weight="700" text-anchor="middle">DECODE: 199 steps × ≈ 25 ms ≈ 5 s</text>
<line x1="240" y1="40" x2="240" y2="170" class="l" stroke-width="1.2" stroke-dasharray="3 3"/>
<circle cx="240" cy="170" r="5" class="b-out" stroke-width="2"/>
<text x="246" y="52" font-size="12" font-weight="700" text-anchor="start">TTFT ≈ 0.5 s: the first token appears</text>
<line x1="560" y1="100" x2="560" y2="170" class="l" stroke-width="1.2" stroke-dasharray="3 3"/>
<circle cx="560" cy="170" r="5" class="b-out" stroke-width="2"/>
<text x="40" y="192" class="t-muted" font-size="12" font-weight="400" text-anchor="middle">t = 0</text>
<text x="240" y="192" class="t-muted" font-size="12" font-weight="400" text-anchor="middle">0.5 s</text>
<text x="560" y="192" font-size="12" font-weight="600" text-anchor="middle">≈ 5.5 s: reply complete</text>
<rect x="546" y="38" width="14" height="14" rx="3" class="s-pre" stroke-width="1"/>
<text x="566" y="49" class="t-pres" font-size="12" font-weight="600" text-anchor="start">Prefill: one long step.</text>
<rect x="546" y="60" width="14" height="14" rx="3" class="b-dec" stroke-width="1.2"/>
<text x="566" y="71" class="t-decs" font-size="12" font-weight="600" text-anchor="start">Decode: many short steps.</text>
<text x="380" y="224" class="t-muted" font-size="12" font-weight="400" text-anchor="middle" font-style="italic">Illustrative numbers for a 200-token reply. Not to scale.</text>
</svg>
{{< /simulation >}}

In this diagram:

- **TTFT lives inside the prefill bar.** The model cannot emit a first token until it has read the whole prompt. A 1-token prompt feels instant, and a 10,000-token prompt does not.
- **Decode steps are all about the same length.** Step time creeps up as the cache grows. It climbs faster once the cache gets large enough to compete with the model weights for GPU memory.
- **The phases add up.** Total time is the prefill time plus the decode steps. A faster prefill lowers TTFT and leaves the decode speed alone. A faster decode step speeds up streaming and leaves TTFT alone.

## Side by side

{{< simulation title="Prefill vs decode: same model, different shape of work" >}}
<svg class="dg" viewBox="0 0 760 332" role="img" aria-label="Prefill sends all four prompt tokens through the transformer in one batched pass, writing four cache entries and predicting jumps. Decode sends only jumps through, reads the four cached entries, adds one entry and predicts over." xmlns="http://www.w3.org/2000/svg">
<defs>
<marker id="pd5" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="ah" d="M 0 0 L 10 5 L 0 10 z"/></marker>
<marker id="pd5p" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="ah-pre" d="M 0 0 L 10 5 L 0 10 z"/></marker>
<marker id="pd5d" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="ah-dec" d="M 0 0 L 10 5 L 0 10 z"/></marker>
</defs>
<rect x="20" y="14" width="350" height="36" rx="6" class="b-pre" stroke-width="1.5"/>
<text x="195" y="37" class="t-pre" font-size="14" font-weight="700" text-anchor="middle">PREFILL: whole prompt, in parallel</text>
<rect x="390" y="14" width="350" height="36" rx="6" class="b-dec" stroke-width="1.5"/>
<text x="565" y="37" class="t-dec" font-size="14" font-weight="700" text-anchor="middle">DECODE: one token per step</text>
<text x="40" y="76" class="t-muted" font-size="11" font-weight="400" text-anchor="start">input: 4 new tokens</text>
<rect x="40" y="84" width="70" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="75" y="105.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">The</text>
<line x1="75" y1="120" x2="150" y2="158" class="l-pre" stroke-width="2" marker-end="url(#pd5p)"/>
<rect x="116" y="84" width="70" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="151" y="105.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">quick</text>
<line x1="151" y1="120" x2="180" y2="158" class="l-pre" stroke-width="2" marker-end="url(#pd5p)"/>
<rect x="192" y="84" width="70" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="227" y="105.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">brown</text>
<line x1="227" y1="120" x2="210" y2="158" class="l-pre" stroke-width="2" marker-end="url(#pd5p)"/>
<rect x="268" y="84" width="70" height="34" rx="6" class="b-pre" stroke-width="1.5"/><text x="303" y="105.68" class="t-pre" font-size="13" font-weight="600" text-anchor="middle">fox</text>
<line x1="303" y1="120" x2="240" y2="158" class="l-pre" stroke-width="2" marker-end="url(#pd5p)"/>
<rect x="60" y="160" width="270" height="56" rx="6" class="b-op" stroke-width="2"/>
<text x="195" y="186" font-size="15" font-weight="600" text-anchor="middle">Transformer</text>
<text x="195" y="205" class="t-muted" font-size="12" font-weight="400" text-anchor="middle">4 tokens, one batched pass</text>
<line x1="160" y1="216" x2="120" y2="246" class="l" stroke-width="1.5" marker-end="url(#pd5)"/>
<line x1="230" y1="216" x2="280" y2="246" class="l" stroke-width="1.5" marker-end="url(#pd5)"/>
<rect x="30" y="248" width="166" height="40" rx="6" class="b-tok" stroke-width="1.5"/><text x="113" y="272.32" font-size="12" font-weight="600" text-anchor="middle">writes 4 cache entries</text>
<rect x="210" y="248" width="140" height="40" rx="6" class="b-out" stroke-width="1.5"/><text x="280" y="272.32" class="t-out" font-size="12" font-weight="700" text-anchor="middle">predicts “jumps”</text>
<text x="195" y="316" class="t-pres" font-size="13" font-weight="700" text-anchor="middle" font-style="italic">limited by compute</text>
<rect x="404" y="78" width="232" height="46" rx="8" class="b-panel" stroke-width="1.2" stroke-dasharray="4 3"/>
<text x="410" y="72" class="t-muted" font-size="11" font-weight="400" text-anchor="start">read from the cache</text>
<text x="710" y="72" class="t-muted" font-size="11" font-weight="400" text-anchor="end">new input</text>
<rect x="410" y="84" width="52" height="34" rx="6" class="b-tok" stroke-width="1.5"/>
<text x="436" y="105" class="t-muted" font-size="11" font-weight="600" text-anchor="middle">The</text>
<rect x="466" y="84" width="52" height="34" rx="6" class="b-tok" stroke-width="1.5"/>
<text x="492" y="105" class="t-muted" font-size="11" font-weight="600" text-anchor="middle">quick</text>
<rect x="522" y="84" width="52" height="34" rx="6" class="b-tok" stroke-width="1.5"/>
<text x="548" y="105" class="t-muted" font-size="11" font-weight="600" text-anchor="middle">brown</text>
<rect x="578" y="84" width="52" height="34" rx="6" class="b-tok" stroke-width="1.5"/>
<text x="604" y="105" class="t-muted" font-size="11" font-weight="600" text-anchor="middle">fox</text>
<rect x="644" y="84" width="66" height="34" rx="6" class="s-dec" stroke-width="2"/>
<text x="677" y="105.5" class="t-on-dec" font-size="13" font-weight="700" text-anchor="middle">jumps</text>
<line x1="520" y1="126" x2="540" y2="158" class="l" stroke-width="1.5" marker-end="url(#pd5)" stroke-dasharray="4 3"/>
<line x1="677" y1="120" x2="620" y2="158" class="l-dec" stroke-width="2" marker-end="url(#pd5d)"/>
<rect x="430" y="160" width="270" height="56" rx="6" class="b-op" stroke-width="2"/>
<text x="565" y="186" font-size="15" font-weight="600" text-anchor="middle">Transformer</text>
<text x="565" y="205" class="t-muted" font-size="12" font-weight="400" text-anchor="middle">1 new token, reads the cache</text>
<line x1="530" y1="216" x2="500" y2="246" class="l" stroke-width="1.5" marker-end="url(#pd5)"/>
<line x1="600" y1="216" x2="650" y2="246" class="l" stroke-width="1.5" marker-end="url(#pd5)"/>
<rect x="410" y="248" width="150" height="40" rx="6" class="b-tok" stroke-width="1.5"/><text x="485" y="272.32" font-size="12" font-weight="600" text-anchor="middle">adds 1 cache entry</text>
<rect x="580" y="248" width="140" height="40" rx="6" class="b-out" stroke-width="1.5"/><text x="650" y="272.32" class="t-out" font-size="12" font-weight="700" text-anchor="middle">predicts “over”</text>
<text x="565" y="316" class="t-decs" font-size="13" font-weight="700" text-anchor="middle" font-style="italic">limited by memory bandwidth</text>
</svg>
{{< /simulation >}}

| | Prefill | Decode |
| --- | --- | --- |
| Tokens per pass | The whole prompt | One |
| Shape of the work | A few large matrix multiplications | Many small, repeated steps |
| Limited by | Compute | Memory bandwidth |
| KV cache | Writes one entry per prompt token | Appends one entry per step |
| Latency it controls | Time to first token | Time per output token |

## The metrics

Three numbers show up on every LLM serving dashboard.

**TTFT (time to first token)** is the time from sending the request to seeing the first output token. To a first approximation it is the prefill time, plus any time the request spent waiting in a queue. It grows with prompt length. At very long contexts it grows faster than linearly, because attention cost grows with the square of the sequence length.

**Tokens per second (TPS)** is the streaming speed after the first token, about `1 / decode step time`. For a given model and hardware it is mostly independent of prompt length, though it does drift down at very long contexts as the cache grows.

**Total response time** is TTFT plus the remaining decode steps: `TTFT + (output tokens − 1) × step time`. The first output token comes out of prefill, so decode only has to produce the rest. A server can have a fast TTFT and a slow TPS, or the reverse, because the two metrics come from different phases. For a chatbot, TTFT is what the user stares at. For throughput per GPU, decode step time matters more.

## Why the two phases hit different limits

Both phases run on the same GPU, and they stress it in different ways.

Prefill is **compute-bound**. A 1,000-token prompt multiplies each weight matrix by 1,000 token vectors at once, so every weight the GPU loads from memory gets reused 1,000 times. The GPU's arithmetic units are the bottleneck, and batching more requests together does not help once they are saturated.

Decode is **memory-bandwidth-bound**. One step multiplies the same weights by a single token vector, so each weight loaded from memory is used once and then discarded. The step also reads the whole KV cache. Most of the step time goes to moving bytes, with little arithmetic to do on them. The way to get more out of the GPU is to run many requests' decode steps together, so one load of the weights serves all of them. This is what continuous batching does.

The cache is the second memory cost. It lives in GPU memory next to the model weights, and every request in flight has its own. Longer contexts mean bigger caches, fewer concurrent requests, and slower steps. A very long context is a problem mostly because of memory, and arithmetic is secondary. The exact size depends on the model, and I don't cover the formula here

## What this explains in practice

- **Continuous batching**: the server mixes decode steps from many requests into one GPU batch. It works because decode steps from different requests are independent, and batching them amortizes the weight loading.
- **Prompt caching**: if many requests share a long prefix, such as a system prompt, the server can keep that prefix's KV cache and reuse it. This saves prefill work, so it lowers TTFT.
- **Speculative decoding**: a small draft model proposes several tokens, and the large model checks them in one pass, which looks like a short prefill. Accepted tokens skip individual decode steps, so TPS rises, and the output distribution stays the same.
- **Separate prefill and decode machines**: large deployments often give each phase its own pool of GPUs. Prefill machines are tuned for compute, decode machines for memory, and a scheduler hands requests from one to the other.

You can feel both phases from the outside. If a chat takes twenty seconds before the first character appears, prefill is working through a huge prompt. If a long conversation streams more slowly as it grows, the cache is getting large and each decode step is reading more memory.


> [!NOTE] A Note on AI Assistance
> Yes, I used AI to help write this blog. But the research, the experiments, figuring out what to cover, deciding what should come before what, and connecting the ideas were done by me.
>AI helped me put my thoughts into better words. The thinking and learning behind the blog are mine.