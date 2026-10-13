---
title: "The KV Cache: Why a Token's Key and Value Live Forever"
summary: "Autoregressive generation, self-attention, the causal mask, and how the KV cache follows from them: once a token's key and value are computed, no later token can change them, so the model stores them and reuses them for the rest of generation. Includes the cache size formula and what it costs at long context."
categories: ["Post", "Blog"]
tags: ["llm", "inference", "kv-cache", "self-attention", "transformer"]
date: 2026-09-10
draft: true
---

{{< katex >}}

In [the prefill and decode post](/posts/prefil-and-decode/), the KV cache is the thing prefill fills and decode grows by one entry per step. This post covers where the cache comes from: why a transformer needs it, what it stores, and how much memory it takes.

The short version: generation is a loop, and a causal mask means a token's key and value vectors depend only on the tokens up to and including that one. Later tokens can never change them. So the model computes each key and value once, stores them, and reads them back on every later step. The size formula and the memory cost of long context both follow from that.

## How an LLM is built

An LLM is a stack of **transformer layers** repeated many times, from a few dozen to over a hundred depending on the model. Each layer has two halves: a **self-attention** block and a **feed-forward** block. The feed-forward block processes each token on its own, so it cannot move information between tokens. Self-attention is the only place one token's representation is mixed with its neighbors'.

Self-attention, in turn, is built from three learned vectors per token, called **query (Q)**, **key (K)**, and **value (V)**. The rest of this post unpacks what those three vectors are, how attention uses them, and why caching K and V matters in practice.

> **LLM → Transformer layer → Self-attention → Q, K, V.**

## Generation is a loop

A language model produces text one token at a time. Each step takes the whole sequence so far, predicts the next token, appends it, and runs again. The model's own output becomes part of its next input. This is called autoregressive generation.

{{< simulation title="Autoregressive generation: each step reads the full sequence and adds one token" height="300px" >}}
<svg viewBox="0 0 760 286" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block; font-family: ui-sans-serif, system-ui, sans-serif;">
<defs><marker id="a1" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/></marker></defs>
<rect width="760" height="286" rx="10" fill="#f8fafc"/>
<text x="240" y="26" font-size="12" font-weight="700" fill="#475569" text-anchor="middle">sequence so far (input)</text>
<text x="510" y="26" font-size="12" font-weight="700" fill="#475569" text-anchor="middle">model</text>
<text x="652" y="26" font-size="12" font-weight="700" fill="#475569" text-anchor="middle">next token</text>
<text x="20" y="67" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">step 1</text>
<rect x="80" y="44" width="56" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><text x="108.0" y="66.5" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">The</text>
<rect x="144" y="44" width="56" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><text x="172.0" y="66.5" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">cat</text>
<rect x="208" y="44" width="56" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><text x="236.0" y="66.5" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">sat</text>
<line x1="404" y1="62" x2="448" y2="62" stroke="#475569" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="450" y="44" width="120" height="36" rx="6" fill="#f1f5f9" stroke="#475569" stroke-width="1.5"/><text x="510.0" y="66.5" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">Transformer</text>
<line x1="570" y1="62" x2="618" y2="62" stroke="#475569" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="620" y="44" width="64" height="36" rx="6" fill="#ede9fe" stroke="#6d28d9" stroke-width="2"/><text x="652.0" y="66.5" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">on</text>
<text x="20" y="139" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">step 2</text>
<rect x="80" y="116" width="56" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><text x="108.0" y="138.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">The</text>
<rect x="144" y="116" width="56" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><text x="172.0" y="138.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">cat</text>
<rect x="208" y="116" width="56" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><text x="236.0" y="138.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">sat</text>
<rect x="272" y="116" width="56" height="36" rx="6" fill="#ede9fe" stroke="#6d28d9" stroke-width="2"/><text x="300.0" y="138.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">on</text>
<line x1="404" y1="134" x2="448" y2="134" stroke="#475569" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="450" y="116" width="120" height="36" rx="6" fill="#f1f5f9" stroke="#475569" stroke-width="1.5"/><text x="510.0" y="138.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">Transformer</text>
<line x1="570" y1="134" x2="618" y2="134" stroke="#475569" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="620" y="116" width="64" height="36" rx="6" fill="#ede9fe" stroke="#6d28d9" stroke-width="2"/><text x="652.0" y="138.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">the</text>
<text x="20" y="211" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">step 3</text>
<rect x="80" y="188" width="56" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><text x="108.0" y="210.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">The</text>
<rect x="144" y="188" width="56" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><text x="172.0" y="210.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">cat</text>
<rect x="208" y="188" width="56" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><text x="236.0" y="210.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">sat</text>
<rect x="272" y="188" width="56" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><text x="300.0" y="210.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">on</text>
<rect x="336" y="188" width="56" height="36" rx="6" fill="#ede9fe" stroke="#6d28d9" stroke-width="2"/><text x="364.0" y="210.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">the</text>
<line x1="404" y1="206" x2="448" y2="206" stroke="#475569" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="450" y="188" width="120" height="36" rx="6" fill="#f1f5f9" stroke="#475569" stroke-width="1.5"/><text x="510.0" y="210.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">Transformer</text>
<line x1="570" y1="206" x2="618" y2="206" stroke="#475569" stroke-width="1.5" marker-end="url(#a1)"/>
<rect x="620" y="188" width="64" height="36" rx="6" fill="#ede9fe" stroke="#6d28d9" stroke-width="2"/><text x="652.0" y="210.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle">mat</text>
<text x="380" y="268" font-size="12" font-weight="400" fill="#64748b" text-anchor="middle">Purple: the token the model just predicted. At the next step it is appended to the input.</text>
</svg>
{{< /simulation >}}

Compare step 1 with step 2. The input at step 2 is the input from step 1 plus one new token, and step 3 does the same again. If the model reprocessed the full sequence from scratch each time, generating \(n\) tokens would cost \(1 + 2 + \dots + n\) token forward passes, which grows as \(n^2\). The KV cache removes the repetition. To see how, we have to look inside a layer.

## A YouTube-search analogy for Q, K, V

To do that lookup, every token is described by three vectors: query (Q), key (K), and value (V). The analogy that makes them click for me is YouTube search.

- Your typed query is the query (Q): it says what you are looking for.
- Every video has a title, and the title's whole job is to be matched against queries. That title is the key (K): it advertises what the video is about.
- If a title matches well, you actually watch the video and read its description or transcript. That content is the value (V): what gets handed over once the match is decided.
- The match score (\(Q \cdot K\)) decides how much of each video's content to blend into the answer. That is what attention does, in vector form.

In a transformer, every token plays all three roles: it has a Q (what it wants to know), a K (how it advertises itself to other tokens), and a V (what it contributes if another token picks it). The model learns the projection matrices \(W_Q\), \(W_K\), and \(W_V\) during training, so "good Q" and "good K" mean whatever ends up useful for predicting the next token.

{{< simulation title="YouTube search as an analogy for Q, K, V" height="320px" >}}
<svg viewBox="0 0 760 308" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block; font-family: ui-sans-serif, system-ui, sans-serif;">
<defs><marker id="a6" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#1d4ed8"/></marker></defs>
<rect width="760" height="308" rx="10" fill="#f8fafc"/>
<text x="22" y="22" font-size="12" font-weight="700" fill="#475569" text-anchor="start">query (q)</text>
<text x="170" y="22" font-size="12" font-weight="700" fill="#475569" text-anchor="start">titles (k) and previews (v) of four videos</text>
<text x="650" y="22" font-size="12" font-weight="700" fill="#475569" text-anchor="start">score</text>

<!-- Search bar -->
<rect x="20" y="36" width="280" height="42" rx="8" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/>
<foreignObject x="34" y="46" width="260" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#1e3a8a; line-height:1.2; text-align:left;">\(q\) = how to fix a bike chain</div></foreignObject>

<!-- Video card 1: title k1 + preview v1 -->
<rect x="320" y="40" width="220" height="28" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/>
<foreignObject x="332" y="43" width="208" height="22"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:700; color:#4c1d95; line-height:1.2; text-align:left;">\(k_1\) = “How to fix a flat tire”</div></foreignObject>
<rect x="320" y="74" width="220" height="22" rx="6" fill="#ffedd5" stroke="#c2410c" stroke-width="1.5"/>
<foreignObject x="332" y="76" width="208" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:500; color:#9a3412; line-height:1.2; text-align:left;">\(v_1\) = tire patching steps…</div></foreignObject>
<text x="650" y="68" font-size="13" font-weight="700" fill="#1f2937" text-anchor="start">0.05</text>

<!-- Video card 2 -->
<rect x="320" y="108" width="220" height="28" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/>
<foreignObject x="332" y="111" width="208" height="22"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:700; color:#4c1d95; line-height:1.2; text-align:left;">\(k_2\) = “Road bike maintenance”</div></foreignObject>
<rect x="320" y="142" width="220" height="22" rx="6" fill="#ffedd5" stroke="#c2410c" stroke-width="1.5"/>
<foreignObject x="332" y="144" width="208" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:500; color:#9a3412; line-height:1.2; text-align:left;">\(v_2\) = cassette and brake tips…</div></foreignObject>
<text x="650" y="136" font-size="13" font-weight="700" fill="#1f2937" text-anchor="start">0.18</text>

<!-- Video card 3 (best match) -->
<rect x="320" y="176" width="220" height="28" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="2.5"/>
<foreignObject x="332" y="179" width="208" height="22"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:700; color:#4c1d95; line-height:1.2; text-align:left;">\(k_3\) = “How to fix a bike chain”</div></foreignObject>
<rect x="320" y="210" width="220" height="22" rx="6" fill="#ffedd5" stroke="#c2410c" stroke-width="1.5"/>
<foreignObject x="332" y="212" width="208" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:500; color:#9a3412; line-height:1.2; text-align:left;">\(v_3\) = broken-link repair walkthrough</div></foreignObject>
<text x="650" y="204" font-size="13" font-weight="700" fill="#1d4ed8" text-anchor="start">0.62</text>

<!-- Video card 4 -->
<rect x="320" y="244" width="220" height="28" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/>
<foreignObject x="332" y="247" width="208" height="22"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:700; color:#4c1d95; line-height:1.2; text-align:left;">\(k_4\) = “Mountain bike gear review”</div></foreignObject>
<rect x="320" y="278" width="220" height="22" rx="6" fill="#ffedd5" stroke="#c2410c" stroke-width="1.5"/>
<foreignObject x="332" y="280" width="208" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:500; color:#9a3412; line-height:1.2; text-align:left;">\(v_4\) = drivetrain shootout…</div></foreignObject>
<text x="650" y="272" font-size="13" font-weight="700" fill="#1f2937" text-anchor="start">0.15</text>

<!-- Arrows from search bar to each video card -->
<path d="M 300 60 Q 312 60 318 56" fill="none" stroke="#1d4ed8" stroke-width="1.2" marker-end="url(#a6)"/>
<path d="M 300 64 Q 308 100 318 122" fill="none" stroke="#1d4ed8" stroke-width="1.6" marker-end="url(#a6)"/>
<path d="M 300 68 Q 306 145 318 190" fill="none" stroke="#1d4ed8" stroke-width="4.0" marker-end="url(#a6)"/>
<path d="M 300 72 Q 308 200 318 258" fill="none" stroke="#1d4ed8" stroke-width="1.4" marker-end="url(#a6)"/>
</svg>
{{< /simulation >}}

The blue search bar on the left is the query \(q\). Each video has a purple title bar (its key, \(k_i\)) and an orange body preview (its value, \(v_i\)). The thickest blue arrow points to the video whose title matches \(q\) best; that video's content is the one that gets blended in. Same shape as attention: a query, a set of keys, scores, and a weighted mix of values.

{{< simulation title="Attention on a sentence: the last word looks back at every earlier word" height="340px" >}}
<svg viewBox="0 0 760 326" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block; font-family: ui-sans-serif, system-ui, sans-serif;">
<defs><marker id="a7" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#1d4ed8"/></marker></defs>
<rect width="760" height="326" rx="10" fill="#f8fafc"/>

<text x="380" y="22" font-size="12" font-weight="700" fill="#475569" text-anchor="middle">token whose query is doing the looking</text>
<foreignObject x="350" y="32" width="60" height="22"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#1d4ed8; line-height:1.2; text-align:center;">\(q_5\)</div></foreignObject>

<!-- Curved arrows from q5 (top of "mat" box) up over the row and down to top of each earlier word.
     All paths travel entirely above y=160 (the boxes are at y=140-190). Apex heights increase
     for longer spans so the four arcs don't overlap. Stroke-width = attention weight. -->
<path d="M 588 140 Q 348 60 108 140" fill="none" stroke="#1d4ed8" stroke-width="1.2" marker-end="url(#a7)"/>
<path d="M 588 140 Q 408 78 228 140" fill="none" stroke="#1d4ed8" stroke-width="1.4" marker-end="url(#a7)"/>
<path d="M 588 140 Q 468 100 348 140" fill="none" stroke="#1d4ed8" stroke-width="3.4" marker-end="url(#a7)"/>
<path d="M 588 140 Q 528 118 468 140" fill="none" stroke="#1d4ed8" stroke-width="2.0" marker-end="url(#a7)"/>

<!-- Earlier words (input blue) -->
<rect x="60" y="140" width="96" height="50" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/>
<foreignObject x="70" y="151" width="76" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:14px; font-weight:700; color:#1f2937; line-height:1.2; text-align:center;">The</div></foreignObject>
<foreignObject x="70" y="171" width="76" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:400; color:#64748b; line-height:1.2; text-align:center;">\(k_1\)</div></foreignObject>

<rect x="180" y="140" width="96" height="50" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/>
<foreignObject x="190" y="151" width="76" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:14px; font-weight:700; color:#1f2937; line-height:1.2; text-align:center;">cat</div></foreignObject>
<foreignObject x="190" y="171" width="76" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:400; color:#64748b; line-height:1.2; text-align:center;">\(k_2\)</div></foreignObject>

<rect x="300" y="140" width="96" height="50" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/>
<foreignObject x="310" y="151" width="76" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:14px; font-weight:700; color:#1f2937; line-height:1.2; text-align:center;">sat</div></foreignObject>
<foreignObject x="310" y="171" width="76" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:400; color:#64748b; line-height:1.2; text-align:center;">\(k_3\)</div></foreignObject>

<rect x="420" y="140" width="96" height="50" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/>
<foreignObject x="430" y="151" width="76" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:14px; font-weight:700; color:#1f2937; line-height:1.2; text-align:center;">on</div></foreignObject>
<foreignObject x="430" y="171" width="76" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:400; color:#64748b; line-height:1.2; text-align:center;">\(k_4\)</div></foreignObject>

<!-- Last word (predicted/purple, doing the looking) -->
<rect x="540" y="140" width="96" height="50" rx="6" fill="#ede9fe" stroke="#6d28d9" stroke-width="2.5"/>
<foreignObject x="550" y="151" width="76" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:14px; font-weight:700; color:#1f2937; line-height:1.2; text-align:center;">mat</div></foreignObject>
<foreignObject x="550" y="171" width="76" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:400; color:#64748b; line-height:1.2; text-align:center;">\(q_5\)</div></foreignObject>

<!-- Weight bars below each earlier word (K = purple) -->
<foreignObject x="60" y="208" width="160" height="16"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:400; color:#64748b; line-height:1.2; text-align:left;">attention weight on \(k_1\)</div></foreignObject>
<rect x="60"  y="228" width="120" height="14" rx="4" fill="#e2e8f0"/>
<rect x="60"  y="228" width="6"  height="14" rx="4" fill="#7c3aed"/>
<text x="190" y="240" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">0.05</text>

<foreignObject x="180" y="208" width="120" height="16"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:400; color:#64748b; line-height:1.2; text-align:left;">on \(k_2\)</div></foreignObject>
<rect x="180" y="228" width="120" height="14" rx="4" fill="#e2e8f0"/>
<rect x="180" y="228" width="12" height="14" rx="4" fill="#7c3aed"/>
<text x="310" y="240" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">0.10</text>

<foreignObject x="300" y="208" width="120" height="16"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:400; color:#64748b; line-height:1.2; text-align:left;">on \(k_3\)</div></foreignObject>
<rect x="300" y="228" width="120" height="14" rx="4" fill="#e2e8f0"/>
<rect x="300" y="228" width="72" height="14" rx="4" fill="#7c3aed"/>
<text x="430" y="240" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">0.60</text>

<foreignObject x="420" y="208" width="120" height="16"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:11px; font-weight:400; color:#64748b; line-height:1.2; text-align:left;">on \(k_4\)</div></foreignObject>
<rect x="420" y="228" width="120" height="14" rx="4" fill="#e2e8f0"/>
<rect x="420" y="228" width="30" height="14" rx="4" fill="#7c3aed"/>
<text x="550" y="240" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">0.25</text>

<foreignObject x="160" y="276" width="440" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:400; color:#64748b; line-height:1.2; text-align:center;">\(q_5\) (the rightmost word) attends to the four earlier words. Thicker arrow = more weight. The weights sum to 1. Q is blue, K is purple.</div></foreignObject>
</svg>
{{< /simulation >}}

"mat" looks back at every earlier word, scoring each one and weighting them so the sum is 1. The thicker the blue arrow, the more \(q_5\) borrows from that word. Next is the same idea in algebra.

## Three projections per token

To do that lookup, each token's hidden state is multiplied by three learned matrices, giving three vectors:

{{< simulation title="Three learned projections per token: query, key, value" height="205px" >}}
<svg viewBox="0 0 760 190" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block; font-family: ui-sans-serif, system-ui, sans-serif;">
<defs>
<marker id="a3" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/></marker>
<marker id="aq" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#1d4ed8"/></marker>
<marker id="ak" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#7c3aed"/></marker>
<marker id="av" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#c2410c"/></marker>
</defs>
<rect width="760" height="190" rx="10" fill="#f8fafc"/>
<rect x="20" y="70" width="110" height="50" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><foreignObject x="40" y="80" width="70" height="32"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:14px; font-weight:700; color:#1f2937; line-height:1; text-align:center;">\(x_i\)</div></foreignObject>
<text x="75" y="138" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">hidden state of token i</text>
<line x1="130" y1="95" x2="188" y2="38" stroke="#475569" stroke-width="1.5" marker-end="url(#a3)"/>
<rect x="190" y="20" width="90" height="36" rx="6" fill="#f1f5f9" stroke="#475569" stroke-width="1.5"/><foreignObject x="195" y="27" width="80" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:600; color:#1f2937; line-height:1.2; text-align:center;">\(W_q\)</div></foreignObject>
<line x1="280" y1="38" x2="348" y2="38" stroke="#1d4ed8" stroke-width="2" marker-end="url(#aq)"/>
<rect x="350" y="20" width="130" height="36" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><foreignObject x="355" y="27" width="120" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#1e3a8a; line-height:1.2; text-align:center;">\(q_i\)  query</div></foreignObject>
<text x="500" y="42" font-size="12" font-weight="400" fill="#475569" text-anchor="start">what am I looking for?</text>
<line x1="130" y1="95" x2="188" y2="95" stroke="#475569" stroke-width="1.5" marker-end="url(#a3)"/>
<rect x="190" y="77" width="90" height="36" rx="6" fill="#f1f5f9" stroke="#475569" stroke-width="1.5"/><foreignObject x="195" y="84" width="80" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:600; color:#1f2937; line-height:1.2; text-align:center;">\(W_k\)</div></foreignObject>
<line x1="280" y1="95" x2="348" y2="95" stroke="#7c3aed" stroke-width="2" marker-end="url(#ak)"/>
<rect x="350" y="77" width="130" height="36" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="2"/><foreignObject x="355" y="84" width="120" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#4c1d95; line-height:1.2; text-align:center;">\(k_i\)  key</div></foreignObject>
<text x="500" y="99" font-size="12" font-weight="400" fill="#475569" text-anchor="start">what do I advertise?</text>
<line x1="130" y1="95" x2="188" y2="152" stroke="#475569" stroke-width="1.5" marker-end="url(#a3)"/>
<rect x="190" y="134" width="90" height="36" rx="6" fill="#f1f5f9" stroke="#475569" stroke-width="1.5"/><foreignObject x="195" y="141" width="80" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:600; color:#1f2937; line-height:1.2; text-align:center;">\(W_v\)</div></foreignObject>
<line x1="280" y1="152" x2="348" y2="152" stroke="#c2410c" stroke-width="2" marker-end="url(#av)"/>
<rect x="350" y="134" width="130" height="36" rx="6" fill="#ffedd5" stroke="#c2410c" stroke-width="2"/><foreignObject x="355" y="141" width="120" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#9a3412; line-height:1.2; text-align:center;">\(v_i\)  value</div></foreignObject>
<text x="500" y="156" font-size="12" font-weight="400" fill="#475569" text-anchor="start">what do I hand over if picked?</text>
</svg>
{{< /simulation >}}

$$
\begin{aligned}
\mathbf{q}_i &= \mathbf{x}_i \mathbf{W}_Q \\
\mathbf{k}_i &= \mathbf{x}_i \mathbf{W}_K \\
\mathbf{v}_i &= \mathbf{x}_i \mathbf{W}_V
\end{aligned}
$$

The query says what this token is looking for, the key says what it advertises, and the value is what it contributes when another token picks it. Attention is a soft lookup: the query is matched against keys, the matches become weights, and the weights mix the values. Training decides what each projection learns to encode.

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

{{< simulation title="One token attends to every token up to and including itself" height="320px" >}}
<svg viewBox="0 0 760 304" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block; font-family: ui-sans-serif, system-ui, sans-serif;">
<defs>
<marker id="a4" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/></marker>
<marker id="aq4" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#1d4ed8"/></marker>
</defs>
<rect width="760" height="304" rx="10" fill="#f8fafc"/>
<foreignObject x="20" y="12" width="70" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:700; color:#1d4ed8; line-height:1.2; text-align:center;">query (\(q\))</div></foreignObject>
<foreignObject x="160" y="12" width="76" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:700; color:#7c3aed; line-height:1.2; text-align:center;">keys (\(k\))</div></foreignObject>
<text x="350" y="24" font-size="12" font-weight="700" fill="#1f2937" text-anchor="middle">attention weights</text>
<foreignObject x="490" y="12" width="76" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:700; color:#c2410c; line-height:1.2; text-align:center;">values (\(v\))</div></foreignObject>
<text x="704" y="24" font-size="12" font-weight="700" fill="#1f2937" text-anchor="middle">output</text>
<rect x="20" y="135.0" width="70" height="40" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/><foreignObject x="22" y="143" width="66" height="26"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:14px; font-weight:700; color:#1e3a8a; line-height:1.2; text-align:center;">\(q_4\)</div></foreignObject>
<text x="55" y="193.0" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">token “on”</text>
<line x1="90" y1="155.0" x2="148" y2="62" stroke="#1d4ed8" stroke-width="1.2" marker-end="url(#aq4)"/>
<rect x="150" y="44" width="96" height="36" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="2"/><foreignObject x="152" y="50" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#4c1d95; line-height:1.2; text-align:center;">\(k_1\) · The</div></foreignObject>
<line x1="246" y1="62" x2="288" y2="62" stroke="#475569" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="290" y="52" width="120" height="20" rx="4" fill="#e2e8f0"/>
<rect x="290" y="52" width="6" height="20" rx="4" fill="#7c3aed"/>
<text x="418" y="67" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">0.05</text>
<line x1="456" y1="62" x2="478" y2="62" stroke="#475569" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="480" y="44" width="96" height="36" rx="6" fill="#ffedd5" stroke="#c2410c" stroke-width="2"/><foreignObject x="482" y="50" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#9a3412; line-height:1.2; text-align:center;">\(v_1\) · The</div></foreignObject>
<line x1="576" y1="62" x2="612" y2="155.0" stroke="#c2410c" stroke-width="1.2"/>
<line x1="90" y1="155.0" x2="148" y2="124" stroke="#1d4ed8" stroke-width="1.4" marker-end="url(#aq4)"/>
<rect x="150" y="106" width="96" height="36" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="2"/><foreignObject x="152" y="112" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#4c1d95; line-height:1.2; text-align:center;">\(k_2\) · cat</div></foreignObject>
<line x1="246" y1="124" x2="288" y2="124" stroke="#475569" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="290" y="114" width="120" height="20" rx="4" fill="#e2e8f0"/>
<rect x="290" y="114" width="12" height="20" rx="4" fill="#7c3aed"/>
<text x="418" y="129" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">0.10</text>
<line x1="456" y1="124" x2="478" y2="124" stroke="#475569" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="480" y="106" width="96" height="36" rx="6" fill="#ffedd5" stroke="#c2410c" stroke-width="2"/><foreignObject x="482" y="112" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#9a3412; line-height:1.2; text-align:center;">\(v_2\) · cat</div></foreignObject>
<line x1="576" y1="124" x2="612" y2="155.0" stroke="#c2410c" stroke-width="1.4"/>
<line x1="90" y1="155.0" x2="148" y2="186" stroke="#1d4ed8" stroke-width="3.4" marker-end="url(#aq4)"/>
<rect x="150" y="168" width="96" height="36" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="2"/><foreignObject x="152" y="174" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#4c1d95; line-height:1.2; text-align:center;">\(k_3\) · sat</div></foreignObject>
<line x1="246" y1="186" x2="288" y2="186" stroke="#475569" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="290" y="176" width="120" height="20" rx="4" fill="#e2e8f0"/>
<rect x="290" y="176" width="72" height="20" rx="4" fill="#7c3aed"/>
<text x="418" y="191" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">0.60</text>
<line x1="456" y1="186" x2="478" y2="186" stroke="#475569" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="480" y="168" width="96" height="36" rx="6" fill="#ffedd5" stroke="#c2410c" stroke-width="2"/><foreignObject x="482" y="174" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#9a3412; line-height:1.2; text-align:center;">\(v_3\) · sat</div></foreignObject>
<line x1="576" y1="186" x2="612" y2="155.0" stroke="#c2410c" stroke-width="3.4"/>
<line x1="90" y1="155.0" x2="148" y2="248" stroke="#1d4ed8" stroke-width="2.0" marker-end="url(#aq4)"/>
<rect x="150" y="230" width="96" height="36" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="2"/><foreignObject x="152" y="236" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#4c1d95; line-height:1.2; text-align:center;">\(k_4\) · on</div></foreignObject>
<line x1="246" y1="248" x2="288" y2="248" stroke="#475569" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="290" y="238" width="120" height="20" rx="4" fill="#e2e8f0"/>
<rect x="290" y="238" width="30" height="20" rx="4" fill="#7c3aed"/>
<text x="418" y="253" font-size="12" font-weight="700" fill="#1f2937" text-anchor="start">0.25</text>
<line x1="456" y1="248" x2="478" y2="248" stroke="#475569" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="480" y="230" width="96" height="36" rx="6" fill="#ffedd5" stroke="#c2410c" stroke-width="2"/><foreignObject x="482" y="236" width="92" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#9a3412; line-height:1.2; text-align:center;">\(v_4\) · on</div></foreignObject>
<line x1="576" y1="248" x2="612" y2="155.0" stroke="#c2410c" stroke-width="2.0"/>
<circle cx="630" cy="155.0" r="18" fill="#ede9fe" stroke="#6d28d9" stroke-width="2"/>
<text x="630" y="161.0" font-size="16" font-weight="700" fill="#4c1d95" text-anchor="middle">Σ</text>
<line x1="648" y1="155.0" x2="676" y2="155.0" stroke="#475569" stroke-width="1.5" marker-end="url(#a4)"/>
<rect x="678" y="135.0" width="72" height="40" rx="6" fill="#ede9fe" stroke="#6d28d9" stroke-width="2"/><foreignObject x="680" y="143" width="68" height="24"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#4c1d95; line-height:1.2; text-align:center;">\(\mathrm{out}_4\)</div></foreignObject>
<foreignObject x="80" y="278" width="600" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:400; color:#64748b; line-height:1.2; text-align:center;">weights = softmax(\(q_4 \cdot k_j / \sqrt{d}\)). They sum to 1, and token 4 attends to itself too (\(j \le i\)).</div></foreignObject>
</svg>
{{< /simulation >}}

Token 4 puts most of its weight on "sat" and some on itself, so its output is mostly the value of "sat". The keys and values of tokens 1 to 3 were computed on earlier steps. Token 4 computes its own query, key, and value on this step, and uses the query only here.

## The causal mask

At position \(i\), the model may attend only to positions \(j \le i\). A causal mask enforces this: before the softmax, every score with \(j > i\) is set to \(-\infty\), which gives that position exactly zero weight. In practice the mask is an additive bias on the attention scores, applied in every layer.

{{< simulation title="Causal mask: a token can only attend to itself and earlier tokens" height="410px" >}}
<svg viewBox="0 0 760 396" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block; font-family: ui-sans-serif, system-ui, sans-serif;">
<defs><marker id="a2" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/></marker></defs>
<rect width="760" height="396" rx="10" fill="#f8fafc"/>
<foreignObject x="265" y="14" width="120" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:700; color:#1f2937; line-height:1.2; text-align:center;">key position \(j\)</div></foreignObject>
<foreignObject x="20" y="203" width="100" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:700; color:#1f2937; line-height:1.2; text-align:center;">query position \(i\)</div></foreignObject>
<foreignObject x="200" y="54" width="34" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#7c3aed; line-height:1.2; text-align:center;">\(k_1\)</div></foreignObject>
<foreignObject x="254" y="54" width="34" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#7c3aed; line-height:1.2; text-align:center;">\(k_2\)</div></foreignObject>
<foreignObject x="308" y="54" width="34" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#7c3aed; line-height:1.2; text-align:center;">\(k_3\)</div></foreignObject>
<foreignObject x="362" y="54" width="34" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#7c3aed; line-height:1.2; text-align:center;">\(k_4\)</div></foreignObject>
<foreignObject x="416" y="54" width="34" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#7c3aed; line-height:1.2; text-align:center;">\(k_5\)</div></foreignObject>
<foreignObject x="148" y="96" width="30" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#1d4ed8; line-height:1.2; text-align:right;">\(q_1\)</div></foreignObject>
<rect x="192" y="78" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="217.0" y="106.8" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="246" y="78" width="50" height="50" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="271.0" y="107.5" font-size="13" font-weight="600" fill="#64748b" text-anchor="middle">−∞</text>
<rect x="300" y="78" width="50" height="50" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="325.0" y="107.5" font-size="13" font-weight="600" fill="#64748b" text-anchor="middle">−∞</text>
<rect x="354" y="78" width="50" height="50" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="379.0" y="107.5" font-size="13" font-weight="600" fill="#64748b" text-anchor="middle">−∞</text>
<rect x="408" y="78" width="50" height="50" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="433.0" y="107.5" font-size="13" font-weight="600" fill="#64748b" text-anchor="middle">−∞</text>
<foreignObject x="148" y="150" width="30" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#1d4ed8; line-height:1.2; text-align:right;">\(q_2\)</div></foreignObject>
<rect x="192" y="132" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="217.0" y="160.8" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="246" y="132" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="271.0" y="160.8" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="300" y="132" width="50" height="50" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="325.0" y="161.6" font-size="13" font-weight="600" fill="#64748b" text-anchor="middle">−∞</text>
<rect x="354" y="132" width="50" height="50" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="379.0" y="161.6" font-size="13" font-weight="600" fill="#64748b" text-anchor="middle">−∞</text>
<rect x="408" y="132" width="50" height="50" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="433.0" y="161.6" font-size="13" font-weight="600" fill="#64748b" text-anchor="middle">−∞</text>
<foreignObject x="148" y="204" width="30" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#1d4ed8; line-height:1.2; text-align:right;">\(q_3\)</div></foreignObject>
<rect x="192" y="186" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="217.0" y="214.8" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="246" y="186" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="271.0" y="214.8" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="300" y="186" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="325.0" y="214.8" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="354" y="186" width="50" height="50" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="379.0" y="215.6" font-size="13" font-weight="600" fill="#64748b" text-anchor="middle">−∞</text>
<rect x="408" y="186" width="50" height="50" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="433.0" y="215.6" font-size="13" font-weight="600" fill="#64748b" text-anchor="middle">−∞</text>
<foreignObject x="148" y="258" width="30" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#1d4ed8; line-height:1.2; text-align:right;">\(q_4\)</div></foreignObject>
<rect x="192" y="240" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="217.0" y="268.9" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="246" y="240" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="271.0" y="268.9" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="300" y="240" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="325.0" y="268.9" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="354" y="240" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="379.0" y="268.9" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="408" y="240" width="50" height="50" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="433.0" y="269.6" font-size="13" font-weight="600" fill="#64748b" text-anchor="middle">−∞</text>
<foreignObject x="148" y="312" width="30" height="20"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:13px; font-weight:700; color:#1d4ed8; line-height:1.2; text-align:right;">\(q_5\)</div></foreignObject>
<rect x="192" y="294" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="217.0" y="322.9" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="246" y="294" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="271.0" y="322.9" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="300" y="294" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="325.0" y="322.9" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="354" y="294" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="379.0" y="322.9" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="408" y="294" width="50" height="50" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="433.0" y="322.9" font-size="11" font-weight="600" fill="#4c1d95" text-anchor="middle">score</text>
<rect x="188" y="238" width="274" height="54" rx="8" fill="none" stroke="#1d4ed8" stroke-width="3"/>
<foreignObject x="490" y="206" width="200" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:700; color:#1f2937; line-height:1.2; text-align:left;">Row \(q_4\) (token 4)</div></foreignObject>
<foreignObject x="490" y="224" width="250" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:400; color:#475569; line-height:1.2; text-align:left;">can read \(k_1\) to \(k_4\).</div></foreignObject>
<foreignObject x="490" y="242" width="260" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:400; color:#475569; line-height:1.2; text-align:left;">\(k_5\) is a future token, so its</div></foreignObject>
<foreignObject x="490" y="260" width="260" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:400; color:#475569; line-height:1.2; text-align:left;">score becomes \(-\infty\) before the</div></foreignObject>
<foreignObject x="490" y="278" width="200" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:400; color:#475569; line-height:1.2; text-align:left;">softmax and its weight is 0.</div></foreignObject>
<rect x="190" y="366" width="16" height="16" rx="6" fill="#ede9fe" stroke="#7c3aed" stroke-width="1.5"/><text x="198.0" y="378.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle"></text>
<foreignObject x="212" y="366" width="170" height="18"><div xmlns="http://www.w3.org/1999/xhtml" style="font-family: ui-sans-serif, system-ui, sans-serif; font-size:12px; font-weight:400; color:#475569; line-height:1.2; text-align:left;">allowed (\(q_i\) can read \(k_j\))</div></foreignObject>
<rect x="380" y="366" width="16" height="16" rx="6" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/><text x="388.0" y="378.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle"></text>
<text x="402" y="378" font-size="12" font-weight="400" fill="#475569" text-anchor="start">masked</text>
</svg>
{{< /simulation >}}

You need the mask even though a generating model has no future tokens to look at. Training processes whole sequences in parallel, and without the mask, position \(i\) could read the very token it is supposed to predict. The mask also makes the model a valid probability distribution over sequences, because the autoregressive factorization \(P(x_1) \cdot P(x_2 \mid x_1) \cdot P(x_3 \mid x_1, x_2) \dots\) only holds if every position uses earlier positions alone. So the mask is part of the architecture, and it applies when the model processes a prompt in prefill too.

One consequence of all this: nothing a token computes is ever influenced by the tokens after it.

## Multi-head attention

Everything above describes one attention head. A real layer runs several heads in parallel, each with its own \(W_Q\), \(W_K\), and \(W_V\). The model dimension is split into \(h\) smaller subspaces, each head attends independently, and the outputs are concatenated at the end.

Different heads learn different things. One might track subject-verb agreement, another might track which noun a pronoun refers to, and a third might just look at the previous few tokens. Nobody assigns these roles; they emerge in training.

For caching, this means the model stores one K and one V per token per head, in every layer. A model with 32 heads and 24 layers keeps 768 K vectors and 768 V vectors for each token. The cache size formula below scales with both numbers.

## Where the cache comes from

In the first layer, \(x_i\) is the token's embedding (plus its position information), so \(q_i\), \(k_i\), and \(v_i\) depend only on that token and its position. In the second layer, \(x_i\) is the first layer's output at position \(i\), which has already mixed in tokens \(1\) to \(i\) through attention. So from layer \(2\) on, \(k_i\) and \(v_i\) depend on every token up to position \(i\).

Because of the causal mask, they never depend on anything after position \(i\). When token \(i + 1\) arrives, no number computed for tokens \(1\) to \(i\) changes. Their keys and values, in every layer and every head, are fixed at the moment they are computed. Recomputing them at a later step would give identical results.

The query behaves differently. Token \(i\)'s query is used once, at step \(i\), to read the keys and values of the tokens before it. Nothing later needs it. So queries are always fresh, and keys and values stay valid for the rest of the sequence.

The cache stores each token's keys and values when they are computed and reads them back on every later step. The same five-step generation, without and with a cache:

{{< simulation title="Keys and values for old tokens: recomputed every step vs read from the cache" height="370px" >}}
<svg viewBox="0 0 760 354" width="100%" xmlns="http://www.w3.org/2000/svg" style="display:block; font-family: ui-sans-serif, system-ui, sans-serif;">
<defs><marker id="a5" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/></marker></defs>
<rect width="760" height="354" rx="10" fill="#f8fafc"/>
<text x="202.0" y="26" font-size="14" font-weight="700" fill="#1f2937" text-anchor="middle">Without a cache</text>
<text x="86" y="62" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">tok 1</text>
<text x="144" y="62" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">tok 2</text>
<text x="202" y="62" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">tok 3</text>
<text x="260" y="62" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">tok 4</text>
<text x="318" y="62" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">tok 5</text>
<text x="52" y="90" font-size="11" font-weight="400" fill="#64748b" text-anchor="end">step 1</text>
<rect x="60" y="72" width="52" height="32" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="86.0" y="91.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">new</text>
<text x="52" y="128" font-size="11" font-weight="400" fill="#64748b" text-anchor="end">step 2</text>
<rect x="60" y="110" width="52" height="32" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="86.0" y="129.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">redo</text>
<rect x="118" y="110" width="52" height="32" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="144.0" y="129.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">new</text>
<text x="52" y="166" font-size="11" font-weight="400" fill="#64748b" text-anchor="end">step 3</text>
<rect x="60" y="148" width="52" height="32" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="86.0" y="167.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">redo</text>
<rect x="118" y="148" width="52" height="32" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="144.0" y="167.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">redo</text>
<rect x="176" y="148" width="52" height="32" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="202.0" y="167.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">new</text>
<text x="52" y="204" font-size="11" font-weight="400" fill="#64748b" text-anchor="end">step 4</text>
<rect x="60" y="186" width="52" height="32" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="86.0" y="205.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">redo</text>
<rect x="118" y="186" width="52" height="32" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="144.0" y="205.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">redo</text>
<rect x="176" y="186" width="52" height="32" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="202.0" y="205.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">redo</text>
<rect x="234" y="186" width="52" height="32" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="260.0" y="205.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">new</text>
<text x="52" y="242" font-size="11" font-weight="400" fill="#64748b" text-anchor="end">step 5</text>
<rect x="60" y="224" width="52" height="32" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="86.0" y="243.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">redo</text>
<rect x="118" y="224" width="52" height="32" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="144.0" y="243.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">redo</text>
<rect x="176" y="224" width="52" height="32" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="202.0" y="243.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">redo</text>
<rect x="234" y="224" width="52" height="32" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="260.0" y="243.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">redo</text>
<rect x="292" y="224" width="52" height="32" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="318.0" y="243.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">new</text>
<text x="202.0" y="284" font-size="13" font-weight="700" fill="#1f2937" text-anchor="middle">15 K/V computations</text>
<text x="582.0" y="26" font-size="14" font-weight="700" fill="#1f2937" text-anchor="middle">With a KV cache</text>
<text x="466" y="62" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">tok 1</text>
<text x="524" y="62" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">tok 2</text>
<text x="582" y="62" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">tok 3</text>
<text x="640" y="62" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">tok 4</text>
<text x="698" y="62" font-size="11" font-weight="400" fill="#64748b" text-anchor="middle">tok 5</text>
<text x="432" y="90" font-size="11" font-weight="400" fill="#64748b" text-anchor="end">step 1</text>
<rect x="440" y="72" width="52" height="32" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="466.0" y="91.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">new</text>
<text x="432" y="128" font-size="11" font-weight="400" fill="#64748b" text-anchor="end">step 2</text>
<rect x="440" y="110" width="52" height="32" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="466.0" y="129.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">cached</text>
<rect x="498" y="110" width="52" height="32" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="524.0" y="129.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">new</text>
<text x="432" y="166" font-size="11" font-weight="400" fill="#64748b" text-anchor="end">step 3</text>
<rect x="440" y="148" width="52" height="32" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="466.0" y="167.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">cached</text>
<rect x="498" y="148" width="52" height="32" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="524.0" y="167.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">cached</text>
<rect x="556" y="148" width="52" height="32" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="582.0" y="167.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">new</text>
<text x="432" y="204" font-size="11" font-weight="400" fill="#64748b" text-anchor="end">step 4</text>
<rect x="440" y="186" width="52" height="32" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="466.0" y="205.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">cached</text>
<rect x="498" y="186" width="52" height="32" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="524.0" y="205.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">cached</text>
<rect x="556" y="186" width="52" height="32" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="582.0" y="205.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">cached</text>
<rect x="614" y="186" width="52" height="32" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="640.0" y="205.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">new</text>
<text x="432" y="242" font-size="11" font-weight="400" fill="#64748b" text-anchor="end">step 5</text>
<rect x="440" y="224" width="52" height="32" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="466.0" y="243.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">cached</text>
<rect x="498" y="224" width="52" height="32" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="524.0" y="243.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">cached</text>
<rect x="556" y="224" width="52" height="32" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="582.0" y="243.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">cached</text>
<rect x="614" y="224" width="52" height="32" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="640.0" y="243.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">cached</text>
<rect x="672" y="224" width="52" height="32" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="698.0" y="243.8" font-size="11" font-weight="600" fill="#1f2937" text-anchor="middle">new</text>
<text x="582.0" y="284" font-size="13" font-weight="700" fill="#1f2937" text-anchor="middle">5 K/V computations</text>
<rect x="60" y="318" width="16" height="16" rx="6" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.5"/><text x="68.0" y="330.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle"></text>
<text x="82" y="330" font-size="12" font-weight="400" fill="#475569" text-anchor="start">new: computed this step</text>
<rect x="290" y="318" width="16" height="16" rx="6" fill="#fed7aa" stroke="#c2410c" stroke-width="1.5"/><text x="298.0" y="330.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle"></text>
<text x="312" y="330" font-size="12" font-weight="400" fill="#475569" text-anchor="start">redo: recomputed from scratch</text>
<rect x="540" y="318" width="16" height="16" rx="6" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/><text x="548.0" y="330.6" font-size="13" font-weight="600" fill="#1f2937" text-anchor="middle"></text>
<text x="562" y="330" font-size="12" font-weight="400" fill="#475569" text-anchor="start">cached: read, not recomputed</text>
</svg>
{{< /simulation >}}

Without a cache, step 5 pushes all five tokens through the whole network again to rebuild keys and values that step 4 already had. With a cache, step 5 processes only the new token, projects its query, key, and value, appends the key and value to the cache, and reads everything else from it. The saving is not just the projections: the old tokens skip every layer.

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

The 2 is for K and V. Bytes per value is 2 for fp16 or bf16, 4 for fp32, and 1 for int8. S counts everything in context: the prompt plus everything generated so far.

Take Llama 3 70B: 80 layers, head dimension 128, bf16. It has 64 query heads but only 8 key/value heads, because it uses grouped-query attention (more on that below). Per token:

$$
2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 \text{ bytes} = 327{,}680 \text{ bytes} \approx 0.33 \text{ MB}
$$

For comparison, here is the same model if every one of its 64 heads kept its own K and V:

| Key/value heads | Cache per token | Cache for a 100k-token request |
| --- | --- | --- |
| 64 (one per query head) | ≈ 2.6 MB | ≈ 262 GB |
| 8 (what Llama 3 70B uses) | ≈ 0.33 MB | ≈ 33 GB |

The model weights take about 140 GB in bf16. So a single 100k-token request adds 33 GB on top of that, and a 128k-token request adds about 43 GB. Without grouped-query attention, one 100k-token request would need nearly twice the memory of the weights.

Each decode step has to read the entire cache from GPU memory, so step time rises with context length. The cache also competes with the weights and with other requests for the same memory, so every extra token of context lowers the number of requests a GPU can serve at once.

The cache grows linearly with sequence length, and the per-token cost comes entirely from the model's architecture and precision. You can compute it from a config file without running a benchmark.

## Variations on the cache

The formula and the argument above stay the same. What changes is how the cache is stored and shared.

- **Grouped-query attention (GQA)**: several query heads share one K head and one V head. Llama 3 70B has 64 query heads and 8 K/V heads, so its cache is 8× smaller than the naive formula predicts, with little quality loss. Most current models do this.
- **Multi-query attention (MQA)**: the extreme version, with a single K head and a single V head shared by all query heads. The cache is smaller still, at a somewhat larger quality cost.
- **Paged attention** (vLLM and similar servers): the cache is split into fixed-size blocks, like virtual memory pages, instead of one contiguous tensor per request. Blocks are allocated and freed as needed, which avoids fragmentation when many requests are in flight.
- **Sliding window attention** (the original Mistral 7B): each token attends only to the last N tokens, so older keys and values are evicted as new ones arrive. Memory stays bounded, and long-range context is lost.
- **Prompt caching**: when two requests share a long prefix, such as a system prompt, the second can start with the first one's cached keys and values for that prefix and skip most of its prefill.
- **Eviction**: when a conversation outgrows memory, the simplest policy drops the oldest entries. The model loses access to that context. Some newer policies try to keep the entries that get the most attention instead of the oldest ones.

## Estimating the cache for your model

To estimate the cache cost for a model you plan to serve, open its `config.json` and read `num_hidden_layers`, `num_key_value_heads`, and the head dimension (`hidden_size` divided by `num_attention_heads`, unless the config sets `head_dim`). Plug them into the formula with your serving precision. For how the cache is filled and consumed at serving time, see [the prefill and decode post](/posts/prefil-and-decode/).