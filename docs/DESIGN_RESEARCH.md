# Dashboard design research (Dec 2026)

## What was studied

Awwwards Sites of the Year and Site of the Day winners, opened live and inspected for structure, type, colour and motion:

| Site | Award | What it does well |
|---|---|---|
| landonorris.com | Site of the Year | Lenis smooth scroll, 400+ split-text elements revealed in sequence, marquee, variable grotesk (Mona Sans) mixed with a display face, one acid accent |
| igloo.inc | Site of the Year | ASCII/glyph loader (`----===+++`) before a WebGL scene; the loader is part of the brand |
| lusion.co | Site of the Year finalist | Preloader counter, rolling text on nav hover, large light-weight grotesk headline, 3D canvas |
| ethiack.com | Site of the Day (AI security) | Deep teal-black (#0b191b), one mint accent (#5eff88), light grotesk + mono labels, pixel display type, grid lines, canvas background, pill nav |

Common rules:

* Dark ground with exactly one bright accent.
* Light-weight grotesk at huge sizes, mono micro-labels.
* Text that animates in by characters or lines.
* A loader that is part of the experience.
* Ambient canvas motion behind everything.
* One idea per screen, and scroll as the narrative.

## What makes a hallucination tool useful

Sources: KR Labs (LettuceDetect authors), Patronus Lynx, LettuceDetect paper.

* The useful output is the **location** of unsupported text, not a score. A reviewer must see what failed, then
  regenerate or block it.
* Show **why**: the source passage that does (or does not) support each sentence.
* Use your own data: paste or **upload a file** (txt, md, pdf).
* Give the result in **plain language**, plus the **cost** of the check (extra calls, tokens, seconds).

## Decisions for CHOKE

1. Dark teal-black ground. Soft celadon (#8fd4b0) means verified, soft coral (#ef8a6f) means unsupported, amber means working.
2. Real readiness loader: the counter follows actual startup steps (server, providers, verifier), never a fake timer.
3. Glyph-scramble headline and line reveals on scroll. Ambient dot-field canvas that pulses on reject and release
   events. Marquee of real archive numbers. Magnetic primary button. `prefers-reduced-motion` turns all of it off.
4. One page as a story:
   1. Hero.
   2. How it works (3 steps).
   3. Live playground.
   4. Evidence (archive).
   5. Theory.
   6. Limits.

   History opens in a drawer.
5. Playground:
   * Examples, question, document with file upload.
   * Ctrl/Cmd+Enter to run.
   * Two lanes with a scan animation while verifying.
   * A plain-language verdict with the cost delta.
   * **Click any sentence** to see its best-supporting source sentences, scored by MiniCheck (real inference). The
     matching source sentence is highlighted.
6. Every number shown is measured or computed from the archive. Every claim keeps its limit next to it.
