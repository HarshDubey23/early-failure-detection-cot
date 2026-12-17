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

## Decision (revised): an academic project page

The animated dark design was replaced after review: it read as a marketing site, not research. The page now follows
the standard academic project-page format (e.g. nerfies.github.io).

* **Header.** White page with a centred title, authors and affiliation, then link pills: Paper (served at
  `/paper.pdf`), Code, Live demo, Results, BibTeX.
* **Opening sections.** A TL;DR box, the abstract, and the method in three boxes.
* **Live demo.** Two plain answer panels with attempt tags. Click a sentence to see its MiniCheck evidence.
* **Table 1.** Booktabs-style table over every calibrated budget, with cluster-bootstrap CIs and a caption.
* **Figure 1.** Identification intervals with a caption, followed by the audit form.
* **Closing sections.** Limitations as a list, artifacts with checksums, and BibTeX.
* **Style.** One blue accent; red and green only for rejected and passed. No loader, custom cursor, canvas or
  marquee.
