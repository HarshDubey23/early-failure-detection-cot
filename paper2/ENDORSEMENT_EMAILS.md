# arXiv endorsement requests (drafts, not sent)

Nothing here is sent automatically. Fill in `[CODE]` with the endorsement code arXiv shows when you start the
submission (primary category **cs.LG**, cross-list cs.CL and stat.ML), attach `paper2/main.pdf`, and send from your
own account. Take each address from the person's homepage or a recent paper; never guess an address.

## Before emailing anyone

1. If any co-author already has an arXiv paper in cs.LG (or cs.CL, cs.AI, stat.ML), they submit and no
   endorsement is needed.
2. Ask KIET faculty first: a local endorser who knows you answers fastest. Strangers rarely endorse unknown authors.
3. One endorsement is enough. Stop once someone endorses.

## Who to ask, and why them (only people whose cited work we verified)

| Person | Why they are relevant | Where to find the email |
|---|---|---|
| A KIET faculty member with arXiv papers in cs.LG / cs.CL / cs.AI / stat.ML | Knows you; fastest | Department page |
| Benedikt Stroebl or Sayash Kapoor (Princeton) | "Inference Scaling fLaws" (arXiv:2411.17501): retry false positives grow with attempts; our paper builds on it | Princeton pages / the paper |
| Victor Quach or Adam Fisch | Conformal language modeling (ICLR 2024): our loop-level bar is a special case; the paper says so | Homepages / the paper |
| Yasin Abbasi Yadkori | Conformal abstention for LLM hallucinations (arXiv:2405.01563), the checker-free baseline we compare to | Paper / Google DeepMind page |
| Ádám Kovács or Gábor Recski | LettuceDetect, the RAG checker we evaluate | Paper / KRLabsOrg GitHub |

Send one short email per person, not a group email.

## Email (personalise the second paragraph)

**Subject:** arXiv endorsement request (cs.LG): calibrating generate-verify-retry loops

Dear Dr. [Last name],

I am an undergraduate researcher at KIET Group of Institutions, India, submitting my first paper to arXiv (cs.LG).
arXiv asks first-time authors for an endorsement, and I would be grateful if you would consider endorsing me.

The paper builds on your work on [their paper]. It studies LLM systems that retry until a checker accepts an answer.
A checker threshold calibrated on first answers overshoots its error budget inside such a loop; calibrating the
loop's delivered answers with Learn-then-Test restores the guarantee. We then compare checker-gated loops with
checker-free self-consistency at matched generator calls and matched compute, and find the checker mainly saves
calls, not compute. The experiments were pre-registered, and the paper reports the hypotheses that failed.

The PDF is attached; code and data are at https://github.com/HarshDubey23/early-failure-detection-cot.
If you are willing, endorsing takes a minute at https://arxiv.org/auth/endorse with the code **[CODE]**.
I understand if you cannot; thank you for reading either way.

Best regards,
Harsh Dubey
Dept. of CSE (AI&ML), KIET Group of Institutions, Ghaziabad
[your email]

## Short version for faculty you know

**Subject:** Request: arXiv endorsement for my paper (cs.LG)

Respected Sir/Ma'am,

I have finished a research paper on making LLM answers reliable when a system retries until a checker accepts
("Calibrate the Loop, Not the Answer"). To post it on arXiv I need an endorsement from someone who has published in
cs.LG (or a related category). If you have arXiv papers there, could you endorse me? It takes a minute at
https://arxiv.org/auth/endorse with the code **[CODE]**. The PDF is attached.

Thank you,
Harsh Dubey
