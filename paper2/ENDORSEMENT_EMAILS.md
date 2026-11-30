# arXiv endorsement requests (drafts, not sent)

Fill in `[CODE]` with the endorsement code arXiv shows you when you start the submission (category **cs.CL**,
cross-list cs.LG), attach `paper2/main.pdf`, and send from your own account. Ask your KIET faculty first: a local
endorser usually answers fastest. Look up each person's current email on their homepage or paper; do not guess
addresses.

## Who to ask, and why them

| Person | Why they are relevant | Where to find the email |
|---|---|---|
| A KIET faculty member with arXiv papers in cs.CL / cs.LG / cs.AI | Knows you; fastest | Department page |
| Sreenivasan Mohandas (IIIT Hyderabad) | Wrote chance-constrained inference for hallucination risk control (arXiv:2602.01637), the closest work; cited as [4] | arXiv paper / IIIT-H page |
| Srinivasan Iyengar (Microsoft Research India) | SPLIT, test-time compute under imperfect verifiers (arXiv:2610.23255); cited as [3] | arXiv paper / MSR page |
| Liyan Tang, Philippe Laban or Greg Durrett | MiniCheck (EMNLP 2024), a checker we evaluate; cited as [10] | Paper / homepages |
| Ádám Kovács or Gábor Recski | LettuceDetect, the main checker we use; cited as [14] | Paper / GitHub (KRLabsOrg) |
| Benedikt Stroebl, Sayash Kapoor or Arvind Narayanan | Showed retry false positives grow with attempts; our paper builds on it; cited as [1] | Princeton pages |

Send one short email per person, not a group email. One endorsement is enough; stop once someone endorses.

## Email (personalise the second paragraph)

**Subject:** arXiv endorsement request (cs.CL): risk control for generate-verify-retry loops

Dear Dr. [Last name],

I am an undergraduate researcher at KIET Group of Institutions, India, and I am submitting my first paper to arXiv
(cs.CL). arXiv asks first-time authors for an endorsement, and I would be grateful if you would consider endorsing
me.

The paper builds on your work on [their paper, e.g. "chance-constrained inference for hallucination risk control"].
It studies LLM systems that retry until a checker accepts an answer, shows that a threshold calibrated on first
answers breaks its error budget inside such a loop, and gives an attempt-indexed acceptance rule with a
finite-sample guarantee, plus a variant that uses the loop's earlier attempts as free evidence about question
difficulty. The replication experiments were pre-registered, and the paper reports the hypotheses that failed.

The PDF is attached; code and data are at https://github.com/HarshDubey23/early-failure-detection-cot.
If you are willing, the endorsement takes a minute at https://arxiv.org/auth/endorse with the code **[CODE]**.
I understand if you cannot; thank you for reading either way.

Best regards,
Harsh Dubey
Dept. of CSE (AI&ML), KIET Group of Institutions, Ghaziabad
[your email] | [your phone, optional]

## Short version for faculty you know

**Subject:** Request: arXiv endorsement for my paper (cs.CL)

Respected Sir/Ma'am,

I have finished a research paper on making LLM answers more reliable ("Every Retry Makes the Checker's 'Yes' Less
True"). To post it on arXiv I need an endorsement from someone who has published in cs.CL or cs.LG. If you have
arXiv papers in these areas, could you endorse me? It takes a minute: https://arxiv.org/auth/endorse, code
**[CODE]**. The PDF is attached.

Thank you,
Harsh Dubey
