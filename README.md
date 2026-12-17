# Retry-based language models: diagnosis, auditing, and risk control

Research artifacts from KIET's AI & ML group. The repository contains two existing manuscripts and a distinct extension to the second. Each studies a different object: failed reasoning prefixes, the output of a calibrated retry policy, or the risk of a policy whose deployed answers have not yet been labeled.

| Study | Question | Artifact |
|---|---|---|
| **Errors Are Not Choke Points** | Where does the probability of recovering a failed reasoning trace collapse, and does rewinding there beat restart? | [Study guide](research/prefix-recoverability/) · [Manuscript](paper/main.pdf) · [ChokeBench](https://huggingface.co/datasets/Harsharhs/ChokeBench) |
| **Calibrate the Loop, Not the Answer** | When labels are available for what the retry policy actually returns, how should the policy be calibrated? When is a checker worth its compute? | [Study guide and errata](research/loop-calibration/) · [Manuscript](paper2/main.pdf) · [Experiment record](results/EXPERIMENTS_2026-11-28.md) |
| **Sharp finite-cap auditing** | What can a first-attempt audit identify when outputs at the deployed cap have not been labeled? | [Existing audit experiment branch](https://github.com/HarshDubey23/early-failure-detection-cot/tree/b56fbe82a57c06ff07f5c2d75f7e9c59af16d02d/research/retry-label-budget) |

## How the results connect

Calibrating first attempts and calibrating a retry loop are not the same operation. Even with a fixed checker, a larger cap changes which questions reach delivery. The sharp-audit extension quantifies what follows from first-attempt labels and coverage alone. If the compatible risk interval crosses the target, the same information cannot decide the audit even with arbitrarily many first-attempt labels. Label actual capped deliveries next, then use a separate loop-level procedure to test the policy. If the threshold is selected using additional data, preserve the selection and multiplicity safeguards required by that procedure.

This is a protocol for deciding **what to label and what one can claim**, not a production safety promise. In the historical archive, direct labels at the deployed cap achieved mean correct-decision probability **86.1% vs 46.8%** for a projected first-only audit at a 20% target and 256 labels. These probabilities enumerate outcomes on fixed archive settings; they are not field success rates.

## Runtime: a verifier pass is not a certificate

The live Choke proxy and the legacy Grounded Answer demo are experimental. The archive's model pool, source population and sampling rule are not the live application's. Passing the configured verifier means only that its score met the current cutoff. It does not state a population error guarantee or certify an individual answer. See [runtime certification errata and migration](research/loop-calibration/runtime-certification.md).

## Live demo: baseline vs CHOKE on one shared first answer

`python -m choke.server` (or `start_choke.ps1` on Windows) opens a dashboard at http://127.0.0.1:8787. It runs the same LLM
(Groq or local Ollama) once and shares the first answer between two arms. The baseline delivers that answer unchanged.
CHOKE verifies it with LettuceDetect, restarts on rejection and abstains at the cap. Events stream live, runs are stored
in SQLite, and the dashboard also shows an exact archived RAGTruth replay, the sharp finite-cap transfer bounds and exact
binomial audits. Setup, offline use and tests are in [docs/LIVE_DEMO.md](docs/LIVE_DEMO.md).

## Reproduce the evidence that is actually shipped

| Check | Command | What it reproduces |
|---|---|---|
| Optimal-policy example | `python scripts/88_example_dp.py` | One constructed example, solved with DP, LP and brute force |
| Registered hypothesis summary | `python scripts/84_hypotheses.py` | The hypothesis checks implemented in stage 84, from retained summaries |
| Selected loop-study figures | `python scripts/80_paper2_figures.py cc` | Figures 2 and 3 from retained summaries |
| Runtime contract | `python -m pytest -q tests/test_choke.py tests/test_choke_server.py` | Local regression tests with stubbed providers; no live safety evaluation |
| Full model runs | [Run configurations and scripts](scripts/kaggle_cc/) | Original configurations. Raw candidate generations are not all in this checkout; a clean checkout cannot recreate every number without regenerating or obtaining those inputs |

See [historical README at the original commit](https://github.com/HarshDubey23/early-failure-detection-cot/blob/41b0bc5f7f858514c3f81249a08851bfd740fac2/README.md) for the original results narrative and plots. See [registration and amendments](results/live_hotpot/PREREGISTRATION.md) for which runs and decisions were confirmatory versus exploratory.

## Status

The two archived PDFs were not silently rewritten. The study guides narrow the claims that readers should take from them. The audit experiments linked above are research artifacts, not peer-reviewed proceedings. Independent ratings of comparative system outputs and external theory review are still outstanding.
