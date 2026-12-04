---
name: test-audit
license: MIT
description: Audit the evaluation TESTS before trusting any number from them, and end with the strongest claim the evidence supports. Use at every evaluation report (readout), when an eval, probe, grader, scorer, prompt template, dataset version or inference setting is built or changed, when a new parent checkpoint is used, when a grader is first used to select training data, when a score is flat across checkpoints or sits at a baseline, when a result looks too good, and before any decision based on a single score.
---

# Test audit

**Why.** A test with a small hidden bias, once acted on, reshapes the training data, and every later measurement is
taken inside the world the biased test created, so the bias confirms itself and disappears from view (a *selection
feedback loop*). Changing the instruction text can change the very behaviour being measured, so a probe can cause what
it measures. This skill checks the tests, scorers and graders, not the model.

**Terms.** *Readout*: an evaluation report for a model version. *Answer opener*: text placed before the model's answer
(e.g. "Answer:"). *Preference training*: e.g. DPO (direct preference optimisation), where a grader picks chosen and
rejected replies. *Shortcut*: a cheap rule that scores well without the intended skill.

## Order
- **New or changed evaluator:** Q4 → Q7 → Q1, then Q2 and Q3. A reversed label, an indexing error or a broken scorer
  makes every later comparison meaningless.
- **Training ancestry, data selection or judging rule changed:** Q5 and Q6. Carry their evidence forward while those
  inputs stay unchanged; reuse an earlier verified check only when its inputs (item ids, prompts, scorer version,
  decoding settings) are identical.
- **Ten minutes at a routine readout:** Q4 (trace one example to the published sentence), Q1 (read saved picks and
  golds), Q2 (score the strongest known shortcut on the same ids). If the scorer changed, use Q7 instead of Q2 and
  mark shortcut coverage *unknown*.

## The seven questions
1. **Can the score move, and against what?** State the choices the scorer actually offers (closed set? K per item?) and
   the baseline that matches them: majority class for classification on the same items, mean 1/K for uniform choice
   among likelihood-scored options (the stored gold position is not visible to the scorer), plus length rules scored
   separately. Read the per-class view: pick share vs gold share and recall per class, with counts. Inspection
   triggers (not pass/fail): max pick share > 95%; any class picked > 2× its gold share; predictions identical over
   three checkpoints on the *same* id set; no paired win over the constant rule at any checkpoint. For multi-rotation
   consistency metrics use a dependence-preserving null (shuffle each item's own picks over rotations) and the genuine
   upper bound (for all-k agreement: the rarest letter's count over complete items); an independent-draw null is a
   sensitivity check only.
2. **Can a shortcut pass it?** Freeze shortcut rules on separate data (not the items being scored): majority,
   template/connective, template × sub-type (e.g. atom kind), cue wording, options only (length, position, numeric
   order, alphabetical), question+options without the passage, option string present in the passage. Compare model
   minus shortcut on the same held-out items with a paired interval (cluster by shared passage). Fix the test by
   balancing within cells when a rule beats chance.
3. **Does it follow content, or a cue?** Two different interventions, two different expectations:
   - *cue-only change* (rephrase the instruction, change or remove the answer opener, rotate options): the semantic
     answer must stay the same (map predictions back to original options);
   - *content change* (a passage or fact that implies a different, verified gold): the prediction must change
     accordingly.
   For label-likelihood margins, compare margins between matched items (true vs false, same template and sub-type) so a
   fixed label prior cancels; say what is matched.
4. **Are the labels right end to end?** Trace one raw example from the source through loader, prompt, option order,
   scorer, reported class *and the published sentence or table caption*. Hand-check ~10 items stratified by class;
   assert the mapping over the whole set; compare class balance with the dataset's published balance.
5. **Has training seen this test, its siblings or its wording?** Two separate checks:
   - *item leakage:* exact, near-duplicate (n-gram containment), passage and generator-family overlap between training
     (all stages, preference pools) and the test; report items the screen could not judge;
   - *cue reuse:* the test's instruction phrases, answer openers and templates in training data **across the parent's
     whole ancestry**, and the behaviour they are paired with there (e.g. "only the final number" followed by a
     reasoning block). A missing counter-example matters as much as a conflicting one.
6. **Is one rule both selecting training data and judging the result?** Procedure: (a) name the claim and the actual
   selector and evaluation functions with versions and the fields they read; (b) trace one accepted and one rejected
   candidate from selector to training pair to reported metric; (c) run both rules on a small set of discriminating
   replies with judgements written down first (correct bare answer; correct reasoning then answer; wrong conclusion
   containing the gold; reply cut off before its conclusion); (d) the main reviewer grades a blind sample of real
   accepted and rejected replies, full prompt and reply; (e) check the claimed gain on held-out replies with that
   independent judgement. Report separately: shared dependency exists / affected selection / inflated the result;
   mark any unproven link *unknown*.
7. **Do the scorers pass self-tests that can fail?** Synthetic inputs with known answers: perfect oracle → 100%,
   anti-oracle → 0%, constant answer → that answer's gold share, fixed example with permuted gold → score follows the
   permutation; candidates tokenised in their real rendered prefix; **negative controls that must fail** (a swapped label
   mapping, a wrong continuation mask). Count assertions, notes and untested paths separately; a note is not a pass.

Also check, when relevant: dataset/prompt/scorer/tokenizer version drift between compared checkpoints (hash items and
rendered prompts; a resume check on weights alone is not enough); decoding and truncation (input clipping, output cap,
stop reason, invalid-answer share); selection and aggregation (all runs considered, decision metric fixed beforehand,
per-task / per-class / per-template changes beside the aggregate); batching/padding and seed variance for sampled
generation.

**Outside the frame (ask once per audit).** Controls inside a test cannot catch an actor that touches the same pool
from outside it. Map the full path of the data and the model from source to score and ask at each step: *who else picks
from here, and what is left?* Typical outside actors: earlier training stages and the parent model's ancestry;
someone else's filtering of a third-party corpus; quality classifiers that prefer fluent-looking text; a published
copy of our own data feeding a later build; the tokenizer/rendering layer between the prompt and the model; one heavy
contributor inside an aggregate (a single source, template or task dominating a mean or an update weight — decompose
aggregates by contributor before interpreting them).

## Output: claims, not checkboxes
For each test, one row: `test | Q1…Q7 each: checked / failed / unknown / n.a. | decisive evidence (one item or paired
comparison, with numbers and file) | what the score measures | strongest supported claim`. Every failed or unknown
check limits the claim: a failed cue swap means "format/cue behaviour", not "comprehension"; leakage means "not
held out"; a circular grader means "not independently verified"; an unequal comparison set means "not comparable".
A test at its baseline is reported as "at floor", a shortcut-solvable one as "shortcut-solvable". Write the audit to a
dated file next to the readout and link it.

## Rules
- Read the per-item outputs and the full replies behind any contradiction; never judge from the summary number alone.
- Scripts collect evidence; the main reviewer reads, decides and signs the interpretation.
- A fixed test gets a new version name; old numbers stay labelled as old.
- Prefer balanced, paired and counterfactual designs over bigger test sets.
- Never report a check as done when it was not run; say "not run" (borrowed from `audit-benchmark-results`, below).

## Background and credits
The checks are not new; this skill packages them as one per-readout procedure. Q1 floors and letter priors: Robinson,
Rytting & Wingate 2022 (arXiv:2210.12353), Zheng et al. 2023 (arXiv:2309.03882). Q2 shortcuts: Gururangan et al. 2018
(arXiv:1803.02324), Poliak et al. 2018 (arXiv:1805.01042), Geirhos et al. 2020 (arXiv:2004.07780), Balepur et al. 2024
(choices-only, arXiv:2402.12483). Q3 cue vs content: Ribeiro et al. 2020 CheckList (arXiv:2005.04118), Gardner et al.
2020 contrast sets (arXiv:2004.02709), Pezeshkpour & Hruschka 2023 option order (arXiv:2308.11483). Q5 leakage: Kapoor
& Narayanan 2022 (arXiv:2207.07048), Oren et al. 2023 (arXiv:2310.17623), Yang et al. 2023 (arXiv:2311.04850),
lm-evaluation-harness decontamination docs (https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/decontamination.md). Q6 graders: Shankar et al. 2024 (arXiv:2404.12272), Panickssery et al. 2024
(arXiv:2404.13076). Q7 and benchmark checklists: Zhu et al. 2025 Agentic Benchmark Checklist (arXiv:2507.02825),
Reuel et al. 2024 BetterBench (arXiv:2411.12990), Bean et al. 2025 construct validity (arXiv:2511.04703). Related
agent skills: `audit-benchmark-results` in https://github.com/shreyasavant/llmbenchmark (broad results audit) and
`eval-audit` / `validate-evaluator` in https://github.com/ai-evals-course/evals-skills (product eval pipelines and LLM
judges). What this skill adds: floors matched to the scorer, paired cue-only vs content-change checks, cue reuse across
the parent model's training ancestry, the selector-grader circularity procedure, scorer self-tests with negative
controls, and the outside-the-frame question.

## Local tools (optional)
A project may keep its paths, scripts and worked examples in a `LOCAL.md` next to this file. The skill works without it.
