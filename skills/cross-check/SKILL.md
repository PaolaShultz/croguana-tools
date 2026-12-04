---
name: cross-check
license: MIT
description: Compare evaluation numbers WITH EACH OTHER and against what is plausible, and tell the user in plain words when they do not add up ("this score is too high given that one is at chance"). Use at every readout or results table, whenever two or more scores, losses or probes for the same model are reported, when a claim compares models or versions, before any number goes into a paper, email, model card or public page, and whenever the user asks "is this good?". The user is not an ML engineer and relies on the assistant to raise these contradictions unprompted.
---

# Cross-check: do the numbers fit together?

**Why.** One test can look fine on its own and still be impossible next to another. A model at chance on the letter
test cannot "understand" the same passages in a second test that scores 70%; a 0.12B model does not beat a 1B model on
general knowledge without a reason. Spotting this needs ML background the user may not have, so the assistant does
it every time and says it first, in plain language. `test-audit` checks each test on its own; this skill checks the
set of results together. Run both at a readout.

## The duty
- At every readout, before the tables, write a short **"Doesn't add up"** list (or "Checked, nothing contradicts", with
  what was compared). Plain words, one or two sentences each: what clashes, why it matters, what would settle it.
- Do it unasked. If a number the user is about to publish or quote fails a check, say so before it goes out.
- Never let a summary word ("improved", "in range of", "jump") stand without checking the comparison under it.

## Checks (go through all; each takes a minute with the per-item files)
1. **Same skill, different tests.** List which tests need the same ability (reading a passage, arithmetic, Croatian
   knowledge, yes/no reasoning). Their results must point the same way. One high and one at chance means one of
   them measures something else (format, a shortcut, a template). Typical pairs: letter MC vs option-text likelihood on
   the same items; passage QA vs passage MC; true/false accuracy vs matched true/false margin; generated answer vs
   likelihood ranking; Croatian vs English version of the same items.
2. **Easier must not lose to harder.** ARC-Easy ≥ ARC-Challenge; 2-digit ≥ 5-digit arithmetic; bare arithmetic ≥ the
   same arithmetic inside a word problem; single-step ≥ multi-step; dev ≈ test. A reversal needs an explanation.
3. **Above the right floor.** Compare each score with the floor that fits its scorer: chance (1/K), the majority class
   (e.g. BoolQ: about 62% "yes"), always-the-same-letter, longest answer, the template rule. "Up from 50 to 61" is not a
   gain if always answering "yes" gives 62. Use the shortcut numbers from `test-audit` Q1/Q2.
4. **Plausible for the size and data.** Compare with published scores of similar-size models on the same or a
   comparable test (keep a reference row in the table). A small model far above its size class, or far above its own
   ability on related tests, is a leak, a shortcut or a scoring error until shown otherwise. Equally, being "in range
   of" a bigger model is only meaningful if both are above the floor on the tasks that drive the average.
5. **Does the change match the cause?** For each moved score, name the training change that should explain it. A jump
   with no matching data, a jump much larger than the data share, no movement where data was added, or identical
   numbers across checkpoints all need a look. Weights that moved 15% while a score stayed to the last digit point at
   the scorer, not the model.
6. **Loss and accuracy agree.** Lower loss on a test set with flat accuracy (or the reverse) usually means the loss
   tracks the wording or template, not the answer. Split the loss into prompt part and answer part.
7. **Averages hide things.** Before quoting a mean over tasks, show which tasks are at chance or below the majority
   floor. A mean lifted by one task (often a shortcut-friendly one) is reported with that task named.
8. **Same items, same settings.** Two numbers are compared only on the same item ids, prompt, scorer version and
   decoding. If not, say "not comparable" instead of giving a difference.
9. **Intervals.** With a few hundred items, differences of 2-3 points are often noise. Give a paired interval or say
   "within noise" before calling anything a gain or a loss.

## Output
In the readout, first:
```
Doesn't add up
- <score A> vs <score B>: <why they clash>. Likely: <format/shortcut/scorer/leak/noise>. Settle by: <check>.
Checked and consistent: <short list of pairs compared>
```
Then record each open contradiction in the project's open-items file until it is explained or fixed. A claim that
fails a check is reported at the level the evidence supports (see `test-audit` "Output").

## Background and credits
Related ideas: Dekoninck et al. 2024 ConStat, plausibility of a score against related tests (arXiv:2405.16281);
Schaeffer et al. 2023, smooth loss vs sharp accuracy (arXiv:2304.15004); Dodge et al. 2019 and Biderman et al. 2024 on
comparable reporting (arXiv:1909.03004, arXiv:2405.14782); Miller 2024, error bars for evals (arXiv:2411.00640);
Singh et al. 2025, the Leaderboard Illusion, on selective disclosure of best-of-many private variants and data-access
asymmetries that distort a leaderboard (arXiv:2504.20879). Related agent
skill: `audit-benchmark-results` in https://github.com/shreyasavant/llmbenchmark. What this skill adds: a fixed set of
contradiction pairs checked at every readout, and reporting them first in plain words for readers who are not ML
engineers. Companion skill: `test-audit` (each test on its own).

## Local tools (optional)
Project paths, reference rows and known cases may live in `LOCAL.md` next to this file. The skill works without it.
