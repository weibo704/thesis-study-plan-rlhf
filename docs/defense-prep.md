# Defense preparation

Four things a committee will press on, and what to say. The hardest question
is in §3 and it is worth rehearsing out loud before anything else here.

---

## 1. Structure: how to present 20 minutes

Allocate by *where the evidence is*, not by how long each part took to build.
The catalog took most of the calendar time and deserves three minutes.

| Minutes | Section | The one thing they should remember |
|---|---|---|
| 0–2 | The problem | Sequencing, not selection. A good course can be the wrong *next* course. |
| 2–4 | The gap | LLMs generate plans well and rank them badly. **+0.2872 is left on the table.** |
| 4–7 | Data and item space | 1,899 courses, 188 skills, 254 edges, 500 learners — and *why* each number is what it is |
| 7–10 | Two disciplines | Pre-registration and the firewall. Lead with the fact that the firewall's cost was **measured** (−0.011). |
| 10–15 | Results | The headline **+0.1136 ± 0.0745**, then immediately the control **−0.1940** |
| 15–17 | What the model learned | **4.6:1** asymmetry recovered from comparisons alone |
| 17–20 | Limits and future work | Selector ceiling, the goal-term defect, the 52 real comparisons |

**Open with the gap, not the pipeline.** The pipeline is a means. If they
remember one number, it should be +0.2872 — the value the generator leaves
unclaimed — because everything after exists to recover it.

**Put the control on the same slide as the headline.** +0.1136 alone invites
"so more candidates helped?" Showing −0.1940 beside it closes that before it
opens.

---

## 2. Data

### What to say in three sentences

Three public Coursera datasets: one spine with descriptions and skill tags,
two donors that only fill gaps in rows that already exist. After
deduplication and subject filtering, **1,899 courses** in computer science,
data science and software development. A 188-skill taxonomy and a 254-edge
prerequisite graph were derived from that catalog, and a 500-learner
population was simulated against them.

### The numbers, and why each is what it is

| Quantity | Value | Why |
|---|---|---|
| Spine rows | 3,522 | Coursera 2021 — the only source pairing descriptions with skill tags |
| After dedup | 3,362 | 160 collapsed; two Coursera snapshots overlap heavily |
| In scope | **1,899** | Subject classification to computing |
| Skill families | 15 | **Authored by hand** — a defensible decision, not an emergent artifact |
| Skill leaves | 188 | Generated, then merged in three bands and filtered |
| Prerequisite edges | 254 | 151 agent-proposed + 103 co-occurrence, 5 dropped for acyclicity |
| Study plans | 122 | Goal-ancestor closures, mean depth 13.6 |
| Learners | 500 | Stratified 200/175/125 by level |

### Decisions you should be able to defend instantly

**Why drop edX?** It contributed 298 arms with zero skills and zero ratings,
which made the provider perfectly predictable from the feature matrix
(AUC 1.000). Any reward term over duration or rating would have been partly a
provider term. Dropping it removed the confound structurally.

**Why drop Udemy?** 22,000 rows, but no descriptions, skill tags or difficulty.
It would have left ~85% of the item space title-only, turning the result into
a measurement of which platform documents its courses better.

**Why stratify the learners instead of matching the catalog?** The catalog is
49% beginner. On a matched population the difficulty term is inert for most
learners — measured directly, two reward specs differing 2.7× on the
over-challenge weight produced *identical* top-10 lists for a beginner.

**Why is 52.5% of the description text damaged?** Replacement characters were
baked in at the original scrape. Encoding detection initially fell through to
cp1252 and a repair library masked it; fixing detection revealed the true
extent. The bytes are gone. This is in Limitations.

### If they ask about the catalog being stale

It is, and say so: snapshots span 2020–2024, so `nlp-and-llm` holds only 26
courses and the item space under-represents what a learner today most wants.
What it does *not* threaten is the method — the question is whether a reward
model ranks better than a generator, and that comparison is internal to
whatever catalog is used.

---

## 3. The RL question — rehearse this one

### The question that will come, in the form it will come

> *"Where is the reinforcement learning? You did not optimise a policy."*

**Answer it directly and immediately. Do not get defensive — the premise is
partly correct.**

Suggested answer:

> "Correct — no policy gradient is run and no generator is fine-tuned. The
> work uses the **reward-modelling half of RLHF** and applies the learned
> reward at **inference time** rather than folding it into a policy. That is
> the route Cobbe et al. took with verifiers for mathematical reasoning. I
> chose it for three reasons: the generator stays fixed so the scorer's
> contribution is measurable on identical candidates; it needs no fine-tuning
> budget; and with a fixed catalog the action space is combinatorial, so
> best-of-N over generated candidates is tractable where policy optimisation
> over sequences is not. Separately, the baseline family *is* sequential
> decision-making — LinUCB and a model-based planner — and those establish
> that learning helps in this item space at all."

### The four algorithms, precisely

**1. LinUCB — contextual bandit (§4.7 baseline).**
Shared-weight linear UCB over 9 context–action interaction features, α = 0.6,
ridge λ = 1.0, candidate set 60 per step.

*Why shared weights and not disjoint per-arm parameters?* With 1,899 arms and
a few thousand interactions, each arm would see one or two pulls and nothing
would be learned. Shared weights also make an unseen arm scorable from its
features, which is what cold start requires.

*Why LinUCB and not Thompson sampling or ε-greedy?* Three reasons: the linear
payoff makes the learned weights **inspectable**, which matters when the
question is *what* the model learned; the UCB bonus makes exploration
directed rather than random; and Li et al. established the offline-evaluation
protocol this logging design follows.

**2. Model-based one-step lookahead — the planner (§4.7).**
`score(a) = r̂(s,a) + γ · max_a' r̂(s',a')` with **γ = 0.85** and 25 successor
actions sampled per simulated state. It reuses LinUCB's θ as r̂, so the *only*
difference from the bandit is the lookahead. The transition model is the
agent's own and uses observable data only — a course teaches the skills listed
in `course_skills`, so taking it raises mastery of those. **It never reads the
prerequisite graph.**

*Why one step and not full value iteration?* The state space is the power set
of 188 skills crossed with a continuous level. One-step lookahead is what the
learned reward model can actually support; deeper search would compound r̂'s
error rather than reduce it.

*Why does it barely help (+0.0640, d = 0.23)?* Be ready for this — it is the
weakest result. Because nothing in the current reward requires lookahead: goal
completion pays nothing (`w_goal_terminal = 0`), so a myopic policy loses
almost nothing by being myopic. §5.3 explains, §5.4 states it, and the fix is
named in future work.

**3. Bradley–Terry preference model — the contribution (§3.8).**
Logistic regression on *feature differences*, fitted by gradient descent,
L2 λ = 1.0, 300 iterations, **no intercept**.

*Why Bradley–Terry and not a regression on ratings?* People compare more
reliably than they rate, and a rating is not comparable across people. The
subtraction φ_a − φ_b also cancels anything constant about the learner, which
is why pairs are built within a learner and never across two.

*Why no intercept?* A constant appears on both sides of the subtraction and
cancels. The feature vector carries a bias term and the fit assigns it
**+0.000**, exactly as the algebra requires — a small but genuine check that
the implementation matches the model.

**4. Online Bradley–Terry update — the deployed path (§3.9).**
One gradient step per comparison, warm-started from the offline weights as a
prior, anchored back with a pull term:
`θ ← θ + lr·[(1−p)·x − anchor·(θ − prior)]`, lr = 0.35, anchor = 0.02.

*Why warm-start instead of refitting?* Thirty real comparisons cannot identify
seven weights from zero, but they can say where the simulated ones are wrong.
*Why the anchor?* So one anomalous click cannot erase the offline fit.
**Say explicitly that this is a mechanism demonstration, not a statistical
result.**

### Follow-ups to expect

**"Why not DPO or PPO?"** Both optimise a *generator*. Here the generator is a
hosted model that is not fine-tuned, and the contribution under test is the
scorer. Best-of-N isolates that contribution — the same six candidates are
re-ranked by every rule, so nothing but the ranking varies. Fine-tuning would
confound the two.

**"Isn't best-of-N just reranking, not RL?"** It is inference-time selection
against a learned reward, which is one of the two standard ways to use a
reward model. The reward model itself is learned exactly as in RLHF. Concede
the terminology and hold the substance.

**"Your reward model is linear. Why not a neural network?"** Tried and
measured. Interaction terms, squared terms and a 15-feature set all moved the
result less than its confidence interval (§4.6). With 120 training learners
the binding constraint is sample size, not model class.

---

## 4. Future work — say these in priority order

**1. Fix the goal specification, then re-run.** The strongest item, because it
addresses an *established negative result*. Every learner currently has exactly
one goal skill, so goal progress is binary and the term is inactive on 99% of
courses — the goal term averages +0.0070 against the over-challenge term's
−0.1401, twenty times smaller. Defining the goal as the *path* to the
milestone raises it to a mean of 12.5 skills and makes progress graded over
~11 steps; adding a terminal payout makes completion worth the detour. This is
also the most plausible route to making the planning contrast meaningful.

**2. Collect real preferences at scale, with left–right randomised.** 52
comparisons exist from 6 participants. Two changes make more worth gathering:
randomising which plan appears on the left (currently 65/35, so part of the
signal is layout), and ethics approval for participants beyond yourself and
your advisor.

**3. Separate the two explanations for the preference-vs-regression result.**
The preference model matched a model trained on true rewards. Either the
ranking objective suits a ranking task, or the noise acts as regularisation.
A sample-size sweep at matched label noise would distinguish them.

**4. Validate the scope classifier.** The audit sample is prepared with an
empty label column; ~100 hand labels closes the one unmeasured step in the
data chapter.

### If asked "what would you do differently?"

Have an honest answer ready. A good one: **start collecting real preferences
earlier.** The simulator was built first and the deployment last, and §5.6
suggests the simulator and real learners disagree on the sign of goal
coverage. Had that been known in month two, the reward specification would
have been different.

---

## 5. The six hardest questions

**"Your preferences are simulated. What have you actually shown?"**
That a reward model trained on comparisons that are wrong 36% of the time
selects better than the generator's own ordering, under a reward frozen before
any run. What it does *not* show is that real learners share the simulated
preferences — and §5.6 gives direct evidence they partly do not. State the
limitation before they do.

**"A 51% win rate is barely better than chance."**
24% of the time the model picks the plan the LLM already put first — agreement,
counted as a non-win. Among the 76% where it overrides, it wins **67%**, gains
+0.3459 when right and loses 0.2549 when wrong. Both framings are in §4.4.

**"d = 0.33 is a small effect."**
Agreed, and it is reported as small. The comparison that matters is against
the ceiling: the oracle selector reaches 0.8438, the feedback model 0.7121,
the generator 0.5985 — so it captures roughly half the available headroom, and
§4.6 shows the remainder is bounded by evaluation power.

**"The taxonomy and graph are LLM-generated. Isn't this circular?"**
It would be, which is why the firewall exists. No component producing a
recommendation reads the graph, the reward spec or hidden state, enforced by a
build assertion on real file reads. And the cost was measured: a feature
exposing the oracle graph learned a weight of −0.011.

**"n = 80 held-out learners is small."**
Yes — and §4.6 makes that the finding rather than hiding it. Several selector
variants differ by amounts the experiment cannot resolve, so the honest
conclusion is a ceiling on the evaluation rather than on the method.

**"Why should anyone trust these numbers?"**
`python -m pipeline.evidence_audit` recomputes 45 headline claims from the
parquet and compares them against the text, exiting non-zero on any
disagreement. 194 tests. Every model call is cached, so the pipeline replays
offline. Appendix A.2 maps each result to the file supporting it.

---

## 6. Three things to say before being asked

Volunteering a weakness is stronger than conceding it.

1. **"Every number in Chapter 4 rests on simulated preferences."** Say it in
   the first three minutes.
2. **"The planner result is statistically established and practically
   negligible."** Say it when presenting §4.7, with the reason.
3. **"The real comparisons disagree with my simulator on goal coverage."**
   Say it in future work, framed as what the next study must resolve.
