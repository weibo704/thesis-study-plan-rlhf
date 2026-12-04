# The algorithms, in depth

Reference material for the defense. §3 of `defense-prep.md` has what to *say*;
this has what you need to know in order to say it and survive the follow-up.

Everything here is read off the implementation, with file and line references,
so you can open the code if challenged.

---

## 1. The decision problem

The environment is a finite-horizon MDP. State the pieces plainly if asked:

| | |
|---|---|
| **State** `s` | A learner: starting level, weekly hours, goal skills, and a mastery dictionary over the 188 skills. `pipeline/environment.py:LearnerState` |
| **Action** `a` | Recommend one course from a candidate set of 60, drawn per step |
| **Horizon** | 8 steps per learner in the reported runs |
| **Reward** `r(s,a)` | The frozen specification: topic match, difficulty fit, time fit, quality, missing-metadata penalty, goal overlap |
| **Transition** | Taking a course raises mastery of the skills it teaches |

**The transition, exactly** (`environment.py:145`):

```
gap        = |level(course) − level(learner)|
absorption = clip(1 − 0.35 · gap, 0.15, 1.0)
mastery[k] ← mastery[k] + absorption · 0.45 · (1 − mastery[k])   for each skill k taught
```

Two things follow. A course far beyond the learner teaches less — absorption
falls to a floor of 0.15. And `level()` itself grows with mastery
(`start_level + mastered/6`), so the state genuinely moves: a course that was
too hard at step 1 may be appropriate by step 5. **That is what makes
sequencing a real problem rather than a relabelling of ranking.**

Reward is computed *after* the transition, so a dense progress term can see
what the action achieved.

---

## 2. LinUCB — the learning baseline

`pipeline/stage14_bandit.py:85`

### The algorithm

Disjoint-free linear UCB with ridge regularisation. For each candidate with
feature vector `x`:

```
A ← λI                     (d × d, λ = 1.0, initialised once)
b ← 0                      (d,)

θ̂   = A⁻¹ b                                    ridge solution
score(x) = xᵀθ̂  +  α · √(xᵀ A⁻¹ x)            mean + exploration bonus
```

and after observing reward `r` for the chosen `x`:

```
A ← A + x xᵀ
b ← b + r x
```

α = 0.6, λ = 1.0, d = 9.

### Why each piece

**The bonus term** `√(xᵀA⁻¹x)` is the ridge standard error of the prediction
at `x`. It is large when `A` has seen little variation in that direction, so
exploration is directed at genuinely unfamiliar feature combinations rather
than randomised uniformly. α scales how much uncertainty is worth.

**Shared weights, not per-arm.** Classic LinUCB has the option of a separate
θ per arm. With 1,899 arms and a few thousand interactions, each arm would be
pulled once or twice and nothing would be estimated. Shared weights over
*context–action interaction features* also let an unseen course be scored
immediately from its features, which is what a cold catalog needs.

**Why ridge rather than ordinary least squares.** `A` is singular until d
linearly independent observations arrive. λI makes it invertible from step
one and shrinks early estimates toward zero, which is the right prior when
nothing has been seen.

### The nine features

`topic, need, too_hard, too_easy, time_over, rating_c, has_level, has_hours, bias`

All are **context–action interactions**, not properties of the course alone:
`too_hard` is `max(0, level(course) − level(learner))`, so the same course has
a different feature value for different learners. `has_level` and `has_hours`
are missingness indicators, so the model can learn what a missing field is
worth rather than having an imputed value forced on it.

### The fixed-weight baseline it is measured against

`_baseline_pick` scores with hand-set weights
`[1.00, 0.60, −0.25, −0.25, −0.15, 0, 0, 0, 0]` — topic and need positive,
both difficulty terms symmetric and negative, no learning. The contrast
**linucb − baseline** is therefore the value of *learning the weights at all*,
holding features and candidate set identical.

---

## 3. The planner — one-step model-based lookahead

`pipeline/stage15_planner.py:40`

### The rule

```
score(a) = r̂(s, a)  +  γ · max_{a'} r̂(ŝ(s,a), a')
```

γ = 0.85. Only the top 12 candidates by `r̂` are simulated, and 25 successor
actions are evaluated at each simulated state.

**It reuses LinUCB's learned θ as r̂.** The planner does not learn its own
reward model — it copies the bandit's `A` and `b` (`stage15_planner.py:108`).
So the single difference between the two policies is the lookahead term,
which is what makes the contrast interpretable.

### The agent's transition model, and the fact it is wrong

`_simulate` applies:

```
mastery[k] ← mastery[k] + 0.45 · (1 − mastery[k])
```

Compare with the environment's true transition above. **The agent assumes a
flat absorption of 0.45; the environment scales absorption by level fit.** The
agent therefore believes a too-hard course teaches exactly as much as a
well-matched one.

This is deliberate — the agent may only use observable information, and it
cannot know the absorption law — but be ready to own it:

> "The planner's model of the world is approximate. It knows a course teaches
> the skills listed against it, but it doesn't know that a course far above
> your level teaches you less. So its lookahead is optimistic about hard
> courses. That's one reason planning underperforms here, alongside the
> reward problem — and it's an honest consequence of the firewall, because
> the absorption law lives in the environment and the agent isn't allowed
> to read it."

### Why one step and not deeper

The state is a mastery vector over 188 skills, so the reachable state space is
combinatorial. More importantly, deeper search compounds error in two
approximations at once — `r̂` is a learned linear model and `ŝ` is a known-wrong
transition. Two-step lookahead would square the error, not halve it.

### One shared successor sample

`nxt_cand` is drawn **once** and reused for every candidate
(`stage15_planner.py:66`). Drawing fresh successors per candidate made the
lookahead term vary by roughly 0.8× the magnitude of the immediate reward —
sampling noise competing with signal. Sharing the sample makes the comparison
between candidates a comparison of plans rather than of draws. This was a bug
found and fixed; say so if asked, it reflects well.

---

## 4. Bradley–Terry preference model — the contribution

`pipeline/preference.py:82`

### The model

```
P(a ≻ b) = σ( θᵀ(φ_a − φ_b) )
```

Fitted by full-batch gradient descent on the logistic loss, L2 λ = 1.0,
300 iterations, learning rate 0.5, **no intercept**:

```
p    = σ(Xθ)
∇    = Xᵀ(p − y)/n  +  λθ/n
θ   ← θ − lr · ∇
```

where each row of `X` is `φ_chosen − φ_rejected` and `y` is the label.

### Why the subtraction is doing the work

Write the latent quality as `q(x) = θᵀφ(x) + c(learner)`. The learner term is
constant across both plans in a pair, so it cancels in `φ_a − φ_b`. Three
consequences:

1. **Hard-to-please learners contribute normally.** Their offset disappears.
2. **Pairs must be within a learner.** A cross-learner pair reintroduces
   `c(learner_a) − c(learner_b)`, and the model would partly learn who is
   easy to please. `build_pairs` enforces this.
3. **No intercept is identifiable.** A constant appears on both sides and
   cancels. The feature vector carries a `bias` column as a deliberate check,
   and the fit returns **+0.000** for it.

**Only ordering is identifiable, not scale.** `θ` and `2θ` induce the same
ranking. The model is a ranking rule, which is all best-of-N consumes.

### Why full-batch gradient descent rather than a solver

At 1,800 pairs × 7 features, the choice is immaterial for accuracy; a closed
form or L-BFGS would converge faster. It is written out explicitly so the
update rule is visible in the thesis, and so the online variant in §5 is
manifestly the same algorithm with one step instead of 300.

### How the pairs are built

Six plans per learner give C(6,2) = 15 comparisons, and all 15 are used.
Capping at 6 discarded 60% of the available supervision and measurably hurt
the result. Labels come from `simulate_choice`:

```
P(learner picks a) = σ( 1.5 · (R_a − R_b) )
```

— logistic in the *true return gap*, so near-identical plans are a coin flip
and clearly different ones are reliable. Measured over the reported run,
simulated learners chose correctly **64%** of the time.

---

## 5. Online Bradley–Terry — the deployed path

`app/online_reward.py`

```
θ ← θ + lr · [ (1 − p) · x  −  anchor · (θ − θ_prior) ]
where x = φ_chosen − φ_rejected,  p = σ(θᵀx)
```

lr = 0.35, anchor = 0.02, warm-started from the offline θ.

**The gradient is self-scaling.** `(1 − p)` is the probability the model
assigned to the plan the person did *not* pick. A comparison the model already
predicts confidently contributes almost nothing; one it gets wrong contributes
a lot. "Aggressive" therefore sharpens disagreement rather than amplifying
noise uniformly.

**The anchor** is a pull back toward the offline prior, so a single anomalous
click cannot destroy a fit built on 1,800 simulated comparisons.

**No stored state.** θ is replayed from the event log on every read, so two
server workers cannot diverge and a restart loses nothing.

---

## 6. Why these, and not the obvious alternatives

| Alternative | Why not |
|---|---|
| **Thompson sampling** instead of UCB | Comparable regret in practice, but the posterior sample makes the learned weights harder to read off at any moment. Inspectability was the priority. |
| **ε-greedy** | Exploration undirected — it would spend the same effort on well-understood and novel feature regions alike. |
| **Per-arm (disjoint) LinUCB** | 1,899 arms, a few thousand pulls: one or two observations per arm. |
| **Deep Q-learning / actor-critic** | Needs far more interaction than 2,500 learner-runs, and gives up the inspectable weights that answer "what did it learn". |
| **Full value iteration** | State space is combinatorial over 188 skills; and the transition model is known to be approximate. |
| **PPO / DPO on the generator** | Both optimise the *generator*. The quantity under test is the *scorer*; fine-tuning would confound them. Also no fine-tuning budget. |
| **Regression on ratings instead of Bradley–Terry** | Ratings are not comparable across people. §4.5 reports the comparison anyway: a model regressed on the true reward scored 0.6819 against the preference model's 0.7121. |
| **A neural reward model** | Tested. Interaction terms, squared terms and a 15-feature set all moved the result less than its confidence interval (§4.6). At 120 training learners the constraint is sample size. |

---

## 7. Deeper follow-ups, with answers

**"What's your regret bound?"**

> "I don't report one. LinUCB has a known Õ(d√T) bound under the realisability
> assumption that the true reward is linear in the features — and in my setup
> it isn't, because the environment's reward includes clipped and
> missing-data terms my features only approximate. So the bound wouldn't apply
> cleanly and I didn't want to quote it as though it did. I evaluate
> empirically against a fixed-weight baseline instead."

**"How did you choose α = 0.6 and γ = 0.85?"**

> "Neither was tuned against the result, which was deliberate — they're part
> of the policy, and tuning them after seeing the outcome is the same
> violation as tuning the reward. α = 0.6 is in the usual range for LinUCB.
> γ = 0.85 over an eight-step horizon means the lookahead still carries
> meaningful weight at the end of the episode. If you want to criticise
> something here, criticise that I didn't do a sensitivity analysis — that's a
> fair hit and it isn't in the thesis."

**"Isn't the bandit acting in an MDP while modelling it as stateless? Isn't that just wrong?"**

> "It is, and that's the point of including it. The environment transitions
> between steps, so the bandit's stationarity assumption is violated. The
> planner is the same setup with lookahead added, so the contrast between them
> measures exactly what that assumption costs. It turns out to cost very
> little here — about 0.06 — and section 5.4 explains why: nothing in the
> reward requires lookahead."

**"Your reward model is fitted offline but you deploy an online update. Aren't those different objectives?"**

> "Same objective, different optimisation. Offline it's 300 gradient steps on
> 1,800 pairs; online it's one step per comparison from the offline solution
> as a starting point, with a pull back toward it. If I ran the online rule
> to convergence on the same data I'd get the same answer. The warm start
> exists because thirty real comparisons can't identify seven weights from
> zero."

**"Why is the best-of-N ceiling the best of six and not the best possible plan?"**

> "Because the comparison I want is about *selection*, not generation. The
> oracle in my table picks the best of the same six plans every other policy
> saw. If I used the best plan in the whole catalog as the ceiling, I'd be
> measuring the generator and the selector together. Section 4.2 does measure
> the generator separately, against random draws from its own shortlist."

**"You said the planner reuses the bandit's weights. Doesn't that mean it inherits the bandit's errors?"**

> "Yes, and deliberately. If the planner learned its own reward model, the
> contrast between them would mix two differences — better reward estimation
> and lookahead — and I couldn't attribute the result to either. Sharing θ
> makes lookahead the only difference. The cost is exactly what you say: a bad
> r̂ makes for a bad lookahead, which is part of why the planning gain is
> small."
