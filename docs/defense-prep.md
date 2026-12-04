# Defense preparation

Four things a committee will press on, and what to say. The hardest question
is in §3 and it is worth rehearsing out loud before anything else here.

---

## 0. The opening — first two minutes

Say this almost word for word. The job of an opening is to make the committee
want the next eighteen minutes, and the way to do that is to hand them a
problem they recognise and a number that surprises them.

### The opening

> "Say you want to move into data analysis. You're comfortable with Excel,
> you've never written code, and you've got about five hours a week.
>
> You search Coursera and you get nineteen hundred results. And here's the
> thing — most of them are fine. Well reviewed, well taught, genuinely
> relevant. So the problem isn't finding a good course. The problem is knowing
> which one to take *first*, and what comes after it.
>
> That's a sequencing problem, not a selection problem. And a course that's
> perfectly good can still be the wrong thing to take next — because it
> assumes something you don't know yet, or because it repeats something you
> already do.
>
> *[pause]*
>
> Now, large language models are genuinely good at this. If I give one a
> learner's goal and a shortlist of real courses, it writes a sensible
> five-course plan with a reason for the order. That part works.
>
> But I found something it doesn't do well. If I ask it for six plans and then
> ask which is best, it picks the wrong one. Not occasionally — systematically.
> In my experiments, the best of its own six plans is worth about three tenths
> of a point more than the one it put first.
>
> That gap is what this thesis is about. The model can generate; it can't rank
> what it generated. So the question I asked is:
>
> **Can a reward model trained on human preferences rank those plans better
> than the model that wrote them?**
>
> The short answer is yes, by about a tenth of a point on held-out learners,
> and I'll show you the control that makes that number mean something.
>
> To get there I had to build three things: a catalog with real difficulty and
> prerequisite structure, a simulated population to evaluate against, and a
> reward function I froze before I ran anything so I couldn't tune my way to a
> result. I'll go through those, then the results, then what I'd do next."

### Delivery notes

**Pause after "repeats something you already do."** That's the end of the
problem statement. Let it sit for a beat before you pivot to the model.

**"Not occasionally — systematically"** is the line that earns their
attention. Slow down on it.

**Don't say the pipeline first.** The catalog took most of your time and it is
tempting to lead with it. Resist that. It's the means, not the point, and an
opening that starts with data collection loses the room.

**Give the answer away.** Some people hold the result back for suspense. Don't
— a committee listens better when it knows where you're going, and "the short
answer is yes" buys you permission to spend five minutes on method.

### The 60-second version, if you're told to be brief

> "A learner choosing from nineteen hundred online courses doesn't have a
> selection problem, they have a sequencing problem — a good course can still
> be the wrong thing to take next.
>
> Language models write good study plans but rank them badly. Ask one for six
> plans and its own first choice is worth about three tenths of a point less
> than the best of the six.
>
> So I trained a reward model on pairwise human preferences to do that ranking
> instead, and it beats the model's own ordering by about a tenth of a point
> on held-out learners. I'll show the control that rules out it being an
> artefact of just having more options.
>
> Everything is evaluated against a reward function I froze and hashed before
> running anything, and no part of the recommender can read the answer key."

### If you demo the live app instead

You have a deployed system, and a 30-second demo opening is stronger than any
slide — but only if it is rehearsed and the network is known good.

> "Before I start — this is running live. *[type a goal, hit the button]*
> While that generates: it's retrieving twenty-five courses out of nineteen
> hundred, writing six different study plans, and scoring them with a model
> trained on preference feedback. *[plans appear]* Those two are what a
> participant compares. Which one would you take?"

**Only do this if you have tested it on the room's wifi that morning**, and
have the screenshots on the next slide as a fallback. A demo that hangs costs
more than it buys.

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

### Decisions you should be able to answer instantly

**"Why did you drop edX?"**

> "It gave me 298 courses with no skills and no ratings at all — edX just
> doesn't have a skills column. And that made the platform perfectly
> predictable from the feature matrix. A classifier could tell edX from
> Coursera with an AUC of 1.0, just from which fields were missing. So any
> reward term involving duration or rating would partly have been measuring
> which platform the course came from. Dropping edX removed that structurally
> instead of me trying to correct for it."

**"Why not use Udemy? It's 22,000 courses."**

> "No descriptions, no skill tags, no difficulty levels. If I'd included it,
> around 85% of my item space would have been title-only, and the result would
> really have been a measurement of which platform documents its courses
> better."

**"Why are your learners stratified instead of matching the catalog?"**

> "Because the catalog is 49% beginner, and on a matched population the
> difficulty term stops doing anything for most learners. I actually checked
> this — I took two reward specifications that differed by almost three times
> on the over-challenge penalty, and for a beginner they produced identical
> top-10 lists. They only diverged for advanced learners. So matching the
> catalog would have meant most of my population couldn't see the effect I was
> studying."

**"Half your course descriptions are corrupted?"**

> "Yes, 52.5% contain replacement characters, and they were baked in when the
> dataset was originally scraped — the bytes are gone.
>
> I'd actually add that I only found this because the encoding detection was
> wrong in a way that hid it. It was falling through to cp1252, and the repair
> library I was using made the output look fine. Fixing the detection is what
> revealed the real extent. It's in Limitations."

**"Your catalog is from 2020 to 2024. Isn't it out of date?"**

> "It is. My NLP and LLM family only has 26 courses, which is exactly the area
> someone would want today. I list it as a limitation.
>
> What I'd say in its defence is that it doesn't threaten the method. The
> question I'm asking is whether a learned reward model ranks better than the
> generator does, and that comparison is internal to whichever catalog you
> use. A fresher catalog would change the absolute numbers, not the contrast."

---

## 3. The RL question — rehearse this one out loud

### The question, in the form it will come

> *"Where is the reinforcement learning? You didn't optimise a policy."*

The premise is partly right, so don't fight it. Concede in the first sentence,
then explain the choice.

**What to actually say:**

> "That's fair — I didn't. There's no policy gradient here and I never
> fine-tuned the generator.
>
> What I used is the first half of RLHF. You learn a reward model from human
> comparisons, and then you've got two options: optimise a policy against it,
> or use it to pick at inference time. I went with the second. That's what
> Cobbe's verifier paper did for math problems.
>
> Three reasons. First, if I fine-tune the generator I can't tell whether the
> gain came from better generation or better selection. Keeping it fixed means
> the same six plans get re-ranked by every method, so the only thing that
> varies is the ranking. Second, I didn't have the budget to fine-tune
> anything. Third, the action space here is combinatorial — ordered sets of
> five courses out of 1,899 — and best-of-N handles that where policy
> optimisation over sequences really doesn't.
>
> And the bandit and the planner baselines are sequential decision-making.
> Those are there to show that learning helps in this item space at all,
> before I get to the preference stuff."

Then stop. Let them follow up.

### If they push: "so is this even RL?"

> "Depends where you draw the line, and I'd rather not argue about the label.
> The reward model is learned exactly the way RLHF learns one — from pairwise
> human comparisons, Bradley–Terry. What I do with it afterwards is selection
> rather than policy optimisation. If the committee wants to call that
> preference-based ranking rather than RL, I won't push back. The substance is
> the same either way."

### The four algorithms — how to talk about each

**LinUCB (the bandit baseline).**

> "It's a contextual bandit with a linear reward model and an exploration
> bonus. Nine features describing the learner–course pair, alpha of 0.6.
>
> The one design choice worth mentioning is that the weights are shared across
> all arms rather than one parameter set per arm. With 1,899 courses and a few
> thousand interactions, per-arm parameters would mean each course gets pulled
> once or twice and nothing is learned. Sharing also means a course the system
> has never shown can still be scored from its features — which is what cold
> start needs.
>
> I picked LinUCB over Thompson sampling mainly because the weights are
> readable. I care what the model learned, not just how well it scored."

**The planner.**

> "Same learned reward model as the bandit, plus one step of lookahead. Score a
> course by its immediate reward, then add the discounted best next step.
> Gamma is 0.85.
>
> The important bit is that it reuses the bandit's weights, so the *only*
> difference between the two policies is the lookahead. That isolates what
> planning is worth.
>
> I kept it to one step because the state is basically which of 188 skills
> you've mastered. You can't search deep over that, and going deeper would just
> compound the error in the learned reward rather than reduce it."

**If they ask why the planner barely helps — and they will:**

> "Honestly, because nothing in my reward function requires looking ahead.
> Completing the goal pays nothing — that weight is set to zero in this bundle.
> So a myopic policy loses almost nothing by being myopic.
>
> I think that's a reward specification problem rather than a planning
> problem, and it's the first thing I'd fix. If finishing paid out at the end,
> you'd have a credit assignment problem that a bandit structurally can't
> solve and a planner can. That's in future work."

**Bradley–Terry.**

> "It's logistic regression, but on the *difference* between two plans'
> feature vectors, with the label being which one the person picked.
>
> Why comparisons instead of ratings — people are much more reliable at saying
> 'this one' than at giving a number, and a number isn't comparable between
> two people anyway. One person's 3 out of 5 is another's 5.
>
> The subtraction does something nice too. Anything constant about the person
> — whether they're hard to please — shows up in both plans and cancels. That's
> also why I only ever build pairs within one learner, never across two.
>
> And there's no intercept, because a constant cancels in the subtraction. I
> left a bias feature in the vector as a check, and the fit gives it exactly
> zero, which is what the algebra says it should."

**The online update, for the deployed version.**

> "For real users I start from the offline weights as a prior and take one
> gradient step per comparison, with a pull back toward the prior so one odd
> click can't wreck it.
>
> The reason is sample size. Thirty real comparisons can't identify seven
> weights from scratch, but they can tell you where the simulated ones are
> wrong. I'd call that a demonstration of the mechanism rather than a
> statistical result, and I say so in the thesis."

### Other follow-ups

**"Why not DPO or PPO?"**

> "Both of those train the generator. My generator is a hosted model I'm not
> fine-tuning, and the thing I'm actually testing is the scorer. If I fine-tuned
> as well, I couldn't separate the two effects. Best-of-N keeps the candidates
> identical so only the ranking changes."

**"Your reward model is linear. Why not a neural net?"**

> "I tried. Interaction terms, squared terms, and a bigger fifteen-feature set
> — none of them moved the result by more than its confidence interval. With
> 120 training learners the constraint is sample size, not model class. That's
> section 4.6, and I report it as a ceiling rather than pretending the linear
> model was a design choice."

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

### "What would you do differently?"

Have a real answer ready — "nothing" sounds defensive and "everything" sounds
unconfident. This one is true:

> "I'd have collected real preferences much earlier. I built the simulator
> first and deployed the app almost last, so I only got real comparisons in
> the final weeks. And those comparisons suggest my simulated learners and
> real people disagree about goal coverage — opposite signs.
>
> If I'd known that in month two, I'd have specified the reward differently.
> The whole study rests on the simulator being a reasonable stand-in, and I
> left checking that assumption until it was too late to act on."

---

## 5. The six hardest questions, answered out loud

Numbers spoken the way you'd actually say them. Nobody says "plus zero point
one one three six."

### "Your preferences are simulated. What have you actually shown?"

> "That a reward model trained on comparisons that are wrong about a third of
> the time still picks better plans than the language model's own ordering —
> and against a reward function I froze and hashed before I ran anything.
>
> What it doesn't show is that real people share those simulated preferences.
> And I have some evidence they partly don't. I collected 52 real comparisons
> through the deployed app, and on two of the seven features the weights come
> out with the opposite sign. It's far too small a sample to conclude anything
> from, but I'd rather put it in the thesis than leave it out. It's in section
> 5.6."

### "A 51% win rate is barely better than chance."

> "That number is misleading and I probably should have led with the
> breakdown.
>
> About a quarter of the time my model picks the exact plan the language model
> already put first. That's a difference of zero, and I counted it as a
> non-win. But it's the model agreeing, not failing.
>
> If you look only at the cases where it actually overrides the LLM — about
> three quarters of them — it wins two times out of three. And when it wins it
> gains about a third of a point, when it loses it drops about a quarter. So
> it intervenes selectively and it's right more often than not when it does.
>
> Both numbers are in section 4.4. Fifty-one percent is the honest headline.
> Sixty-seven is what it means."

### "The effect size is small."

> "It is, and I report it as small — Cohen's d is about 0.33.
>
> The way I'd frame it is against the ceiling. If you could pick perfectly from
> those six plans you'd get 0.84. The language model's own first pick gets 0.60.
> My model gets 0.71. So it closes roughly half the gap between the generator
> and a perfect selector.
>
> And section 4.6 is about why it doesn't close more. I tested whether better
> labels, more features, or a nonlinear model would help, and none of them
> moved it beyond the confidence interval. At 80 held-out learners the
> experiment genuinely can't resolve differences that size. So the remaining
> half is a limit on my evaluation, not something I left on the table through
> laziness."

### "Your taxonomy and prerequisite graph are LLM-generated. Isn't that circular?"

> "It would be, and that's exactly why the firewall is there.
>
> The problem would be this: the prerequisite edges are partly derived from
> course difficulty, and difficulty is also what the recommender scores on. If
> those edges reached the recommender while the reward was paying for
> prerequisite satisfaction, the system would win by construction and the
> result would be meaningless.
>
> So nothing that produces a recommendation is allowed to read the graph, the
> reward spec, or the learner's hidden state. It's enforced by a build check
> that tracks actual file reads, not by me being careful.
>
> And I measured what that discipline costs. I built a feature that exposes the
> oracle graph to the reward model, and it learned a weight of basically zero —
> minus 0.011. So the firewall costs nothing here. That's a measurement, not an
> assumption."

### "Eighty held-out learners is a small sample."

> "Agreed. And rather than work around it I made it the finding.
>
> Section 4.6 compares four versions of the selector, and they all land inside
> each other's confidence intervals. The interval is roughly half the size of
> the effect I'm measuring. To resolve a difference of about one percent I'd
> need something like a hundred times more learners.
>
> So the honest conclusion is that the ceiling is on the evaluation, not on the
> method. I'd rather say that than report the best-looking variant and call it
> an improvement."

### "Why should we trust these numbers?"

> "Three things.
>
> There's a script that recomputes every headline number from the saved data
> and checks it against what the thesis says. It fails if anything disagrees.
> Right now it verifies 45 out of 45.
>
> There are 194 tests, and the one I care about most checks that the features
> the live system serves are in the same order the reward model was fitted on.
> If those ever drifted, every plan would still get a score, every number would
> still look reasonable, and the wrong plan would come out on top. Nothing else
> would catch it.
>
> And every model call is cached, so the whole pipeline replays offline with no
> API access. Appendix A.2 maps each result to the file that supports it."

## 6. Three things to say before being asked

Volunteering a weakness is stronger than conceding it.

1. **"Every number in Chapter 4 rests on simulated preferences."** Say it in
   the first three minutes.
2. **"The planner result is statistically established and practically
   negligible."** Say it when presenting §4.7, with the reason.
3. **"The real comparisons disagree with my simulator on goal coverage."**
   Say it in future work, framed as what the next study must resolve.
