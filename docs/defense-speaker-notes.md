# Speaker notes

One page per slide. The left column is roughly what to say; the right-hand
notes are what to do if something goes sideways. Timings assume 20 minutes
with 10 for questions.

Numbers are written the way you should **say** them, not the way they appear
in the thesis. Nobody says "plus zero point one one three six."

---

## Slide 1 — Cover · 0:00–0:30

Let people settle. Don't read the title aloud; they can see it.

> "Thank you. I'm going to talk about why a language model can write a good
> study plan and still not know which of its own plans is best — and what you
> can do about that."

Then straight into slide 2. Don't thank the committee individually, don't
walk through the agenda. Both cost thirty seconds you need later.

---

## Slide 2 — The problem · 0:30–2:30

> "Say you want to move into data analysis. You're comfortable with Excel,
> you've never written code, and you've got about five hours a week.
>
> You search Coursera and you get nineteen hundred results. And here's the
> thing — most of them are fine. Well reviewed, well taught, genuinely
> relevant. So the problem isn't finding a good course. The problem is knowing
> which one to take *first*, and what comes after it.
>
> That's a sequencing problem, not a selection problem. A course that's
> perfectly good can still be the wrong thing to take next — because it
> assumes something you don't know yet, or because it repeats something you
> already do."

**Pause here.** That's the end of the problem statement. Let it sit for a beat
before you pivot.

> "Now, language models are genuinely good at this. Give one a goal and a
> shortlist of real courses and it writes a sensible five-course plan with a
> reason for the order. That part works."

---

## Slide 3 — The gap · 2:30–4:00

This is the slide that earns their attention for the next fifteen minutes.

> "But I found something it doesn't do well. If I ask it for six plans and
> then ask which one is best, it picks the wrong one. Not occasionally —
> **systematically**."

Slow down on "systematically."

> "In my experiments the best of its own six plans is worth about three tenths
> of a point more than the one it put first. That holds for about three
> quarters of learners.
>
> That gap is what this thesis is about. The model can generate. It can't rank
> what it generated. So the question I asked is: can a reward model trained on
> human preferences rank those plans better than the model that wrote them?
>
> The short answer is yes, and I'll show you the control that makes that
> number mean something."

**Give the answer away.** A committee listens better knowing where you're
going, and it buys permission to spend five minutes on method.

---

## Slide 4 — The approach · 4:00–6:00

> "Three steps. Retrieve twenty-five courses out of nineteen hundred by
> embedding the learner's goal. Generate six different five-course plans from
> that shortlist and nothing outside it. Then score the six and pick one.
>
> The scorer is a Bradley–Terry model — it learns from pairwise comparisons,
> which plan a person preferred, and it never sees a reward value at all.
>
> The important design choice is that the generator is never fine-tuned. The
> same six candidates get re-ranked by every method I compare, so the only
> thing that varies is the ranking."

**If the RL question comes here rather than at the end**, this is the slide
to be standing on. See §3 of `defense-prep.md` — concede immediately, then
give the three reasons.

---

## Slide 5 — Data · 6:00–9:00

Three minutes, no more. This took most of your calendar and it is still the
means, not the point.

> "To evaluate any of this I needed an item space with real difficulty and
> real prerequisite structure, because sequencing only matters if the ordering
> is grounded in something.
>
> Nineteen hundred computing courses from three public datasets. One carries
> descriptions and skill tags and acts as the spine; the other two only fill
> gaps in rows that already exist — a donor never adds a course. That took
> effort-hours coverage from twenty-two percent to fifty-six.
>
> On top of that, a hundred and eighty-eight skills in fifteen families, and a
> two hundred and fifty-four edge prerequisite graph, both derived from the
> catalog itself. And five hundred simulated learners."

**If asked why you dropped edX:** the number does the work.

> "It gave me 298 courses with no skills and no ratings at all. That made the
> platform perfectly predictable from the feature matrix — a classifier could
> tell edX from Coursera with an AUC of one point zero, just from which fields
> were missing. So any reward term over duration or rating would partly have
> been measuring which platform a course came from."

**If asked about the stratified population:** say you measured it. Two reward
specs differing nearly threefold on the difficulty penalty produced identical
top-tens for a beginner.

---

## Slide 6 — The two disciplines · 9:00–11:00

> "Two things make the result checkable rather than just reported.
>
> First, the reward function is frozen and hashed before any policy runs. In a
> simulator study the reward *is* the ground truth, so tuning its weights after
> seeing a policy underperform would invalidate the whole thing. It's hashed
> together with the taxonomy and the graph, because changing either of those
> would change what the reward means while leaving its own hash untouched.
>
> Second, nothing that produces a recommendation can read the prerequisite
> graph, the reward spec, or the learner's hidden state. That's enforced by a
> build check on actual file reads, not by me being careful.
>
> The reason is circularity — the edges partly derive from difficulty, and
> difficulty is what the recommender scores on. Without the firewall the
> system wins by construction.
>
> And I measured what that discipline costs. I built a feature that exposes
> the oracle graph to the reward model, and it learned a weight of basically
> zero. So the firewall is free here. That's a measurement, not an assumption."

That last line is what stops this slide sounding like process for its own sake.

---

## Slide 7 — The result · 11:00–14:00

Put the headline and the control on screen together.

> "On eighty held-out learners, the feedback-trained model beats the language
> model's own first choice by about a tenth of a point, and the interval
> excludes zero.
>
> But the row that matters most is the third one. If you generate six
> candidates and pick one at random, you do *worse* than just taking the
> first — about two tenths of a point worse. So the gain isn't 'more options
> helped.' It's specifically the scoring."

**On the 51% figure — own it before they raise it:**

> "I should say something about the win rate, because it reads as fifty-one
> percent and that looks like a coin flip.
>
> About a quarter of the time my model picks the exact plan the LLM already
> put first. That's a difference of zero and I counted it as a non-win. But
> it's the model agreeing, not failing. If you look only at the cases where it
> actually overrides — about three quarters of them — it wins two times out of
> three. And when it wins it gains about a third of a point, when it loses it
> drops about a quarter.
>
> Fifty-one percent is the honest headline. Sixty-seven is what it means."

---

## Slide 8 — What it learned · 14:00–16:00

Spend time here. This is the most interesting result you have.

> "This is the part I didn't expect.
>
> The model learned that pushing someone past their level is about four and a
> half times worse than leaving them under-challenged. My frozen reward
> encodes three to one. So it got the shape right and overshot the magnitude a
> little.
>
> It never saw a reward value. It only ever saw which of two plans a learner
> picked — and those picks are deliberately wrong about a third of the time.
>
> It also learned that difficulty should rise across a plan. That's sequencing
> behaviour emerging from preferences, not something I specified.
>
> And the thing I find most interesting: it slightly outperformed a model
> trained directly on the true reward. Point seven one against point six
> eight. So learning from noisy comparisons cost nothing against learning from
> the answer key."

**If asked why:** two explanations and be honest that you can't separate them.
The ranking objective may suit a ranking task better than squared error, or
the noise may be acting as regularisation. A sample-size sweep at matched
label noise would tell you. It's in future work.

---

## Slide 9 — What bounds it · 16:00–18:00

Volunteer the sample-size limit. Don't wait to be hit with it.

> "The selector captures about half the available headroom, and I want to be
> clear about why it doesn't capture more.
>
> I tested four things. Perfect noiseless labels buy about three thousandths —
> so feedback quality isn't the constraint. More features make it worse.
> Interaction terms and squared terms moved nothing. And the training curve
> across thirty, sixty and a hundred and twenty learners is flattening, not
> climbing.
>
> The decisive bit is that every one of those variants falls inside every
> other one's confidence interval. The interval is roughly half the size of
> the effect I'm measuring. At eighty held-out learners the experiment simply
> can't tell them apart — resolving a one percent difference would need
> something like a hundred times more learners.
>
> So the remaining headroom is a limit on my evaluation, not on the method. I
> report it as a ceiling rather than as something I left on the table."

---

## Slide 10 — What's open · 18:00–20:00

Close on the limitation. It reads as confidence, and it pre-empts the first
question.

> "Three things I'd do next.
>
> First and most important, fix the goal specification. Right now every
> learner has exactly one goal skill, so goal progress is binary and the term
> is dead on ninety-nine percent of courses — it averages seven thousandths
> against the difficulty term's fourteen hundredths. Twenty times smaller.
> Defining the goal as the whole path rather than the endpoint takes it to
> about twelve skills. That's also the most plausible route to making the
> planning result mean anything.
>
> Second, collect real preferences at scale, with the left-right position
> randomised.
>
> And that brings me to the limitation that matters most. **Every number in
> this talk rests on simulated preferences.** I deployed the system and
> collected fifty-two real comparisons from six people. On two of the seven
> features the weights come out with the opposite sign — including goal
> coverage, which my reward function pays for and real testers chose against.
>
> Fifty-two comparisons is far too few to conclude anything from, and the
> left-hand plan was picked sixty-five percent of the time so some of that is
> layout. But it's the strongest evidence I have on whether my simulator
> stands in for a person, and what it suggests is: partly not.
>
> That's where I'd start. Thank you."

**Then stop.** Don't re-summarise. Take questions.

---

## If you run long

Cut in this order:

1. **Slide 6 to one minute.** Say the firewall exists and costs nothing;
   drop the pre-registration explanation.
2. **Slide 5 to ninety seconds.** The four numbers, and drop the edX story
   unless asked.
3. **Slide 9 entirely** — fold one sentence into slide 7: "about half the
   headroom, and section 4.6 shows the rest is bounded by sample size."

Never cut slide 3 or the control row on slide 7. Those are the talk.

## If a demo is wanted

The deployed system is live. Load the page five minutes before you start so
App Runner is warm, and keep the screenshots on hand. A demo that hangs costs
more than it buys.
