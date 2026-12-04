// Thesis defense deck — PowerPoint build.
// Mirrors the Artifact deck slide for slide, rebuilt natively so the file
// opens and edits cleanly in PowerPoint rather than being a flattened export.
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/Users/weibo/Library/Application Support/Claude/local-agent-mode-sessions/skills-plugin/02812373-138d-4a58-874b-33e46fa50871/b8d3a354-b815-47c1-be73-a81750159a44/skills/pptx/scripts/apply_theme.js");

const THEME = {
  name: "Thesis Defense",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A2238",  // ink
    lt1: "FBFAF7",  // paper
    dk2: "4A5468",  // body text
    lt2: "F2EFE8",  // panel
    accent1: "9A5B00", // amber
    accent2: "35459B", // indigo
    accent3: "2E6B3E", // positive
    accent4: "9A3B1C", // negative
    accent5: "80848F",
    accent6: "DFDAD0",
    hlink: "35459B", folHlink: "6D2E46",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";          // 13.3 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Thesis Defense — Learning to Rank Study Plans";
pres.author = "Weibo Zheng";
const C = pres.SchemeColor;

const W = 13.3, H = 7.5, M = 0.7;     // margins
const CW = W - 2 * M;                 // content width 11.9

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "LIGHT",
  background: { color: THEME.colors.lt1 },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: M, y: 0.45, w: CW, h: 0.32,
      fontSize: 12, bold: true, charSpacing: 2, color: C.accent1, align: "left" }, text: " " } },
    // 1.25in, not 1.0: four of the titles wrap to two lines at 30pt and a
    // one-line box clips the second.
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.85, w: CW, h: 1.25,
      fontSize: 30, bold: true, color: C.text1, align: "left", valign: "top" }, text: " " } },
  ],
  slideNumber: { x: W - 0.85, y: H - 0.45, fontSize: 10, color: THEME.colors.accent5 },
});

pres.defineSlideMaster({
  title: "DARK",
  background: { color: THEME.colors.dk1 },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: M, y: 0.45, w: CW, h: 0.32,
      fontSize: 12, bold: true, charSpacing: 2, color: "D9A24A", align: "left" }, text: " " } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.85, w: CW, h: 1.25,
      fontSize: 32, bold: true, color: THEME.colors.lt1, align: "left", valign: "top" }, text: " " } },
  ],
  slideNumber: { x: W - 0.85, y: H - 0.45, fontSize: 10, color: "6B7490" },
});

pres.defineSlideMaster({ title: "COVER", background: { color: THEME.colors.dk1 } });

// ---------- helpers ----------
const card = (s, { x, y, w, h, fill }) =>
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.08, fill: { color: fill || THEME.colors.lt2 },
    line: { color: fill || THEME.colors.lt2, width: 0.5 }, objectName: "card",
  });

const foot = (s, t) => s.addText(t, {
  x: M, y: H - 0.72, w: CW, h: 0.32, fontSize: 10.5, color: THEME.colors.accent5,
  isTextBox: true, margin: 0, objectName: "footnote",
});

// ======================================================= 1 COVER
// Section must be declared before the first slide that names it.
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "COVER", sectionTitle: "Opening" });
s.addText("MASTER'S THESIS DEFENSE", { x: M, y: 1.9, w: CW, h: 0.3, fontSize: 12,
  bold: true, charSpacing: 2, color: "D9A24A", isTextBox: true, margin: 0 });
s.addText("Learning to Rank\nLLM-Generated Study Plans\nfrom Human Feedback", {
  x: M, y: 2.35, w: CW, h: 2.1, fontSize: 36, bold: true, color: THEME.colors.lt1,
  fontFace: "Cambria", lineSpacing: 44, isTextBox: true, margin: 0 });
s.addShape(pres.ShapeType.rect, { x: M, y: 4.7, w: 1.5, h: 0.05,
  fill: { color: "D9A24A" }, line: { color: "D9A24A", width: 0 } });
s.addText("Weibo Zheng\nAdvisor: Prof. Xuemin Jin\nData Analytics Engineering · Northeastern University",
  { x: M, y: 5.0, w: CW, h: 1.1, fontSize: 13, color: "B9C0D2", lineSpacing: 22,
    isTextBox: true, margin: 0 });
s.addNotes("Let people settle. Don't read the title aloud. Go straight into: \"Say you want to move into data analysis...\"");

// ======================================================= 2 PROBLEM
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Opening" });
s.addText("THE PROBLEM", { placeholder: "eyebrow" });
s.addText("Not “which course is good?” but “which one comes next?”", { placeholder: "title" });
s.addText([
  { text: "A learner searching Coursera for data analysis gets about ", options: {} },
  { text: "1,900", options: { bold: true, color: C.text1 } },
  { text: " results. Most of them are fine — well reviewed, well taught, genuinely relevant.\n\n", options: {} },
  { text: "So finding a good course isn’t the hard part.", options: { color: C.text1, bold: true } },
], { x: M, y: 2.2, w: 5.6, h: 2.4, fontSize: 15, color: C.text2, lineSpacing: 24,
     isTextBox: true, margin: 0 });
card(s, { x: 6.9, y: 2.15, w: CW - 6.2, h: 2.7 });
s.addText("A good course can still be the wrong next course", {
  x: 7.2, y: 2.4, w: 5.1, h: 0.4, fontSize: 15, bold: true, color: C.text1,
  isTextBox: true, margin: 0 });
s.addText([
  { text: "it assumes something the learner doesn’t know yet", options: { bullet: true, breakLine: true } },
  { text: "or it repeats something they already do", options: { bullet: true, breakLine: true } },
  { text: "or it fits the goal but not this point in the path", options: { bullet: true } },
], { x: 7.2, y: 2.95, w: 5.1, h: 1.7, fontSize: 13.5, color: C.text2,
     paraSpaceAfter: 8, isTextBox: true, margin: 0 });
foot(s, "This is a sequencing problem. Most published course recommenders rank items, not paths.");
s.addNotes("Pause after \"repeats something they already do\" — that ends the problem statement. Then pivot: \"Now, language models are genuinely good at this.\"");

// ======================================================= 3 THE GAP
pres.addSection({ title: "The gap" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "The gap" });
s.addText("THE GAP", { placeholder: "eyebrow" });
s.addText("The model writes six plans. It picks the wrong one.", { placeholder: "title" });
s.addText([
  { text: "Give a language model a goal and a shortlist of real courses and it writes a sensible, ordered five-course plan. ", options: {} },
  { text: "That part works.\n\n", options: { bold: true, color: THEME.colors.lt1 } },
  { text: "Ask it which of its own six plans is best, and its answer is worth measurably less than the best one it wrote.", options: {} },
], { x: M, y: 2.6, w: 6.0, h: 2.3, fontSize: 15, color: "C6CCDC", lineSpacing: 24,
     isTextBox: true, margin: 0 });
s.addText("+0.2872", { x: 7.3, y: 2.5, w: 5.3, h: 1.3, fontSize: 60, bold: true,
  color: "D9A24A", fontFace: "Cambria", isTextBox: true, margin: 0 });
s.addText("The best of its six, against the one it put first.\n74% of learners.  95% CI ±0.0435.",
  { x: 7.3, y: 3.8, w: 5.3, h: 1.0, fontSize: 13, color: "C6CCDC", lineSpacing: 20,
    isTextBox: true, margin: 0 });
s.addText("This gap is what the thesis recovers. Everything after here exists for it.",
  { x: M, y: H - 0.72, w: CW, h: 0.32, fontSize: 10.5, color: "8792AE", isTextBox: true, margin: 0 });
s.addNotes("The slide that earns their attention. Slow down on \"Not occasionally — systematically.\" Say it as \"about three tenths of a point\". Source: reports/stage1_evidence.md");

// ======================================================= 4 APPROACH
pres.addSection({ title: "What was built" });
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "What was built" });
s.addText("THE QUESTION, AND THE SHAPE OF THE ANSWER", { placeholder: "eyebrow" });
s.addText("Can a reward model trained on human preferences rank those plans better than the model that wrote them?",
  { placeholder: "title", fontSize: 24 });
const steps = [
  ["25", "RETRIEVE", "Embed the learner’s goal, take the 25 nearest courses out of 1,899.", null],
  ["6", "GENERATE", "An LLM writes six distinct five-course plans, each ordered, from that shortlist only.", null],
  ["1", "SELECT", "A Bradley–Terry model fitted on pairwise preferences picks one. It never sees a reward value.", "EFF3EC"],
];
steps.forEach(([n, lab, body, fill], i) => {
  const x = M + i * 4.07;
  card(s, { x, y: 2.65, w: 3.75, h: 2.5, fill });
  s.addText(n, { x: x + 0.3, y: 2.85, w: 3.15, h: 0.75, fontSize: 36, bold: true,
    fontFace: "Cambria", color: fill ? THEME.colors.accent3 : C.text1, isTextBox: true, margin: 0 });
  s.addText(lab, { x: x + 0.3, y: 3.6, w: 3.15, h: 0.3, fontSize: 11.5, bold: true,
    charSpacing: 1.5, color: C.text2, isTextBox: true, margin: 0 });
  s.addText(body, { x: x + 0.3, y: 3.95, w: 3.15, h: 1.05, fontSize: 12.5, color: C.text2,
    lineSpacing: 18, isTextBox: true, margin: 0 });
});
foot(s, "The generator is never fine-tuned. The same six candidates are re-ranked by every method, so only the ranking varies.");
s.addNotes("If the RL question comes here: concede immediately — reward-modelling half of RLHF, applied at inference time, the route Cobbe's verifier paper took. The generator stays fixed on purpose: that's what makes the scorer's contribution measurable.");

// ======================================================= 5 DATA
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "What was built" });
s.addText("WHAT HAD TO BE BUILT FIRST", { placeholder: "eyebrow" });
s.addText("An item space with real difficulty and real prerequisite structure", { placeholder: "title" });
[["1,899", "courses, computing only"], ["188", "skills in 15 families"],
 ["254", "prerequisite edges"], ["500", "simulated learners"]].forEach(([n, lab], i) => {
  const x = M + i * 3.03;
  card(s, { x, y: 2.15, w: 2.75, h: 1.35 });
  s.addText(n, { x: x + 0.22, y: 2.32, w: 2.3, h: 0.6, fontSize: 28, bold: true,
    fontFace: "Cambria", color: C.text1, isTextBox: true, margin: 0 });
  s.addText(lab, { x: x + 0.22, y: 2.9, w: 2.35, h: 0.4, fontSize: 11.5, color: C.text2,
    isTextBox: true, margin: 0 });
});
s.addText("Three sources, one spine", { x: M, y: 3.85, w: 5.6, h: 0.3, fontSize: 14,
  bold: true, color: C.text1, isTextBox: true, margin: 0 });
s.addText("One dataset carries descriptions and skill tags. Two donors only fill gaps in rows that already exist — a donor never adds a course. Effort-hours coverage went from 22% to 56%.",
  { x: M, y: 4.2, w: 5.6, h: 1.1, fontSize: 13, color: C.text2, lineSpacing: 19,
    isTextBox: true, margin: 0 });
s.addText("Two sources dropped, for cause", { x: 6.9, y: 3.85, w: 5.7, h: 0.3, fontSize: 14,
  bold: true, color: C.text1, isTextBox: true, margin: 0 });
s.addText([
  { text: "edX", options: { bold: true, color: C.text1 } },
  { text: " made the platform perfectly predictable from the features (AUC 1.000). ", options: {} },
  { text: "Udemy", options: { bold: true, color: C.text1 } },
  { text: " would have left 85% of the item space title-only.", options: {} },
], { x: 6.9, y: 4.2, w: 5.7, h: 1.1, fontSize: 13, color: C.text2, lineSpacing: 19,
     isTextBox: true, margin: 0 });
foot(s, "Learners are stratified 200/175/125 by level, not catalog-matched: the catalog is 49% beginner, which would leave the difficulty term inert.");
s.addNotes("Three minutes, no more. The catalog took most of the calendar but it is the means, not the point. If pressed on edX, the number does the work: AUC 1.000 from missingness indicators alone.");

// ======================================================= 6 DISCIPLINES
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "What was built" });
s.addText("TWO DISCIPLINES THE RESULT DEPENDS ON", { placeholder: "eyebrow" });
s.addText("So the answer couldn’t be tuned into existence", { placeholder: "title" });
[["PRE-REGISTRATION", THEME.colors.accent1, "The reward is frozen before anything runs",
  "In a simulator study the reward function is the ground truth. Tuning its weights after seeing a policy lose would invalidate the whole result.\n\nIt is hashed together with the taxonomy and the prerequisite graph — changing either would change what the reward means while leaving its own hash untouched.", M],
 ["FIREWALL", THEME.colors.accent2, "The recommender cannot read the answer key",
  "Nothing that produces a recommendation may read the prerequisite graph, the reward spec, or a learner’s hidden state. Enforced by a build check on real file reads.\n\nWithout it the system would win by construction: the edges derive from difficulty, and difficulty is what the recommender scores on.", 7.0],
].forEach(([tag, tagColor, head, body, x]) => {
  card(s, { x, y: 2.15, w: 5.6, h: 3.5 });
  s.addShape(pres.ShapeType.roundRect, { x: x + 0.3, y: 2.4, w: 2.25, h: 0.34,
    rectRadius: 0.17, fill: { color: tagColor }, line: { color: tagColor, width: 0 } });
  s.addText(tag, { x: x + 0.3, y: 2.4, w: 2.25, h: 0.34, fontSize: 10, bold: true,
    color: "FFFFFF", align: "center", valign: "middle", isTextBox: true, margin: 0 });
  s.addText(head, { x: x + 0.3, y: 2.9, w: 5.0, h: 0.5, fontSize: 14.5, bold: true,
    color: C.text1, isTextBox: true, margin: 0 });
  s.addText(body, { x: x + 0.3, y: 3.45, w: 5.0, h: 2.0, fontSize: 12.5, color: C.text2,
    lineSpacing: 18, isTextBox: true, margin: 0 });
});
foot(s, "And the cost was measured, not assumed: a feature exposing the oracle graph to the reward model learned a weight of −0.011.");
s.addNotes("Lead with the measured cost — \"I didn't just assert the firewall was free, I tested it.\" The −0.011 is what stops this sounding like process for its own sake.");

// ======================================================= 7 RESULT
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Results" });
s.addText("THE RESULT — AND THE CONTROL THAT GIVES IT MEANING", { placeholder: "eyebrow" });
s.addText("Preference-learned selection beats the generator’s own ordering", { placeholder: "title" });
s.addTable([
  [{ text: "Paired contrast, 80 held-out learners", options: { bold: true, color: THEME.colors.dk1 } },
   { text: "Difference", options: { bold: true, color: THEME.colors.dk1, align: "right" } },
   { text: "95% CI", options: { bold: true, color: THEME.colors.dk1, align: "right" } },
   { text: "Verdict", options: { bold: true, color: THEME.colors.dk1 } }],
  [{ text: "Feedback model over the raw LLM", options: { bold: true, color: THEME.colors.dk1 } },
   { text: "+0.1136", options: { bold: true, color: THEME.colors.dk1, align: "right" } },
   { text: "±0.0745", options: { color: THEME.colors.dk2, align: "right" } },
   { text: "established", options: { bold: true, color: THEME.colors.accent3 } }],
  [{ text: "Scoring over random sampling", options: { color: THEME.colors.dk2 } },
   { text: "+0.3075", options: { color: THEME.colors.dk2, align: "right" } },
   { text: "±0.0995", options: { color: THEME.colors.dk2, align: "right" } },
   { text: "established", options: { color: THEME.colors.accent3 } }],
  [{ text: "More candidates alone, no scoring", options: { bold: true, color: THEME.colors.dk1 } },
   { text: "−0.1940", options: { bold: true, color: THEME.colors.accent4, align: "right" } },
   { text: "±0.1001", options: { color: THEME.colors.dk2, align: "right" } },
   { text: "established", options: { bold: true, color: THEME.colors.accent3 } }],
], { x: M, y: 2.2, w: CW, colW: [5.9, 2.1, 1.9, 2.0], fontSize: 12.5, fontFace: "Calibri",
     border: { type: "solid", color: THEME.colors.accent6, pt: 0.5 },
     fill: { color: "FFFFFF" }, rowH: 0.42, valign: "middle", margin: 0.08 });
card(s, { x: M, y: 4.5, w: 5.8, h: 1.65, fill: "F7EEE9" });
s.addText("−0.1940", { x: M + 0.3, y: 4.68, w: 5.2, h: 0.55, fontSize: 26, bold: true,
  fontFace: "Cambria", color: THEME.colors.accent4, isTextBox: true, margin: 0 });
s.addText("Picking randomly from the same six is worse than taking the first. So the gain is not “more options helped.” It is the scoring.",
  { x: M + 0.3, y: 5.22, w: 5.2, h: 0.8, fontSize: 12.5, color: C.text2, lineSpacing: 17,
    isTextBox: true, margin: 0 });
card(s, { x: 6.9, y: 4.5, w: 5.7, h: 1.65, fill: "EFF3EC" });
s.addText("67%", { x: 7.2, y: 4.68, w: 5.1, h: 0.55, fontSize: 26, bold: true,
  fontFace: "Cambria", color: THEME.colors.accent3, isTextBox: true, margin: 0 });
s.addText("Win rate where the model overrides the LLM. It agrees 24% of the time — a difference of zero, counted as a non-win. That is what makes the headline read 51%.",
  { x: 7.2, y: 5.22, w: 5.1, h: 0.8, fontSize: 12.5, color: C.text2, lineSpacing: 17,
    isTextBox: true, margin: 0 });
s.addNotes("Headline and control on screen together. If you show +0.1136 alone the first question is \"so more candidates helped?\" — answer it before it is asked. On the 51%: own the presentation choice, say you should have led with the breakdown.");

// ======================================================= 8 LEARNED
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Results" });
s.addText("WHAT THE MODEL LEARNED", { placeholder: "eyebrow" });
s.addText("It recovered a rule it was never shown", { placeholder: "title" });
s.addText("4.6 : 1", { x: M, y: 2.5, w: 5.6, h: 1.2, fontSize: 56, bold: true,
  fontFace: "Cambria", color: "D9A24A", isTextBox: true, margin: 0 });
s.addText([
  { text: "The penalty it learned for pushing a learner ", options: {} },
  { text: "past", options: { bold: true, color: THEME.colors.lt1 } },
  { text: " their level, against the penalty for leaving them ", options: {} },
  { text: "under", options: { bold: true, color: THEME.colors.lt1 } },
  { text: "-challenged.\n\nThe frozen reward encodes ", options: {} },
  { text: "3 : 1", options: { bold: true, color: THEME.colors.lt1 } },
  { text: ". It got the shape right and overshot the magnitude.", options: {} },
], { x: M, y: 3.75, w: 5.6, h: 1.9, fontSize: 13, color: "C6CCDC", lineSpacing: 20,
     isTextBox: true, margin: 0 });
s.addText([
  { text: "The model never observes a reward value. It sees only which of two plans a learner picked — and those picks are wrong about a third of the time by construction.\n\n", options: {} },
  { text: "It also learned that difficulty should ", options: {} },
  { text: "rise", options: { bold: true, color: THEME.colors.lt1 } },
  { text: " across a plan. That is sequencing behaviour emerging from preferences, not something specified.\n\n", options: {} },
  { text: "And it slightly outperformed a model regressed directly on the true reward — 0.7121 against 0.6819.", options: { bold: true, color: "D9A24A" } },
], { x: 7.0, y: 2.55, w: 5.6, h: 3.4, fontSize: 13, color: "C6CCDC", lineSpacing: 20,
     isTextBox: true, margin: 0 });
s.addNotes("The most interesting result in the thesis. Learning from comparisons cost nothing against learning from the answer key. Two explanations — ranking objective suiting a ranking task, or noise as regularisation — and the data doesn't separate them. Say so.");

// ======================================================= 9 CEILING
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "Results" });
s.addText("WHAT BOUNDS THE RESULT", { placeholder: "eyebrow" });
s.addText("The selector captures about half the available headroom — and that is a ceiling", { placeholder: "title" });
s.addTable([
  [{ text: "What I changed", options: { bold: true, color: THEME.colors.dk1 } },
   { text: "Gain", options: { bold: true, color: THEME.colors.dk1, align: "right" } },
   { text: "Captured", options: { bold: true, color: THEME.colors.dk1, align: "right" } }],
  [{ text: "Linear, 7 features — reported", options: { color: THEME.colors.dk2 } },
   { text: "+0.1194", options: { color: THEME.colors.dk2, align: "right" } },
   { text: "48.7%", options: { color: THEME.colors.dk2, align: "right" } }],
  [{ text: "Perfect, noiseless labels", options: { color: THEME.colors.dk2 } },
   { text: "+0.1220", options: { color: THEME.colors.dk2, align: "right" } },
   { text: "49.7%", options: { color: THEME.colors.dk2, align: "right" } }],
  [{ text: "All 15 aggregate features", options: { color: THEME.colors.dk2 } },
   { text: "+0.0984", options: { color: THEME.colors.dk2, align: "right" } },
   { text: "40.1%", options: { color: THEME.colors.dk2, align: "right" } }],
  [{ text: "Plus per-position features", options: { color: THEME.colors.dk2 } },
   { text: "+0.1323", options: { color: THEME.colors.dk2, align: "right" } },
   { text: "54.0%", options: { color: THEME.colors.dk2, align: "right" } }],
], { x: M, y: 2.35, w: 6.2, colW: [3.5, 1.4, 1.3], fontSize: 12.5, fontFace: "Calibri",
     border: { type: "solid", color: THEME.colors.accent6, pt: 0.5 },
     fill: { color: "FFFFFF" }, rowH: 0.38, valign: "middle", margin: 0.08 });
s.addText("Interaction terms, squared terms and two orders of magnitude of regularisation were also tested. None moved it.",
  { x: M, y: 4.75, w: 6.2, h: 0.7, fontSize: 12, color: C.text2, lineSpacing: 17,
    isTextBox: true, margin: 0 });
card(s, { x: 7.4, y: 2.3, w: 5.2, h: 3.3 });
s.addText("Every variant falls inside every other variant’s confidence interval", {
  x: 7.7, y: 2.55, w: 4.6, h: 0.75, fontSize: 14, bold: true, color: C.text1,
  isTextBox: true, margin: 0 });
s.addText([
  { text: "Perfect labels buy +0.003, so feedback quality isn’t the constraint. More features make it worse. The training curve is flattening, not climbing.\n\n", options: {} },
  { text: "At 80 held-out learners the experiment cannot tell these apart.", options: { bold: true, color: C.text1 } },
  { text: " Resolving a difference of +0.013 would need roughly two orders of magnitude more learners.", options: {} },
], { x: 7.7, y: 3.35, w: 4.6, h: 2.0, fontSize: 12.5, color: C.text2, lineSpacing: 18,
     isTextBox: true, margin: 0 });
foot(s, "So the remaining headroom is a limit of evaluation power, not of method. Reported as a ceiling rather than as slack.");
s.addNotes("Volunteer this rather than waiting for \"n=80 is small\". Making the sample-size limit the finding is stronger than defending against it.");

// ======================================================= 10 NEXT
pres.addSection({ title: "What is open" });
s = pres.addSlide({ masterName: "LIGHT", sectionTitle: "What is open" });
s.addText("WHAT IS STILL OPEN", { placeholder: "eyebrow" });
s.addText("What I would do next, in order", { placeholder: "title" });
card(s, { x: M, y: 2.15, w: 5.8, h: 1.85 });
s.addText("1 — Fix the goal specification", { x: M + 0.3, y: 2.35, w: 5.2, h: 0.32,
  fontSize: 14, bold: true, color: C.text1, isTextBox: true, margin: 0 });
s.addText([
  { text: "Every learner has exactly one goal skill, so goal progress is binary and the term is dead on 99% of courses. It averages ", options: {} },
  { text: "+0.0070", options: { bold: true, color: C.text1 } },
  { text: " against the difficulty term’s ", options: {} },
  { text: "−0.1401", options: { bold: true, color: C.text1 } },
  { text: ". Defining the goal as the path raises it to ~12.5 skills.", options: {} },
], { x: M + 0.3, y: 2.72, w: 5.2, h: 1.2, fontSize: 12, color: C.text2, lineSpacing: 16.5,
     isTextBox: true, margin: 0 });
card(s, { x: M, y: 4.15, w: 5.8, h: 1.45 });
s.addText("2 — Collect real preferences, left/right randomised", { x: M + 0.3, y: 4.33,
  w: 5.2, h: 0.32, fontSize: 14, bold: true, color: C.text1, isTextBox: true, margin: 0 });
s.addText("52 comparisons exist from 6 people. The left plan was chosen 65% of the time, so part of that signal is layout, not judgement.",
  { x: M + 0.3, y: 4.7, w: 5.2, h: 0.8, fontSize: 12, color: C.text2, lineSpacing: 16.5,
    isTextBox: true, margin: 0 });
card(s, { x: 6.9, y: 2.15, w: 5.7, h: 3.45, fill: "F7EEE9" });
s.addText("The limitation that matters most", { x: 7.2, y: 2.4, w: 5.1, h: 0.32,
  fontSize: 14, bold: true, color: C.text1, isTextBox: true, margin: 0 });
s.addText([
  { text: "Every number in this talk rests on simulated preferences.\n\n", options: { bold: true, color: C.text1 } },
  { text: "On the 52 real comparisons collected, two of the seven weights come out with the ", options: {} },
  { text: "opposite sign", options: { bold: true, color: THEME.colors.accent4 } },
  { text: " — including goal coverage, which the frozen reward pays for and real testers chose against.\n\n", options: {} },
  { text: "Far too small to conclude from. But it is the strongest evidence I have on whether the simulator stands in for a person, and it says: partly not.", options: {} },
], { x: 7.2, y: 2.8, w: 5.1, h: 2.6, fontSize: 12.5, color: C.text2, lineSpacing: 17.5,
     isTextBox: true, margin: 0 });
foot(s, "Also open: separating the two explanations for why preference learning matched direct regression, and validating the scope classifier.");
s.addNotes("Close on the limitation, not the result — it reads as confidence and pre-empts the first question. Then stop. Do not re-summarise.");

(async () => {
  await pres.writeFile({ fileName: "/tmp/deckbuild/Thesis-Defense.pptx" });
  await applyTheme("/tmp/deckbuild/Thesis-Defense.pptx", THEME);
  console.log("built /tmp/deckbuild/Thesis-Defense.pptx");
})();
