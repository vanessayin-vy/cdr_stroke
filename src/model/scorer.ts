// CDAR 2026 · Course 1 · Module 6 · Day 3
// scorer.ts — the R model, re-expressed as arithmetic.
//
// Prof. Sungjong ROH (talktoroh.com) · SMU · sroh@smu.edu.sg
//
// Team, read what this file does NOT contain. There is no R. There is no
// tidymodels. There is no xgboost library. There are four functions and a
// loop over 500 trees. That is the entire model.
//
// The contract is exact numerical parity with predict(workflow, type = "prob").
// 02_check_parity.mjs enforces it against 300 patients scored in R.

// ---------------------------------------------------------------- types ----

export interface CardMeta {
  course: string;
  source_rds: string;
  trained_on: string;
  winning_id: string;
  exported_on: string;
  class_balance: { stroke: string; n: number; pct: string }[];
  metrics: { ".metric": string; ".estimate": number }[];
  vip_top: { Variable: string; Importance: number }[];
}

export interface ModelCard {
  meta: CardMeta;
  suggested_threshold: number;
  schema: Record<string, NumericSpec | FactorSpec>;
  preprocess: {
    numeric_vars: string[];
    factor_vars: string[];
    boxcox_lambdas: Record<string, number>;
    normalize_means: Record<string, number>;
    normalize_sds: Record<string, number>;
    dummy_map: DummySpec[];
    feature_order: string[];
    zero_is_missing: boolean;
  };
  model: {
    objective: string;
    base_score: number;
    n_trees: number;
    trees: Tree[];
  };
}

export interface NumericSpec { type: "numeric"; min: number; max: number; median: number }
export interface FactorSpec  { type: "factor";  levels: string[] }

export interface DummySpec {
  variable: string;
  reference: string;   // the level step_dummy() dropped
  levels: string[];    // levels that received a column
  columns: string[];   // the column each of those levels sets to 1
}

export interface Tree {
  left: number[];    // -1 marks a leaf
  right: number[];
  feat: number[];    // 0-based index into feature_order
  cond: number[];    // split threshold, or the LEAF VALUE when left === -1
  dleft: number[];   // 1 = a missing value goes left
}

export type Patient = Record<string, string | number>;

/** A card whose tree arrays have been narrowed to the precision xgboost uses. */
export interface PreparedCard extends Omit<ModelCard, "model"> {
  model: Omit<ModelCard["model"], "trees"> & { trees: PreparedTree[] };
}

export interface PreparedTree {
  left: Int32Array;
  right: Int32Array;
  feat: Int32Array;
  cond: Float32Array;
  dleft: Int32Array;
}

/**
 * Call this ONCE after JSON.parse, and score against the result.
 *
 * XGBoost stores split thresholds and leaf weights as float32. JSON has no
 * float32, so the exported card carries decimal approximations: the threshold
 * written as 1.1143749 parses to a double a hair ABOVE the float32 the model
 * actually branches on. When a patient's value lands exactly on that boundary
 * the comparison flips and one tree of 500 returns the wrong leaf.
 *
 * We found this the honest way. One patient in the parity set differed by
 * 4.8e-4; the diagnostic said "tree 146, R leaf 12, TS leaf 11" and the node
 * read v=1.1143748760223389 against cond=1.1143749. Float32Array narrows the
 * threshold back to the stored value and the two sides land on the same leaf.
 */
export function prepareCard(card: ModelCard): PreparedCard {
  return {
    ...card,
    model: {
      ...card.model,
      trees: card.model.trees.map((t) => ({
        left:  Int32Array.from(t.left),
        right: Int32Array.from(t.right),
        feat:  Int32Array.from(t.feat),
        cond:  Float32Array.from(t.cond),
        dleft: Int32Array.from(t.dleft),
      })),
    },
  };
}

// ------------------------------------------------------- preprocessing ----

// recipes::step_BoxCox uses eps = 0.001: lambdas nearer zero than that become
// a plain log. Reproducing the epsilon matters — not the textbook formula.
const BOXCOX_EPS = 0.001;

export function boxCox(x: number, lambda: number): number {
  if (!Number.isFinite(lambda)) return x;
  return Math.abs(lambda) < BOXCOX_EPS
    ? Math.log(x)
    : (Math.pow(x, lambda) - 1) / lambda;
}

/**
 * Build the 16-slot feature vector the booster expects.
 *
 * NaN is our marker for "missing". That is not a defensive nicety — it is the
 * whole reason this port agrees with R. parsnip hands xgboost a sparse
 * dgCMatrix, sparse matrices do not store zeros, and xgboost therefore reads
 * every one-hot 0 as missing and routes it by default_left. Write a literal 0
 * into these slots and the answers drift apart with no error raised.
 */
export function buildFeatures(card: ModelCard | PreparedCard, patient: Patient): number[] {
  const P = card.preprocess;
  const missing = P.zero_is_missing ? NaN : 0;
  const vec = new Array<number>(P.feature_order.length).fill(missing);
  const slot = new Map(P.feature_order.map((n, i) => [n, i]));

  for (const v of P.numeric_vars) {
    const raw = Number(patient[v]);
    if (!Number.isFinite(raw)) {
      throw new Error(`Numeric predictor "${v}" is missing. The exported card ` +
        `carries no k-NN imputation, so every numeric field must be supplied.`);
    }
    const t = boxCox(raw, P.boxcox_lambdas[v]);
    const z = (t - P.normalize_means[v]) / P.normalize_sds[v];
    // R does this arithmetic in double precision, then xgb.DMatrix stores the
    // result as float32 and compares in float32. Math.fround reproduces that
    // narrowing. Leave it out and a value sitting within ~1e-7 of a split
    // threshold takes the other branch: most patients are unaffected, a few
    // move by whole percentage points. Precision here is a routing decision,
    // not a rounding nicety.
    vec[slot.get(v)!] = Math.fround(z);
  }

  for (const d of P.dummy_map) {
    const value = String(patient[d.variable]);
    const known = value === d.reference || d.levels.includes(value);
    if (!known) {
      throw new Error(`"${d.variable}" got "${value}". Allowed: ` +
        `${[d.reference, ...d.levels].join(", ")}.`);
    }
    const k = d.levels.indexOf(value);
    if (k >= 0) vec[slot.get(d.columns[k])!] = 1;   // reference level leaves all slots missing
  }

  return vec;
}

// ------------------------------------------------------------ the model ----

/** Walk one tree to a leaf and return its weight. */
export function walkTree(tree: PreparedTree, x: number[]): number {
  let node = 0;
  while (tree.left[node] !== -1) {
    const v = x[tree.feat[node]];
    // Missing is decided before any comparison — NaN < c is false in JS, so
    // relying on the comparison alone would silently send every missing value
    // right, which is only correct when default_left happens to be 0.
    node = Number.isNaN(v)
      ? (tree.dleft[node] === 1 ? tree.left[node] : tree.right[node])
      : (v < tree.cond[node] ? tree.left[node] : tree.right[node]);
  }
  return tree.cond[node];
}

const logit   = (p: number) => Math.log(p / (1 - p));
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

/** P(stroke = "Yes") — the same number predict(..., type = "prob") returns. */
export function predictProb(card: PreparedCard, patient: Patient): number {
  const x = buildFeatures(card, patient);
  let margin = logit(card.model.base_score);      // 0 when base_score is 0.5
  for (const tree of card.model.trees) margin += walkTree(tree, x);
  return sigmoid(margin);
}

// ----------------------------------------------------------- the verdict ---

export type VerdictColour = "red" | "amber" | "green";

export interface Verdict {
  headline: string;
  detail: string;
  colour: VerdictColour;
}

/**
 * The plain-English layer from the Shiny app, unchanged in meaning.
 *
 * The margin is what stops the headline flipping every time the probability
 * twitches in the sixth decimal. Without it the app looks broken to a
 * clinician nudging a slider.
 */
export function verdict(prob: number, threshold: number, margin = 0.05): Verdict {
  const pct = (x: number) => (x * 100).toFixed(1);

  if (prob > threshold + margin) {
    return {
      headline: "Intervene — high risk.",
      colour: "red",
      detail: `The model places this patient's stroke risk at ${pct(prob)}%, ` +
        `which is ${pct(prob - threshold)} percentage points above your ` +
        `threshold of ${pct(threshold)}%. Schedule screening, recommend ` +
        `lifestyle counselling, and consider a specialist referral.`,
    };
  }

  if (prob < threshold - margin) {
    return {
      headline: "No action — low risk.",
      colour: "green",
      detail: `The model places this patient's stroke risk at ${pct(prob)}%, ` +
        `which is ${pct(threshold - prob)} percentage points below your ` +
        `threshold of ${pct(threshold)}%. Routine follow-up; no additional ` +
        `screening warranted on this evidence.`,
    };
  }

  return {
    headline: "Borderline — use clinician judgement.",
    colour: "amber",
    detail: `The model places this patient's stroke risk at ${pct(prob)}%, ` +
      `within +/- ${pct(margin)} points of your threshold of ` +
      `${pct(threshold)}%. The data alone is ambiguous; weigh other clinical ` +
      `factors before deciding.`,
  };
}
