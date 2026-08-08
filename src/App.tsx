// CDAR 2026 · Course 1 · Module 6 · Day 3
// App.tsx — the Shiny dashboard's UI, rebuilt in React.
//
// Team, compare this against CDAR_2026_C1M3_Day3_Deploy_Classification_to_Dashboard.R
// and notice what carried over unchanged: the three input boxes, the three
// value boxes, the threshold slider as the decision policy, and the verdict
// that only fires on a button press. The framework changed. The design did not.
//
// Notice too what is NOT here: any arithmetic. Every number on this page comes
// from scorer.ts, which is the only file allowed to know how the model works.

import { useMemo, useState } from "react";
import {
  prepareCard,
  predictProb,
  verdict,
  type FactorSpec,
  type ModelCard,
  type NumericSpec,
  type Patient,
} from "./model/scorer";
import cardJson from "./model/model_card.json";

// The JSON literal type would be thousands of members wide and would slow the
// compiler to a crawl for no benefit. The parity test is what actually
// validates the file's shape, so we assert here and verify by measurement.
const CARD = prepareCard(cardJson as unknown as ModelCard);
const SCHEMA = CARD.schema;
const META = CARD.meta;

const num = (k: string) => SCHEMA[k] as NumericSpec;
const fac = (k: string) => SCHEMA[k] as FactorSpec;

const pct = (x: number, dp = 1) => `${(x * 100).toFixed(dp)}%`;

// Hypertension and heart disease arrive as the strings "0" and "1" because
// that is how the factor was coded at training time. The model must keep
// seeing those exact strings; only the label the clinician reads changes.
const YES_NO: Record<string, string> = { "0": "No", "1": "Yes" };

const DEFAULTS: Patient = {
  gender: fac("gender").levels[0],
  age: Math.round(num("age").median),
  hypertension: "0",
  heart_disease: "0",
  ever_married: fac("ever_married").levels[0],
  work_type: fac("work_type").levels[0],
  Residence_type: fac("Residence_type").levels[0],
  avg_glucose_level: Math.round(num("avg_glucose_level").median * 10) / 10,
  bmi: Math.round(num("bmi").median * 10) / 10,
  smoking_status: fac("smoking_status").levels[0],
};

export default function App() {
  const [patient, setPatient] = useState<Patient>(DEFAULTS);
  const [threshold, setThreshold] = useState(
    Math.round(CARD.suggested_threshold * 100) / 100,
  );
  const [margin, setMargin] = useState(0.05);
  const [decided, setDecided] = useState<{ prob: number; t: number; m: number } | null>(null);

  const set = (k: string, v: string | number) =>
    setPatient((p) => ({ ...p, [k]: v }));

  // 500 trees is roughly a tenth of a millisecond, so this could run inline on
  // every keystroke. It is memoised anyway: the cost is one comparison, and it
  // keeps the pattern right for the day someone swaps in 5,000 trees.
  const prob = useMemo(() => predictProb(CARD, patient), [patient]);
  const predClass = prob >= threshold ? "Yes" : "No";

  const v = decided ? verdict(decided.prob, decided.t, decided.m) : null;
  const stale =
    decided !== null &&
    (decided.prob !== prob || decided.t !== threshold || decided.m !== margin);

  return (
    <div className="page">
      <header className="masthead">
        <div>
          <h1>Stroke Risk Decision Support</h1>
          <p className="sub">
            CDAR 2026 · Module 6 Day 3 · scored entirely in your browser
          </p>
        </div>
        <div className="provenance">
          <span><strong>{META.winning_id}</strong> · trained {META.trained_on.slice(0, 10)}</span>
          <span>
            {META.metrics.map((m) => `${m[".metric"]} ${m[".estimate"].toFixed(3)}`).join(" · ")}
          </span>
        </div>
      </header>

      <main className="grid">
        <section className="card">
          <h2 className="demographics">Demographics</h2>

          <Select label="Gender" value={patient.gender as string}
                  options={fac("gender").levels} onChange={(x) => set("gender", x)} />

          <Slider label="Age" unit="years" value={patient.age as number}
                  min={Math.floor(num("age").min)} max={Math.ceil(num("age").max)}
                  step={1} onChange={(x) => set("age", x)} />

          <Select label="Ever married" value={patient.ever_married as string}
                  options={fac("ever_married").levels} onChange={(x) => set("ever_married", x)} />

          <Select label="Work type" value={patient.work_type as string}
                  options={fac("work_type").levels} onChange={(x) => set("work_type", x)} />

          <Select label="Residence type" value={patient.Residence_type as string}
                  options={fac("Residence_type").levels} onChange={(x) => set("Residence_type", x)} />
        </section>

        <section className="card">
          <h2 className="clinical">Clinical History</h2>

          <Select label="Hypertension" value={patient.hypertension as string}
                  options={fac("hypertension").levels} labels={YES_NO}
                  onChange={(x) => set("hypertension", x)} />

          <Select label="Heart disease" value={patient.heart_disease as string}
                  options={fac("heart_disease").levels} labels={YES_NO}
                  onChange={(x) => set("heart_disease", x)} />

          <Select label="Smoking status" value={patient.smoking_status as string}
                  options={fac("smoking_status").levels} onChange={(x) => set("smoking_status", x)} />

          <Slider label="Average glucose" unit="mg/dL" value={patient.avg_glucose_level as number}
                  min={Math.floor(num("avg_glucose_level").min)}
                  max={Math.ceil(num("avg_glucose_level").max)}
                  step={0.1} onChange={(x) => set("avg_glucose_level", x)} />

          <Slider label="BMI" unit="kg/m²" value={patient.bmi as number}
                  min={Math.floor(num("bmi").min)} max={Math.ceil(num("bmi").max)}
                  step={0.1} onChange={(x) => set("bmi", x)} />
        </section>

        <section className="card">
          <h2 className="policy">Decision Policy</h2>

          <Slider label="Risk threshold for intervention" unit="%" percent
                  value={threshold} min={0.01} max={0.9} step={0.01}
                  onChange={setThreshold} />

          <Slider label="Borderline half-width" unit="%" percent
                  value={margin} min={0.01} max={0.15} step={0.01}
                  onChange={setMargin} />

          <p className="help">
            Default is the Youden-J optimum from training ({pct(CARD.suggested_threshold)}).
            Move it left to catch more strokes at the cost of more false alarms;
            right to be more conservative.
          </p>

          <button className="decide" onClick={() => setDecided({ prob, t: threshold, m: margin })}>
            Evaluate against threshold
          </button>
        </section>
      </main>

      <section className="boxes">
        <ValueBox tone="risk" value={pct(prob)} label="Predicted probability of stroke" />
        <ValueBox tone={predClass === "Yes" ? "flag" : "clear"} value={predClass}
                  label="Predicted class at this threshold" />
        <ValueBox tone="policy" value={pct(threshold)} label="Active intervention threshold" />
      </section>

      <section className={`verdict ${v ? v.colour : "idle"}`}>
        {v ? (
          <>
            <h2>{v.headline}</h2>
            <p>{v.detail}</p>
            {stale && (
              <p className="stale">
                Inputs have changed since this verdict. Press
                “Evaluate against threshold” again to refresh it.
              </p>
            )}
          </>
        ) : (
          <p className="idle-text">
            Set the patient's features and your intervention threshold, then press
            <strong> Evaluate against threshold</strong>.
          </p>
        )}
      </section>

      <footer className="about">
        <div>
          <h3>What this is</h3>
          <p>
            The winning model from a tidymodels <code>workflow_set</code> across three
            class-imbalance treatments and three engines. It ships as a model card:
            the Box-Cox lambdas, the normalisation constants, the dummy layout, and
            all {CARD.model.n_trees} boosted trees, written to JSON and walked in
            TypeScript. No R runs on this page, and no request leaves your browser.
          </p>
          <p className="fineprint">
            Teaching material for CDAR 2026. Not a medical device and not clinical advice.
            Training data was {META.class_balance.find((c) => c.stroke === "Yes")?.pct} positive,
            so calibration at the extremes is thin.
          </p>
        </div>
        <div>
          <h3>Strongest predictors</h3>
          <ol className="vip">
            {META.vip_top.map((f) => (
              <li key={f.Variable}>
                <span>{f.Variable}</span>
                <span className="bar" style={{ width: `${Math.max(f.Importance * 100, 1.5)}%` }} />
              </li>
            ))}
          </ol>
          <p className="fineprint">
            Global gain importance, not a per-patient explanation.
          </p>
        </div>
      </footer>
    </div>
  );
}

/* ------------------------------------------------------------- controls -- */

function Slider(props: {
  label: string; unit?: string; value: number; min: number; max: number;
  step: number; percent?: boolean; onChange: (v: number) => void;
}) {
  const { label, unit, value, min, max, step, percent, onChange } = props;
  return (
    <label className="field">
      <span className="field-head">
        {label}
        <output>{percent ? pct(value) : `${value}${unit ? ` ${unit}` : ""}`}</output>
      </span>
      <input type="range" min={min} max={max} step={step} value={value}
             onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

function Select(props: {
  label: string; value: string; options: string[];
  labels?: Record<string, string>; onChange: (v: string) => void;
}) {
  const { label, value, options, labels, onChange } = props;
  return (
    <label className="field">
      <span className="field-head">{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => (
          <option key={o} value={o}>{labels?.[o] ?? o}</option>
        ))}
      </select>
    </label>
  );
}

function ValueBox(props: { tone: string; value: string; label: string }) {
  return (
    <div className={`vbox ${props.tone}`}>
      <strong>{props.value}</strong>
      <span>{props.label}</span>
    </div>
  );
}
