"use client";
import { useState } from "react";
import { ArrowRight, RotateCcw, ShieldCheck, Info } from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { Head, Button, Wait, post } from "./ui";
import data from "./performance.json";
const months = ["September", "August", "July", "June", "May", "April"];
const fields = (i: number) => [
  "PAY_" + (i ? i + 1 : 0),
  "BILL_AMT" + (i + 1),
  "PAY_AMT" + (i + 1),
];
const samples = ["Low", "Moderate", "High"];
function profile(idx: number): Record<string, number | string> {
  const record: Record<string, number> = { LIMIT_BAL: 100000 };
  months.forEach((_, i) =>
    fields(i).forEach(
      (k, j) =>
        (record[k] = [
          idx === 2 ? 2 : idx === 1 && [1, 2].includes(i) ? 2 : 0,
          25000,
          4000,
        ][j]),
    ),
  );
  return record;
}
const label = (feature: string) => {
  for (let i = 0; i < 6; i++) {
    const j = fields(i).indexOf(feature);
    if (j >= 0) return months[i] + " " + ["status", "statement", "payment"][j];
  }
  return feature === "LIMIT_BAL"
    ? "Credit limit"
    : feature.replaceAll("_", " ");
};
type Result = {
  prediction: {
    probability: number;
    risk_band: string;
    model_version: string;
    predicted_class: number;
  };
  contributions: { feature: string; contribution: number }[];
};
function Assessment() {
  const [form, setForm] = useState(profile(0)),
    [sample, select] = useState(0),
    [busy, setBusy] = useState(false),
    [error, warn] = useState(""),
    [result, set] = useState<Result>();
  function reset(i: number) {
    select(i);
    setForm(profile(i));
    set(undefined);
    warn("");
  }
  async function run() {
    setBusy(true);
    warn("");
    try {
      const v = await post("/explain", form);
      if (v.prediction.model_version !== data.version)
        throw Error("Model release changed. Refresh this page.");
      set(v);
    } catch (e) {
      warn((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const input = (k: string, name: string, min: number, max = 1e12) => (
    <input
      required
      aria-label={name}
      type="number"
      step={max === 9 ? 1 : "any"}
      value={form[k]}
      min={min}
      max={max}
      onChange={(e) => {
        setForm({
          ...form,
          [k]: e.target.value === "" ? "" : Number(e.target.value),
        });
        select(-1);
        set(undefined);
        warn("");
      }}
    />
  );
  const pct = (result?.prediction.probability || 0) * 100;
  return (
    <>
      <div className="flex justify-between items-center gap-2">
        <h1>Default risk assessment</h1>
        <Button disabled={busy} variant="ghost" onClick={() => reset(0)}>
          <RotateCcw size={15} />
          Reset
        </Button>
      </div>
      <p>Estimate next-payment default from six months of card activity.</p>
      <div className="grid md:grid-cols-[1.45fr_1fr] gap-5 mt-6 items-start">
        <form
          className="panel"
          onSubmit={(e) => {
            e.preventDefault();
            run();
          }}
        >
          <fieldset disabled={busy}>
            <div className="flex items-center justify-between flex-wrap gap-3">
              <h2>Sample applicant</h2>
              <div className="flex gap-2">
                {samples.map((s, i) => (
                  <Button
                    key={s}
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => reset(i)}
                    aria-pressed={sample === i}
                  >
                    <i
                      style={{
                        background: ["#158271", "#cb8224", "#bd5044"][i],
                      }}
                    />
                    {s}
                  </Button>
                ))}
              </div>
            </div>
            <label className="flex items-center justify-between mt-5 mb-3 font-medium">
              Credit limit (NT$){input("LIMIT_BAL", "Credit limit", 1)}
            </label>
            <div className="history mini">
              {["Month", "Status", "Bill (NT$)", "Paid (NT$)"].map((s) => (
                <span key={s}>{s}</span>
              ))}
            </div>
            {months.map((m, i) => (
              <div className="history" key={m}>
                <span>{m.slice(0, 3)}</span>
                {fields(i).map((k, j) => (
                  <div key={k}>
                    {input(
                      k,
                      m + " " + ["status", "bill", "payment"][j],
                      [-2, -1e12, 0][j],
                      j === 0 ? 9 : 1e12,
                    )}
                  </div>
                ))}
              </div>
            ))}
            <details className="mini my-4">
              <summary>What do the status codes mean?</summary>Positive codes
              count months late (9 means nine or more). −1 denotes timely
              payment. The source also contains −2 and 0, retained as distinct
              nonpositive codes. Negative statements represent credits.
            </details>
            <Button className="w-full" type="submit">
              Assess risk <ArrowRight size={16} />
            </Button>
          </fieldset>
        </form>
        <section aria-live="polite">
          {busy ? (
            <Wait />
          ) : error ? (
            <div role="alert">{error}</div>
          ) : result ? (
            <div className="panel">
              <div className="kicker">Predicted probability</div>
              <div className="flex items-center justify-between mt-2">
                <b className="text-4xl">{pct.toFixed(2)}%</b>
                <strong>{result.prediction.risk_band} risk</strong>
              </div>
              <div className="meter">
                <span style={{ width: pct + "%" }} />
                <b />
              </div>
              <div className="mini">
                0%　↑ 13.5% threshold <span className="float-right">100%</span>
              </div>
              <p>
                {result.prediction.predicted_class
                  ? "Flagged for possible default"
                  : "Below the default threshold"}
                . The band describes probability. The flag uses the separate
                cost threshold.
              </p>
              <h2 className="mt-6">What moved this score?</h2>
              <p className="mini mb-4">Local TreeSHAP · change in log odds</p>
              {[1, -1].map((sign) => (
                <div key={sign} className="mt-3">
                  <span className="mini">
                    {sign === 1 ? "Increased risk" : "Reduced risk"}
                  </span>
                  {result.contributions
                    .filter((x) => x.contribution * sign > 0)
                    .slice(0, 3)
                    .map((c) => (
                      <div className="factor" key={c.feature}>
                        <span>{label(c.feature)}</span>
                        <div>
                          <div
                            style={{
                              width:
                                100 *
                                  Math.abs(
                                    c.contribution /
                                      result.contributions[0].contribution,
                                  ) +
                                "%",
                              height: 6,
                              background: sign === 1 ? "#b94734" : "#078477",
                            }}
                          />
                        </div>
                        {sign === 1 ? "+" : ""}
                        {c.contribution.toFixed(3)}
                      </div>
                    ))}
                </div>
              ))}
            </div>
          ) : (
            <div className="panel intro">
              <ShieldCheck size={34} />
              <h2 className="mt-5">Your assessment</h2>
              <p>
                Select a sample or edit its history, then choose{" "}
                <b>Assess risk</b> to see the probability and the factors behind
                it.
              </p>
              <div className="flex justify-between mt-7 mb-1 mini">
                <span>Decision threshold</span>
                <b>13.5%</b>
              </div>
              <div className="meter">
                <b />
              </div>
              <p className="mini">
                The policy weights a missed default five times as heavily as a
                false alarm.
              </p>
            </div>
          )}
          <div className="panel mt-4">
            <div className="kicker">Held-out test · 4,500 accounts</div>
            <div className="flex gap-4 justify-between mt-3">
              {[
                ["ROC-AUC", "0.7835"],
                ["Recall", "84.34%"],
                ["Precision", "33.39%"],
              ].map(([k, v]) => (
                <div key={k}>
                  <b className="text-xl">{v}</b>
                  <br />
                  <small>{k}</small>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>
    </>
  );
}
function Performance() {
  const m = data.metrics;
  return (
    <>
      <h1>Model performance</h1>
      <p>4,500 held-out accounts · 996 defaults · frozen threshold 0.135</p>
      <div className="grid md:grid-cols-2 gap-5 mt-6">
        <div className="panel">
          <h2>ROC curve · AUC {m.roc_auc.toFixed(4)}</h2>
          <p>True positive rate against false positive rate</p>
          <ResponsiveContainer width="100%" height={240}>
            <AreaChart data={data.curve}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="x" type="number" domain={[0, 1]} />
              <YAxis width={34} />
              <Tooltip />
              <Area dataKey="y" stroke="#06695d" fill="#c8e7df" />
            </AreaChart>
          </ResponsiveContainer>
          <p>
            AUC measures ranking across thresholds. Average precision is{" "}
            {m.average_precision.toFixed(4)} against a 22.1% default rate.
          </p>
        </div>
        <div className="panel">
          <h2>Prediction outcomes</h2>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Observed</th>
                  <th>Clear</th>
                  <th>Flagged</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Paid</td>
                  <td>{m.tn}</td>
                  <td>{m.fp}</td>
                </tr>
                <tr>
                  <td>Default</td>
                  <td>{m.fn}</td>
                  <td>{m.tp}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p>
            Recall of 84.34% means the policy caught 840 defaults. Precision of
            33.39% means about a third of flagged accounts defaulted.
          </p>
          <p>
            F1 {m.f1.toFixed(4)} balances precision and recall. Brier score{" "}
            {m.brier.toFixed(4)} measures mean squared probability error.
          </p>
        </div>
        {[
          data.importance.map(
            (x) => [label(x.feature), x.mean_abs_shap] as const,
          ),
          data.comparison.map((x) => [x.label, x.cv_roc_auc_mean] as const),
        ].map((rows, i) => (
          <div className="panel" key={i}>
            <h2>
              {i
                ? "Five-fold CV · ROC-AUC"
                : "Global mean |SHAP| · 160 accounts"}
            </h2>
            {rows.map(([k, v]) => (
              <p className="flex justify-between" key={k}>
                {k}
                <b>{v.toFixed(4)}</b>
              </p>
            ))}
          </div>
        ))}
      </div>
    </>
  );
}
export default function Page() {
  const [page, change] = useState(0);
  return (
    <>
      <Head
        labels={["Assessment", "Performance", "Methodology"]}
        page={page}
        change={change}
      />
      <main>
        <div hidden={page !== 0}>
          <Assessment />
        </div>
        {page === 1 ? (
          <Performance />
        ) : page === 2 ? (
          <article className="panel article">
            <h1>From statement to score</h1>
            <h2>Historical data</h2>
            <p>
              30,000 Taiwanese accounts from April to September 2005. Only the
              19 financial inputs enter the pipeline. Demographics and
              identifiers are excluded.
            </p>
            <h2>Model and policy</h2>
            <p>
              FastAPI validates the record. A fitted pipeline adds 21 summaries,
              imputes missing derived ratios with training medians and applies
              90 boosted trees. Validation chose raw probabilities and a 13.5%
              cost threshold. Risk bands change at 20%, 50% and 75%.
            </p>
            <h2>Explanation</h2>
            <p>
              Local TreeSHAP uses training path frequencies. The separate global
              study used an interventional background. Attribution reflects
              model behaviour and cannot show causality.
            </p>
            <p>
              Only aggregate daily band counts may be stored. Use synthetic
              inputs.
            </p>
          </article>
        ) : null}
        <footer className="flex gap-2">
          <Info size={17} />
          Educational demonstration only. Never use these scores for lending
          decisions.
        </footer>
      </main>
    </>
  );
}
