"use client";

import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { formatScorePercent } from "./score-format.mjs";

const API_BASE = "http://127.0.0.1:8000";

type Observation = {
  Type: "L" | "M" | "H";
  "Air temperature [K]": number;
  "Process temperature [K]": number;
  "Rotational speed [rpm]": number;
  "Torque [Nm]": number;
  "Tool wear [min]": number;
};

type PredictionResponse = {
  prediction: number;
  prediction_label: string;
  model_score: { value: number; label: string };
  human_review_required: boolean;
  warning: string;
};

type ModelInfo = {
  model_loaded: boolean;
  metadata: {
    model_name?: string;
    model_version?: string;
    target?: string;
    preprocessing?: { classifier?: string; decision_threshold?: number };
    libraries?: { python?: string; pandas?: string; scikit_learn?: string };
  };
  feature_schema?: Array<{ name: string; type: string; allowed_values?: string[] }>;
  score?: string;
  human_review_warning?: string;
};

type Health = {
  status: string;
  application_loaded: boolean;
  model_loaded: boolean;
};

type Activity = {
  id: number;
  createdAt: Date;
  observation: Observation;
  response: PredictionResponse;
};

type ApiState = "checking" | "online" | "degraded" | "offline";

const initialObservation: Observation = {
  Type: "M",
  "Air temperature [K]": 298.1,
  "Process temperature [K]": 308.6,
  "Rotational speed [rpm]": 1500,
  "Torque [Nm]": 40,
  "Tool wear [min]": 120,
};

const fields: Array<{
  key: Exclude<keyof Observation, "Type">;
  label: string;
  unit: string;
}> = [
  { key: "Air temperature [K]", label: "Air temperature", unit: "K" },
  { key: "Process temperature [K]", label: "Process temperature", unit: "K" },
  { key: "Rotational speed [rpm]", label: "Rotational speed", unit: "rpm" },
  { key: "Torque [Nm]", label: "Torque", unit: "Nm" },
  { key: "Tool wear [min]", label: "Tool wear", unit: "min" },
];

function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.7,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
  };

  switch (name) {
    case "grid":
      return <svg {...common}><rect x="3" y="3" width="7" height="7" rx="1.5" /><rect x="14" y="3" width="7" height="7" rx="1.5" /><rect x="3" y="14" width="7" height="7" rx="1.5" /><rect x="14" y="14" width="7" height="7" rx="1.5" /></svg>;
    case "pulse":
      return <svg {...common}><path d="M3 12h4l2.2-6 4.1 12 2.3-6H21" /></svg>;
    case "history":
      return <svg {...common}><path d="M3 12a9 9 0 1 0 2.6-6.4L3 8" /><path d="M3 3v5h5M12 7v5l3 2" /></svg>;
    case "shield":
      return <svg {...common}><path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z" /><path d="m9 12 2 2 4-4" /></svg>;
    case "cpu":
      return <svg {...common}><rect x="5" y="5" width="14" height="14" rx="2" /><path d="M9 9h6v6H9zM9 1v4m6-4v4m-6 14v4m6-4v4M1 9h4m-4 6h4m14-6h4m-4 6h4" /></svg>;
    case "arrow":
      return <svg {...common}><path d="M5 12h14m-6-6 6 6-6 6" /></svg>;
    case "refresh":
      return <svg {...common}><path d="M20 7v5h-5M4 17v-5h5" /><path d="M5.6 9a7 7 0 0 1 11.6-2L20 12M4 12l2.8 5a7 7 0 0 0 11.6-2" /></svg>;
    case "alert":
      return <svg {...common}><path d="M10.3 3.9 2.8 17a2 2 0 0 0 1.7 3h15a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" /><path d="M12 9v4m0 4h.01" /></svg>;
    case "check":
      return <svg {...common}><path d="m5 12 4 4L19 6" /></svg>;
    case "clock":
      return <svg {...common}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></svg>;
    case "sliders":
      return <svg {...common}><path d="M4 21v-7m0-4V3m8 18v-9m0-4V3m8 18v-5m0-4V3M2 14h4m4-6h4m4 8h4" /></svg>;
    case "external":
      return <svg {...common}><path d="M14 3h7v7m-1-6-9 9" /><path d="M19 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h6" /></svg>;
    default:
      return <svg {...common}><circle cx="12" cy="12" r="9" /></svg>;
  }
}

function errorMessage(body: unknown, status: number) {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((item) => {
          if (item && typeof item === "object" && "msg" in item) {
            const location = "loc" in item && Array.isArray(item.loc) ? item.loc.join(" → ") : "Input";
            return `${location}: ${String(item.msg)}`;
          }
          return String(item);
        })
        .join("; ");
    }
  }
  return `Request failed (${status}). Please try again.`;
}

function stateLabel(state: ApiState) {
  if (state === "online") return "Connected";
  if (state === "degraded") return "Model unavailable";
  if (state === "offline") return "Offline";
  return "Checking";
}

export default function Home() {
  const [observation, setObservation] = useState<Observation>(initialObservation);
  const [summaryObservation, setSummaryObservation] = useState<Observation>(initialObservation);
  const [apiState, setApiState] = useState<ApiState>("checking");
  const [health, setHealth] = useState<Health | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [statusError, setStatusError] = useState("");
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [predictionError, setPredictionError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [activity, setActivity] = useState<Activity[]>([]);
  const submissionInFlight = useRef(false);

  const checkStatus = useCallback(async () => {
    try {
      const [healthResponse, infoResponse] = await Promise.all([
        fetch(`${API_BASE}/health`, { cache: "no-store" }),
        fetch(`${API_BASE}/model/info`, { cache: "no-store" }),
      ]);
      const healthBody = await healthResponse.json();
      if (!healthResponse.ok) throw new Error(errorMessage(healthBody, healthResponse.status));
      setHealth(healthBody as Health);
      setStatusError("");

      if (infoResponse.ok) {
        setModelInfo((await infoResponse.json()) as ModelInfo);
      } else {
        setModelInfo(null);
      }

      const currentHealth = healthBody as Health;
      if (currentHealth.application_loaded && currentHealth.model_loaded && infoResponse.ok) {
        setApiState("online");
      } else {
        setApiState("degraded");
        if (!infoResponse.ok) {
          const infoBody = await infoResponse.json().catch(() => null);
          setStatusError(errorMessage(infoBody, infoResponse.status));
        }
      }
    } catch (error) {
      setApiState("offline");
      setHealth(null);
      setModelInfo(null);
      setStatusError(error instanceof Error ? error.message : "Could not reach the API.");
    }
  }, []);

  const refreshStatus = () => {
    setApiState("checking");
    setStatusError("");
    void checkStatus();
  };

  useEffect(() => {
    const timer = window.setTimeout(() => void checkStatus(), 0);
    return () => window.clearTimeout(timer);
  }, [checkStatus]);

  const updateNumber = (key: Exclude<keyof Observation, "Type">, value: string) => {
    setObservation((current) => ({ ...current, [key]: value === "" ? ("" as unknown as number) : Number(value) }));
  };

  const formValuesValid = useMemo(
    () => fields.every(({ key }) => Number.isFinite(observation[key])),
    [observation],
  );
  const humanReviewConfigured = Boolean(modelInfo?.human_review_warning);
  const balancedClassWeighting = modelInfo?.metadata?.preprocessing?.classifier?.includes("class_weight='balanced'");

  const submitPrediction = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (submissionInFlight.current) return;
    if (!formValuesValid) {
      setPredictionError("Enter a finite number for every sensor measurement.");
      return;
    }

    submissionInFlight.current = true;
    setPredictionError("");
    setPrediction(null);
    setIsSubmitting(true);
    const submittedObservation = { ...observation };
    setSummaryObservation(submittedObservation);
    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(submittedObservation),
      });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(errorMessage(body, response.status));
      if (
        !body ||
        (body.prediction !== 0 && body.prediction !== 1) ||
        typeof body.prediction_label !== "string" ||
        typeof body.model_score?.value !== "number" ||
        !Number.isFinite(body.model_score.value) ||
        body.model_score.value < 0 ||
        body.model_score.value > 1 ||
        typeof body.model_score?.label !== "string" ||
        typeof body.human_review_required !== "boolean" ||
        typeof body.warning !== "string"
      ) {
        throw new Error("The API returned a response that does not match the prediction contract.");
      }

      const result = body as PredictionResponse;
      setPrediction(result);
      setActivity((current) => [
        { id: Date.now(), createdAt: new Date(), observation: submittedObservation, response: result },
        ...current,
      ].slice(0, 8));
    } catch (error) {
      setPredictionError(error instanceof Error ? error.message : "Prediction request failed.");
    } finally {
      submissionInFlight.current = false;
      setIsSubmitting(false);
    }
  };

  const resetForm = () => {
    setObservation(initialObservation);
    setSummaryObservation(initialObservation);
    setPrediction(null);
    setPredictionError("");
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" aria-label="MachineGuard AI overview">
          <span className="brand-mark"><Icon name="cpu" size={21} /></span>
          <span className="brand-copy"><strong>MachineGuard</strong><small>AI MONITORING</small></span>
        </a>

        <div className="workspace-tag"><span className="live-dot" /> LOCAL WORKSPACE</div>
        <nav className="side-nav" aria-label="Main navigation">
          <p className="nav-caption">WORKSPACE</p>
          <a className="nav-link active" href="#overview"><Icon name="grid" /> Overview</a>
          <a className="nav-link" href="#predict"><Icon name="pulse" /> New prediction</a>
          <a className="nav-link" href="#activity"><Icon name="history" /> Activity</a>
          <p className="nav-caption secondary-caption">SYSTEM</p>
          <a className="nav-link" href="#model"><Icon name="cpu" /> Model details</a>
          <a className="nav-link" href="#guardrails"><Icon name="shield" /> Safety &amp; limits</a>
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-note-icon"><Icon name="shield" size={17} /></div>
          <strong>Human-led decisions</strong>
          <p>Predictions are experimental decision support and always require qualified review.</p>
          <span className="sidebar-version">TASK 1 · PROTOTYPE</span>
        </div>
      </aside>

      <main className="main-area" id="overview">
        <header className="topbar">
          <div className="breadcrumb"><span>Workspace</span><i>/</i><strong>Overview</strong></div>
          <div className="topbar-right">
            <span className={`api-pill ${apiState}`}><span className="status-dot" /> API {stateLabel(apiState)}</span>
            <button className="icon-button" onClick={refreshStatus} aria-label="Refresh API status" title="Refresh API status">
              <Icon name="refresh" size={17} />
            </button>
            <span className="avatar">MG</span>
          </div>
        </header>

        <div className="content-wrap">
          <section className="page-heading">
            <div>
              <p className="eyebrow"><span className="eyebrow-line" /> MACHINE INTELLIGENCE · TASK 1</p>
              <h1>Predictive Maintenance</h1>
              <p className="page-subtitle">Evaluate a sensor observation with the saved AI4I baseline model.</p>
            </div>
            <div className="heading-model-badge"><span className="model-glyph"><Icon name="cpu" size={17} /></span><span><small>ACTIVE MODEL</small><strong>{modelInfo?.metadata?.model_name ?? "Model status unavailable"}</strong></span></div>
          </section>

          <section className="summary-grid" aria-label="System summary">
            <article className="summary-card">
              <div className="summary-top"><span className="summary-icon green"><Icon name="pulse" /></span><span className={`tiny-status ${apiState}`}><i />{stateLabel(apiState)}</span></div>
              <p className="summary-label">API status</p>
              <strong className="summary-value">{apiState === "checking" ? "Checking…" : apiState === "online" ? "Operational" : apiState === "degraded" ? "Degraded" : "Unavailable"}</strong>
              <span className="summary-foot">Live check · 127.0.0.1:8000</span>
            </article>
            <article className="summary-card">
              <div className="summary-top"><span className="summary-icon blue"><Icon name="cpu" /></span><span className={`tiny-status ${health?.model_loaded ? "online" : apiState === "checking" ? "checking" : "offline"}`}><i />{health?.model_loaded ? "Loaded" : apiState === "checking" ? "Checking" : "Unavailable"}</span></div>
              <p className="summary-label">Model status</p>
              <strong className="summary-value">{health?.model_loaded ? "Ready" : apiState === "checking" ? "Checking…" : "Not ready"}</strong>
              <span className="summary-foot">Verified from API health</span>
            </article>
            <article className="summary-card">
              <div className="summary-top"><span className="summary-icon violet"><Icon name="sliders" /></span><span className="model-version">v{modelInfo?.metadata?.model_version ?? "—"}</span></div>
              <p className="summary-label">Model type</p>
              <strong className="summary-value model-type">{modelInfo?.metadata?.preprocessing?.classifier?.split("(")[0] ?? "Unavailable"}</strong>
              <span className="summary-foot">{balancedClassWeighting ? "Balanced class weighting" : "Verified by model metadata"}</span>
            </article>
            <article className="summary-card">
              <div className="summary-top"><span className="summary-icon amber"><Icon name="shield" /></span><span className="review-tag">{humanReviewConfigured ? "REQUIRED" : "UNAVAILABLE"}</span></div>
              <p className="summary-label">Decision mode</p>
              <strong className="summary-value">{humanReviewConfigured ? "Human review" : apiState === "checking" ? "Checking…" : "Unavailable"}</strong>
              <span className="summary-foot">{humanReviewConfigured ? "Required by live model information" : "Review policy not verified"}</span>
            </article>
          </section>

          {(statusError || apiState === "offline" || apiState === "degraded") && (
            <div className={`connection-banner ${apiState}`} role="status">
              <Icon name="alert" size={18} />
              <div><strong>{apiState === "offline" ? "Could not reach the prediction API" : "The API is available with limited model status"}</strong><p>{statusError || "Check the backend and saved model, then refresh the status."}</p></div>
              <button onClick={refreshStatus}>Retry</button>
            </div>
          )}

          <div className="work-grid">
            <section className="panel form-panel" id="predict">
              <div className="panel-heading">
                <div className="section-icon"><Icon name="sliders" /></div>
                <div><p className="panel-kicker">SENSOR INPUT</p><h2>Machine observation</h2></div>
                <span className="required-label"><i /> ALL FIELDS REQUIRED</span>
              </div>
              <p className="panel-description">Enter the six sensor values for one observation. Values are sent directly to the local API.</p>

              <form onSubmit={submitPrediction}>
                <div className="field-label">Machine type <span>Required</span></div>
                <div className="type-options" role="radiogroup" aria-label="Machine type">
                  {(["L", "M", "H"] as const).map((type) => (
                    <label className={`type-option ${observation.Type === type ? "selected" : ""}`} key={type}>
                      <input type="radio" name="Type" value={type} checked={observation.Type === type} onChange={() => setObservation((current) => ({ ...current, Type: type }))} />
                      <span className="type-letter">{type}</span><span className="type-description">{type === "L" ? "Low" : type === "M" ? "Medium" : "High"}</span>
                    </label>
                  ))}
                </div>

                <div className="fields-grid">
                  {fields.map(({ key, label, unit }, index) => (
                    <label className="sensor-field" key={key} htmlFor={`sensor-${index}`}>
                      <span className="field-label">{label}<span>{unit}</span></span>
                      <span className="input-shell"><input id={`sensor-${index}`} type="number" step="any" required value={observation[key]} onChange={(event) => updateNumber(key, event.target.value)} inputMode="decimal" /><em>{unit}</em></span>
                    </label>
                  ))}
                </div>

                {predictionError && <p className="form-error" role="alert"><Icon name="alert" size={16} />{predictionError}</p>}
                <div className="form-actions">
                  <button className="button-secondary" type="button" onClick={resetForm}>Reset values</button>
                  <button className="button-primary" type="submit" disabled={isSubmitting || !formValuesValid}>
                    {isSubmitting ? <><span className="spinner" />Evaluating…</> : <>Run prediction <Icon name="arrow" size={16} /></>}
                  </button>
                </div>
                <p className="form-footnote"><Icon name="shield" size={14} /> This result is a model estimate and requires human review.</p>
              </form>
            </section>

            <section className="panel result-panel" aria-live="polite">
              <div className="panel-heading result-heading">
                <div className="section-icon result-icon"><Icon name="pulse" /></div>
                <div><p className="panel-kicker">MODEL OUTPUT</p><h2>Prediction result</h2></div>
                <span className="response-chip">LIVE RESPONSE</span>
              </div>

              {!prediction && !predictionError && (
                <div className="empty-result">
                  <div className="empty-orbit"><span className="orbit-core"><Icon name="pulse" size={26} /></span><i /><b /></div>
                  <p className="empty-title">Awaiting your first prediction</p>
                  <p className="empty-copy">Submit a sensor observation to see the model output and review details here.</p>
                  {isSubmitting && <span className="loading-line"><span className="spinner" /> Evaluating sensor values…</span>}
                </div>
              )}

              {predictionError && !prediction && (
                <div className="result-error"><span className="error-icon"><Icon name="alert" size={21} /></span><strong>Prediction unavailable</strong><p>{predictionError}</p><span>Check API status and input values, then try again.</span></div>
              )}

              {prediction && (
                <div className={`prediction-content ${prediction.prediction === 1 ? "failure" : "normal"}`}>
                  <div className="prediction-status-row"><span className="result-status"><i />{prediction.prediction === 1 ? "REVIEW FLAGGED" : "CLASSIFICATION"}</span><span className="result-time"><Icon name="clock" size={14} /> Just now</span></div>
                  <div className="prediction-main"><span className="prediction-mark"><Icon name={prediction.prediction === 1 ? "alert" : "check"} size={27} /></span><div><span className="prediction-caption">RETURNED CLASS {prediction.prediction}</span><h3>{prediction.prediction_label}</h3></div></div>
                  <div className="score-box"><span><small>MODEL SCORE</small><strong>{formatScorePercent(prediction.model_score.value)}<em>%</em></strong></span><span className="score-note">Uncalibrated<br />model score</span></div>
                  <p className="score-contract">{prediction.model_score.label}</p>
                  <div className="warning-box"><Icon name="alert" size={17} /><p>{prediction.warning}</p></div>
                  {prediction.human_review_required && <div className="human-review-line"><Icon name="shield" size={15} /> Human review required</div>}
                </div>
              )}

              <div className="result-divider" />
              <div className="input-summary-heading"><span>INPUT SUMMARY</span><span>OBSERVATION VALUES</span></div>
              <div className="input-summary-grid">
                <div><span>Type</span><strong>{summaryObservation.Type}</strong></div>
                {fields.map(({ key, label, unit }) => <div key={key}><span>{label}</span><strong>{Number.isFinite(summaryObservation[key]) ? summaryObservation[key] : "—"} <small>{unit}</small></strong></div>)}
              </div>
            </section>
          </div>

          <div className="details-grid">
            <section className="panel model-panel" id="model">
              <div className="panel-heading compact-heading"><div className="section-icon"><Icon name="cpu" /></div><div><p className="panel-kicker">MODEL &amp; API</p><h2>System information</h2></div><a className="docs-link" href={`${API_BASE}/docs`} target="_blank" rel="noreferrer">API docs <Icon name="external" size={13} /></a></div>
              <div className="system-info-grid">
                <div className="info-item"><span>Model</span><strong>{modelInfo?.metadata?.model_name ?? "Unavailable"}</strong></div>
                <div className="info-item"><span>Version</span><strong>{modelInfo?.metadata?.model_version ?? "—"}</strong></div>
                <div className="info-item"><span>Target</span><strong>{modelInfo?.metadata?.target ?? "—"}</strong></div>
                <div className="info-item"><span>API endpoint</span><strong className="mono">127.0.0.1:8000</strong></div>
              </div>
              <div className="feature-list"><span>MODEL INPUTS</span><div>{modelInfo?.feature_schema?.length ? modelInfo.feature_schema.map((feature) => <b key={feature.name}>{feature.name}</b>) : <em>Feature details unavailable until API responds.</em>}</div></div>
            </section>

            <section className="panel guardrails-panel" id="guardrails">
              <div className="panel-heading compact-heading"><div className="section-icon amber-icon"><Icon name="shield" /></div><div><p className="panel-kicker">LIMITATIONS</p><h2>Operational guardrails</h2></div></div>
              <ul className="guardrail-list">
                <li><span className="guardrail-bullet"><Icon name="alert" size={14} /></span><span><strong>Public benchmark only</strong><small>AI4I results do not establish production reliability.</small></span></li>
                <li><span className="guardrail-bullet"><Icon name="clock" size={14} /></span><span><strong>No time-based validation</strong><small>The dataset has no observation timestamp.</small></span></li>
                <li><span className="guardrail-bullet"><Icon name="pulse" size={14} /></span><span><strong>Score is uncalibrated</strong><small>Do not interpret it as calibrated risk.</small></span></li>
                <li><span className="guardrail-bullet"><Icon name="shield" size={14} /></span><span><strong>Human review is mandatory</strong><small>Never use this prototype for autonomous or certified decisions.</small></span></li>
              </ul>
            </section>
          </div>

          <section className="panel activity-panel" id="activity">
            <div className="panel-heading activity-heading"><div className="section-icon"><Icon name="history" /></div><div><p className="panel-kicker">SESSION ACTIVITY</p><h2>Recent predictions</h2></div><span className="session-only">BROWSER SESSION ONLY</span></div>
            {activity.length === 0 ? (
              <div className="empty-activity"><span className="activity-empty-icon"><Icon name="history" size={20} /></span><div><strong>No predictions yet</strong><p>Completed API responses will appear here for this browser session.</p></div></div>
            ) : (
              <div className="table-wrap"><table><thead><tr><th>TIME</th><th>TYPE</th><th>OBSERVATION</th><th>MODEL RESULT</th><th>CLASS</th><th>SCORE · UNCALIBRATED</th></tr></thead><tbody>{activity.map((item) => <tr key={item.id}><td className="time-cell">{item.createdAt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</td><td><span className="type-chip">{item.observation.Type}</span></td><td className="observation-cell">{item.observation["Air temperature [K]"]} K <span>·</span> {item.observation["Rotational speed [rpm]"]} rpm</td><td>{item.response.prediction_label}</td><td><span className={`class-chip ${item.response.prediction === 1 ? "warning" : "safe"}`}>Class {item.response.prediction}</span></td><td className="score-cell">{formatScorePercent(item.response.model_score.value)}%</td></tr>)}</tbody></table></div>
            )}
          </section>

          <footer className="page-footer"><span><span className="footer-mark"><Icon name="cpu" size={13} /></span> MachineGuard AI <i>·</i> C5SIR Task 1</span><span>Experimental decision support <i>·</i> Human review required</span></footer>
        </div>
      </main>
    </div>
  );
}
