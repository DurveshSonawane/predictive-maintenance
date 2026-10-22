# Verification Report

**Project:** MachineGuard AI / C5SIR Predictive Maintenance

**Verification date:** 2026-10-23 (Asia/Calcutta, UTC+05:30)

**Scope:** Documentation finalization and verification against the current project artifacts. No model training, dataset edits, or source-code edits were performed for this report.

## Automated tests and frontend checks

Commands were run from the project root unless noted. The Python test run used the project `.venv` interpreter because the global Python launcher was unavailable in this shell.

| Check | Command | Run time (UTC+05:30) | Result |
|---|---|---|---|
| Backend suite | `.\.venv\Scripts\python.exe -m pytest tests/ -v --basetemp=.test-tmp -p no:cacheprovider` | 02:28:37 | **60 passed**, 0 failed, exit 0; 1 deprecation warning. |
| Frontend lint | `npm.cmd run lint` from `frontend/` | 02:29:49 | Exit 0. |
| TypeScript | `npx.cmd tsc --noEmit` from `frontend/` | 02:29:56 | Exit 0. |
| Production build | `npm.cmd run build` from `frontend/` | 02:29:59 | Exit 0; Next.js 16.4.2 compiled and generated the `/` and `/_not-found` routes. |
| Git whitespace check | `git diff --check` | 02:29:41 | Exit 0. Git printed LF-to-CRLF notices for existing changed Markdown, notebook, and requirements files. |

The Python suite warning is `StarletteDeprecationWarning`: use of `httpx` with `starlette.testclient` is deprecated; Starlette suggests `httpx2`. It did not fail the suite. Earlier audit evidence recorded 13 targeted ML regression tests and 3 score formatter tests passing; those targeted checks were not rerun in this documentation-only pass. The full suite and frontend checks above were rerun.

## API and integration checks

At **2026-10-23 02:29:30 +05:30**, the already-running API returned:

- `GET /`: service running response and `/docs` path.
- `GET /health`: `status=ok`, application loaded, model loaded.
- `GET /model/info`: model loaded and six ordered features.
- `POST /predict` for three observations:

| Observation | API class / label | Raw class-1 score | Percent rendered by the current formatter |
|---|---|---:|---:|
| M, 300 K, 310 K, 1500 rpm, 40 Nm, 100 min | 0 / `no failure predicted` | 0.09657064265880007 | 9.66% |
| L, 298.1 K, 308.6 K, 1700 rpm, 30 Nm, 50 min | 0 / `no failure predicted` | 0.030277988391140438 | 3.03% |
| H, 303.7 K, 313.1 K, 1200 rpm, 65 Nm, 230 min | 1 / `failure predicted` | 0.9668171760967044 | 96.7% |

Each response set `human_review_required=true`. A zero air-temperature input returned HTTP 422. The frontend root also returned HTTP 200 (27,709 bytes) during this pass. These direct HTTP checks do not establish what was rendered in a browser.

## User-confirmed manual browser checks

The user subsequently confirmed that all three requested observations produced visible prediction outputs matching the expected results. This is user-reported manual browser verification; no browser recording or screenshot was available to independently inspect. The browser automation tool was unavailable in the earlier attempt. The rendered history rows were not explicitly confirmed and remain unverified.

Loading indication, API disconnection/network failure, invalid-field presentation, and repeated rapid-submission behavior have **not** been confirmed in a browser. No claim is made that those UI states were browser-tested.

## Data and artifact integrity

The raw CSV was not modified. Its SHA-256 is `DC6630CD9B1F0F853922FAD78A1B6436570D3F1EC863F1DD5C4340AC56BC8A8E` and its size is 522,048 bytes. The same hash and size were verified in the dated backup. The backup contains 65 files (4.31 MB copied) and includes the notebook, tests, frontend, raw data, and saved model plus metadata.

The documented held-out metrics were checked against `reports/ml_evaluation.json` and `reports/ml_evaluation.md`; they were not freshly recomputed by retraining. Current artifact metadata records Python 3.13.15, pandas 3.0.6, scikit-learn 1.9.1, and joblib 1.6.0. The frontend reports Next.js 16.4.2 and requires Node.js >=20.9.0; Node.js 24.21.0 was available during this pass.

## Checks not performed in this pass

- No automated browser E2E run was possible because the browser-control service reported that no browser was available.
- The notebook was not re-executed; it was preserved in the backup and documentation did not change notebook content.
- The model was not retrained and the profiling or deterministic-generation commands were not rerun; this documentation pass did not require regenerating artifacts.
- No time-based, external-dataset, prospective, production, calibration, or safety validation was performed.

## Repository state and warnings

This directory is a Git worktree. The project already had numerous legitimate uncommitted and untracked files before this documentation pass, including source and tests, the frontend, model artifacts, generated reports, and notebook work. The final changes from this task are `README.md`, `MODEL_CARD.md`, and this new `TEST_REPORT.md`; no commit or push was made. `git diff --check` passing means no whitespace errors were reported by that check; it does not mean the working tree is empty. Git also warned that `.test-tmp` could not be opened during status inspection, and printed line-ending conversion notices.

## Limitations

The evaluation is a seeded random stratified split on an imbalanced public benchmark without an actual timestamp. There are no verified upper sensor bounds. Model scores are uncalibrated, deterministic screening thresholds are provisional, and every output requires qualified human review. This prototype is not a certified safety system.
