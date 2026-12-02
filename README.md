# Pinning the model: evals as a CI gate

A tiny support-ticket classifier (`app/classifier.py`) calling a **pinned** Gemini model
(`gemini-3.1-flash-lite`, free tier), plus 12 eval cases (`evals/cases.json`) run by GitHub Actions
on every PR, every push to main, and every night.

- The pinned model ID lives in `env.MODEL` in `.github/workflows/evals.yml` (and as the default in the app).
- Pass threshold: 90% accuracy (`EVAL_THRESHOLD`). Below that the job exits 1 and the pipeline goes red.
- Demo: Actions tab -> "LLM evals" -> Run workflow -> tick **simulate_drift** -> pipeline goes red.
- Needs one repo secret: `GEMINI_API_KEY` (free key from Google AI Studio). Demo data is made up.

Run locally:

    export GEMINI_API_KEY=...
    python evals/run_evals.py
    SIMULATE_DRIFT=1 python evals/run_evals.py   # should fail
