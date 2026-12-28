# Privacy and security design

This repository contains **only synthetic notes**. It never needs, stores, or processes
protected health information (PHI). It is built the way a system that *will* touch PHI
should be built, and this page is explicit about what that does and does not cover.

## Trust boundary

Raw notes are read by exactly one step, `cnrag deid`. Indexing, search, the API and any LLM
see only its output. `index_step` in `pipeline.py` has no path to the raw notes.

## What the code already does

| Practice | Implementation |
|---|---|
| Identifiers removed before indexing | Rules and a learned tagger; a token is redacted when either one flags it |
| Recall favored over precision | The tagger uses the lowest threshold that stays inside an over-redaction budget set on a dev hospital |
| No re-identification table | Pseudonyms and date shifts are derived with HMAC-SHA256 from a secret key, so there is no lookup file to leak |
| Weak secrets rejected | Outside the `local` environment the app will not start with the demo secret, a short one, or no API key |
| Questions are redacted too | People type names into search boxes; PHI is removed before search, logging or any LLM call |
| One patient at a time | The patient filter runs before ranking, so a question cannot surface another patient's text |
| Egress check | Before an LLM call, the outgoing text is scanned again; a hit blocks the request |
| Verified citations | Every quote from the LLM must exist word for word in a retrieved chunk, or the answer is discarded |
| Prompt injection | Notes are passed as data, the model has no tools, and output must fit a schema and pass the quote check |
| No text in logs | Logs carry counts and timings. The audit log stores a keyed hash of the question and the cited note ids |
| No data in git | `.gitignore` and a pre-commit hook block notes, models and extracts |
| Least-privilege container | The Docker image runs as a non-root user with data on mounted volumes |

## What it does not do

* **It is not Safe Harbor de-identification.** Safe Harbor removes all elements of dates
  except the year. This project shifts dates to keep the time between events, which in practice
  means relying on Expert Determination or a limited data set with a data use agreement.
* **It misses some identifiers.** The [sample report](sample_evaluation_report.md) shows how
  many. Lowercase names are the hardest case, in notes and in questions.
* **It does not remove rare facts.** An unusual diagnosis or event can identify someone
  even when every name is gone.
* **It has one shared API key**, not user identities or per-patient access rules.

## What a real deployment adds

1. **Business Associate Agreement (BAA)** with every vendor that stores or processes PHI,
   including the LLM provider, plus a check of that model's data retention terms.
2. **Local validation**: label a sample at each hospital, measure recall, and have people review
   released notes on a schedule.
3. **Identity and access**: single sign-on, role-based access, and a check that the user has a
   treatment, payment or operations reason to open that patient's chart.
4. **Encryption** at rest and in transit, with the de-identification secret in a key manager.
5. **Audit retention** per policy (commonly six years) in storage the application cannot edit.
6. **Clinical safety review** before any answer is used in care, and a way to report bad ones.

This document is an engineering checklist, not legal advice.
