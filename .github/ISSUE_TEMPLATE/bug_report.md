---
name: Bug report
about: Something behaves differently from what the code or the docs say
title: "bug: "
labels: bug
assignees: ''
---

**Never paste an API key, a `.env` file or raw trace content into an issue.** Run IDs are fine;
step text is not.

## What happened

<!-- One or two sentences. What did you see? -->

## What you expected instead

<!-- And where that expectation comes from, if a file says so: README, a report, a docstring. -->

## How to reproduce

```bash
# the exact command, including flags
uv run agentdoctor ...
```

Does it happen every time, or only sometimes?

## Output

<!--
Paste the error and the last few lines before it. Trim anything that looks like a key.
If the command printed a projection or a ledger line, include that too.
-->

```
```

## Environment

| | |
|---|---|
| OS | <!-- e.g. Windows 11, Ubuntu 24.04 --> |
| Python | <!-- `uv run python -V` --> |
| Installed with | <!-- `uv sync --frozen` or plain `uv sync` --> |
| Commit | <!-- `git rev-parse --short HEAD` --> |

## Checks

<!-- Please tick what applies; each one rules out a common cause. -->

- [ ] `uv run ruff check .` passes
- [ ] `uv run pytest -q` passes, or I have pasted the failures above
- [ ] `uv run agentdoctor freeze` reports OK
- [ ] I have built the scorer artefacts (`uv run agentdoctor scorer run`), or the failure does not
      involve them

## Anything else

<!--
If this touches cost or the budget, say what `uv run agentdoctor budget` reports.
If it touches a number in a report, name the report and the section.
-->
