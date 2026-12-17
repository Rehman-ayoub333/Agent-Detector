---
name: Feature request
about: Propose a change to what the project does or measures
title: "feat: "
labels: enhancement
assignees: ''
---

## What problem does this solve

<!--
Start with the problem, not the solution. What is hard, wrong or unmeasurable today?
If it is a research gap, say what a reviewer would ask that we currently cannot answer.
-->

## Proposal

<!-- What you think should happen. Rough is fine. -->

## Alternatives you considered

<!-- Including doing nothing, and why that is worse. -->

## Cost

<!--
This project runs under a hard $20 cap and roughly $16.5 of it is left, so anything needing model
calls has to be costed before it is agreed. If it needs none, say "no API calls" and move on.
-->

- API calls needed: <!-- none / how many, on which model, on which split -->
- Estimated cost: <!-- `uv run agentdoctor arms run --arm A1 --set promptdev --dry-run` projects -->

## Does this touch anything frozen

<!-- Tick anything that applies. Any tick means this needs a decision record, not just a PR. -->

- [ ] A frozen prompt (`prompts/`) or `configs/frozen.yaml`
- [ ] The trained scorer (`models/`)
- [ ] A split file or a database value
- [ ] A metric already quoted in `reports/`, `README.md` or `docs/paper/draft.md`
- [ ] None of the above

## Which milestone

<!--
See the roadmap in README.md. Work that belongs to a later milestone is usually better recorded
and scheduled than built early, because the schedule runs to a fixed March 2027 paper gate.
-->
