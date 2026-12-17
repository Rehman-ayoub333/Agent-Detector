# Contributing

Thank you for looking. AgentDoctor is a final-year research project with a frozen prompt, a frozen
scorer and a hard USD 20 budget, so a few rules here are stricter than in an ordinary repository.
Please read the two short sections at the end before changing anything under `prompts/`,
`configs/frozen.yaml` or `models/`.

Issues and pull requests are welcome. For anything larger than a fix, open an issue first so we can
agree the approach before you spend time on it.

## Setup

Requires Python 3.12 (pinned in `.python-version`) and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Rehman-ayoub333/Agent-Detector.git
cd Agent-Detector
uv sync --frozen            # the exact locked environment CI uses
```

`--frozen` installs from `uv.lock` without updating it. Use plain `uv sync` only when you intend to
change a dependency, and commit the resulting `uv.lock` in the same commit.

API keys are optional. They are needed only to make real model calls:

```bash
cp .env.example .env        # then paste your keys into .env
uv run agentdoctor keys     # reports set / missing / placeholder, never the value
```

Keys live **only** in `.env`, which is git-ignored. See [SECURITY.md](SECURITY.md).

## Tests

```bash
uv run pytest               # the full suite
uv run ruff check .         # lint
uv run ruff check . --fix   # lint and fix what is safely fixable
```

A bare `uv run pytest` **cannot spend money**: provider tests carry the `live` marker and
`pyproject.toml` deselects them by default. Run them deliberately, and only with a key set:

```bash
uv run pytest -m live       # hits real providers; each live test must cost under $0.01
```

Two groups of tests skip rather than fail depending on your checkout:

- **Tests needing the frozen scorer** skip until you have built the artefacts, because `models/` is
  git-ignored and the four files are 6.7 MB of binary. Build them with
  `uv run agentdoctor scorer run`. CI skips them for the same reason — see `tests/conftest.py`.
- **Live provider tests** skip when the matching key is absent.

A skipped test is reported as skipped. If you see a *failure* on a fresh clone, that is a bug and
worth an issue.

Please add a test with any behaviour change. The suite is the main defence here: several real bugs
in this project were caught by a test rather than by review, including a database delete that was
scoped wider than the insert that followed it.

## Pre-commit hooks

Optional but recommended. Revisions are pinned so the hooks cannot change under you.

```bash
uv tool install pre-commit
pre-commit install               # run on every commit from now on
pre-commit run --all-files       # one pass over the whole repository
```

The hooks are `ruff check --fix` and `ruff format --check`, plus end-of-file and trailing-whitespace
fixers and a check that no large file or private key is committed. They are the same lint CI runs,
so a clean `pre-commit run` means CI will not fail on style. Note that `ruff format` is only
*checked*, never applied: the repository is not fully formatted and reformatting it in one pass
would bury real changes in diff noise.

## Commit style

[Conventional Commits](https://www.conventionalcommits.org/), with a body that explains **why**:

```
type(scope): summary in the imperative, under 72 characters

Why the change was needed, what it measured or fixed, and anything a reader
would otherwise have to reconstruct. Numbers belong here with their source.
```

Types used in this repository: `feat`, `fix`, `test`, `docs`, `chore`, `ci`, `refactor`, `perf`.
Scopes are usually a milestone or a module: `a1`, `m4`, `paper`, `scorer`, `router`, `reports`.

Conventions worth matching:

- **State what was measured, not what was intended.** If a run cost money, say what it cost.
- **Record negative findings.** Several commits here exist mainly to write down something that did
  not work.
- **Never rewrite published history.** No squashing, rebasing, amending or force-pushing on `main`.

## The frozen parts

These files are frozen by SHA-256 in `configs/frozen.yaml` and verified before any paid run:

- `prompts/diagnoser_v0.md` and `prompts/fewshot_wwp_train.json` (prompt freeze, DEC-069)
- the four `models/scorer_*` artefacts (scorer freeze, DEC-073)

Editing any of them fails `uv run agentdoctor freeze` and fails the test suite — including if you
update `configs/frozen.yaml` to match, which is deliberate. A frozen prompt is how the project can
claim a test-set number was not tuned, and that claim is worth exactly as much as its enforcement.
If a prompt genuinely needs to change, it becomes a **new version with a new decision record**, not
an edit.

For the same reason, please do not rename the package, the CLI commands, the database values or the
split files, even where the documentation now uses different words for them. The terminology
decision (DEC-075) changes human-facing text only, on purpose.

## Test-set metrics

The project withholds every test-set metric until the escalation policy is frozen (DEC-060), so
that no modelling choice can be made while a test number is visible. The evaluation code raises an
exception rather than scoring a test split, and reports are expected to say which split they are
on. Please do not add code that computes or prints an accuracy over `testA`, `testB` or the
Who&When Pro `test` split. If you find code that does so by accident, that is a bug worth reporting
— one such query was found and fixed in December 2026.
