# Security policy

AgentDoctor is a research repository. It holds no server, no user accounts and no production
deployment, so the realistic risk here is a **leaked API key** rather than a remote exploit.

## Reporting a vulnerability

Please report privately first, not in a public issue:

1. **Preferred:** GitHub's private reporting — *Security* → *Report a vulnerability* on
   [the repository](https://github.com/Rehman-ayoub333/Agent-Detector/security/advisories/new).
2. **Or email:** ranarehman333x@gmail.com with `SECURITY` in the subject.

Please include what you found, how to reproduce it, and what it would let someone do. You will get
an acknowledgement within **7 days**. This is a student project with teaching commitments, so a
fix may take longer than that; you will be told either way, and credited in the fix unless you ask
not to be.

**If you believe a live API key is exposed anywhere in this repository or its history, say so in
the first line of the report.** That gets a same-day response, because the key has to be revoked
before anything else.

## Supported versions

There is no released version and no backport branch. `main` is the only supported state.

## How keys are handled

| Rule | Where it is enforced |
|---|---|
| Keys live only in `.env` | `.env` and `.env.*` are git-ignored; `.env.example` holds placeholders only |
| No key is ever printed | `agentdoctor keys` reports set / missing / placeholder and never the value |
| No key reaches a log or a report | logs are git-ignored; reports are generated from the database |
| The repository is scanned for key-shaped strings | `tests/test_secrets.py`, part of the normal suite |
| CI needs no secret | live provider tests are deselected by default, so the build cannot use a key |

`tests/test_secrets.py` runs on every commit and every CI build. It searches tracked files for each
provider's key prefix followed by a body long enough to be a real key, and allowlists only the
files that document those patterns on purpose.

The whole git history was audited in December 2026: no `.env`, no database, no raw dataset payload
and **zero** key-shaped strings in any blob in any commit. No history has been rewritten.

## If you leak a key

Revoke it at the provider **first**, then clean up:

- Groq: <https://console.groq.com/keys>
- Anthropic: <https://platform.claude.com/>

A key that reached a public commit must be treated as compromised even after the commit is removed,
because it may already have been cloned, cached or indexed. Rotation is the only real fix.

## Out of scope

- The datasets' own content. Who&When and Who&When Pro are third-party research datasets; report
  problems with them to their maintainers.
- Model outputs. A wrong or odd diagnosis from a language model is a research result, not a
  vulnerability.
- Dependency advisories with no reachable path in this code. Report them anyway if you are unsure;
  a note costs nothing.
