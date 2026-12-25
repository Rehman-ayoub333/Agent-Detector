# Arm runs

Appended by `agentdoctor arms run`, one row per finished run. The database holds the predictions
and the cost ledger but is not committed (it contains raw trace text), so without this file the
repository would carry no record of which runs actually happened.

**No accuracy metric appears here.** DEC-060 withholds every test-set metric until after the
router freeze, and a file in git is exactly the place such a number would leak from. The columns
are deliberately limited to what a run *cost* and how it behaved.

`abstain` is not the same column as `invalid`: an unrepairable schema failure is counted as
invalid, but a run can also abstain with perfectly valid JSON, and DEC-034's 5% ceiling is about
abstentions. They coincided until 19 Dec 2026, when A3 recorded **two abstentions and zero
invalids** — and the row said `0`, because only `n_invalid_json` was ever written. Since the
database is not committed, that made the committed record silently understate the quantity the
escalation-policy freeze gates on. Rows written before the column existed carry `—`.

| finished (UTC) | arm | set | prompt | runs | calls | cached | trimmed | invalid | abstain | list $ | paid $ | batch / turnaround |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| (reconstructed) | A1 | promptdev | `71f39b0e3c38` | 30 | 32 | — | 2 | 2 | — | 0.0251 | 0.0251 | — |
| (reconstructed) | A2 | promptdev | `71f39b0e3c38` | 30 | 30 | — | 2 | 0 | — | 0.2040 | 0.2040 | — |
| (reconstructed) | A2 | routerfit | `71f39b0e3c38` | 100 | 100 | 0 | — | 0 | — | 0.6368 | 0.6368 | `msgbatch_0154QySoHEwGQjSGLZeYABKk` / 193 s |
| (reconstructed) | A2 | testB | `71f39b0e3c38` | 120 | 120 | 0 | — | 0 | — | 0.7406 | 0.7406 | `msgbatch_018M7ym8NA1GCHYJ2wYvbWzS` / 184 s |
| 2026-12-13 08:46 | A2 | testA | `71f39b0e3c38` | 184 | 184 | 0 | 37 | 0 | — | 1.4963 | 1.4963 | `msgbatch_01P47pV1srJse67BrJPwkhkM` / 1188 s |

*Rows marked `(reconstructed)` were added from the database after the fact: the run log was written partway through the 13 December session, so earlier runs did not record themselves. The two batch rows are costed from their own `experiments` row rather than from the purpose total, because `test_arms` covers Test B and Test A together and a purpose total would count Test A twice. `—` marks a column the database cannot answer retrospectively.*
| 2026-12-14 09:02 | A1 | routerfit | `71f39b0e3c38` | 89 | 89 | 49 | 0 | 0 | — | 0.0300 | 0.0300 | — |
| 2026-12-15 13:58 | A1 | routerfit | `71f39b0e3c38` | 100 | 100 | 89 | 0 | 0 | — | 0.0071 | 0.0071 | — |
| 2026-12-15 14:36 | A1 | testB | `71f39b0e3c38` | 34 | 34 | 0 | 0 | 0 | — | 0.0296 | 0.0296 | — |
| 2026-12-15 15:36 | A1 | testB | `71f39b0e3c38` | 23 | 23 | 22 | 0 | 0 | — | 0.0011 | 0.0011 | — |
| 2026-12-16 10:01 | A1 | routerfit | `71f39b0e3c38` | 100 | 100 | 97 | 3 | 0 | — | 0.0039 | 0.0039 | — |
| 2026-12-16 10:42 | A1 | testB | `71f39b0e3c38` | 73 | 73 | 73 | 0 | 0 | — | 0.0000 | 0.0000 | — |
| 2026-12-17 11:16 | A1 | testB | `71f39b0e3c38` | 119 | 119 | 73 | 1 | 0 | — | 0.0349 | 0.0349 | — |
| 2026-12-17 14:25 | A1 | testB | `71f39b0e3c38` | 120 | 120 | 119 | 0 | 0 | — | 0.0006 | 0.0006 | — |
| 2026-12-18 09:05 | A4 | routerfit | `71f39b0e3c38` | 3 | 3 | 0 | 0 | 0 | — | 0.0232 | 0.0232 | `msgbatch_01Dg46GTVdKqxs6EQ61VitnK` / 114 s |
| 2026-12-18 09:09 | A4 | routerfit | `71f39b0e3c38` | 100 | 100 | 0 | 0 | 1 | — | 0.5486 | 0.5486 | `msgbatch_01BjDq6gx1vqVJBiFJqHRY6q` / 212 s |
| 2026-12-18 09:46 | A1 | testA | `71f39b0e3c38` | 43 | 43 | 0 | 0 | 0 | — | 0.0360 | 0.0360 | — |
| 2026-12-18 10:37 | A1 | val | `71f39b0e3c38` | 3 | 3 | 0 | 0 | 0 | — | 0.0000 | 0.0000 | — |
| 2026-12-19 15:00 | A3 | routerfit | `71f39b0e3c38` | 46 | 46 | 0 | 0 | 0 | 2 | 0.0331 | 0.0331 | — |
| 2026-12-19 15:29 | A3 | routerfit | `71f39b0e3c38` | 47 | 47 | 44 | 0 | 0 | 0 | 0.0024 | 0.0024 | — |
| 2026-12-20 15:48 | A3 | routerfit | `71f39b0e3c38` | 86 | 86 | 86 | 0 | 0 | 0 | 0.0000 | 0.0000 | — |
| 2026-12-20 16:00 | A3 | routerfit | `71f39b0e3c38` | 92 | 92 | 92 | 0 | 0 | 1 | 0.0000 | 0.0000 | — |
| 2026-12-21 15:44 | A3 | routerfit | `71f39b0e3c38` | 100 | 100 | 92 | 0 | 0 | 1 | 0.0047 | 0.0047 | — |
| 2026-12-21 16:39 | A1 | testA | `71f39b0e3c38` | 76 | 76 | 41 | 0 | 0 | 1 | 0.0317 | 0.0317 | — |
| 2026-12-22 10:35 | A1 | testA | `71f39b0e3c38` | 116 | 116 | 75 | 0 | 0 | 1 | 0.0371 | 0.0371 | — |
| 2026-12-23 11:16 | A1 | testA | `71f39b0e3c38` | 184 | 184 | 124 | 36 | 0 | 2 | 0.0826 | 0.0826 | — |
| 2026-12-23 11:17 | A1 | testA | `71f39b0e3c38` | 184 | 184 | 183 | 1 | 0 | 1 | 0.0016 | 0.0016 | — |
| 2026-12-23 11:18 | A1 | testA | `71f39b0e3c38` | 184 | 184 | 184 | 0 | 0 | 1 | 0.0000 | 0.0000 | — |
| 2026-12-23 11:23 | A3 | routerfit | `71f39b0e3c38` | 100 | 200 | 0 | 0 | 0 | 4 | 0.1428 | 0.1428 | — |
| 2026-12-23 11:29 | A1 | routerfit | `71f39b0e3c38` | 100 | 200 | 0 | 6 | 0 | 3 | 0.1590 | 0.1590 | — |
| 2026-12-23 11:35 | A1 | testB | `71f39b0e3c38` | 120 | 240 | 0 | 2 | 0 | 6 | 0.1883 | 0.1883 | — |
| 2026-12-23 11:44 | A3 | testB | `71f39b0e3c38` | 120 | 360 | 0 | 0 | 0 | 7 | 0.2656 | 0.2656 | — |
| 2026-12-23 11:58 | A1 | testA | `71f39b0e3c38` | 184 | 368 | 350 | 8 | 0 | 7 | 0.0188 | 0.0188 | — |
| 2026-12-23 12:05 | A3 | testA | `71f39b0e3c38` | 80 | 240 | 69 | 0 | 0 | 4 | 0.1323 | 0.1323 | — |
| 2026-12-23 12:09 | A3 | testA | `71f39b0e3c38` | 184 | 184 | 93 | 9 | 0 | 4 | 0.0888 | 0.0888 | — |
| 2026-12-23 12:12 | A3 | testA | `71f39b0e3c38` | 184 | 184 | 80 | 9 | 0 | 2 | 0.1014 | 0.1014 | — |
| 2026-12-23 12:17 | A3 | testA | `71f39b0e3c38` | 184 | 184 | 79 | 9 | 0 | 4 | 0.0982 | 0.0982 | — |
| 2026-12-23 12:23 | A4 | testB | `71f39b0e3c38` | 120 | 120 | 0 | 0 | 1 | 1 | 0.6982 | 0.6982 | `msgbatch_017127uHcd2VwYzwgw1kpaNy` / 161 s |
| 2026-12-23 12:26 | A4 | testA | `71f39b0e3c38` | 184 | 184 | 0 | 9 | 0 | 0 | 1.2212 | 1.2212 | `msgbatch_01MLH8EyhY1F2DGXfNSBAZKH` / 109 s |
| 2026-12-24 16:07 | A5 | routerfit | `71f39b0e3c38` | 100 | 100 | 0 | 0 | 0 | 100 | 0.0000 | 0.0000 | — |
| 2026-12-24 16:16 | A5 | routerfit | `71f39b0e3c38` | 100 | 100 | 0 | 0 | 0 | 0 | 0.1388 | 0.1388 | — |
| 2026-12-24 16:21 | A5 | testB | `71f39b0e3c38` | 120 | 120 | 0 | 0 | 0 | 0 | 0.1739 | 0.1739 | — |
| 2026-12-24 16:25 | A5 | testA | `71f39b0e3c38` | 184 | 184 | 0 | 9 | 0 | 0 | 0.2862 | 0.2862 | — |
| 2026-12-25 09:19 | A3 | third_cal | `71f39b0e3c38` | 5 | 5 | 0 | 0 | 0 | 5 | 0.0000 | 0.0000 | — |
| 2026-12-25 09:22 | A3 | third_cal | `71f39b0e3c38` | 5 | 5 | 0 | 0 | 0 | 0 | 0.0040 | 0.0040 | — |
| 2026-12-25 10:22 | A3 | third_cal | `71f39b0e3c38` | 120 | 120 | 5 | 1 | 0 | 1 | 0.1049 | 0.1049 | — |
| 2026-12-25 10:32 | A3 | third_test | `71f39b0e3c38` | 280 | 280 | 0 | 0 | 0 | 4 | 0.2483 | 0.2483 | — |
| 2026-12-25 11:34 | A6 | third_cal | `71f39b0e3c38` | 5 | 5 | 0 | 0 | 0 | 0 | 0.0016 | 0.0016 | `msgbatch_015Vz2eUYwxtVD5JfcntntGt` / 2087 s |
| 2026-12-25 11:41 | A6 | third_cal | `71f39b0e3c38` | 5 | 5 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 |  / 0 s |
| 2026-12-25 11:47 | A6 | third_cal | `71f39b0e3c38` | 120 | 120 | 0 | 1 | 3 | 4 | 0.0372 | 0.0372 | `msgbatch_01G96yt2as7YnhQ5nvQmLwnx` / 371 s |
| 2026-12-25 11:51 | A6 | third_test | `71f39b0e3c38` | 280 | 280 | 0 | 0 | 6 | 12 | 0.0882 | 0.0882 | `msgbatch_01PgcQdhQVq8MsFwEizrPJb4` / 231 s |
| 2026-12-25 12:05 | A7 | third_cal | `71f39b0e3c38` | 5 | 5 | 0 | 0 | 0 | 0 | 0.0858 | 0.0858 | `msgbatch_01ErTLu7KzQ5gAxstdA7jd8R` / 116 s |
| 2026-12-25 12:06 | A7 | third_cal | `71f39b0e3c38` | 5 | 5 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 |  / 0 s |
| 2026-12-25 13:38 | A4 | third_cal | `71f39b0e3c38` | 5 | 5 | 0 | 0 | 5 | 5 | 0.0323 | 0.0323 | `msgbatch_01GcdfsJn8TgA54eva29rXs3` / 12 s |
| 2026-12-25 13:40 | A4 | third_cal | `71f39b0e3c38` | 5 | 5 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 |  / 0 s |
| 2026-12-25 13:41 | A3 | third_cal | `71f39b0e3c38` | 5 | 5 | 5 | 0 | 0 | 0 | 0.0000 | 0.0000 | — |
| 2026-12-25 13:41 | A4 | third_cal | `71f39b0e3c38` | 5 | 5 | 0 | 0 | 0 | 0 | 0.0000 | 0.0000 |  / 0 s |
| 2026-12-25 13:41 | A3 | third_cal | `71f39b0e3c38` | 120 | 120 | 119 | 0 | 0 | 0 | 0.0008 | 0.0008 | — |
| 2026-12-25 13:41 | A3 | third_test | `71f39b0e3c38` | 280 | 280 | 277 | 0 | 0 | 1 | 0.0026 | 0.0026 | — |
| 2026-12-25 13:44 | A4 | third_cal | `71f39b0e3c38` | 120 | 120 | 0 | 1 | 3 | 11 | 0.7536 | 0.7536 | `msgbatch_01LQWciQ2WpkxcvUd76cQbvG` / 145 s |
| 2026-12-25 13:53 | A4 | third_test | `71f39b0e3c38` | 140 | 140 | 0 | 0 | 2 | 2 | 0.8994 | 0.8994 | `msgbatch_01RpQ5LCCwvYjTaK9aUcCYr3` / 446 s |
| 2026-12-25 14:02 | A4 | third_test | `71f39b0e3c38` | 280 | 280 | 0 | 0 | 4 | 5 | 0.8912 | 0.8912 | `msgbatch_01FN8roUNrFngVwc3hUtSjm1` / 110 s |
