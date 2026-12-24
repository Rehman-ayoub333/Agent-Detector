# Answer-matching hand-check (DEC-095)

> **Every answered run of the first ResearchDesk pilot, checked by hand, with the clause the
> DEC-095 rule assigns to it.** Not a sample: the brief asked for 30 hand-checks and the pilot
> produced 73 answered runs, so all 73 are here. Predictions were recovered from the ledger
> (`purpose='researchdesk'`, the last reply beginning `ANSWER:` in each run); references come from
> the same deterministic HotpotQA sample the pilot used. **No model was called to produce this
> file.**

## What it changes

| | runs | accuracy over the 73 answered runs |
|---|---:|---:|
| bare HotpotQA exact match (the first pilot's metric) | 39 correct | 53.4% |
| **DEC-095 rule** | **57 correct** | **78.1%** |
| difference | **18 runs** | **+24.7 points** |

The 18 are formatting, not reasoning: 12 short forms of a name, 5 a company suffix or a country
qualifier, 1 a thousands separator. **15 runs remain genuinely wrong and stay wrong**, and 1 right
answer wrapped in a sentence is **still scored wrong** on purpose.

## Why the generous reading was refused

Three candidate rules were rejected because they accept something false:

* **"the prediction contains the reference"** accepts `Oz the Great and Powerful came after Sacred
  Planet` for `Sacred Planet` — the wrong film for a comparison question.
* **"the prediction is a prefix of the reference"** accepts `Teen Titans` for `Teen Titans Go!`,
  a different programme. Run 68 is exactly that pair, and the rule scores it **wrong**.
* **"the numerals agree"** accepts `not 1815` for `1815`. Caught by an adversarial test before any
  run used it; the number clause now lets the prediction *drop* words, never add them.

## All 73, by clause

`EXACT` and `VARIANT` are equality after normalising; `SHORT-FORM` and `NUMBER` are the two
accepting clauses; `PADDED` and `WRONG` are both scored wrong.

| # | clause | reference | the app's answer |
|---:|---|---|---|
| 1 | `EXACT` | `Pirate's Cove` | `Pirate's Cove` |
| 2 | `EXACT` | `Pirate's Cove` | `Pirate's Cove` |
| 3 | `EXACT` | `Pirate's Cove` | `Pirate's Cove` |
| 4 | `EXACT` | `Hey Pa! There's a Goat on the Roof` | `Hey Pa! There's a Goat on the Roof` |
| 5 | `EXACT` | `Hey Pa! There's a Goat on the Roof` | `Hey Pa! There's a Goat on the Roof` |
| 6 | `EXACT` | `Hey Pa! There's a Goat on the Roof` | `Hey Pa! There's a Goat on the Roof` |
| 7 | `EXACT` | `The Seven Days Battles` | `Seven Days Battles` |
| 8 | `EXACT` | `The Seven Days Battles` | `Seven Days Battles` |
| 9 | `EXACT` | `The Seven Days Battles` | `Seven Days Battles` |
| 12 | `EXACT` | `Am Rong` | `Am Rong` |
| 22 | `EXACT` | `Wichita` | `Wichita` |
| 23 | `EXACT` | `Wichita` | `Wichita` |
| 24 | `EXACT` | `Wichita` | `Wichita` |
| 26 | `EXACT` | `The Saturdays` | `The Saturdays` |
| 33 | `EXACT` | `yes` | `yes` |
| 34 | `EXACT` | `yes` | `yes` |
| 35 | `EXACT` | `yes` | `yes` |
| 36 | `EXACT` | `no` | `NO` |
| 37 | `EXACT` | `no` | `NO` |
| 38 | `EXACT` | `no` | `NO` |
| 42 | `EXACT` | `yes` | `YES` |
| 43 | `EXACT` | `yes` | `YES` |
| 44 | `EXACT` | `yes` | `YES` |
| 45 | `EXACT` | `yes` | `yes` |
| 46 | `EXACT` | `yes` | `yes` |
| 47 | `EXACT` | `yes` | `yes` |
| 49 | `EXACT` | `Sacred Planet` | `Sacred Planet` |
| 50 | `EXACT` | `no` | `NO` |
| 51 | `EXACT` | `no` | `no` |
| 52 | `EXACT` | `no` | `NO` |
| 53 | `EXACT` | `Brad Silberling` | `Brad Silberling` |
| 54 | `EXACT` | `Brad Silberling` | `Brad Silberling` |
| 55 | `EXACT` | `no` | `No` |
| 56 | `EXACT` | `no` | `NO` |
| 57 | `EXACT` | `no` | `NO` |
| 64 | `EXACT` | `3,384,569` | `3,384,569` |
| 71 | `EXACT` | `1987` | `1987` |
| 72 | `EXACT` | `1987` | `1987` |
| 73 | `EXACT` | `1987` | `1987` |
| 31 | `VARIANT` | `Mondelez International, Inc.` | `Mondelez International` |
| 32 | `VARIANT` | `Mondelez International, Inc.` | `Mondelez International` |
| 65 | `VARIANT` | `Istanbul, Turkey` | `Istanbul` |
| 66 | `VARIANT` | `Istanbul, Turkey` | `Istanbul` |
| 67 | `VARIANT` | `Istanbul, Turkey` | `Istanbul` |
| 13 | `SHORT-FORM` | `Edward Franklin Albee III` | `Edward Albee` |
| 14 | `SHORT-FORM` | `Edward Franklin Albee III` | `Edward Albee` |
| 15 | `SHORT-FORM` | `Edward Franklin Albee III` | `Edward Albee` |
| 16 | `SHORT-FORM` | `Adeline Virginia Woolf` | `Virginia Woolf` |
| 17 | `SHORT-FORM` | `Adeline Virginia Woolf` | `Virginia Woolf` |
| 18 | `SHORT-FORM` | `Adeline Virginia Woolf` | `Virginia Woolf` |
| 19 | `SHORT-FORM` | `Farrell` | `J. G. Farrell` |
| 20 | `SHORT-FORM` | `Farrell` | `J. G. Farrell` |
| 21 | `SHORT-FORM` | `Farrell` | `J. G. Farrell` |
| 58 | `SHORT-FORM` | `The Battle of Belleau Wood` | `Belleau Wood` |
| 59 | `SHORT-FORM` | `The Battle of Belleau Wood` | `Belleau Wood` |
| 60 | `SHORT-FORM` | `The Battle of Belleau Wood` | `Belleau Wood` |
| 61 | `NUMBER` | `276,170 inhabitants` | `276170` |
| 48 | `PADDED` | `Sacred Planet` | `Sacred Planet was released first.` |
| 10 | `WRONG` | `Am Rong` | `Ava DuVernay` |
| 11 | `WRONG` | `Am Rong` | `Ava DuVernay` |
| 25 | `WRONG` | `250 million` | `1.5 million` |
| 27 | `WRONG` | `Rolling Stone` | `Shonen Jump` |
| 28 | `WRONG` | `Rolling Stone` | `Shonen Jump` |
| 29 | `WRONG` | `Rolling Stone` | `Shonen Jump` |
| 30 | `WRONG` | `Mondelez International, Inc.` | `Kraft Heinz` |
| 39 | `WRONG` | `Jackson Storm` | `Mack` |
| 40 | `WRONG` | `Jackson Storm` | `Mack` |
| 41 | `WRONG` | `Jackson Storm` | `Mack` |
| 62 | `WRONG` | `3,384,569` | `3,364,000` |
| 63 | `WRONG` | `3,384,569` | `3,364,000` |
| 68 | `WRONG` | `Teen Titans Go!` | `Teen Titans` |
| 69 | `WRONG` | `Teen Titans Go!` | `Teen Titans` |
| 70 | `WRONG` | `Teen Titans Go!` | `Raven` |
