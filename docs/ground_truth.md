# Ground truth (answer key, not for the AI)

**Main cause:** In January 2025 Coral Bay cut motor rates by 10%. Drivers under 25 with vehicles worth over TT$250,000 in Chaguanas, San Juan–Laventille and Tunapuna–Piarco became underpriced. Their claim frequency stayed high, so the motor loss ratio rose from about 60% (2024) to about 78% (2026).

How it was planted:

- The cut makes every motor policy 10% cheaper with no change in risk, which on its own lifts the rest of the book from about 57% to about 66%.
- The risky group costs about 3 times what it is charged and claims 2.5 times as often, so its loss ratio is about 150% every year.
- The cut attracted about 1,000 new young customers in those three regions in 2025 and 2026, each with a newer, valuable car (WRX, Civic Type R, C-Class, X5, Prado, RAV4, CR-V). The group grows from about 3% of motor premium in 2024 to about 15% in 2026.
- Settings: `SEGMENT_*`, `YOUNG_INFLUX`, `SEGMENT_RISK_MULTIPLIER` and `SEGMENT_FREQUENCY_MULTIPLIER` in `config.py`.

**Decoy 1:** Flood claims spike every June to November across all lines, worst in flood-zone areas. The pattern is the same each year, so it does not explain the rise.

**Decoy 2:** A small fraud ring through agents AG0017 and AG0044: motor claims reported within days, soon after the policy starts, at round amounts (TT$15,000 to TT$50,000). Real, but too small to move the loss ratio.
