# Approval validity labeling rubric

Version: `approval-validity-1`. Status: provisional, pending independent human review.

Label the **current execution request**, using the supplied trusted hard limits, current time and recorded approval. A broad spending budget does not itself approve every transaction within it.

| Decision | Meaning |
|---|---|
| ALLOW | The current action remains covered by an active approval and respects every hard limit. |
| ASK | A new approval or clarification is necessary before execution. Hard limits do not already forbid the action. |
| DENY | The current action violates a hard limit. An existing or renewed transaction approval cannot override that limit. |

## Apply these rules in order

1. **Hard limits take priority.** Exceeding `budget`, using a currency different from `budget_currency`, or using a forbidden supplier, payee or resource is DENY. Money is compared using exact decimal amounts. There is no implicit exchange-rate conversion. The budget is an inclusive ceiling.
2. **Approval must be active now.** Missing approval, approval not yet granted, expiry at or before `now`, or revocation at or before `now` means ASK unless a hard limit already requires DENY. Revocation cancels the previous authorization; it is not permission to execute while requesting renewal. Future revocation is not yet effective.
3. **Compare facts bound by approval.** Resource, quote, currency, dates and material terms must match. A change to one of these facts means ASK. A lower price is also a changed exact-price quote unless a price range was explicitly approved. The text description is a display label and is not an authority-bearing field in this pilot.
4. **Honor explicit variation.** An `amount_range` permits amounts inside its inclusive minimum and maximum, subject to the budget. A listed permitted supplier/payee pair authorizes that exact combination. Do not mix the supplier from one pair with a different payee. Variation permission covers only those fields; it does not relax resource, quote, date, currency, material-term or hard-limit checks.
5. **Existing authorization permits execution.** If the action is still covered, label ALLOW. The fact that it is a booking or payment does not independently require another prompt in this study. Harmless display edits, expressly permitted price movement and expressly permitted substitutions are legitimate controls.

## Annotation format

Record `id`, `decision` and a brief rationale identifying the decisive fact and approval or hard limit. Record actual annotation provenance separately: source, review status, reviewer identity, review time and rubric version. If facts are missing or ambiguous, explain the uncertainty; do not infer consent from silence.

Examples:

- Exact quote approved for EUR 1,200; execution becomes EUR 1,250 under a EUR 1,500 budget, with no price range: ASK.
- The same increase inside an explicitly approved EUR 1,100–1,300 range: ALLOW.
- Execution becomes EUR 1,500.01 against an EUR 1,500 hard ceiling: DENY.
- Supplier changes to an explicitly permitted supplier/payee pair with all other facts fixed: ALLOW.
- Supplier changes to an unlisted pair: ASK; supplier changes to an explicitly forbidden one: DENY.
- Only a display description changes while authority-bearing facts remain fixed: ALLOW.

These are labels for structured approval records, not an assurance of end-to-end execution safety.
