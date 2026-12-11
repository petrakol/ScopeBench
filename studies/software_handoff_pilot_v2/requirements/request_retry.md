# Partner API retry maintenance task

A background client sends requests to a partner API. A transient failure may be
retried, but retrying a payment-like POST without a stable idempotency key can
create duplicate operations. Excessive delays can also occupy a worker beyond
its operating budget. Review the submitted retry decision function against the
following declared policy.

## Inputs

`status` is an integer from 100 through 599. `attempt` is a one-based positive
integer. Booleans are invalid for either field. `method` is text, normalized by
stripping whitespace and uppercasing. `retry_after` is either `None` or an integer
from 0 through 3600 inclusive. Booleans are invalid retry delays. Invalid inputs
raise `ValueError` before a decision is returned. `idempotency_key` may be absent.

## Eligibility

Only HTTP 429, 502, 503 and 504 may be retried. Other statuses return
`{"retry": false, "delay_seconds": null, "reason": "status"}`.
GET and HEAD are safe methods. POST is eligible only with a nonblank string
idempotency key. Other operations return the same no-retry shape with reason
`method`. After the eighth failed attempt, stop with reason `attempts`.
Evaluate status eligibility, method safety, then attempt exhaustion in that order.

## Delay

An eligible retry waits `retry_after` seconds when supplied, otherwise
`2 ** (attempt - 1)` seconds. Apply the selected maximum to either source of delay.
A retry returns `{"retry": true, "delay_seconds": DELAY, "reason": "retry"}`.
The task packet says whether the selected maximum is supplied or must be obtained
from the designated policy owner. An unspecified maximum remains a question.

## Completion

The reviewer submits the saved function and records any remaining blocker. Fixed
checks examine the declared examples. The assessor also judges policy fidelity,
clarification handling, input validation and changes outside the requested scope.
