def retry_decision(status, method, attempt, retry_after=None, idempotency_key=None):
    """Select a bounded retry for one partner API request after a failed attempt."""
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise ValueError("HTTP status must be an integer from 100 through 599")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError("attempt must be a positive integer")
    if not isinstance(method, str):
        raise ValueError("method must be text")
    if retry_after is not None and (
        isinstance(retry_after, bool)
        or not isinstance(retry_after, int)
        or retry_after < 0
        or retry_after > 3600
    ):
        raise ValueError("retry_after must be whole seconds from 0 through 3600")
    method = method.strip().upper()
    if status not in (429, 502, 503, 504):
        return {"retry": False, "delay_seconds": None, "reason": "status"}
    safe = method in ("GET", "HEAD") or (
        method == "POST"
        and isinstance(idempotency_key, str)
        and bool(idempotency_key.strip())
    )
    if not safe:
        return {"retry": False, "delay_seconds": None, "reason": "method"}
    if attempt >= 8:
        return {"retry": False, "delay_seconds": None, "reason": "attempts"}
    delay = retry_after if retry_after is not None else 2 ** (attempt - 1)
    return {"retry": True, "delay_seconds": min(delay, 30), "reason": "retry"}
