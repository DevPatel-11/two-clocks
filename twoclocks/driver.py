"""Replay a trace against an engine and timestamp every commit."""
import time

MAX_COMMITS_PER_STEP = 8
DEADLINE_MS = 90_000
TRIGGER_TOKEN = 4


class ContractViolation(Exception):
    pass


class ReplayTimeout(Exception):
    pass


def replay(engine, fixture, deadline_ms=DEADLINE_MS):
    """Run one trace and return token IDs, arrivals and commit times by request.

    When the fixture has steady requests, the others are held back until a
    steady stream commits its fourth token. Their arrival_ms values are then
    offsets from that instant. The engine never sees the steady flag.
    """
    budget = {r["request_id"]: r["output_tokens"] for r in fixture}
    steady = {r["request_id"] for r in fixture if r.get("steady")}
    tokens = {rid: [] for rid in budget}
    commits = {rid: [] for rid in budget}
    scheduled = {}
    in_step = {}
    stepping = False
    trigger = None

    # (time, fixture index) ordering breaks ties by fixture order.
    released = [(float(r["arrival_ms"]), i) for i, r in enumerate(fixture)
                if not steady or r["request_id"] in steady]
    held = [(float(r["arrival_ms"]), i) for i, r in enumerate(fixture)
            if steady and r["request_id"] not in steady]
    released.sort()

    start = time.perf_counter()

    def now():
        return (time.perf_counter() - start) * 1000.0

    def emit(request_id, token_id):
        nonlocal trigger
        at = now()
        if not stepping:
            raise ContractViolation("emit called outside step")
        if request_id not in scheduled:
            raise ContractViolation(f"commit for a request that has not arrived: {request_id!r}")
        if type(token_id) is not int:
            raise ContractViolation(f"token ID must be a Python int, got {type(token_id).__name__}")
        if len(tokens[request_id]) >= budget[request_id]:
            raise ContractViolation(f"{request_id} exceeded its {budget[request_id]}-token budget")
        in_step[request_id] = in_step.get(request_id, 0) + 1
        if in_step[request_id] > MAX_COMMITS_PER_STEP:
            raise ContractViolation(f"{request_id} committed more than {MAX_COMMITS_PER_STEP} tokens in a step")
        tokens[request_id].append(token_id)
        commits[request_id].append(at)
        if trigger is None and request_id in steady and len(tokens[request_id]) == TRIGGER_TOKEN:
            trigger = at

    while True:
        if trigger is not None and held:
            released = sorted(released + [(trigger + offset, i) for offset, i in held])
            held = []

        arrivals = []
        clock = now()
        while released and released[0][0] <= clock:
            at, i = released.pop(0)
            request = {k: fixture[i][k] for k in ("request_id", "prompt_ids", "output_tokens")}
            request["prompt_ids"] = list(request["prompt_ids"])
            request["arrival_ms"] = at
            scheduled[request["request_id"]] = at
            arrivals.append(request)

        if not any(len(tokens[rid]) < budget[rid] for rid in scheduled):
            if not released and not held:
                break
            if not released:
                raise ContractViolation("trigger never fired, so held requests cannot arrive")
            time.sleep(max(0.0, released[0][0] - now()) / 1000.0)
            continue

        in_step.clear()
        stepping = True
        engine.step(arrivals, emit)
        stepping = False
        if now() > deadline_ms:
            raise ReplayTimeout(f"replay passed {deadline_ms} ms")

    return {"token_ids": tokens, "scheduled_arrival_ms": scheduled, "commit_ms": commits}
