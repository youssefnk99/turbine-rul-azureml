"""Replace the live model without interrupting the service.

The endpoint has two slots, blue and green. The new model goes into the free
slot with no traffic, answers a control request, then receives traffic step by
step. Any failure sends all traffic back to the previous model.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

STEPS = (10, 50, 100)
SLOTS = ("blue", "green")


class RolloutError(RuntimeError):
    pass


def live_slot(traffic: dict[str, int] | None) -> str | None:
    active = {slot: share for slot, share in (traffic or {}).items() if share > 0}
    return max(active, key=active.get) if active else None


def check_answer(raw: str) -> None:
    """The control request holds two engines: number 1 is worn out, number 2 is new."""
    rows = json.loads(raw)
    if isinstance(rows, str):
        rows = json.loads(rows)
    by_unit = {int(r["unit"]): r for r in rows}
    if set(by_unit) != {1, 2}:
        raise RolloutError(f"expected engines 1 and 2, received {sorted(by_unit)}")
    worn, new = by_unit[1], by_unit[2]
    if not (worn["plan_maintenance"] and not new["plan_maintenance"]):
        raise RolloutError(f"wrong decision on the control engines: {rows}")


def when_free(action, pause: float, attempts: int = 20):
    """Run an Azure operation, and wait while another one holds the same object."""
    from azure.core.exceptions import HttpResponseError

    for left in reversed(range(attempts)):
        try:
            return action()
        except HttpResponseError as error:
            if "Conflict" not in str(error) or not left:
                raise
            print("another operation is running, waiting", flush=True)
            time.sleep(pause)


def _set_traffic(client, endpoint_name: str, traffic: dict[str, int]) -> None:
    endpoint = client.online_endpoints.get(endpoint_name)
    endpoint.traffic = traffic
    client.online_endpoints.begin_create_or_update(endpoint).result()


def _control(client, endpoint_name: str, slot: str, request: Path) -> None:
    raw = client.online_endpoints.invoke(
        endpoint_name=endpoint_name, deployment_name=slot, request_file=str(request)
    )
    check_answer(raw)


def container_log(client, endpoint_name: str, slot: str) -> str:
    """The first error raised in the container, or its last lines when there is none."""
    try:
        log = client.online_deployments.get_logs(
            name=slot, endpoint_name=endpoint_name, lines=5000
        ).replace("\\n", "\n")
    except Exception as error:  # the first error matters more than a missing log
        return f"no container log for {slot}: {error}"
    start = log.find("Traceback")
    return log[-3000:] if start < 0 else log[start : start + 6000]


def roll_out(
    client,
    endpoint_name: str,
    make_deployment,
    request: Path,
    steps: tuple[int, ...] = STEPS,
    pause: float = 60,
) -> str:
    """Deploy into the free slot and return its name.

    `make_deployment(slot)` builds the Azure ML deployment for that slot.
    """
    before = client.online_endpoints.get(endpoint_name).traffic or {}
    old = live_slot(before)
    new = next(slot for slot in SLOTS if slot != old)
    if before.get(new):  # an earlier rollout was interrupted halfway
        _set_traffic(client, endpoint_name, {old: 100})
    if new in {d.name for d in client.online_deployments.list(endpoint_name=endpoint_name)}:
        when_free(
            lambda: client.online_deployments.begin_delete(
                name=new, endpoint_name=endpoint_name
            ).result(),
            pause,
        )
    try:
        client.online_deployments.begin_create_or_update(make_deployment(new)).result()
        _control(client, endpoint_name, new, request)
        for share in steps if old else (100,):
            traffic = {new: share} if share == 100 else {new: share, old: 100 - share}
            _set_traffic(client, endpoint_name, traffic)
            print(f"{endpoint_name}: {traffic}", flush=True)
            if share < 100:
                time.sleep(pause)
            _control(client, endpoint_name, new, request)
    except Exception as error:
        if old:
            _set_traffic(client, endpoint_name, {old: 100})
        print(container_log(client, endpoint_name, new), flush=True)
        raise RolloutError(f"{new} refused, traffic stays on {old}: {error}") from error
    if old:
        client.online_deployments.begin_delete(name=old, endpoint_name=endpoint_name).result()
    return new
