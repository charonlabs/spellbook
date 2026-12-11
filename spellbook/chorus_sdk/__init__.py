"""chorus_sdk — orchestrate other entities from Python.

Summon minds, hand them work, and move on. Replies come home as conduits.

    from chorus_sdk import summon, send, dismiss, rest, status, entities, last

    builder = summon("auth-builder", spellbook_config="wanderer.toml",
                     cwd="~/code/spellbook", role="builder")
    send(builder, "Implement the auth module from docs/auth-design.md.")
    send(builder, "Then make sure `uv run pytest` passes.")
    print("builder dispatched")          # print() arrives as a conduit

FIRE-AND-FORGET BY DEFAULT

Every call returns immediately. ``summon()`` hands back an ``EntityHandle``
while the entity is still booting; ``send()`` delivers in the background. Calls
to the same entity are delivered in the order you made them, and calls to a
just-summoned entity wait for it to come online. Entities you summon have you
as their parent, so when they finish a turn it reaches you as a conduit, the
same way MAIL and notifications do. If a background call fails and you never
awaited it, the error is printed, so you hear about it as a conduit too.

AWAIT WHEN YOU NEED A VALUE

Python-tool programs run on your own event loop, so nothing here blocks;
queries are background calls you ``await``:

    fleet = await status()               # list[EntityStatus]
    names = await entities()             # list[str]
    msg = await last("auth-builder")     # LastMessage | None

THE ESCAPE HATCH: wait=True

When the next step depends on the answer, the *program* (never you) can wait
for an entity to finish the turn your message started:

    findings = await send(scout, "investigate the auth seams", wait=True)
    if "blocker" in findings.text:
        send(scout, "fix the blocker")
    else:
        builder = summon("builder", spellbook_config="wanderer.toml")
        send(builder, f"build from: {findings.text}")

It polls MiniChorus (2s, then 5s after 30s, then 10s after 2 minutes) and gives
up after ``timeout`` seconds (default 30 minutes) with ``ChorusTimeoutError``.

OUTSIDE AN EVENT LOOP

In a plain script with no running loop, every call simply blocks and returns
its value: ``status()`` is a list, ``summon()`` returns once the entity is up.

CONFIGURATION

    $CHORUS_URL       MiniChorus base URL (default http://127.0.0.1:8766)
    $CHORUS_SESSION   your entity name: default `source` for send(), default
                      parent for summon(), and the scope of status()

ERRORS

    ChorusError                 base: HTTP failures (.status, .message) and
                                an unreachable MiniChorus (.status is None)
    ChorusEntityNotFoundError   no entity by that name (HTTP 404)
    ChorusTimeoutError          send(..., wait=True) ran out of time

Run help() on any name for its parameters and an example: help(summon).
"""

from spellbook.chorus_sdk.client import (
    chorus_url,
    dismiss,
    entities,
    last,
    rest,
    send,
    session_name,
    status,
    summon,
)
from spellbook.chorus_sdk.errors import (
    ChorusEntityNotFoundError,
    ChorusError,
    ChorusTimeoutError,
)
from spellbook.chorus_sdk.models import (
    Delivery,
    EntityHandle,
    EntityStatus,
    LastMessage,
    Pending,
    SendResult,
)

__all__ = [
    "summon",
    "send",
    "dismiss",
    "rest",
    "status",
    "entities",
    "last",
    "chorus_url",
    "session_name",
    "EntityHandle",
    "SendResult",
    "EntityStatus",
    "LastMessage",
    "Delivery",
    "Pending",
    "ChorusError",
    "ChorusEntityNotFoundError",
    "ChorusTimeoutError",
]
