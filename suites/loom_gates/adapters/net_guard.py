"""Socket-level network guard for loom_gates replay adapters.

Kept inside suites/loom_gates/adapters/ using only the Python standard library
so lg_replay.py packs it automatically into the replay container tar as
harness/adapters/net_guard.py and adapters run cleanly under `python3 -I`.
"""

from __future__ import annotations

import socket


def block_network() -> None:
    """Refuse outbound socket operations as a second layer under --network none."""

    def refuse(*_a, **_k):
        raise OSError("network is off in the loom gates replay")

    # A second layer under the container's --network none:
    # the checkout's code is imported here, so the socket module refuses too.
    for owner, name in (
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket.socket, "sendto"),
        (socket.socket, "sendmsg"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
    ):
        setattr(owner, name, refuse)
