"""Messages between sgn and the ROS 2 bridge: one JSON header and any number of arrays, over a TCP connection.

Standard library and numpy only, any Python >= 3.8: ros2/sgn_bridge.py loads this file inside the robot's ROS environment.
Layout: 4 bytes header length, 4 bytes data length (big endian), header (JSON), the arrays' bytes one after the other.
"""
import json
import socket
import struct

import numpy as np

MAX_HEADER, MAX_DATA = 1 << 20, 1 << 28
TYPES = {"uint8", "float32", "float64"}


def send(sock, header, arrays=None):
    """header: dict of JSON values; arrays: {name: array}."""
    arrays = {k: np.ascontiguousarray(a) for k, a in (arrays or {}).items()}
    head = dict(header, _arrays=[[k, str(a.dtype), list(a.shape)] for k, a in arrays.items()])
    head = json.dumps(head).encode()
    data = b"".join(a.tobytes() for a in arrays.values())
    sock.sendall(struct.pack(">II", len(head), len(data)) + head + data)


def _read(sock, n):
    buf, view, got = bytearray(n), None, 0
    view = memoryview(buf)
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if not k:
            raise ConnectionError("the other side closed the connection")
        got += k
    return buf


def receive(sock):
    """-> (header, {name: array}). Raises ConnectionError when the connection ends."""
    nh, nd = struct.unpack(">II", _read(sock, 8))
    if nh > MAX_HEADER or nd > MAX_DATA:
        raise ConnectionError("not an sgn message")
    head, data = json.loads(bytes(_read(sock, nh))), _read(sock, nd)
    arrays, at = {}, 0
    for name, dtype, shape in head.pop("_arrays"):
        if dtype not in TYPES:
            raise ConnectionError("unknown array type " + dtype)
        n = int(np.prod(shape, dtype=np.int64))
        arrays[name] = np.frombuffer(data, dtype, n, at).reshape(shape)
        at += n * np.dtype(dtype).itemsize
    return head, arrays


def connect(address, timeout=10.0):
    """address: "host:port"."""
    host, _, port = address.rpartition(":")
    s = socket.create_connection((host or "127.0.0.1", int(port)), timeout)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s
