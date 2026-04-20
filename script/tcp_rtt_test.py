"""TCP RTT test: measures raw TCP round-trip latency to kingpin1:7777 echo server."""
import socket
import time

s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
s.connect(("kingpin1.crnch.gatech.edu", 7777))

for size in [64, 1024, 4096]:
    data = b"x" * size
    rtts = []
    for i in range(50):
        t0 = time.perf_counter()
        s.sendall(data)
        resp = b""
        while len(resp) < size:
            resp += s.recv(size - len(resp))
        t1 = time.perf_counter()
        rtts.append((t1 - t0) * 1000)

    rtts.sort()
    print(f"{size}B: mean={sum(rtts)/len(rtts):.2f}ms  median={rtts[25]:.2f}ms  min={rtts[0]:.2f}ms  p90={rtts[45]:.2f}ms")

s.close()
