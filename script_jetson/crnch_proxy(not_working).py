import socket, threading
def forward(src, dst):
    try:
        while d := src.recv(65536): dst.sendall(d)
    except: pass
    finally: src.close(); dst.close()
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(('', 9000))
s.listen(5)
print('Listening on :9000')
while True:
    c, _ = s.accept()
    r = socket.create_connection(('frozone3', 8000))
    threading.Thread(target=forward, args=(c, r), daemon=True).start()
    threading.Thread(target=forward, args=(r, c), daemon=True).start()