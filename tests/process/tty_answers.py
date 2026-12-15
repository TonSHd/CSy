import os
import pty
import select
import sys
import time

answers = [line for line in sys.argv[1].split("\n") if line != ""]
command = sys.argv[2:]

master, slave = pty.openpty()
slave_name = os.ttyname(slave)
pid = os.fork()
if pid == 0:
    os.close(master)
    os.setsid()
    os.close(slave)
    fd = os.open(slave_name, os.O_RDWR)
    os.close(fd)
    os.execvp(command[0], command)

os.close(slave)
seen = bytearray()
status = None
deadline = time.monotonic() + 60
while time.monotonic() < deadline:
    waited, raw_status = os.waitpid(pid, os.WNOHANG)
    if waited == pid:
        status = os.waitstatus_to_exitcode(raw_status)
        break
    ready, _, _ = select.select([master], [], [], 0.05)
    if not ready:
        continue
    try:
        chunk = os.read(master, 4096)
    except OSError:
        continue
    os.write(2, chunk)
    seen.extend(chunk)
    if seen.rstrip().endswith((b"2, or 3:", b"[y/N]:")) and answers:
        os.write(master, answers.pop(0).encode() + b"\n")
        seen.clear()
if status is None:
    os.kill(pid, 9)
    os.waitpid(pid, 0)
    sys.exit(124)
sys.exit(status)
