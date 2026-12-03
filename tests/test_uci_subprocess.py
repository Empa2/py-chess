"""End-to-end UCI protocol tests using the real engine process."""
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys
import threading
from time import monotonic

import pytest
from uci import apply_uci_moves, parse_position

ROOT = Path(__file__).resolve().parents[1]
STARTUP_TIMEOUT = 300
COMMAND_TIMEOUT = 30


class Client:
    def __init__(self):
        self.lines = Queue()
        self.errors = []
        self.process = subprocess.Popen(
            [sys.executable, '-u', str(ROOT / 'uci.py')], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        def drain(stream, output):
            for line in stream:
                output(line.strip())
        self.readers = [threading.Thread(target=drain, args=(self.process.stdout, self.lines.put), daemon=True),
                        threading.Thread(target=drain, args=(self.process.stderr, self.errors.append), daemon=True)]
        for reader in self.readers:
            reader.start()

    def send(self, command):
        self.process.stdin.write(command + '\n')
        self.process.stdin.flush()

    def until(self, predicate, timeout=COMMAND_TIMEOUT):
        deadline = monotonic() + timeout
        seen = []
        while True:
            try:
                line = self.lines.get(timeout=max(0, deadline - monotonic()))
            except Empty:
                raise AssertionError(f'UCI timeout; stdout={seen[-10:]}; stderr={self.errors[-10:]}') from None
            seen.append(line)
            if predicate(line):
                return seen

    def ready(self, timeout=COMMAND_TIMEOUT):
        self.send('isready')
        return self.until(lambda line: line == 'readyok', timeout)

    def finish(self):
        return self.until(lambda line: line.startswith('bestmove '))

    def close(self):
        try:
            if self.process.poll() is None:
                self.send('quit')
                self.process.wait(timeout=COMMAND_TIMEOUT)
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=5)
            for reader in self.readers:
                reader.join(timeout=5)
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                stream.close()


@pytest.fixture(scope='module')
def client():
    c = Client()
    try:
        c.send('uci')
        handshake = c.until(lambda line: line == 'uciok', STARTUP_TIMEOUT)
        assert any(line.startswith('id name ') for line in handshake)
        assert any(line.startswith('option name AdaptiveTime ') for line in handshake)
        c.send('setoption name Hash value 1')
        c.ready(STARTUP_TIMEOUT)
        # Warm the PV path and any additional depth-dependent signatures.
        c.send('go depth 3')
        warm = c.until(lambda line: line.startswith('bestmove '), STARTUP_TIMEOUT)
        validate(warm, 'position startpos')
        yield c
        # Exercise quit with an active search during normal fixture teardown.
        c.send('position startpos')
        c.send('go infinite')
        prefix = c.until(lambda line: line.startswith('info depth '))
        c.send('quit')
        validate(prefix + c.finish(), 'position startpos')
        c.process.wait(timeout=COMMAND_TIMEOUT)
    finally:
        c.close()
    assert c.process.returncode == 0
    assert not c.errors, c.errors


def validate(lines, position, node_limit=None, depth_limit=None):
    fen, _ = parse_position(position)
    best = [line.split()[1] for line in lines if line.startswith('bestmove ')]
    assert len(best) == 1, lines
    apply_uci_moves(fen, best)
    depths, counts, pvs = [], [], []
    for line in lines:
        assert line.startswith(('info ', 'bestmove ', 'readyok')), line
        tokens = line.split()
        if 'nodes' in tokens:
            counts.append(int(tokens[tokens.index('nodes') + 1]))
        if 'depth' in tokens:
            depth = int(tokens[tokens.index('depth') + 1])
            depths.append(depth)
            assert 'pv' in tokens, line
            pv = tokens[tokens.index('pv') + 1:]
            assert 1 <= len(pv) <= depth
            apply_uci_moves(fen, pv)
            pvs.append(pv)
    assert depths == sorted(set(depths))
    assert counts == sorted(counts)
    if pvs:
        assert pvs[-1][0] == best[0]
    if node_limit is not None:
        assert counts and max(counts) <= node_limit
    if depth_limit is not None:
        assert all(d <= depth_limit for d in depths)
    return depths, counts


def run(client, position, go, **limits):
    client.send(position)
    client.send(go)
    lines = client.finish()
    # Barrier: any duplicate bestmove already emitted must precede readyok.
    trailing = client.ready()
    assert trailing == ['readyok'], trailing
    return validate(lines, position, **limits)


def test_depth_history_and_repeated_go(client):
    for position in ('position startpos moves e2e4 e7e5',
                     'position startpos moves d2d4 g8f6'):
        for _ in range(2):
            depths, _ = run(client, position, 'go depth 4', depth_limit=4)
            assert depths[-1] == 4
    client.send('ucinewgame')
    client.send('go depth 3')
    assert validate(client.finish(), 'position startpos')[0][-1] == 3


@pytest.mark.parametrize('command,limit,depth', [
    ('go nodes 1', 1, None), ('go nodes 10000', 10000, None),
    ('go depth 20 nodes 1000', 1000, 20),
    ('go movetime 500 nodes 1000', 1000, None),
    ('go depth 3 movetime 500', None, 3),
    ('go movetime 200', None, None),
])
def test_limits(client, command, limit, depth):
    _, counts = run(client, 'position startpos', command, node_limit=limit, depth_limit=depth)
    if limit is not None and 'movetime' not in command:
        assert counts[-1] == limit


def test_stop_and_ready_during_search(client):
    position = 'position startpos moves e2e4'
    client.send(position)
    client.send('go infinite')
    prefix = client.until(lambda line: line.startswith('info depth '))
    ready = client.ready()
    assert not any(line.startswith('bestmove ') for line in ready)
    client.send('stop')
    validate(prefix + ready + client.finish(), position)
    assert client.ready() == ['readyok']
    assert run(client, position, 'go depth 3')[0][-1] == 3


@pytest.mark.parametrize('adaptive', ['true', 'false'])
def test_clock_and_options(client, adaptive):
    client.send(f'setoption name AdaptiveTime value {adaptive}')
    client.send('setoption name Clear Hash')
    run(client, 'position startpos moves e2e4', 'go wtime 6000 btime 6000 winc 100 binc 100')
    client.send('setoption name AdaptiveTime value true')


def test_terminal_position(client):
    client.send('position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1')
    client.send('go depth 3')
    assert client.finish()[-1] == 'bestmove 0000'
    assert client.ready() == ['readyok']

