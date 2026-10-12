#!/bin/sh
set -eu
exec python3 - "$1" <<'PY'
import queue
import re
import subprocess
import sys
import threading

p = subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, text=True, bufsize=1)
out, err = queue.Queue(), queue.Queue()
def read(stream, target):
    for line in stream:
        target.put(line.rstrip('\n'))
    target.put(None)
for stream, target in ((p.stdout, out), (p.stderr, err)):
    threading.Thread(target=read, args=(stream, target), daemon=True).start()

bestmoves = 0
mate_scores = []
def send(command):
    p.stdin.write(command + '\n')
    p.stdin.flush()
def receive(target=out):
    try:
        # Generous: a 1024 MB Hash resize alone takes ~9 s under TSAN.
        line = target.get(timeout=30)
    except queue.Empty:
        raise AssertionError('timeout waiting for engine response')
    assert line is not None, 'unexpected engine exit'
    return line
def until(expected):
    global bestmoves
    while True:
        line = receive()
        if line.startswith('bestmove '):
            assert re.fullmatch(r'bestmove (0000|[a-h][1-8][a-h][1-8][qrbn]?)', line), line
            bestmoves += 1
        elif line.startswith('info string build type '):
            assert re.fullmatch(r'info string build type \S+ identity [0-9a-f]{64}', line), line
        elif line == 'info string evaluator_status backend classical fallback_evals 0':
            pass
        elif line.startswith('info string evaluator '):
            assert line == 'info string evaluator classical' or line.startswith(
                'info string evaluator nnue file '), line
        elif line.startswith('info '):
            assert re.fullmatch(r'info depth \d+ seldepth \d+ score (?:cp -?\d+|mate -?\d+) nodes \d+ pv(?: [a-h][1-8][a-h][1-8][qrbn]?)+', line), line
            if ' score mate ' in line:
                mate_scores.append(line)
        else:
            assert line == 'readyok', line
        if line.startswith(expected):
            return line
def barrier(expected_count):
    send('isready')
    until('readyok')
    assert bestmoves == expected_count, (bestmoves, expected_count)

try:
    # Pin classical; a build whose default network is missing says so once.
    send('setoption name NNUEFile value')
    barrier(0)
    try:
        startup = err.get(timeout=0.2)
    except queue.Empty:
        pass
    else:
        assert startup.startswith('nnue default unavailable: '), startup
    send('position startpos')
    send('go infinite')
    # Repeated ready responses must arrive while the search remains active.
    for _ in range(20):
        barrier(0)
    send('stop')
    # Queue the next command immediately: bestmove must precede its readyok.
    assert until('bestmove ') != 'bestmove 0000'
    barrier(1)
    send('stop')
    barrier(1)
    assert err.empty(), 'go infinite was rejected'

    # Invalid go must not replace an active search. Diagnostics (cerr is tied
    # to cout) and readiness must remain safe while workers write results.
    send('go infinite')
    send('go depth 0')
    assert receive(err).startswith('invalid go:')
    barrier(1)
    send('stop')
    until('bestmove ')
    barrier(2)
    for _ in range(30):
        before = bestmoves
        send('go nodes 1')
        send('unknown-command')
        assert receive(err).startswith('invalid command:')
        assert until('bestmove ') != 'bestmove 0000'
        barrier(before + 1)

    # Natural completion followed by stop must not report twice.
    for command in ('go depth 1', 'go nodes 1', 'go movetime 20',
                    'go wtime 20 btime 600000 movestogo 1',
                    'go movetime 20 wtime 600000 winc 10000',
                    'go wtime 0 winc 0', 'go wtime 1 winc 1000'):
        before = bestmoves
        send(command)
        assert until('bestmove ') != 'bestmove 0000'
        send('stop')
        barrier(before + 1)
    send('position startpos moves e2e4')
    send('go wtime 600000 btime 20 binc 0 movestogo 1')
    until('bestmove ')
    barrier(40)

    # Replacement and all mutations must join before the next ready response.
    for command in ('go nodes 1', 'position startpos', 'ucinewgame',
                    'setoption name Hash value 32',
                    'setoption name NNUEFile value a network.nnue'):
        before = bestmoves
        send('go infinite')
        barrier(before)
        send(command)
        if command.startswith('setoption name NNUEFile value a '):
            assert receive(err).startswith('invalid option:'), command
        if command.startswith('go '):
            send('isready')
            until('readyok')
            assert before + 1 <= bestmoves <= before + 2
            if bestmoves == before + 1:
                until('bestmove ')
            barrier(before + 2)
        else:
            barrier(before + 1)

    for command in ('go', 'go depth 0', 'go nodes -1', 'go infinite infinite',
                    'go movetime 0', 'go wtime -1', 'go btime nope',
                    'go winc -1', 'go binc', 'go movestogo 0',
                    'go nodes 1 nodes 2', 'go depth 1 depth 2',
                    'go movetime 1 movetime 2', 'go wtime 1 wtime 2',
                    'go btime 1 btime 2', 'go winc 1 winc 2',
                    'go binc 1 binc 2', 'go movestogo 1 movestogo 2',
                    'go movetime 999999999999999999999999',
                    'setoption name Hash value 0', 'setoption name Hash value 1025',
                    'setoption name Hash value 1.5', 'setoption name Threads value 65',
                    'setoption name Threads value 0', 'setoption name Unknown value x'):
        send(command)
        assert receive(err).startswith('invalid '), command
        barrier(bestmoves)
    for command in ('setoption name Hash value 1', 'setoption name Hash value 1024',
                    'setoption name Threads value 64', 'setoption name Threads value 2',
                    'setoption name Threads value 1', 'setoption name NNUEFile value'):
        send(command)
        barrier(bestmoves)
    assert err.empty(), 'unexpected diagnostic'

    # Lazy SMP: helpers never print; stop, replacement and every limit still
    # produce exactly one bestmove, and a Threads change joins the search.
    send('setoption name Threads value 4')
    send('position startpos')
    for _ in range(3):
        before = bestmoves
        send('go infinite')
        for _ in range(5):
            barrier(before)
        send('stop')
        assert until('bestmove ') != 'bestmove 0000'
        barrier(before + 1)
    for command in ('go depth 4', 'go nodes 20000', 'go movetime 50',
                    'go wtime 200 btime 200'):
        before = bestmoves
        send(command)
        assert until('bestmove ') != 'bestmove 0000'
        send('stop')
        barrier(before + 1)
    before = bestmoves
    send('go infinite')
    barrier(before)
    send('setoption name Threads value 1')
    barrier(before + 1)
    assert err.empty(), 'unexpected diagnostic'

    # These roots finish internally immediately. Unbounded infinite must keep
    # the result pending, with readiness responsive, until cancellation.
    repeated = ('position startpos moves g1f3 g8f6 f3g1 f6g8 '
                'g1f3 g8f6 f3g1 f6g8')
    for root in (repeated,
                 'position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1',
                 'position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1'):
        before = bestmoves
        send(root)
        send('go infinite')
        for _ in range(20):
            barrier(before)
        try:
            premature = out.get(timeout=0.2)
        except queue.Empty:
            pass
        else:
            raise AssertionError(f'infinite search reported before stop: {premature}')
        send('stop')
        line = until('bestmove ')
        if root == repeated:
            assert line != 'bestmove 0000', line
        else:
            assert line == 'bestmove 0000', line
        barrier(before + 1)
        send('stop')
        barrier(before + 1)

        # Explicit limits must still complete naturally, even with infinite.
        for limit in ('depth 1', 'nodes 1', 'movetime 20'):
            before = bestmoves
            send('go infinite ' + limit)
            line = until('bestmove ')
            if root == repeated:
                assert line != 'bestmove 0000', line
            else:
                assert line == 'bestmove 0000', line
            send('stop')
            barrier(before + 1)

        # A new go must wake and join an internally finished infinite search.
        before = bestmoves
        send('go infinite')
        barrier(before)
        send('go nodes 1')
        line = until('bestmove ')
        next_line = until('bestmove ')
        if root == repeated:
            assert line != 'bestmove 0000', line
            assert next_line != 'bestmove 0000', next_line
        else:
            assert line == 'bestmove 0000', line
            assert next_line == 'bestmove 0000', next_line
        barrier(before + 2)

    mate_scores.clear()
    send('position fen 7k/8/6K1/6Q1/8/8/8/8 w - - 0 1')
    send('go depth 1')
    until('bestmove ')
    assert any('score mate 1 ' in line for line in mate_scores), mate_scores

    # Quit must also wake an infinite worker holding a repetition result.
    send(repeated)
    before = bestmoves
    send('go infinite')
    barrier(before)
    send('quit')
    until('bestmove ')
    assert p.wait(timeout=5) == 0
    assert out.get(timeout=5) is None, 'duplicate output after quit'
    assert err.get(timeout=5) is None, 'unexpected diagnostic at exit'
    print('PASS: responsive infinite/stop/quit, replacement, clocks, options, validation')
finally:
    if p.poll() is None:
        p.kill()
    p.wait()
PY
