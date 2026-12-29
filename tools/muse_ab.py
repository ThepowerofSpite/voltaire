# SPDX-License-Identifier: AGPL-3.0-only
"""Test a private Muse pipe engine. No service management or network access.

Use the same kernel defaults as voltaire.py and four fixed tokenized prompts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def requests(prompts, seed, limit):
    return [f"{i} {len(p)} {' '.join(map(str, p))} {limit} 1.0 0.95 64 {seed+i}\n"
            for i, p in enumerate(prompts)]


def extend(base, size, width):
    out = []
    for i in range(width):
        p = base[i].copy()
        j = i
        while len(p) < size:
            j = (j+1) % 4
            p.extend(base[j][16:])
        out.append(p[:size])
    return out


class Engine:
    def __init__(self, process):
        self.p = process
        self.caps = self.read()
        check(self.caps[0] == "caps", self.caps)

    def read(self):
        line = self.p.stdout.readline().split()
        check(line, "engine exited, inspect .log")
        return line

    def send(self, data):
        self.p.stdin.write(data)
        self.p.stdin.flush()

    def voice(self, a=0, b=0):
        self.send(f"voice {a} {b}\n")
        result = self.read()
        check(result[:2] == ["voice", "ready"] or result == ["voice", "busy"], result)
        return int(result[2]) if len(result) == 3 else None

    def batch(self, lines, stagger=False, cancel=False, busy=None):
        got = [[] for _ in lines]
        first = [None] * len(lines)
        end = [None] * len(lines)
        start = time.monotonic()
        self.send(lines[0] if stagger else "".join(lines))
        joined = cancelled = denied = False
        while None in end:
            msg = self.read()
            if msg[0] == "voice":
                check(busy and msg == ["voice", "busy"], msg)
                denied = True
                continue
            check(msg[0] != "reject", msg)
            i = int(msg[0])
            check(0 <= i < len(lines) and not end[i], msg)
            if msg[1] == "end":
                end[i] = msg[2]
                check(i or not stagger or joined, "first writer ended before join")
                continue
            if not got[i]:
                first[i] = time.monotonic() - start
            got[i].append(int(msg[1]))
            if i == 0 and len(got[i]) == 8:
                if stagger:
                    self.send("".join(lines[1:]))
                    joined = True
                if cancel:
                    self.send("0 cancel\n")
                    cancelled = True
                if busy:
                    self.send(f"voice {busy} 0\n")
        elapsed = time.monotonic() - start
        check(not busy or denied, "hold missing")
        check(all(got), "empty response")
        if cancel:
            check(cancelled and end == ["cancel"], end)
        else:
            check(all(e in ("stop", "length") for e in end), end)
        return dict(inputs=digest("".join(lines).encode()), ids=got, end=end, ttft=first,
                    seconds=elapsed, rate=sum(map(len, got))/elapsed)


def overlap(base, k):
    # Each arrival has a fresh prefix. Keep the original task and template suffix.
    batch = []
    for i, p in enumerate(base):
        ids = p[:20] + [3000 + 4*k + i] + p[-(330 + 150*i):]
        batch.append(ids)
    return requests(batch, 443 + k*7, 128)


def first_difference(a, b):
    return next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))


def suite(engine, base, emit, rounds, sizes, window):
    def measure(name, lines, **kw):
        r = engine.batch(lines, **kw)
        emit(name, **r)
        return r

    for k in range(rounds):
        lines = overlap(base, k)
        if k % 2:
            lines = [line.replace(" 1.0 0.95 64 ", " 0 1 1 ") for line in lines]
        r = measure(f"stagger/{k}", lines, stagger=True)
        for i, line in enumerate(lines):
            solo = measure(f"solo/{k}/{i}", ["0 " + line.split(" ", 1)[1]])
            before, after = r["ids"][i], solo["ids"][0]
            if before != after or r["end"][i] != solo["end"][0]:
                emit(f"divergence/{k}/{i}", at=first_difference(before, after))
    cancel = requests([base[0][-700:]], 551, 256)
    engine.batch(cancel, cancel=True)
    measure("after-cancel", cancel)
    if "steer" in engine.caps:
        steered = requests([base[0][-780:]], 613, 96)
        measure("steer", [steered[0].rstrip()+" steer 0.5\n"])
        measure("unsteer", steered)
    for n in (8064, 8065, 8193):
        # Guard of 64 plus a 64-token reply puts the first turn exactly at a block edge.
        measure(f"edge/{n}", requests([base[0][:n]], 700+n, 64))

    for kind in sizes:
        width = 2 if kind == "128k" else 4
        prompts = base if kind == "short" else extend(base, int(kind[:-1])*1000, width)
        # Priming may reuse prefixes from earlier cases. Report its time separately.
        measure(f"prime/{kind}", requests(prompts, 854, 8))
        for w in (1, width):
            for seed in (849, 951, 1052):
                lines = requests(prompts[:w], seed, 320 if kind == "short" else 192)
                measure(f"warm/{kind}/{w}/{seed}", lines)
    if "elastic" in engine.caps:
        reserve_test(engine, base, emit, window)


def pressure_test(engine, base, window):
    lines = requests([base[0]], 70, 128)
    if window == 1048576:
        # One active lane can spill the second block to host memory.
        engine.batch(lines)
    else:
        engine.send(lines[0])
        check(engine.read() == ["reject", "0", "capacity"], "oversize turn admitted")


def reserve_test(engine, base, emit, window):
    full = engine.voice()
    check(full and full > 1, full)
    check(engine.voice(65536, 0) is None, "impossible hold accepted")
    # Find a valid, restrictive hold independent of driver overhead or card size.
    lo, hi = 0, 65536
    while hi - lo > 1:
        mid = (hi + lo)//2
        if engine.voice(mid) is None:
            hi = mid
        else:
            lo = mid
    check(engine.voice(lo) == 1, "expected a single remaining block")
    pressure_test(engine, base, window)
    check(engine.voice() == full, "release failed")
    lines = requests([base[0]], 70, 128)
    active = engine.batch(lines, busy=lo)
    again = engine.batch(lines)
    check(active["ids"] == again["ids"], "failed hold altered active turn")
    for a, b in ((5055, 0), (5055, 2385), (5428, 2560)):
        remaining = engine.voice(a, b)
        if remaining:
            engine.batch(requests([base[1][-500:]], 111, 32))
        emit(f"voice/{a}/{b}", blocks=remaining, full=full)
        check(engine.voice() == full, "capacity did not recover")
    check(again["ids"] == engine.batch(lines)["ids"], "restore mismatch")


def gpu_status():
    # Query only between cases. Never sample in the output loop.
    query = "index,memory.free,temperature.gpu,clocks.sm,power.draw"
    data = subprocess.check_output(["nvidia-smi", "--query-gpu="+query, "--format=csv,noheader,nounits"],
                                   text=True, timeout=10)
    return [dict(zip(query.split(","), line.split(", "))) for line in data.splitlines()]


def run(args):
    out = args.output
    check(args.rounds > 0 and args.timeout > 0, "positive rounds and timeout required")
    check(len(set(args.sizes)) == len(args.sizes), "repeated sizes")
    base = json.loads(args.prompts.read_bytes())
    check(len(base) == 4 and len(base[0]) >= 8193 and min(map(len, base)) > 1000,
          "use four v13 tokenized prompts")
    env = {k: v for k, v in os.environ.items() if not k.startswith("MUSE_")}
    env.update(json.loads((Path(__file__).resolve().parents[1] / "models/muse/defaults.json").read_text()))
    env.update(MUSE_ELASTIC=str(int(args.elastic)), MUSE_ELASTIC_WINDOW=str(args.window),
               MUSE_LIVE=str(out)+".live")
    check(args.elastic or args.window == 131072, "extended windows require --elastic")
    def timeout(*_):
        raise TimeoutError("benchmark timer expired")
    signal.signal(signal.SIGALRM, timeout)
    with out.open("x") as f, open(str(out)+".log", "x") as log:
        def emit(name, **fields):
            if args.gpu_stats and (name == "start" or name.startswith(("voice/", "prime/")) or name.endswith("/1052")):
                fields["gpu"] = gpu_status()
            print(json.dumps(dict(name=name, **fields)), file=f, flush=True)
            print(name, round(fields["rate"], 2) if "rate" in fields else fields, flush=True)
        started = time.monotonic()
        with subprocess.Popen([args.engine.resolve(), args.model, "-", args.draft, "serve"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                              text=True, env=env) as p:
            try:
                signal.alarm(args.timeout)
                engine = Engine(p)
                check(("elastic" in engine.caps) == args.elastic, engine.caps)
                emit("start", sha=digest(args.engine.read_bytes()), caps=engine.caps,
                     load_s=time.monotonic()-started, rounds=args.rounds, sizes=args.sizes, window=args.window)
                suite(engine, base, emit, args.rounds, args.sizes, args.window)
                p.stdin.close()
                check(p.wait(45) == 0, "nonzero engine exit")
                emit("done")
            finally:
                signal.alarm(0)
                if p.poll() is None:
                    p.kill()


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    check(rows and rows[-1]["name"] == "done", f"incomplete {path}")
    data = {r["name"]: r for r in rows if "ids" in r}
    check(len(data) == sum("ids" in r for r in rows) and data, "duplicate or missing cases")
    return data


def compare(args):
    a, b = load(args.old), load(args.new)
    check(a.keys() == b.keys(), "case set mismatch")
    flags = []
    problems = 0
    exact = 0
    for name, row in a.items():
        other = b[name]
        check(row["inputs"] == other["inputs"], f"{name} different requests")
        check(len(row["ids"]) == len(other["ids"]), f"{name} width mismatch")
        for i, (left, right) in enumerate(zip(row["ids"], other["ids"])):
            if left != right:
                at = first_difference(left, right)
                print(f"{name} slot {i} token {at} differs {left[at:at+1]} vs {right[at:at+1]}")
                problems += 1
        if row["end"] != other["end"]:
            print(f"{name} different finish reasons")
            problems += 1
        if (row["ids"], row["end"]) == (other["ids"], other["end"]):
            exact += 1
        if name.startswith("solo/"):
            _, k, i = name.split("/")
            for tag, captured in [("old", a), ("new", b)]:
                stagger = captured["stagger/"+k]
                solo = captured[name]
                if any(stagger[f][int(i)] != solo[f][0] for f in ("ids", "end")):
                    print(f"{tag} {name} diverged from concurrent output at",
                          first_difference(stagger["ids"][int(i)], solo["ids"][0]))
                    problems += 1
    print(f"{exact}/{len(a)} identical batches,", sum(sum(map(len, r["ids"])) for r in a.values()), "baseline tokens")
    for name in a:
        if name.startswith("prime/"):
            x, y = a[name]["seconds"], b[name]["seconds"]
            print(f"{name} seconds {x:.3f} -> {y:.3f} ({(y/x-1)*100:+.1f}%)")
    for case in sorted({k.rsplit("/", 1)[0] for k in a if k.startswith("warm/")}):
        keys = [k for k in a if k.startswith(case+"/")]
        for field in ("rate", "ttft"):
            x, y = (statistics.median(r[k][field] if field == "rate" else
                                      1000*max(r[k][field]) for k in keys) for r in (a,b))
            delta = (y/x-1)*100
            flag = delta < -args.threshold if field == "rate" else delta > args.threshold
            print(f"{case} {field} {x:.2f} -> {y:.2f} ({delta:+.1f}%)", "REVIEW" if flag else "")
            if flag:
                flags.append((case, field))
    if problems:
        raise RuntimeError(f"{problems} output checks failed")
    if flags:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    r = sub.add_parser("run")
    for name in ("engine", "model", "draft", "prompts", "output"):
        r.add_argument(name, type=Path)
    r.add_argument("--rounds", type=int, default=6)
    r.add_argument("--sizes", nargs="+", choices=("short","48k","128k"),
                   default=["short","48k","128k"])
    r.add_argument("--elastic", action="store_true")
    r.add_argument("--window", type=int, choices=(131072, 262144, 1048576), default=131072)
    r.add_argument("--gpu-stats", action="store_true")
    r.add_argument("--timeout", type=int, default=1200)
    r.set_defaults(func=run)
    c = sub.add_parser("compare")
    c.add_argument("old", type=Path)
    c.add_argument("new", type=Path)
    c.add_argument("--threshold", type=float, default=10)
    c.set_defaults(func=compare)
    opts = parser.parse_args()
    opts.func(opts)
