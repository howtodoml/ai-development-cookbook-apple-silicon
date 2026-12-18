"""Test a local model as a coding assistant: how long you wait, and does it work?

Starts mlx_lm server with the model, then measures two things.

wait   Sends Python files of three sizes from the standard library, each with a
       question, the way an editor plug-in does. For each file it times the
       first token of four requests:
           first     the file is new to the server
           followup  a second question in the same chat
           edit_end  the first question again, after a change near the file's end
           edit_top  the first question again, after a change on its first line
tasks  Asks for ten small functions and runs each answer against tests.

The tasks run code written by the model, in a separate process with a time
limit but no sandbox. Read them first, or skip them with --only wait.

Usage:
    python code_assistant.py --model mlx-community/Qwen3-8B-4bit
        [--only wait|tasks] [--repeats 3] [--out results.json]

Time another program with the same requests, such as the Swift version:
    python code_assistant.py --write requests.json
    python code_assistant.py --score results.json

Written against mlx-lm 0.32.2.
"""

import argparse
import http.client
import importlib.util
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PORT = 8091
FILES = ["textwrap", "csv", "argparse"]
QUESTION = "Which function or method in this file is the longest? Answer in one sentence."
FOLLOWUP = "Suggest one more test case for it, in one sentence."

# name, what to write, tests that must all pass
TASKS = [
    ("parse_duration",
     "parse_duration(text) turns strings such as '1h30m', '45s' or '2d4h' into seconds as an "
     "int. Units are d, h, m and s, each at most once and in that order. Raise ValueError for "
     "anything else, including an empty string.",
     """assert f('1h30m') == 5400 and f('45s') == 45 and f('2d4h') == 187200
for bad in ('', '30', '5x', '30m1h', '1h1h', 'h', '1h 30m'):
    raises(ValueError, f, bad)"""),
    ("merge_intervals",
     "merge_intervals(intervals) takes a list of (start, end) tuples in any order and returns a "
     "sorted list of tuples with overlapping or touching intervals merged. Don't change the input.",
     """x = [(5, 7), (1, 3), (3, 4), (10, 12), (11, 11)]
assert f(x) == [(1, 4), (5, 7), (10, 12)] and x[0] == (5, 7) and f([]) == []
assert f([(1, 10), (2, 3)]) == [(1, 10)]"""),
    ("compare_versions",
     "compare_versions(a, b) compares two semantic versions such as '1.2.0' or '1.2.0-rc.1' and "
     "returns -1, 0 or 1. Follow the SemVer 2.0.0 precedence rules, including pre-release "
     "identifiers. Ignore build metadata after '+'.",
     """order = ['1.0.0-alpha', '1.0.0-alpha.1', '1.0.0-alpha.beta', '1.0.0-beta', '1.0.0-beta.2',
         '1.0.0-beta.11', '1.0.0-rc.1', '1.0.0', '1.2.0', '1.10.0']
for i, a in enumerate(order):
    for j, b in enumerate(order):
        assert f(a, b) == (i > j) - (i < j), (a, b)
assert f('1.0.0+x', '1.0.0+y') == 0"""),
    ("build_order",
     "build_order(deps) takes a dict that maps each item to a list of the items it depends on. "
     "Return a list with every item, including ones that appear only as dependencies, where each "
     "item comes after everything it depends on. When several are ready, pick the alphabetically "
     "first. Raise ValueError if there is a cycle.",
     """deps = {'app': ['lib', 'log'], 'lib': ['core'], 'log': ['core']}
assert f(deps) == ['core', 'lib', 'log', 'app']
assert f({'b': [], 'a': []}) == ['a', 'b'] and f({}) == []
assert f({'a': ['z'], 'b': []}) == ['b', 'z', 'a']
raises(ValueError, f, {'a': ['b'], 'b': ['a']})"""),
    ("split_csv_line",
     "split_csv_line(line) splits one CSV line into a list of strings without using the csv "
     "module. Fields may be wrapped in double quotes, may then contain commas, and use two double "
     "quotes for one. Keep spaces. An empty line gives ['']. Raise ValueError if a quote is never "
     "closed.",
     '''assert f("a,b,c") == ["a", "b", "c"] and f("") == [""] and f(",") == ["", ""]
assert f('"a,b",c') == ["a,b", "c"] and f('"say ""hi""",x') == ['say "hi"', "x"]
assert f(" a , b") == [" a ", " b"] and f('"",1') == ["", "1"]
raises(ValueError, f, '"abc')'''),
    ("json_pointer",
     "json_pointer(document, pointer) returns the value that an RFC 6901 JSON Pointer refers to. "
     "Handle the ~0 and ~1 escapes and list indexes. Raise KeyError if nothing is there or a list "
     "index isn't valid, including indexes with leading zeros and '-'.",
     """d = {'a': [10, {'b': 2}], 'x/y': 3, 'm~n': 4, '': 5, '~1': 6}
assert f(d, '') is d and f(d, '/a/1/b') == 2 and f(d, '/x~1y') == 3 and f(d, '/m~0n') == 4
assert f(d, '/') == 5 and f(d, '/~01') == 6 and f(d, '/a/0') == 10
for bad in ('/q', '/a/2', '/a/01', '/a/-', '/a/-1', '/a/0/b'):
    raises(KeyError, f, d, bad)"""),
    ("wrap_words",
     "wrap_words(text, width) splits text on whitespace and returns a list of lines, each at most "
     "width characters, filling each line with as many words as fit. Break a word longer than "
     "width into pieces of width characters, starting on a new line. The last piece can share its "
     "line with the next words.",
     """assert f('the quick brown fox', 10) == ['the quick', 'brown fox'] and f('', 5) == []
assert f('a  b\\n c', 3) == ['a b', 'c']
assert f('hi abcdefgh x', 3) == ['hi', 'abc', 'def', 'gh', 'x']
assert f('abcdefg x y', 3) == ['abc', 'def', 'g x', 'y']"""),
    ("allocate",
     "allocate(total_cents, weights) splits an integer number of cents in proportion to a list of "
     "non-negative integer weights, using the largest remainder method. The parts are ints that "
     "add up to the total. Ties in the remainder go to the earlier position. Raise ValueError if "
     "the weights add up to 0. Use exact arithmetic, because the numbers can be very large.",
     """assert f(100, [1, 1, 1]) == [34, 33, 33] and f(5, [3, 7]) == [2, 3]
assert f(0, [1, 2]) == [0, 0]
assert f(10, [0, 1, 2]) == [0, 3, 7]
big = f(10**30 + 1, [1, 1]); assert big == [5 * 10**29 + 1, 5 * 10**29]
raises(ValueError, f, 10, [0, 0])"""),
    ("next_weekday",
     "next_weekday(day, weekday, holidays) takes a datetime.date, a weekday number (Monday is 0) "
     "and a set of dates. Return the first date strictly after day that falls on that weekday and "
     "isn't in holidays.",
     """from datetime import date as D
assert f(D(2026, 12, 15), 2, set()) == D(2026, 12, 16)
assert f(D(2026, 12, 15), 1, set()) == D(2026, 12, 22)
assert f(D(2026, 12, 18), 4, {D(2026, 12, 25), D(2027, 1, 1)}) == D(2027, 1, 8)"""),
    ("match_glob",
     "match_glob(pattern, path) returns True if the whole path matches the pattern. '?' matches "
     "one character except '/', '*' matches any run of characters except '/', and '**' matches any "
     "run of characters including '/'. Everything else is literal. Don't use fnmatch, glob or "
     "pathlib.",
     """assert f('*.py', 'a.py') and not f('*.py', 'x/a.py') and f('**.py', 'x/a.py')
assert f('src/**/t?st.c', 'src/a/b/test.c') and not f('a?b', 'a/b') and f('', '')
assert not f('a.c', 'abc') and f('[x]+', '[x]+') and not f('a', 'ab') and f('a*', 'a')"""),
]
RAISES = """def raises(kind, fn, *args):
    try:
        fn(*args)
    except kind:
        return
    raise AssertionError(f"no {kind.__name__} for {args}")
"""


def ask(messages, max_tokens):
    """One streamed request. Returns the answer and its timings."""
    body = json.dumps({
        "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False}})
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900)
    start = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    reply = conn.getresponse()
    if reply.status != 200:
        raise SystemExit(f"server said {reply.status}: {reply.read()[:300]}")
    text, first, last, usage = "", None, None, {}
    for line in reply:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        chunk = json.loads(line[6:])
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices", []):
            if piece := choice.get("delta", {}).get("content"):
                last = time.perf_counter()
                first = first or last
                text += piece
    conn.close()
    n = usage["completion_tokens"]
    return text, {
        "wait_s": round(first - start, 3) if first else None,
        "prompt_tokens": usage["prompt_tokens"],
        "reused_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        "tok_s": round((n - 1) / (last - first), 1) if first and last > first else None}


def chat(session, source):
    return [{"role": "system", "content": f"You are a coding assistant. Session {session}."},
            {"role": "user", "content": f"```python\n{source}\n```\n\n{QUESTION}"}]


def add_up(runs):
    """The median of every measurement, for each file and kind of request."""
    rows = []
    for (name, lines, kind), ts in runs.items():
        row = {"file": name, "lines": lines, "request": kind}
        for key in ("prompt_tokens", "reused_tokens", "wait_s", "tok_s"):
            values = [t[key] for t in ts if t.get(key) is not None]
            row[key] = round(statistics.median(values), 3) if values else None
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def versions(name):
    """The file as it is, with a change near the end, and with one on its first line."""
    source = Path(importlib.util.find_spec(name).origin).read_text()
    lines = source.rstrip().split("\n")
    end = "\n".join(lines[:-3] + ["# checked"] + lines[-3:])
    top = "\n".join(["# checked"] + lines)
    return len(lines), source, end, top


def measure_waits(repeats):
    rows = []
    for name in FILES:
        lines, source, end, top = versions(name)
        runs = {}
        for r in range(repeats):
            session = f"{name}-{r}"  # comes first, so a new session reuses nothing
            first = chat(session, source)
            answer, t = ask(first, 48)
            runs.setdefault((name, lines, "first"), []).append(t)
            more = first + [{"role": "assistant", "content": answer},
                            {"role": "user", "content": FOLLOWUP}]
            runs.setdefault((name, lines, "followup"), []).append(ask(more, 48)[1])
            runs.setdefault((name, lines, "edit_end"), []).append(
                ask(chat(session, end), 48)[1])
            runs.setdefault((name, lines, "edit_top"), []).append(
                ask(chat(session, top), 48)[1])
        rows += add_up(runs)
    return rows


def write_requests(path, repeats):
    """The requests of measure_waits, in the same order, for another program to time."""
    requests = []
    for name in FILES:
        lines, source, end, top = versions(name)
        for r in range(repeats):
            for kind, text in (("first", source), ("followup", None), ("edit_end", end),
                               ("edit_top", top)):
                system, user = chat(f"{name}-{r}", text)
                requests.append({
                    "file": name, "lines": lines, "request": kind, "max_tokens": 48,
                    "starts_new_chat": text is not None, "system": system["content"],
                    "question": user["content"] if text is not None else FOLLOWUP})
    Path(path).write_text(json.dumps(requests, indent=1))


def score_file(path):
    given = json.loads(Path(path).read_text())
    print(json.dumps({k: v for k, v in given.items() if k != "rows"}))
    runs = {}
    for row in given["rows"]:
        runs.setdefault((row["file"], row["lines"], row["request"]), []).append(row)
    add_up(runs)


def run_tests(name, answer, tests):
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", answer, re.S)
    code = "\n".join(blocks) if blocks else answer
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "check.py"
        path.write_text(f"{code}\n\n{RAISES}\nf = {name}\n{tests}\nprint('all passed')\n")
        try:
            done = subprocess.run([sys.executable, "-I", str(path)], cwd=folder, text=True,
                                  capture_output=True, timeout=20)
        except subprocess.TimeoutExpired:
            return "timed out"
    if done.stdout.strip().endswith("all passed"):
        return None
    return (done.stderr.strip().splitlines() or ["no output"])[-1]


def measure_tasks():
    results = []
    for name, spec, tests in TASKS:
        start = time.perf_counter()
        answer, _ = ask([{"role": "user", "content": f"Write a Python function. {spec} Use only "
                          "the standard library. Reply with one code block and nothing else."}],
                        2000)
        seconds = time.perf_counter() - start
        error = run_tests(name, answer, tests)
        results.append({"task": name, "passed": error is None, "error": error,
                        "seconds": round(seconds, 1), "answer": answer})
        print(f"{name:<18}{'pass' if error is None else 'FAIL'}  {seconds:5.1f} s  {error or ''}",
              flush=True)
    print(f"tasks passed: {sum(r['passed'] for r in results)} of {len(results)}", flush=True)
    return results


def start_server(model):
    # Ten saved conversations about a long file can fill the memory, so set a limit.
    server = subprocess.Popen(
        [sys.executable, "-m", "mlx_lm", "server", "--model", model, "--port", str(PORT),
         "--prompt-cache-bytes", "6GB", "--log-level", "WARNING"])
    for _ in range(600):
        if server.poll() is not None:
            raise SystemExit("the server stopped before it was ready")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                return server
        except OSError:
            pass
        time.sleep(1)
    raise SystemExit("the server wasn't ready after 10 minutes")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--only", choices=["wait", "tasks"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", help="write everything to this JSON file")
    ap.add_argument("--write", help="write the timed requests to this JSON file and stop")
    ap.add_argument("--score", help="add up the timings in this JSON file and stop")
    args = ap.parse_args()
    if args.write:
        return write_requests(args.write, args.repeats)
    if args.score:
        return score_file(args.score)
    if not args.model:
        ap.error("give --model")

    print(f"model {args.model}", flush=True)
    server = start_server(args.model)
    result = {"model": args.model}
    try:
        ask([{"role": "user", "content": "Say hello."}], 16)  # warm-up
        if args.only != "tasks":
            result["wait"] = measure_waits(args.repeats)
        if args.only != "wait":
            result["tasks"] = measure_tasks()
    finally:
        server.terminate()
        server.wait()
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
