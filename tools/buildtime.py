"""Estimate a build's wall time from the commits that built similar things.

The rule this exists to enforce: an estimate is the median of the last three commits with the same tag
prefix, inflated 1.5x, and never a guess. Commit spacing includes the GPU runs that happened between
commits, so build-only commits are the ones to read (`plan:`, `testbed:`, `mathlab:`, `opt8:`, `T9.2:`).

    python -m tools.buildtime            # every commit with its minutes since the previous one
    python -m tools.buildtime --tag plan # one prefix's history
"""

import argparse
import statistics

from tools import proc


def commits(limit=200):
    out = proc.run(
        ["git", "log", "-%d" % limit, "--date=format:%s", "--format=%ad\t%h\t%s"],
        capture_output=True,
        text=True,
        check=True,
        encoding="utf-8",
    ).stdout
    rows = []
    for line in out.splitlines():
        ts, sha, subject = line.split("\t", 2)
        rows.append((int(ts), sha, subject))
    rows.reverse()
    return [((b[0] - a[0]) / 60.0, b[1], b[2]) for a, b in zip(rows, rows[1:], strict=False)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="only commits whose subject starts with this prefix")
    args = ap.parse_args()
    rows = commits()
    if args.tag:
        rows = [r for r in rows if r[2].startswith(args.tag)]
    if not rows:
        raise SystemExit("no commits match %r" % args.tag)
    for m, sha, subject in rows:
        print("%6.1f min  %s  %s" % (m, sha, subject[:70]))
    mins = [r[0] for r in rows]
    print(
        "\nmedian %.1f min, mean %.1f, max %.1f over %d commits"
        % (statistics.median(mins), statistics.mean(mins), max(mins), len(mins))
    )
    print("estimate for a comparable build: %.0f min (median x 1.5)" % (statistics.median(mins) * 1.5))


if __name__ == "__main__":
    main()
