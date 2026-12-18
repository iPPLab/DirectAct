"""Verify the frozen metadata and recompute the multi-route and prefix tables."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
METHODS = ("FlowMatching", "DirectAct", "MeanFlow", "Endpoint FM")
DOMAINS = ("clean", "randomized")
SEEDS = ("42", "43", "44")


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit_pool():
    pool = read("manifests/train_pool.csv")
    val = read("manifests/validation.csv")
    tasks = {x["task"] for x in read("manifests/tasks.csv")}
    check(len(pool) == 6000 and len(tasks) == 5 and len(val) == 50, "Unexpected split size")
    for field in ("sha256", "episode_id"):
        check(len({x[field] for x in pool + val}) == 6050, f"Duplicate {field}")
    check(
        sum(any(x[f"recipe{i}"] == "1" for i in range(1, 6)) for x in pool) == 4500, "Unexpected recipe union"
    )
    for task in tasks:
        held = Counter((x["scene_slot"], x["route"]) for x in val if x["task"] == task)
        check(len(held) == 10 and len({k[0] for k in held}) == 5, "Validation pairs")
        for domain in DOMAINS:
            rows = [x for x in pool if x["task"] == task and x["domain"] == domain]
            selections = []
            check(len(rows) == 600, "Pool size")
            pairs = defaultdict(set)
            for row in rows:
                pairs[row["scene_slot"]].add(row["route"] + row["replicate"])
            check(
                Counter(tuple(sorted(v)) for v in pairs.values())
                == Counter({("A1", "B1"): 100, ("A1", "A2", "B1", "B2"): 100}),
                "Incomplete pool",
            )
            for i, n_b in enumerate([0, 50, 100, 100, 100], 1):
                scenes = defaultdict(list)
                for x in rows:
                    if x[f"recipe{i}"] == "1":
                        scenes[x["scene_slot"]].append(x["route"] + x["replicate"])
                counts = Counter(tuple(sorted(v)) for v in scenes.values())
                expected = {("A1",): 200 - n_b, ("B1",): n_b}
                if i == 4:
                    expected = {("A1", "B1"): 100}
                if i == 5:
                    expected = {("A1", "A2"): 50, ("B1", "B2"): 50}
                check(
                    counts == Counter({k: v for k, v in expected.items() if v}),
                    f"Recipe {i} mismatch in {task} {domain}",
                )
                selections.append(set(scenes))
            check(selections[0] == selections[1] == selections[2], "Scene coverage 1-3")
            check(selections[3] == selections[4] < selections[0], "Scene coverage 4-5")
    return tasks


def key(row):
    return tuple(row[f] for f in ("recipe", "method", "seed", "domain", "task", "scene_slot"))


def guidance_table(prefix24):
    """Match each short prefix to the same policy, seed and scene at 24 steps."""
    matched = {}
    for x in prefix24:
        k = key(x)
        if k[1] in ("FlowMatching", "DirectAct"):
            check(k not in matched, "Duplicate reference trial")
            matched[k] = x
    check(len(matched) == 3600, "Missing reference trials")
    grouped = defaultdict(list)
    for row in read("results/short_prefix.csv"):
        k = key(row)
        ref = matched.pop(k, None)
        check(ref is not None, "Duplicate or unmatched short prefix")
        for n in (3, 6, 12, 24):
            if n == 24:
                policy, a, b = (int(ref[f]) for f in ("original", "expert_A", "expert_B"))
            else:
                a, b = (int(row[f"expert_{side}_{n}"]) for side in "AB")
                policy = None if n == 3 else int(row[f"policy_{n}"])
            check({a, b} <= {0, 1} and policy in (None, 0, 1), "Invalid prefix outcome")
            grouped[k[0], k[1], n].append((policy, (a + b) / 2))
    check(not matched, "Missing short prefixes")
    print("First replanning step | success (%) | expert minus policy (percentage points)")
    print("Recipe  Method          Step    Policy    Expert     Delta")
    for r in "345":
        for m in ("FlowMatching", "DirectAct"):
            for n in (3, 6, 12, 24):
                trials = grouped[r, m, n]
                check(len(trials) == 600, "Incomplete replanning cohort")
                # Compute the difference before rounding either percentage.
                p, e = zip(*trials)
                expert = sum(e) * 100 / len(e)
                own = f"{sum(p) * 100 / len(p):.2f}" if n != 3 else "-"
                gain = f"{(sum(e) - sum(p)) * 100 / len(p):+.2f}" if n != 3 else "-"
                print(f"{r:>4}    {m:14}{n:>6}{own:>10}{expert:10.2f}{gain:>10}")


def report(by_task=False, *, guidance=False):
    tasks = audit_pool()
    results = {}
    cohorts = defaultdict(set)
    scores = defaultdict(list)
    for x in read("results/main.csv"):
        k = key(x)
        check(k not in results and x["success"] in ("0", "1"), "Invalid main record")
        results[k] = int(x["success"])
        cohorts[k[:3]].add(k[3:])
        scores[k[:4]].append(results[k])
    check(len(results) == 39600 and len(cohorts) == 60, "Main coverage")
    check(len({frozenset(s) for s in cohorts.values()}) == 1, "Main scenes differ")
    main = next(iter(cohorts.values()))
    check(
        Counter(s[:2] for s in main) == Counter({(d, t): 66 for d in DOMAINS for t in tasks}),
        "Main scene counts",
    )
    if not by_task and not guidance:
        main_table(scores)

    prefix = defaultdict(list)
    subset = defaultdict(set)
    prefix24 = read("results/prefix24.csv")
    for x in prefix24:
        k = key(x)
        check(k[3:] not in subset[k[:3]] and results[k] == int(x["original"]), "Invalid original match")
        subset[k[:3]].add(k[3:])
        o, a, b, mid = [int(x[f]) for f in ("original", "expert_A", "expert_B", "midpoint")]
        check({o, a, b, mid} <= {0, 1}, "Invalid outcome")
        prefix[k[:2]].append((o, (a + b) / 2, mid))
    check(
        len(subset) == 36 and len({frozenset(s) for s in subset.values()}) == 1, "Intervention scenes differ"
    )
    check(
        Counter(s[:2] for s in next(iter(subset.values())))
        == Counter({(d, t): 20 for d in DOMAINS for t in tasks}),
        "Intervention scene counts",
    )
    if guidance:
        return guidance_table(prefix24)
    if by_task:
        return task_tables(results)
    print("\nFirst 24 actions | same scenes and seeds | success (%)")
    print("Recipe  Method           Original    Expert  Midpoint")
    for r in "345":
        for m in METHODS:
            rows = prefix[r, m]
            check(len(rows) == 600, "Missing matched trial")
            print(f"{r:>4}    {m:14}" + "".join(f"{100 * mean(v):10.2f}" for v in zip(*rows)))


def main_table(scores):
    print("Main success (%) | mean ± sample SD across three training seeds")
    print("Recipe  Domain    " + " ".join(f"{m:>16}" for m in METHODS))
    for r in "12345":
        for d in (*DOMAINS, "average"):
            cells = []
            for m in METHODS:
                values = [
                    100 * mean(mean(scores[r, m, s, b]) for b in DOMAINS if d in (b, "average"))
                    for s in SEEDS
                ]
                cells.append(f"{mean(values):.2f} ± {stdev(values):.2f}")
            print(f"{r:>4}    {d:10}" + " ".join(f"{v:>16}" for v in cells))


def task_tables(results):
    print("[← Multi-route study](README.md)\n\n# Results by task\n")
    print(
        "Success (%) across the same three training seeds. Each main cell is the mean ± "
        "sample standard deviation of three scores, each over 66 Clean and 66 Randomized scenes. "
        "Recipe 4 pairs A and B in each scene. Recipe 5 repeats one route in each of those scenes.\n"
    )
    print(
        "The intervention table for each task varies only the first 24 actions. "
        "All intervention columns use the same 20 Clean and 20 Randomized scenes per seed. "
        "Expert averages A and B success. Midpoint executes the averaged commands.\n"
    )
    scores = defaultdict(list)
    for (r, m, seed, domain, task, slot), outcome in results.items():
        scores[task, r, m, seed, domain].append(outcome)
    trials = defaultdict(list)
    for row in read("results/prefix24.csv"):
        r, m, seed, domain, task, slot = key(row)
        check(results[key(row)] == int(row["original"]), "Original outcome mismatch")
        o, a, b, mid = [int(row[f]) for f in ("original", "expert_A", "expert_B", "midpoint")]
        trials[task, r, m].append((o, a, b, (a + b) / 2, mid))
    for entry in read("manifests/tasks.csv"):
        task = entry["task"]
        print(f"## {entry['instruction']}\n\n[Watch A, midpoint and B](media/{task}.mp4)\n")
        for domain in ("average", *DOMAINS):
            if domain == "clean":
                print("\n<details>\n<summary>Clean and Randomized separately</summary>")
            print(f"\n**{domain.capitalize()}**\n")
            print("| Recipe | " + " | ".join(METHODS) + " |\n|:--|--:|--:|--:|--:|")
            for r in "12345":
                cells = []
                for m in METHODS:
                    values = [
                        100
                        * mean(mean(scores[task, r, m, s, d]) for d in DOMAINS if domain in (d, "average"))
                        for s in SEEDS
                    ]
                    cells.append(f"{mean(values):.2f} ± {stdev(values):.2f}")
                print("| " + r + " | " + " | ".join(cells) + " |")
        print("\n</details>")
        print("\n| Recipe | Method | Original | A | B | Expert | Midpoint |\n|:--|:--|--:|--:|--:|--:|--:|")
        for r in "345":
            for m in METHODS:
                check(len(trials[task, r, m]) == 120, "Incomplete task")
                values = [f"{100 * mean(x):.2f}" for x in zip(*trials[task, r, m])]
                print(f"| {r} | {m} | " + " | ".join(values) + " |")
        if task != "move_pillbottle_pad":
            print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--guidance", action="store_true", help="Compare expert guidance with early replanning")
    mode.add_argument("--tasks", action="store_true", help="Print task tables as Markdown")
    args = parser.parse_args()
    report(args.tasks, guidance=args.guidance)
