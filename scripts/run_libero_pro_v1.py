"""Schedule LIBERO-PRO evaluations and matched baseline replays."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout, suppress
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import random
import secrets
import signal
import subprocess
import sys
import tempfile
from threading import Event

ROOT = Path(__file__).resolve().parents[1]
V1_LOG_ROOT = ROOT / "logs/libero_pro_v1"
BASELINE_LOG_ROOT = ROOT / "logs/libero_pro_baseline_matched"
GPUS = tuple(range(6))
SUITES = tuple(
    f"libero_{family}_{perturbation}"
    for family in ("spatial", "object", "goal", "10")
    for perturbation in ("task", "swap")
)
MODEL = "gpt-6-astra"
PLANNER_TIMEOUTS = {"baseline": 5000, "v1": 6000}
MAX_PLANNER_ATTEMPTS = {"baseline": 2, "v1": 1}
TASKS = tuple((suite, task) for suite in SUITES for task in range(10))


def valid_task_seeds():
    # Follow env_server's import order and benchmark adapter so the sampling
    # plan uses the same installed LIBERO-PRO data as the episode runner.
    # Keep dependency notices off stdout, which is the JSON plan in preview.
    with redirect_stdout(sys.stderr):
        from robots.libero import env_server  # noqa: F401
        from rlinf.envs.libero.utils import benchmark

        suites = {name: benchmark.get_benchmark(name)() for name in SUITES}
        valid = {}
        for suite, task in TASKS:
            trials = len(suites[suite].get_task_init_states(task))
            seeds = range(1, min(11, trials))  # Seed 0 builds the original task memory.
            if seeds:
                valid[suite, task] = seeds
    return valid


def sample_cases(valid, candidates, count, sample_seed):
    if len(candidates) < count:
        raise ValueError(f"Need {count} eligible tasks, found only {len(candidates)}.")
    rng = random.Random(sample_seed)
    return [
        {"suite": suite, "task": task, "seed": rng.choice(valid[suite, task])}
        for suite, task in rng.sample(candidates, count)
    ]


def episode_slug(case):
    return f"{case['episode']:02d}_{case['suite']}_t{case['task']}_s{case['seed']}"


def replacement_plan(source, valid, sample_seed):
    original = json.loads(source.read_text(encoding="utf-8"))
    if original.get("variant") != "v1" or original.get("replaces_manifest"):
        raise ValueError("Provide the original v1 batch manifest.")

    episodes = original["episodes"]
    attempted = {(case["suite"], case["task"]) for case in episodes}
    if len(episodes) != len(attempted) or not attempted <= set(TASKS):
        raise ValueError("The source manifest must contain distinct LIBERO-PRO tasks.")

    failures = []
    for case in episodes:
        slug = episode_slug(case)
        exit_file = source.parent / f"{slug}.exit.json"
        if not exit_file.is_file():
            raise ValueError(f"The original batch still has an episode without an exit record: {slug}.")
        status = json.loads(exit_file.read_text(encoding="utf-8"))
        log_dir = source.parent / slug
        if status["exit_code"] == 0 or (log_dir / "states.json").exists():
            continue
        env_log = log_dir / "env_server.log"
        if env_log.is_file():
            error = env_log.read_text(encoding="utf-8", errors="replace")
            if "seed % trials" in error and "ZeroDivisionError" in error:
                failures.append(case)

    if not failures:
        raise ValueError("No empty-initial-state startup failures found in the original batch.")

    candidates = [task for task in valid if task not in attempted]
    replacements = sample_cases(valid, candidates, len(failures), sample_seed)
    return [
        {"episode": failed["episode"], **case, "replaces": failed}
        for failed, case in zip(failures, replacements)
    ], len(candidates)


def matched_baseline_plan(source, supplement, valid):
    original = json.loads(source.read_text(encoding="utf-8"))
    additions = json.loads(supplement.read_text(encoding="utf-8"))
    if original.get("variant") != "v1" or original.get("replaces_manifest"):
        raise ValueError("The first manifest must be the original v1 batch.")
    if additions.get("variant") != "v1" or not additions.get("replaces_manifest"):
        raise ValueError("The second manifest must be the v1 replacement batch.")
    if Path(additions["replaces_manifest"]).resolve() != source:
        raise ValueError("The replacement manifest refers to a different original batch.")

    originals = {case["episode"]: case for case in original["episodes"]}
    if len(original["episodes"]) != 60 or originals.keys() != set(range(1, 61)):
        raise ValueError("The original manifest must contain exactly episode numbers 1–60.")
    replacements = {}
    for case in additions["episodes"]:
        number = case["episode"]
        if number in replacements or originals.get(number) != case["replaces"]:
            raise ValueError(f"The replacement for episode {number} does not match its original case.")
        replacements[number] = case

    return validate_matched_cases(list({**originals, **replacements}.values()), valid)


def validate_matched_cases(cases, valid):
    by_number = {case["episode"]: case for case in cases}
    if len(cases) != 60 or by_number.keys() != set(range(1, 61)):
        raise ValueError("The paired case list must contain exactly episode numbers 1–60.")
    cases = [
        {name: by_number[number][name] for name in ("episode", "suite", "task", "seed")}
        for number in sorted(by_number)
    ]
    task_keys = {(case["suite"], case["task"]) for case in cases}
    if len(task_keys) != 60:
        raise ValueError("The combined v1 manifest must contain 60 distinct tasks.")
    for case in cases:
        if case["seed"] not in valid.get((case["suite"], case["task"]), ()):
            raise ValueError(f"This LIBERO-PRO installation cannot run {episode_slug(case)}.")
    return cases


def nvidia_query(*args):
    return subprocess.check_output(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    ).strip()


def get_cuda_ordinals():
    devices = []
    for line in nvidia_query("--query-gpu=index,pci.bus_id").splitlines():
        index, bus = line.split(",")
        pci_order = int(bus.strip().replace(":", "").replace(".", ""), 16)
        devices.append((pci_order, int(index)))
    if not devices:
        raise ValueError("nvidia-smi returned no physical GPUs.")
    # The Bash entry point sets CUDA_DEVICE_ORDER=PCI_BUS_ID.
    return {index: ordinal for ordinal, (_, index) in enumerate(sorted(devices))}


def gpu_idle(gpu):
    try:
        snapshot = nvidia_query(f"--id={gpu}", "--query-gpu=memory.used,utilization.gpu")
        memory, utilization = (int(field) for field in snapshot.split(","))
        processes = nvidia_query(f"--id={gpu}", "--query-compute-apps=pid")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"GPU {gpu}: could not check status ({exc})", flush=True)
        return False
    return not processes and memory <= 512 and utilization == 0


def episode_command(case, cuda_device, output_dir, variant):
    suite, task, seed = (case[key] for key in ("suite", "task", "seed"))
    return [
        str(ROOT / ".venv/bin/rpent"), "--env", "libero", "--libero-type", "pro",
        "--libero-variant", variant, "--planner", "codex", "--model", MODEL,
        "--suite", suite, "--task", str(task), "--seed", str(seed),
        "--max-turns", "100", "--max-episode-steps", "10000",
        "--planner-timeout-s", str(PLANNER_TIMEOUTS[variant]), "--cuda-device", str(cuda_device),
        "--output-dir", str(output_dir),
    ]


def run_attempt(case, cuda_device, output_dir, console_path, stop, variant):
    command = episode_command(case, cuda_device, output_dir, variant)
    with console_path.open("x") as console:
        with subprocess.Popen(
            command, cwd=ROOT, stdout=console, stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process:
            while process.poll() is None and not stop.wait(1):
                pass
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()

    # RPent can exit with code 0 even when the Codex planner hit its deadline.
    message = f"Codex SDK timed out after {PLANNER_TIMEOUTS[variant]}s"
    for report in [output_dir / "run.log", *output_dir.glob("codex_*.txt")]:
        if report.is_file():
            with report.open(encoding="utf-8", errors="replace") as log:
                for line in log:
                    line = line.rstrip()
                    if line.endswith(f" E [agent] error: {message}") or line == f"[codex-planner] {message}":
                        return process.returncode, True
    return process.returncode, False


def run_case(case, gpu, cuda_device, batch_dir, stop, variant):
    slug = episode_slug(case)
    max_attempts = MAX_PLANNER_ATTEMPTS[variant]
    attempts = []
    for number in range(1, max_attempts + 1):
        attempt_root = batch_dir if number == 1 else batch_dir / "retries"
        attempt_root.mkdir(exist_ok=True)
        output_dir = attempt_root / slug
        console_path = attempt_root / f"{slug}.console.log"
        print(f"GPU {gpu}: starting {slug} (attempt {number}/{max_attempts})", flush=True)
        exit_code, timed_out = run_attempt(case, cuda_device, output_dir, console_path, stop, variant)
        attempts.append({
            "attempt": number,
            "output_dir": str(output_dir.relative_to(batch_dir)),
            "console_log": str(console_path.relative_to(batch_dir)),
            "exit_code": exit_code,
            "planner_timed_out": timed_out,
        })
        if not timed_out or stop.is_set() or number == max_attempts:
            break
        print(f"GPU {gpu}: {slug} hit the Planner timeout; retrying from the initial state.", flush=True)

    result = {
        **case, "gpu": gpu, "exit_code": exit_code, "planner_timed_out": timed_out,
        "final_output_dir": attempts[-1]["output_dir"], "attempts": attempts,
    }
    with (batch_dir / f"{slug}.exit.json").open("x") as status:
        json.dump(result, status, indent=2)
    outcome = "Planner timeout" if timed_out else f"exit {exit_code}"
    print(f"GPU {gpu}: finished {slug} ({outcome}, {len(attempts)} attempt(s))", flush=True)
    return exit_code


def worker(gpu, cuda_device, slots, pending, batch_dir, stop, variant):
    failures = 0
    lock_path = V1_LOG_ROOT / f".gpu{gpu}.lock"
    with lock_path.open("a") as lock, ThreadPoolExecutor(max_workers=slots) as episodes:
        while not stop.is_set() and not pending.empty():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stop.wait(30)
                continue
            try:
                if gpu_idle(gpu):
                    # Hold the physical GPU lock while the whole group runs.
                    # A second idle check would see the first episode as busy.
                    group = []
                    try:
                        for _ in range(slots):
                            if stop.is_set():
                                break
                            try:
                                case = pending.get_nowait()
                            except Empty:
                                break
                            group.append(episodes.submit(
                                run_case, case, gpu, cuda_device, batch_dir, stop, variant,
                            ))
                        failures += sum(future.result() != 0 for future in as_completed(group))
                    except BaseException:
                        stop.set()
                        episodes.shutdown(wait=True)
                        raise
                    continue
                print(f"GPU {gpu}: waiting until idle", flush=True)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            stop.wait(30)
    return failures


def preflight():
    from rpent.planner.codex import CodexPlanner

    if bool(os.environ.get("CODEX_BASE_URL")) != bool(os.environ.get("CODEX_API_KEY")):
        raise SystemExit("Set both CODEX_BASE_URL and CODEX_API_KEY to override the relay.")
    planner = CodexPlanner(output_dir=".", dashboard_events=None)
    if not planner._base_url or not planner._api_key:
        raise SystemExit("Configure a Responses relay in CODEX_HOME or provide the environment pair.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="launch the episodes in the plan")
    parser.add_argument("--sample-seed", type=int, help="seed for reproducible case sampling")
    parser.add_argument("--episodes-per-gpu", type=int, choices=(1, 2),
                        help="parallel episodes on the baseline's last GPU (default: 2)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replace-empty-init", type=Path, metavar="MANIFEST",
                      help="replace the original batch's empty-initial-state startup failures")
    mode.add_argument("--baseline-from-v1", nargs=2, type=Path, metavar=("ORIGINAL", "SUPPLEMENT"),
                      help="replay the merged v1 cases with the original Memory-enabled framework")
    mode.add_argument("--baseline-case-file", type=Path, metavar="CASES",
                      help="replay a frozen 60-case list with the original Memory-enabled framework")
    args = parser.parse_args()
    baseline = bool(args.baseline_from_v1 or args.baseline_case_file)
    variant = "baseline" if baseline else "v1"
    if baseline and args.sample_seed is not None:
        parser.error("The baseline replay uses a fixed case list and takes no sampling seed.")
    if not baseline and args.episodes_per_gpu is not None:
        parser.error("--episodes-per-gpu applies to the matched baseline replay.")

    valid = valid_task_seeds()
    provenance = {}
    try:
        cuda_ordinals = get_cuda_ordinals() if baseline or args.run else {gpu: gpu for gpu in GPUS}
        gpus = (max(cuda_ordinals),) if baseline else GPUS
        slots = (args.episodes_per_gpu or 2) if baseline else 1
        if not baseline and any(cuda_ordinals.get(gpu) != gpu for gpu in gpus):
            raise ValueError("GPU indices 0–5 do not match the physical CUDA PCI order on this host.")
        if args.baseline_from_v1:
            source, supplement = (path.resolve() for path in args.baseline_from_v1)
            cases = matched_baseline_plan(source, supplement, valid)
            provenance = {"source_v1_manifests": [str(source), str(supplement)]}
        elif args.baseline_case_file:
            cases = validate_matched_cases(json.loads(args.baseline_case_file.read_text(encoding="utf-8")), valid)
            provenance = {"baseline_case_file": str(args.baseline_case_file)}
        else:
            sample_seed = args.sample_seed if args.sample_seed is not None else secrets.randbits(64)
            provenance = {"sample_seed": sample_seed}
            if args.replace_empty_init:
                source = args.replace_empty_init.resolve()
                cases, candidates = replacement_plan(source, valid, sample_seed)
                provenance.update(replaces_manifest=str(source), replacement_pool_size=candidates)
            else:
                cases = [
                    {"episode": number, **case}
                    for number, case in enumerate(sample_cases(valid, list(valid), 60, sample_seed), 1)
                ]
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))

    manifest = {
        "variant": variant, "model": MODEL,
        "reasoning_effort": "low", "planner_timeout_s": PLANNER_TIMEOUTS[variant],
        "planner_max_attempts": MAX_PLANNER_ATTEMPTS[variant],
        "gpus": gpus, "episodes_per_gpu": slots, "eligible_task_count": len(valid),
        "excluded_tasks": [{"suite": suite, "task": task} for suite, task in TASKS if (suite, task) not in valid],
        **provenance, "episodes": cases,
    }
    if not args.run:
        print(json.dumps(manifest, indent=2))
        return 0

    preflight()
    V1_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_root = BASELINE_LOG_ROOT if baseline else V1_LOG_ROOT
    log_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    batch_dir = Path(tempfile.mkdtemp(prefix=f"{stamp}_", dir=log_root))
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    batch_info = "original Memory enabled" if baseline else f"sample seed {sample_seed}"
    print(f"Batch output: {batch_dir} ({batch_info})", flush=True)

    pending = Queue()
    for case in cases:
        pending.put(case)
    stop = Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [
            pool.submit(worker, gpu, cuda_ordinals[gpu], slots, pending, batch_dir, stop, variant)
            for gpu in gpus
        ]
        try:
            failures = sum(future.result() for future in as_completed(futures))
        finally:
            stop.set()
    print(f"Batch ended: {pending.qsize()} unstarted, {failures} nonzero child exits. "
          f"See states.json and Planner logs in {batch_dir}.", flush=True)
    return int(bool(failures or pending.qsize()))


if __name__ == "__main__":
    sys.exit(main())
