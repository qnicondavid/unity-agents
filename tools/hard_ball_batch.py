"""
Run one batch of 3DBallHard with the settings of 3DBall.

The numbers stay the same: 3DBallHard_b45_c00_s2 gets the settings of 3DBall_b45_c00_s2. They are
read from the 3DBall configs in data/configs, nothing is drawn. If two 3DBall configs have the same
settings, only the first one runs.

    python tools/hard_ball_batch.py b45 --env-path <built-3DBallHard> --parallel 6 --dry-run
    python tools/hard_ball_batch.py b45 --env-path <built-3DBallHard> --parallel 6

A name that ends in _test repeats five old configs instead, to check a new build. With m02_test,
the runs are 3DBallHard_c15_s2_m02_test and so on.

Use the ML-Agents environment. Ctrl+C or closing the window stops the batch, and the same command
goes on with it. Export the curves afterwards with tools/export_curves.py.
"""

import argparse
import ctypes
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

import collect_run
from collect_run import CONFIG_DIR, CSV_FILE, REPO_ROOT, RESULTS_DIR, TUNEABLE_SECTION
from paired_batch import logged_runs

BASE_CONFIG = REPO_ROOT / "3DBallHard_config.yaml"
LOG_DIR = RESULTS_DIR / "logs"
SEEDS = (2, 3)
TEST_CONFIGS = ("b44_c24", "c15", "c18", "c46", "b44_c19")
SUMMARIES = 41  # 500,000 steps, one summary every 12,000
FIRST_PORT, PORT_STEP = 5005, 10
MAX_FAILURES = 3

# in 3DBallHard_b45_c00_s2, the config is b45_c00; the first batch has no number, as in 3DBall_c00_s2
RUN_ID = re.compile(r"(3DBall|3DBallHard)_((?:b(\d+)_)?c(\d+))_s([23])")


# Which runs --------------------------------------------------------------------------------------

def ball_configs(logged: dict[str, dict]) -> dict[str, tuple]:
    """The settings of every 3DBall config, in the order of the batches."""
    names = [name for name, section in TUNEABLE_SECTION.items() if section]
    found = {}
    for run_id, row in logged.items():
        match = RUN_ID.fullmatch(run_id)
        if match and match[1] == "3DBall":
            settings = tuple(float(row[name]) for name in names)
            found[int(match[3] or 0), int(match[4])] = (match[2], settings)
    return dict(found[number] for number in sorted(found))


def planned_runs(batch: str, logged: dict[str, dict]) -> list[str]:
    if batch.endswith("_test"):
        return [f"3DBallHard_{config}_s{seed}_{batch}" for seed in SEEDS for config in TEST_CONFIGS]
    all_configs = ball_configs(logged)
    first = {}
    for config, settings in all_configs.items():
        first.setdefault(settings, config)
    configs = []
    for config, settings in all_configs.items():
        if not config.startswith(f"{batch}_"):
            continue
        other = first[settings]
        if other == config:
            configs.append(config)
            continue
        state = "already has" if f"3DBallHard_{other}_s2" in logged else "gets"
        print(f"[LEFT OUT] {config}: 3DBallHard {state} these settings as {other}")
    return [f"3DBallHard_{config}_s{seed}" for seed in SEEDS for config in configs]


def read_behavior(path: Path, name: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["behaviors"][name]


def settings_for(run_id: str) -> dict:
    """The settings of the 3DBall run with the same number. All other values must be equal already."""
    match = RUN_ID.match(run_id)
    ball_run = f"3DBall_{match[2]}_s{match[5]}"
    ball = read_behavior(CONFIG_DIR / f"{ball_run}.yaml", "3DBall")
    hard = read_behavior(BASE_CONFIG, "3DBallHard")
    settings = {}
    for name, section in TUNEABLE_SECTION.items():
        settings[name] = (ball[section] if section else ball).pop(name)
        (hard[section] if section else hard).pop(name)
    if ball != hard:
        raise ValueError(f"{ball_run} and {BASE_CONFIG.name} differ in a value that is not one of the settings")
    return settings


# One run -----------------------------------------------------------------------------------------

def row_file(run_id: str) -> Path:
    return LOG_DIR / f"{run_id}.csv"


def run_one(run_id: str, port: int, env_path: str) -> None:
    """Runs in a process of its own and writes its row to a file of its own."""
    with open(BASE_CONFIG) as f:
        config = yaml.safe_load(f)
    config["env_settings"] = {"base_port": port}
    config["engine_settings"] = {"no_graphics": True}
    base = RESULTS_DIR / f"3DBallHard_{port}_base.yaml"
    with open(base, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]  # for mlagents-learn
    collect_run.CSV_FILE = row_file(run_id)
    collect_run.CSV_FILE.unlink(missing_ok=True)
    collect_run.run_and_log_experiment(base, run_id, seed=int(RUN_ID.match(run_id)[5]),
                                       tuneables=settings_for(run_id), env_path=env_path)


def add_to_run_log(run_id: str) -> bool:
    """Adds a finished run. Only the main process does this, one run at a time, so no two rows can mix."""
    if not row_file(run_id).exists():
        return False
    row = row_file(run_id).read_bytes().partition(b"\n")[2]  # without the header
    if not row or len(collect_run.get_reward_curve(run_id, "3DBallHard")) != SUMMARIES:
        return False
    with open(CSV_FILE, "ab") as f:
        f.write(row)
    return True


def add_waiting_rows(runs: list[str]) -> None:
    """Adds runs that finished while the main process was gone or the run log was open in another program."""
    logged = logged_runs()
    try:
        for run_id in runs:
            if run_id not in logged and add_to_run_log(run_id):
                print(f"{run_id}: finished earlier, added to the run log now")
    except PermissionError:
        print("[ERROR] the run log is open in another program. Close it and start the same command again.")


# The batch ---------------------------------------------------------------------------------------

def port_in_use(port: int) -> bool:
    for host in ("localhost", ""):
        with socket.socket() as s:
            try:
                s.bind((host, port))
            except OSError:
                return True
    return False


def run_batch(runs: list[str], ports: list[int], env_path: str) -> None:
    waiting = queue.Queue()
    for run_id in runs:
        waiting.put(run_id)
    minutes, failed = [], []
    lock, stop = threading.Lock(), threading.Event()

    def stream(port: int) -> None:
        while not stop.is_set():
            try:
                run_id = waiting.get_nowait()
            except queue.Empty:
                return
            started = time.time()
            with open(LOG_DIR / f"{run_id}.log", "w") as output:
                subprocess.run([sys.executable, __file__, "--one", run_id, "--port", str(port), "--env-path", env_path],
                               stdout=output, stderr=subprocess.STDOUT)
            took = (time.time() - started) / 60
            with lock:
                try:
                    finished, note = add_to_run_log(run_id), ""
                except PermissionError:  # for example when it is open in Excel
                    finished, note = True, " | the run log is open in another program, its row is added at the end"
                if finished:
                    minutes.append(took)
                    left = (len(runs) - len(minutes) - len(failed)) * sum(minutes) / len(minutes) / len(ports) / 60
                    print(f"{time.strftime('%H:%M')} {run_id}: {took:.1f} min | {len(minutes)} of {len(runs)} done, "
                          f"about {left:.1f} h left{note}", flush=True)
                    continue
                failed.append(run_id)
                print(f"{time.strftime('%H:%M')} [FAILED] {run_id}: see results/logs/{run_id}.log", flush=True)
                if len(failed) == MAX_FAILURES:
                    print(f"{MAX_FAILURES} runs failed, so no new ones are started", flush=True)
                    stop.set()

    threads = [threading.Thread(target=stream, args=(port,), daemon=True) for port in ports]
    for thread in threads:
        thread.start()
    try:
        for thread in threads:
            while thread.is_alive():
                thread.join(timeout=1)
    except KeyboardInterrupt:
        # the runs in progress get the Ctrl+C too and end early, so they are not logged
        stop.set()
        print("stopping, the runs in progress are not logged", flush=True)
        for thread in threads:
            thread.join()
    if minutes:
        print(f"{len(minutes)} runs finished, {len(failed)} failed, {sum(minutes) / len(minutes):.1f} minutes per run")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", nargs="?", help="a batch of 3DBall, such as b45, or a name that ends in _test")
    parser.add_argument("--env-path", help="the built 3DBallHard environment")
    parser.add_argument("--parallel", type=int, default=1, help="how many runs side by side")
    parser.add_argument("--dry-run", action="store_true", help="only print what would run")
    parser.add_argument("--one", metavar="RUN_ID", help="used by the script itself, for a single run")
    parser.add_argument("--port", type=int, default=FIRST_PORT, help="used with --one")
    args = parser.parse_args(argv)
    if not args.batch and not args.one:
        parser.error("name a batch, such as b45")
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    if not args.dry_run and not (args.env_path and Path(args.env_path).exists()):
        parser.error("--env-path must be the built 3DBallHard environment")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.one:
        run_one(args.one, args.port, args.env_path)
        return 0

    collect_run.check_headers()
    if not CSV_FILE.read_bytes().endswith(b"\n"):
        print(f"[ERROR] {CSV_FILE.name} does not end with a new line, so a new row would damage its last one")
        return 1
    logged = logged_runs()
    runs = planned_runs(args.batch, logged)
    if not runs:
        print(f"[ERROR] 3DBall has no batch {args.batch}")
        return 1
    settings = {run_id: settings_for(run_id) for run_id in runs}

    if not args.dry_run:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        add_waiting_rows(runs)
        logged = logged_runs()
    alone = [run_id for run_id in runs if run_id not in logged and (RESULTS_DIR / run_id).exists()]
    for run_id in alone:
        print(f"[LEFT ALONE] {run_id}: its folder is in results/, but it is not in the run log. "
              "To run it again, move that folder away first.")
    todo = [run_id for run_id in runs if run_id not in logged and run_id not in alone]
    print(f"{args.batch}: {len(runs)} runs, {len(runs) - len(todo) - len(alone)} in the run log, "
          f"{len(alone)} left alone, {len(todo)} to do, {args.parallel} at a time")

    if args.dry_run:
        for run_id in todo:
            print(run_id, *(f"{name}={value}" for name, value in settings[run_id].items()))
        return 0
    ports = [FIRST_PORT + PORT_STEP * i for i in range(args.parallel)]
    busy = [port for port in ports if port_in_use(port)]
    if busy:
        print(f"[ERROR] these ports are in use: {busy}. Is another batch running?")
        return 1
    if os.name == "nt":  # no standby while this runs, the screen can still turn off
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    run_batch(todo, ports, args.env_path)
    add_waiting_rows(todo)
    return 0 if set(runs) <= set(logged_runs()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
