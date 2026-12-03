"""Measure the frozen held-out workload on macOS. Run with python -m tools.runtime_checks."""

import errno
import io
import json
import os
import platform
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "evals/held-out/frozen.json"
REVISION = "453ac90316040a08a71cab0b72efb9f293ea0da4"
PROFILE = '(version 1)(allow default)(deny network-outbound (remote ip))(allow network-outbound (remote ip "localhost:*"))'
TEST_ADDRESS = (
    "192.0.2.1",
    443,
)  # Reserved documentation address, no DNS or data sent.
SAMPLE_INTERVAL = 0.05


def frozen_source(folder):
    """Use the exact implementation, grammar and study driver recorded at the freeze."""
    archive = subprocess.check_output(
        [
            "git",
            "archive",
            REVISION,
            "src",
            "tools/bilingual_study.py",
            "config",
            "requirements.lock",
        ],
        cwd=ROOT,
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        tree.extractall(folder, filter="data")
    for name in ("models", "corpus", "evals"):
        (folder / name).symlink_to(ROOT / name, target_is_directory=True)


def worker(folder, mode, language, output):
    sys.path[:0] = [str(folder), str(folder / "src")]
    from tools import bilingual_study as study
    from veridossier.security.zero_egress import (
        install_loopback_socket_guard,
        is_loopback_host,
        runtime_downloads_disabled,
    )

    frozen = json.loads(FREEZE.read_text())
    config = {**frozen["config"], "retriever": mode}
    settings = study.settings_for(config)
    if (
        study.implementation_id() != frozen["implementation"]
        or study.sha(study.BANK.read_bytes()) != frozen["bank"]
        or study.sha(study.MANIFEST.read_bytes()) != frozen["manifest"]
        or settings.embedding_model_name != frozen["embedding"]
        or study.model_digest(settings.generation_model_path) != frozen["model"]
    ):
        raise RuntimeError("The workload differs from the held-out freeze.")
    if not (
        settings.zero_egress
        and settings.enforce_loopback_only
        and runtime_downloads_disabled(settings)
    ):
        raise RuntimeError("Enable local-only runtime settings before this check.")

    # This fresh interpreter inherits the macOS restriction, but has no VeriDossier guard.
    native = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            f"import socket; s=socket.socket(); s.settimeout(2); print(s.connect_ex({TEST_ADDRESS!r}))",
        ],
        text=True,
    ).strip()
    if int(native) != errno.EPERM:
        raise RuntimeError(
            f"Expected a macOS denial for the child probe, got {native}."
        )
    install_loopback_socket_guard()
    guarded_connect = socket.socket.connect
    phase = "control"
    connections = Counter()

    def logged_connect(sock, address):
        if not isinstance(address, tuple):
            return guarded_connect(sock, address)
        host, port = address[:2]
        try:
            result = guarded_connect(sock, address)
        except OSError as exc:
            outcome = (
                "blocked by app"
                if "zero-egress guard" in str(exc)
                else "connection error"
            )
            connections[phase, host, port, outcome] += 1
            raise
        connections[phase, host, port, "connected"] += 1
        return result

    bank = study.load_bank()
    pairs = [
        {**p, "question": {language: p["question"][language]}}
        for p in bank
        if p["split"] == "test"
    ]
    with patch.object(socket.socket, "connect", logged_connect):
        try:
            with socket.create_connection(TEST_ADDRESS, timeout=2):
                raise RuntimeError("The app allowed the external control.")
        except OSError as exc:
            if "zero-egress guard" not in str(exc):
                raise
        phase = "workload"
        # Separate fresh processes give EN and FR independent memory measurements.
        with patch.object(study, "load_bank", return_value=pairs):
            rows = study.trial(config, "test", generate=True)
    statuses = Counter(r["status"] for r in rows)
    if len(rows) != 30 or statuses["error"] == len(rows):
        raise RuntimeError(f"Incomplete {mode} workload: {dict(statuses)}")
    events = [
        {"phase": p, "host": host, "port": port, "outcome": decision, "count": count}
        for (p, host, port, decision), count in sorted(connections.items())
    ]
    if mode == "hybrid" and not any(
        e["phase"] == "workload"
        and e["outcome"] == "connected"
        and is_loopback_host(e["host"])
        for e in events
    ):
        raise RuntimeError("The positive loopback control did not run.")
    output.write_text(
        json.dumps(
            {
                "mode": mode,
                "language": language,
                "questions": len(rows),
                "statuses": dict(statuses),
                "empty_nonerror_outputs": sum(
                    r["status"] != "error" and not r["answer"].strip() for r in rows
                ),
                "child_probe": {
                    "host": TEST_ADDRESS[0],
                    "port": TEST_ADDRESS[1],
                    "outcome": "EPERM",
                },
                "python_tcp_connect_log": events,
            }
        )
    )


def measure(folder, mode, language):
    import psutil

    output = folder / f"{mode}-{language}.json"
    command = [
        "/usr/bin/sandbox-exec",
        "-p",
        PROFILE,
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--worker",
        str(folder),
        mode,
        language,
        str(output),
    ]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    peak = samples = 0
    llama_pids = set()
    with subprocess.Popen(command, cwd=ROOT, env=env) as child:
        process = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                descendants = process.children(recursive=True)
                rss = process.memory_info().rss
            except psutil.NoSuchProcess:
                break
            for proc in descendants:
                try:
                    rss += proc.memory_info().rss
                    if proc.name().startswith("llama"):
                        llama_pids.add(proc.pid)
                except psutil.NoSuchProcess:
                    continue
            peak = max(peak, rss)
            samples += 1
            time.sleep(SAMPLE_INTERVAL)
        if child.wait():
            raise RuntimeError(f"The {mode}/{language} worker failed.")
    result = json.loads(output.read_text())
    if not llama_pids:
        raise RuntimeError("The monitor missed the local generator.")
    result.update(
        peak_rss_bytes=peak, samples=samples, llama_processes_observed=len(llama_pids)
    )
    print(
        f"{mode} {language}: {peak / 2**30:.2f} GiB, {dict(result['statuses'])}",
        flush=True,
    )
    return result


def host_info():
    chip, ram = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], text=True
    ).splitlines()
    return {"chip": chip, "installed_ram_bytes": int(ram)}


def run():
    if sys.platform != "darwin":
        raise RuntimeError("These checks use process-local macOS network restrictions.")
    started = datetime.now(UTC).isoformat()
    with tempfile.TemporaryDirectory(prefix="veridossier-profile-") as tmp:
        folder = Path(tmp)
        frozen_source(folder)
        runs = [
            measure(folder, mode, lang)
            for mode in ("hybrid", "model-only")
            for lang in ("en", "fr")
        ]
    frozen = json.loads(FREEZE.read_text())
    report = {
        "started_utc": started,
        "completed_utc": datetime.now(UTC).isoformat(),
        "system": f"macOS {platform.mac_ver()[0]} {platform.machine()}",
        "hardware": host_info(),
        "source_revision": REVISION,
        "implementation": frozen["implementation"],
        "model_sha256": frozen["model"],
        "seed": frozen["config"]["seed"],
        "memory": "Largest sampled sum of resident bytes in Python and its descendants. Shared pages can count twice. This process measure excludes the MongoDB VM and gives no separate GPU total.",
        "sample_interval_seconds": SAMPLE_INTERVAL,
        "macos_network_profile": PROFILE,
        "network": "macOS restricts workers and children to loopback IP connections. The log covers the deliberate TCP probes and workload calls through Python socket.connect.",
        "runs": runs,
    }
    # Replays never overwrite the published measurements or the graded answers.
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = ROOT / "runtime_data/bilingual-study/runtime-checks" / f"{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)
    return path


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5]))
    else:
        run()
