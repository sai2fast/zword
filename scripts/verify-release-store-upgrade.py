#!/usr/bin/env python3
"""Verify preserved pins and resumption across two native release archives."""

import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile


archive_check = import_module("verify-release-archive")


def open_package(path, checksum, target, revision, work, env):
    archive_check.require(archive_check.digest(path) == checksum, f"wrong archive digest: {path.name}")
    work.mkdir()
    files = archive_check.unpack(path, work)
    archive_check.require(
        archive_check.digest(path) == checksum, f"archive changed during unpacking: {path.name}"
    )
    cli, mcp = archive_check.executables(files, ".exe" if sys.platform == "win32" else "")
    _, cli_build = archive_check.version(cli, "zword", target, env)
    _, mcp_build = archive_check.version(mcp, "zword-mcp", target, env)
    archive_check.require(
        cli_build == mcp_build and cli_build[1] in (revision, revision[:12]),
        f"unexpected source revision: {path.name}",
    )
    return cli, mcp


def confirm_upgrade(args, work):
    env = archive_check.environment(work)
    old_cli, old_mcp = open_package(
        args.old_archive, args.old_sha256, args.target, args.old_revision, work / "old", env
    )
    new_cli, new_mcp = open_package(
        args.new_archive, args.new_sha256, args.target, args.new_revision, work / "new", env
    )
    samples = work / "samples"
    store = work / "store"
    samples.mkdir()
    store.mkdir(mode=0o700)
    fixture = Path(__file__).resolve().parents[1] / archive_check.FIXTURE
    sample = samples / "sample.dylib"
    shutil.copyfile(fixture, sample)
    binary_id = archive_check.FIXTURE_SHA256

    with archive_check.server(old_mcp, samples, store, env, work / "old.stderr") as client:
        archive_check.require(
            client.call("import_artifact", path=sample.name)["binary_id"] == binary_id,
            "previous build imported an unexpected fixture",
        )
        sweep_id = client.call("prepare_sweep", binary_id=binary_id)["sweep_id"]
        progress = client.call(
            "run_sweep_slice", binary_id=binary_id, sweep_id=sweep_id, max_candidates=1
        )
        before = archive_check.sweep_rows(client, binary_id, sweep_id)
        committed = [row for row in before if row is not None]
        archive_check.require(
            len(committed) == 1 and progress["processed_this_call"] == 1,
            "previous build did not commit one fixture result",
        )
        row = committed[0]
        old_mcp_page = archive_check.read_mcp(client, binary_id, row)
    old_cli_page = archive_check.read_cli(old_cli, env, store, binary_id, row)

    with archive_check.server(new_mcp, samples, store, env, work / "new.stderr") as client:
        archive_check.require(
            archive_check.sweep_rows(client, binary_id, sweep_id) == before,
            "new MCP changed the previous sweep's published rows",
        )
        archive_check.require(
            archive_check.read_mcp(client, binary_id, row) == old_mcp_page,
            "new MCP changed the previous artifact pages",
        )
        expected_remaining = len(before) - len(committed)
        progress = client.call(
            "run_sweep_slice", binary_id=binary_id, sweep_id=sweep_id, max_candidates=expected_remaining
        )
        after = archive_check.sweep_rows(client, binary_id, sweep_id)
        archive_check.require(
            (progress["processed_this_call"], progress["pending"], progress["failed"])
            == (expected_remaining, 0, 0),
            "new MCP did not finish the previous sweep",
        )
        archive_check.require(
            len(after) == len(before)
            and all(result is not None for result in after)
            and all(prior is None or prior == current for prior, current in zip(before, after)),
            "new MCP changed previously committed sweep results",
        )

    sample.unlink()
    removed = archive_check.check_detached(
        new_cli, new_mcp, samples, store, env, work / "detached.stderr", binary_id,
        committed, [old_mcp_page], [old_cli_page],
    )
    prior_pages = json.dumps(old_cli_page, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "target": args.target,
        "old_revision": args.old_revision,
        "old_archive_sha256": args.old_sha256,
        "new_revision": args.new_revision,
        "new_archive_sha256": args.new_sha256,
        "fixture_sha256": binary_id,
        "sweep_id": sweep_id,
        "preserved_rows": len(committed),
        "resumed_rows": expected_remaining,
        "snapshot_count_removed": removed,
        "previous_graph_and_pseudocode_sha256": hashlib.sha256(prior_pages).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=archive_check.TARGETS)
    for label in ("old", "new"):
        parser.add_argument(f"--{label}-archive", required=True, type=Path)
        parser.add_argument(f"--{label}-sha256", required=True)
        parser.add_argument(f"--{label}-revision", required=True)
    args = parser.parse_args()
    for revision in (args.old_revision, args.new_revision):
        archive_check.require(re.fullmatch(r"[0-9a-f]{40}", revision), "invalid source revision")
    for checksum in (args.old_sha256, args.new_sha256):
        archive_check.require(re.fullmatch(r"[0-9a-f]{64}", checksum), "invalid archive digest")
    host = archive_check.ARCHITECTURES.get(platform.machine().lower())
    archive_check.require(
        (sys.platform, host) == archive_check.TARGETS[args.target],
        f"expected native {args.target} host, found {sys.platform}/{platform.machine()}",
    )
    archive_check.require(
        args.old_revision != args.new_revision and args.old_sha256 != args.new_sha256,
        "old and new packages must be different",
    )
    with tempfile.TemporaryDirectory(prefix="zw-upgrade-", dir=archive_check.scratch_parent()) as folder:
        print(json.dumps(confirm_upgrade(args, Path(folder)), indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        sys.exit(f"release store upgrade failed: {error}")
