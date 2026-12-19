#!/usr/bin/env python3
"""Agentic RL sandbox concurrency, cold-start, timeout, and pool capacity simulator.

Pure Python 3.10+ standard library. Uses shared GPU/model baselines from common/rl_specs.py.

Usage:
    python3 sim_sandbox_pool.py --scenario all
    python3 sim_sandbox_pool.py --scenario coldstart|timeout|pool|hetero
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.rl_specs import GPUS, MODELS


@dataclass(frozen=True)
class SandboxRuntimeSpec:
    """Startup latency and per-instance resource footprint of a sandbox runtime."""

    name: str
    boot_ms: float
    reset_ms: float
    vcpu_per_env: float
    ram_gib_per_env: float
    iops_per_env: float
    isolation_tier: str


RUNTIMES: dict[str, SandboxRuntimeSpec] = {
    "docker-cold": SandboxRuntimeSpec(
        name="Docker Cold Start",
        boot_ms=2800.0,
        reset_ms=420.0,
        vcpu_per_env=1.0,
        ram_gib_per_env=1.5,
        iops_per_env=85.0,
        isolation_tier="namespace/cgroups",
    ),
    "kata-vm": SandboxRuntimeSpec(
        name="Kata MicroVM",
        boot_ms=650.0,
        reset_ms=210.0,
        vcpu_per_env=1.25,
        ram_gib_per_env=1.75,
        iops_per_env=65.0,
        isolation_tier="lightweight VM",
    ),
    "firecracker-snap": SandboxRuntimeSpec(
        name="Firecracker Snapshot",
        boot_ms=95.0,
        reset_ms=45.0,
        vcpu_per_env=1.0,
        ram_gib_per_env=1.25,
        iops_per_env=40.0,
        isolation_tier="KVM snapshot",
    ),
    "warm-pool": SandboxRuntimeSpec(
        name="Pre-warmed Pool",
        boot_ms=12.0,
        reset_ms=18.0,
        vcpu_per_env=1.0,
        ram_gib_per_env=1.50,
        iops_per_env=30.0,
        isolation_tier="pooled KVM",
    ),
}


@dataclass(frozen=True)
class ColdStartResult:
    runtime: str
    boot_ms: float
    episode_llm_s: float
    episode_tool_s: float
    episode_env_s: float
    episode_total_s: float
    gpu_busy_pct: float
    eff_tok_per_s_per_gpu: float


def simulate_cold_start(
    model_key: str = "qwen3-8b",
    gpu_key: str = "h100-80g",
    turns: int = 6,
    tokens_per_turn: int = 320,
    tool_exec_s: float = 1.80,
    batch_per_gpu: int = 16,
    bw_eff: float = 0.68,
) -> list[ColdStartResult]:
    """Compare episode makespan and GPU utilization across sandbox boot technologies."""
    model = MODELS[model_key]
    gpu = GPUS[gpu_key]
    # Decode throughput per GPU is memory-bandwidth bound at batch_per_gpu
    active_gb = model.active_weight_gb(2.0)
    kv_gb = batch_per_gpu * (turns * tokens_per_turn * 0.5) * model.kv_bytes_per_token(2.0) / 1e9
    step_ms = (active_gb + kv_gb) / (gpu.hbm_bw_tb_s * 1e3 * bw_eff) * 1e3
    agg_tok_s = batch_per_gpu / (step_ms / 1e3)
    per_seq_tok_s = agg_tok_s / batch_per_gpu

    total_tokens = turns * tokens_per_turn
    episode_llm_s = total_tokens / per_seq_tok_s
    episode_tool_s = turns * tool_exec_s

    results: list[ColdStartResult] = []
    for key in ("docker-cold", "kata-vm", "firecracker-snap", "warm-pool"):
        rt = RUNTIMES[key]
        # One initial boot + (turns - 1) incremental container resets/checkpoints
        env_s = (rt.boot_ms + (turns - 1) * rt.reset_ms) / 1e3
        # Add container image pull / overlayfs jitter for cold start
        if key == "docker-cold":
            env_s += 3.60
        total_s = episode_llm_s + episode_tool_s + env_s
        gpu_busy_pct = episode_llm_s / total_s * 100.0
        eff_tok_s = (total_tokens * batch_per_gpu) / total_s
        results.append(
            ColdStartResult(
                runtime=rt.name,
                boot_ms=rt.boot_ms,
                episode_llm_s=round(episode_llm_s, 3),
                episode_tool_s=round(episode_tool_s, 3),
                episode_env_s=round(env_s, 3),
                episode_total_s=round(total_s, 3),
                gpu_busy_pct=round(gpu_busy_pct, 2),
                eff_tok_per_s_per_gpu=round(eff_tok_s, 1),
            )
        )
    return results


@dataclass(frozen=True)
class TimeoutSweepResult:
    timeout_s: float
    p50_turn_s: float
    p99_turn_s: float
    batch_makespan_s: float
    false_kill_pct: float
    hang_cut_pct: float
    valid_traj_per_min: float


def simulate_timeout_sweep(
    timeouts_s: tuple[float, ...] = (10.0, 20.0, 30.0, 60.0, 120.0, 300.0),
    group_size: int = 8,
    turns: int = 6,
    llm_turn_s: float = 1.45,
    hang_prob: float = 0.04,
    num_groups: int = 600,
    seed: int = 42,
) -> list[TimeoutSweepResult]:
    """Monte Carlo heavy-tailed tool execution under per-turn hard timeout thresholds."""
    rng = random.Random(seed)
    # Pre-generate raw tool durations for reproducibility across all timeout thresholds.
    # Normal tool calls follow LogNormal(mu=1.1, sigma=0.95); hangs take 600s+ (infinite loop).
    raw_groups: list[list[list[tuple[float, bool]]]] = []
    for _ in range(num_groups):
        grp: list[list[tuple[float, bool]]] = []
        for _ in range(group_size):
            traj: list[tuple[float, bool]] = []
            for _ in range(turns):
                is_hang = rng.random() < hang_prob
                if is_hang:
                    dur = 600.0
                else:
                    dur = math.exp(rng.gauss(1.1, 0.95))
                traj.append((dur, is_hang))
            grp.append(traj)
        raw_groups.append(grp)

    results: list[TimeoutSweepResult] = []
    for to_s in timeouts_s:
        turn_durs: list[float] = []
        group_makespans: list[float] = []
        valid_nonhang_turns = 0
        false_kills = 0
        hang_turns = 0
        hang_cuts = 0
        valid_trajs = 0

        for grp in raw_groups:
            max_traj_t = 0.0
            for traj in grp:
                traj_t = 0.0
                traj_valid = True
                for dur, is_hang in traj:
                    if is_hang:
                        hang_turns += 1
                        if dur > to_s:
                            hang_cuts += 1
                        capped = min(dur, to_s)
                        traj_valid = False
                    else:
                        valid_nonhang_turns += 1
                        if dur > to_s:
                            false_kills += 1
                            traj_valid = False
                        capped = min(dur, to_s)
                    turn_durs.append(capped)
                    traj_t += llm_turn_s + capped
                if traj_valid:
                    valid_trajs += 1
                max_traj_t = max(max_traj_t, traj_t)
            group_makespans.append(max_traj_t)

        turn_durs.sort()
        p50 = turn_durs[int(0.50 * len(turn_durs))]
        p99 = turn_durs[int(0.99 * len(turn_durs))]
        mean_makespan = sum(group_makespans) / len(group_makespans)
        false_kill_pct = (false_kills / valid_nonhang_turns) * 100.0
        hang_cut_pct = (hang_cuts / max(1, hang_turns)) * 100.0
        total_time_min = sum(group_makespans) / 60.0
        valid_traj_per_min = valid_trajs / total_time_min

        results.append(
            TimeoutSweepResult(
                timeout_s=to_s,
                p50_turn_s=round(p50, 2),
                p99_turn_s=round(p99, 2),
                batch_makespan_s=round(mean_makespan, 2),
                false_kill_pct=round(false_kill_pct, 2),
                hang_cut_pct=round(hang_cut_pct, 2),
                valid_traj_per_min=round(valid_traj_per_min, 2),
            )
        )
    return results


@dataclass(frozen=True)
class PoolCapacityRow:
    concurrency: int
    warm_standby: int
    total_sandboxes: int
    vcpu_req: int
    ram_gib_req: int
    iops_req: int
    cpu_nodes_128c: int
    sandbox_usd_hr: float
    gpu_usd_hr: float
    sandbox_cost_share_pct: float


def simulate_pool_capacity(
    concurrencies: tuple[int, ...] = (256, 512, 1024, 2048),
    runtime_key: str = "firecracker-snap",
    turns_per_ep: int = 6,
    mean_ep_s: float = 42.0,
    burst_factor: float = 2.5,
    headroom: float = 0.25,
    node_vcpu: int = 128,
    node_ram_gib: int = 512,
    node_usd_hr: float = 4.20,
    gpu_key: str = "h100-80g",
    envs_per_gpu: int = 16,
) -> list[PoolCapacityRow]:
    """Capacity ledger via Little's Law + burst warm standby sizing."""
    rt = RUNTIMES[runtime_key]
    gpu = GPUS[gpu_key]
    boot_s = rt.boot_ms / 1e3
    rows: list[PoolCapacityRow] = []

    for conc in concurrencies:
        # Episode completion rate lambda = C / W (Little's Law)
        ep_rate_s = conc / mean_ep_s
        # Warm standby covers peak burst replacements during boot_s plus 15% turnover buffer
        warm = max(
            math.ceil(conc * 0.12),
            math.ceil(ep_rate_s * burst_factor * (boot_s + 2.0) * (1.0 + headroom)),
        )
        total = conc + warm
        vcpu_req = math.ceil(total * rt.vcpu_per_env * (1.0 + headroom))
        ram_gib_req = math.ceil(total * rt.ram_gib_per_env * (1.0 + headroom))
        iops_req = math.ceil(total * rt.iops_per_env * (1.0 + 0.1 * turns_per_ep))
        nodes_cpu = math.ceil(vcpu_req / node_vcpu)
        nodes_ram = math.ceil(ram_gib_req / node_ram_gib)
        cpu_nodes = max(nodes_cpu, nodes_ram)

        sandbox_usd_hr = cpu_nodes * node_usd_hr
        gpus_needed = math.ceil(conc / envs_per_gpu)
        gpu_usd_hr = gpus_needed * gpu.hourly_usd
        cost_share = sandbox_usd_hr / (sandbox_usd_hr + gpu_usd_hr) * 100.0

        rows.append(
            PoolCapacityRow(
                concurrency=conc,
                warm_standby=warm,
                total_sandboxes=total,
                vcpu_req=vcpu_req,
                ram_gib_req=ram_gib_req,
                iops_req=iops_req,
                cpu_nodes_128c=cpu_nodes,
                sandbox_usd_hr=round(sandbox_usd_hr, 2),
                gpu_usd_hr=round(gpu_usd_hr, 2),
                sandbox_cost_share_pct=round(cost_share, 2),
            )
        )
    return rows


@dataclass(frozen=True)
class AsyncScheduleRow:
    mode: str
    overprov_factor: float
    step_wall_s: float
    gpu_util_pct: float
    wasted_tool_pct: float
    speedup_vs_sync: float


# Continuous-batching GPU pipeline occupancy gain under async over-provisioning:
# Overlapping ~3 active decoding waves across the sandbox tool-wait window at ~78.3%
# steady batch fill yields 3.0 * 0.783 ~= 2.35x effective GPU decode utilization
# relative to a single barrier-coupled wave (llm_ep_s / cutoff_wall).
ASYNC_DECODE_PIPELINE_GAIN = 2.35


def simulate_async_scheduler(
    target_trajs: int = 512,
    overprov_factors: tuple[float, ...] = (1.0, 1.15, 1.30, 1.50),
    turns: int = 6,
    llm_turn_s: float = 1.45,
    timeout_s: float = 30.0,
    async_pipeline_gain: float = ASYNC_DECODE_PIPELINE_GAIN,
    seed: int = 107,
) -> list[AsyncScheduleRow]:
    """Compare synchronous barrier rollout against decoupled async over-provisioned pool."""
    rng = random.Random(seed)
    # Generate 1500 candidate trajectory durations (sum of 6 turns)
    llm_ep_s = turns * llm_turn_s
    all_ep_durs: list[float] = []
    for _ in range(1500):
        t_tool = 0.0
        for _ in range(turns):
            if rng.random() < 0.04:
                d = timeout_s
            else:
                d = min(timeout_s, math.exp(rng.gauss(1.1, 0.95)))
            t_tool += d
        all_ep_durs.append(llm_ep_s + t_tool)

    # Sync baseline: launch exactly target_trajs, wait for slowest straggler
    sync_batch = sorted(all_ep_durs[:target_trajs])
    sync_wall = sync_batch[-1]
    # GPU concurrency is 512 trajectories sharing 32 GPUs (16 seqs/GPU -> llm_ep_s is per-seq active time)
    sync_gpu_util = (llm_ep_s / sync_wall) * 100.0

    rows: list[AsyncScheduleRow] = [
        AsyncScheduleRow(
            mode="Sync Barrier (1.00x)",
            overprov_factor=1.00,
            step_wall_s=round(sync_wall, 2),
            gpu_util_pct=round(sync_gpu_util, 2),
            wasted_tool_pct=0.00,
            speedup_vs_sync=1.00,
        )
    ]

    for alpha in overprov_factors:
        if alpha <= 1.0:
            continue
        launched = math.ceil(target_trajs * alpha)
        batch = sorted(all_ep_durs[:launched])
        # Async pool collects the first target_trajs completed and aborts the straggler tail
        cutoff_wall = batch[target_trajs - 1]
        # Tool work done on aborted tail trajectories before cancellation
        kept_tool = sum(d - llm_ep_s for d in batch[:target_trajs])
        aborted_tool = (launched - target_trajs) * max(0.0, cutoff_wall - llm_ep_s)
        wasted_pct = aborted_tool / (kept_tool + aborted_tool) * 100.0
        # Async decouples GPU decode from tool waits using continuous queue refill:
        # overlapping waves scale per-wave GPU busy ratio by async_pipeline_gain (capped at 94%).
        gpu_util = min(94.0, (llm_ep_s / cutoff_wall) * 100.0 * async_pipeline_gain)
        speedup = sync_wall / cutoff_wall
        rows.append(
            AsyncScheduleRow(
                mode=f"Async Overprov ({alpha:.2f}x)",
                overprov_factor=alpha,
                step_wall_s=round(cutoff_wall, 2),
                gpu_util_pct=round(gpu_util, 2),
                wasted_tool_pct=round(wasted_pct, 2),
                speedup_vs_sync=round(speedup, 2),
            )
        )
    return rows


def _print_coldstart(rows: list[ColdStartResult]) -> None:
    print("\n=== Scenario 1: Sandbox Cold Start vs Pre-warmed Pool (Qwen3-8B on H100, 6 turns) ===")
    print(
        f"{'Runtime':<22} {'Boot(ms)':>9} {'LLM(s)':>8} {'Tool(s)':>8} "
        f"{'Env(s)':>8} {'Total(s)':>9} {'GPU Busy%':>10} {'Eff tok/s/GPU':>14}"
    )
    for r in rows:
        print(
            f"{r.runtime:<22} {r.boot_ms:>9.1f} {r.episode_llm_s:>8.3f} {r.episode_tool_s:>8.3f} "
            f"{r.episode_env_s:>8.3f} {r.episode_total_s:>9.3f} {r.gpu_busy_pct:>9.2f}% "
            f"{r.eff_tok_per_s_per_gpu:>14.1f}"
        )


def _print_timeout(rows: list[TimeoutSweepResult]) -> None:
    print("\n=== Scenario 2: Heavy-Tailed Tool Timeout Sweep (G=8, 6 turns, 4% hang tail) ===")
    print(
        f"{'Timeout(s)':>10} {'P50(s)':>8} {'P99(s)':>8} {'Makespan(s)':>12} "
        f"{'FalseKill%':>11} {'HangCut%':>9} {'ValidTraj/min':>14}"
    )
    for r in rows:
        print(
            f"{r.timeout_s:>10.1f} {r.p50_turn_s:>8.2f} {r.p99_turn_s:>8.2f} "
            f"{r.batch_makespan_s:>12.2f} {r.false_kill_pct:>10.2f}% "
            f"{r.hang_cut_pct:>8.2f}% {r.valid_traj_per_min:>14.2f}"
        )


def _print_pool(rows: list[PoolCapacityRow]) -> None:
    print("\n=== Scenario 3: Sandbox Pool Capacity & Cost Ledger (Firecracker Snap, 128C/512G nodes) ===")
    print(
        f"{'Conc':>6} {'Warm':>6} {'Total':>6} {'vCPU':>6} {'RAM(GiB)':>9} "
        f"{'IOPS':>8} {'Nodes':>6} {'CPU$/hr':>9} {'GPU$/hr':>9} {'EnvShare%':>10}"
    )
    for r in rows:
        print(
            f"{r.concurrency:>6d} {r.warm_standby:>6d} {r.total_sandboxes:>6d} "
            f"{r.vcpu_req:>6d} {r.ram_gib_req:>9d} {r.iops_req:>8d} "
            f"{r.cpu_nodes_128c:>6d} {r.sandbox_usd_hr:>9.2f} {r.gpu_usd_hr:>9.2f} "
            f"{r.sandbox_cost_share_pct:>9.2f}%"
        )


def _print_hetero(rows: list[AsyncScheduleRow]) -> None:
    print("\n=== Scenario 4: Sync Barrier vs Async Over-Provisioned Rollout (target=512 trajs) ===")
    print(
        f"{'Schedule Mode':<24} {'Alpha':>6} {'Wall(s)':>9} {'GPU Util%':>10} "
        f"{'WasteTool%':>11} {'Speedup':>8}"
    )
    for r in rows:
        print(
            f"{r.mode:<24} {r.overprov_factor:>6.2f} {r.step_wall_s:>9.2f} "
            f"{r.gpu_util_pct:>9.2f}% {r.wasted_tool_pct:>10.2f}% {r.speedup_vs_sync:>7.2f}x"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agentic RL sandbox concurrency simulator.")
    parser.add_argument(
        "--scenario",
        choices=("all", "coldstart", "timeout", "pool", "hetero"),
        default="all",
        help="Scenario to run",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "coldstart"):
        _print_coldstart(simulate_cold_start())
    if args.scenario in ("all", "timeout"):
        _print_timeout(simulate_timeout_sweep())
    if args.scenario in ("all", "pool"):
        _print_pool(simulate_pool_capacity())
    if args.scenario in ("all", "hetero"):
        _print_hetero(simulate_async_scheduler())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
