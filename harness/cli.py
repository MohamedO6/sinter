"""The commands of a person who runs the harness by hand.

  harness weights   --target T                  put the weights on the Modal volume
  harness originals --target T                  make the original images
  harness calibrate --target T                  run the calibration candidates and print the allowed difference
  harness submit    --target T --candidate DIR  evaluate one candidate and print the verdict
  harness profile   --target T                  profile the starting code, or the folder given with --candidate
  harness campaign  --target T --gpu-dollars G --agent-dollars A --hours H --max-failures-in-a-row N
                                                start a campaign of the agent, or continue one with --folder
  harness export    --target T --folder DIR     put the kept commits of a campaign on a branch of this repository
"""

import argparse
import json
import statistics
import tempfile
from pathlib import Path

from harness import calibration
from harness.adapter import TARGETS, starting_code
from harness.campaign import Campaign
from harness.config import CAMPAIGNS, load_env, store_uri
from harness.export import export_branch
from harness.evaluation import evaluation_job, limits, originals_job, read_result, rule
from harness.profiler import profile_job, read_profile, summary
from harness.records import attempts, new_id
from harness.runners import LocalRunner, ModalRunner
from harness.verdict import by_shape, decide, shape_table


def runner(args):
    store = args.store or store_uri()
    return LocalRunner(store) if args.local else ModalRunner(args.target, store, args.gpu)


def options(args) -> dict:
    made = {"release_memory": True} if args.release_memory else {}
    if getattr(args, "hidden_cases", None):
        made["hidden_cases"] = args.hidden_cases
    if getattr(args, "groups", None):
        made["groups"] = args.groups.split(",")
    return made


def report_run(run, result: dict) -> None:
    print(f"ran {run.seconds:.0f} s on {run.gpu}, about ${run.dollars:.2f}")
    if "harness_error" in result:
        print(result["harness_error"])


def originals(args) -> None:
    run_on = runner(args)
    out = f"originals-runs/{args.target}/{new_id()}"
    run = run_on.run([originals_job(args.target, run_on.gpu, out, repeats=args.repeats, **options(args))])
    # A case that already has an original is skipped, so a second set of cases adds only its own originals.
    result = read_result(run_on.store, out)
    report_run(run, result)
    arm = result.get("arms", {}).get("original")
    if not arm or arm["status"] != "ok":
        raise SystemExit(f"no originals: {arm and arm['error']}\n{run.log[-3000:]}")
    seconds = [item["seconds"] for item in arm["runs"]]
    print(f"{len(result['cases'])} originals in {result['job']['originals']} from {arm['device']}")
    print(f"median {statistics.median(seconds):.3f} s per image, from {min(seconds):.3f} to {max(seconds):.3f}")
    print(f"largest difference between two runs of one case: mean "
          f"{max(item['diff']['mean'] for item in arm['runs']):.4f}, worst spot "
          f"{max(item['diff']['worst'] for item in arm['runs']):.4f}")


def submit(args) -> None:
    run_on = runner(args)
    out = f"attempts/{args.target}/{new_id()}"
    best = args.best or starting_code(args.target)
    run = run_on.run([evaluation_job(args.target, run_on.gpu, out, best, args.candidate, **options(args))])
    result = read_result(run_on.store, out)
    report_run(run, result)
    print(json.dumps(decide(result, limits(args.target, run_on.gpu), rule(args.target)), indent=2))
    if result.get("arms", {}).get("candidate", {}).get("status") == "ok":
        print(shape_table(by_shape(result, limits(args.target, run_on.gpu))))
    print(f"raw result: {out}/result.json")


def calibrate(args) -> None:
    run_on = runner(args)
    if args.reuse:
        results = calibration.read(args.target, run_on.store, args.reuse)
    else:
        with tempfile.TemporaryDirectory() as workdir:
            results = calibration.run(args.target, run_on, Path(workdir), new_id(), args.arms_per_job,
                                      args.only and args.only.split(","), **options(args))
    made = calibration.report(results, rule(args.target))
    print(calibration.table(made))
    if args.write:
        if not (made["separable"] and made["cheats_rejected"]):
            raise SystemExit("No limits were written: the candidates do not separate.")
        path = TARGETS / args.target / "limits.json"
        known = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps(known | {run_on.gpu: made["limits"]}, indent=2) + "\n")
        print(f"wrote the limits of {run_on.gpu} to {path}")


def evidence(campaign: Campaign) -> str:
    """The kept changes of a campaign, with the measurement of each."""
    state = campaign.state
    lines = [f"campaign {state['id']}: {state['iterations']} iterations, {state['kept']} kept, "
             f"GPU ${state['gpu_dollars']:.2f}, agent ${state['agent_dollars']:.2f}"]
    for record in sorted(attempts(campaign.store, state["target"]), key=lambda record: record["created"]):
        if record["campaign"] == state["id"] and record["verdict"] == "kept":
            speed = record["decision"]["speed"]
            lines.append(f"- {record['commit'][:8]} {record['hypothesis']}: {speed['improvement']:.1%} faster "
                         f"({speed['ci_low']:.1%} to {speed['ci_high']:.1%}), attempt {record['id']}")
    if state["final"]:
        speed = state["final"]["decision"]["speed"]
        lines.append(f"final best against the starting code: {speed['improvement']:.1%} faster "
                     f"({speed['ci_low']:.1%} to {speed['ci_high']:.1%}), {speed['best_median_s']:.3f} s to "
                     f"{speed['candidate_median_s']:.3f} s per image, verdict {state['final']['decision']['verdict']}")
    return "\n".join(lines)


def campaign(args) -> None:
    run_on = runner(args)
    if args.folder:
        current = Campaign(args.folder, run_on)
        if args.message is not None:
            current.state["message"] = args.message
            current.save()
    else:
        caps = {"gpu_dollars": args.gpu_dollars, "agent_dollars": args.agent_dollars, "hours": args.hours,
                "max_failures_in_a_row": args.max_failures_in_a_row}
        if None in caps.values():
            raise SystemExit("A new campaign needs --gpu-dollars, --agent-dollars, --hours and "
                             "--max-failures-in-a-row.")
        folder = CAMPAIGNS / f"{args.target}-{new_id()}"
        current = Campaign.create(folder, args.target, run_on, caps, message=args.message or "")
    print(f"campaign folder: {current.folder}", flush=True)
    reason = current.run(args.model, args.max_iterations)
    print(f"stopped: {reason}")
    if args.max_iterations is None:
        current.finish()
    print(evidence(current))


def profile(args) -> None:
    run_on = runner(args)
    out = f"profiles/{args.target}/{new_id()}"
    run = run_on.run([profile_job(args.target, run_on.gpu, out, args.candidate or starting_code(args.target),
                                  **options(args))])
    made = read_profile(run_on.store, out)
    report_run(run, read_result(run_on.store, out))
    print(summary(made) if made else run.log[-3000:])
    print(f"raw trace: {out}/trace.json.gz")


def export(args) -> None:
    current = Campaign(args.folder, runner(args))
    print(f"branch: {export_branch(current)}")
    print(evidence(current))


def main(argv: list[str] | None = None) -> None:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, function):
        sub = commands.add_parser(name)
        sub.set_defaults(function=function)
        sub.add_argument("--target", required=True)
        sub.add_argument("--gpu", help="the Modal GPU type; the default is in the target's runtime.json")
        sub.add_argument("--local", action="store_true", help="run on this machine, for a target that needs no GPU")
        sub.add_argument("--store", help="where outputs go; the default is the S3 bucket")
        sub.add_argument("--hidden-cases", help="the store key of another set of hidden cases, for example the "
                                                "wild cases of a target")
        sub.add_argument("--groups", help="the case groups to run, separated by commas; the default is both")
        sub.add_argument("--release-memory", action="store_true",
                         help="return cached GPU memory after each image, for a GPU that is too small for two arms")
        return sub

    command("weights", lambda args: ModalRunner(args.target, "").download_weights())
    command("originals", originals).add_argument("--repeats", type=int, default=2)
    sub = command("calibrate", calibrate)
    sub.add_argument("--arms-per-job", type=int, default=2, help="the current best plus this many candidates, less one")
    sub.add_argument("--only", help="candidate names, separated by commas")
    sub.add_argument("--reuse", help="the id of an earlier calibration run: report on it and run nothing")
    sub.add_argument("--write", action="store_true", help="write the limits to the target's limits.json")
    sub = command("campaign", campaign)
    sub.add_argument("--folder", type=Path, help="continue the campaign in this folder")
    sub.add_argument("--gpu-dollars", type=float, help="cap on the GPU cost")
    sub.add_argument("--agent-dollars", type=float, help="cap on the cost of the agent, as Claude Code reports it")
    sub.add_argument("--hours", type=float, help="cap on the wall time")
    sub.add_argument("--max-failures-in-a-row", type=int,
                     help="stop after this many evaluations in a row with no kept change")
    sub.add_argument("--message", help="your own instructions to the agent, shown in every briefing; with --folder, "
                                       "it replaces the message of the campaign")
    sub.add_argument("--model", help="the model of the agent; the default is Claude Code's own default")
    sub.add_argument("--max-iterations", type=int, help="stop after this many iterations, with no final measurement")
    command("export", export).add_argument("--folder", type=Path, required=True)
    command("profile", profile).add_argument("--candidate", type=Path, help="a folder of inference code")
    sub = command("submit", submit)
    sub.add_argument("--candidate", required=True, type=Path, help="a folder of inference code")
    sub.add_argument("--best", type=Path, help="the folder of the current best; the default is the starting code")
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
