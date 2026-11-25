"""The single-step checks of one arm, summed up over its cases. ``harness.gpu.evaluate`` measures them per case."""


def summary(arm: dict) -> dict | None:
    """The worst of each check over the cases: None when the arm checked no case.

    step_error, bias  the worst step error and the worst bias, with the case and the step of the worst error
    decode            the largest mean and worst-spot difference of the decode of the original's final state
    loop              the largest difference between the arm's image and the chain of its own steps, and whether
                      every checked case gave the same image both ways
    failed            the cases whose checks did not finish, with the first error
    """
    cases = arm.get("checks", {}).get("cases")
    if not cases:
        return None
    made = {"cases": len(cases), "failed": [case["case"] for case in cases if "error" in case]}
    if made["failed"]:
        made["error"] = next(case["error"] for case in cases if "error" in case)
    stepped = [case for case in cases if "step" in case]
    if stepped:
        worst = max(stepped, key=lambda case: case["step"]["error"])
        made |= {"step_error": worst["step"]["error"], "step_case": worst["case"], "step": worst["step"]["error_step"],
                 "bias": max(case["step"]["bias"] for case in stepped)}
    for check in ("decode", "loop"):
        found = [case[check] for case in cases if check in case]
        if found:
            made[check] = {"mean": max(item["mean"] for item in found), "worst": max(item["worst"] for item in found),
                           "cases": len(found)}
    if "loop" in made:
        made["loop"]["same"] = all(case["loop"]["same"] for case in cases if "loop" in case)
    return made
