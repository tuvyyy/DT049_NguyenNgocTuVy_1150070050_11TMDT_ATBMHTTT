"""Select logical CPUs within the process mask without changing the training config."""
import json
import psutil


def configure(process, config, *, apply):
    wanted = list(config["cpu_affinity"])
    info = dict(requested=wanted, threads=config["cpu_threads"], allowed=None,
                selected=None, effective=None, mode="apply" if apply else "preview")
    try:
        affinity = getattr(process, "cpu_affinity", None)
        if not callable(affinity):
            raise NotImplementedError
        allowed = sorted(set(affinity()))
        info.update(allowed=allowed, effective=allowed)
        if not allowed:
            raise NotImplementedError
        exact = set(wanted).issubset(allowed)
        selected = wanted if exact else allowed[:config["cpu_threads"]]
        info.update(selected=selected, policy="original" if exact else "fallback")
        if apply:
            affinity(selected)
            info["effective"] = sorted(affinity())
            if set(info["effective"]) != set(selected):
                raise RuntimeError("CPU mask was not applied as requested")
    except (NotImplementedError, OSError, psutil.AccessDenied) as error:
        info.update(policy="OS-managed", reason=type(error).__name__, effective=None)
    finally:
        print("USAD affinity", json.dumps(info), flush=True)
    return info
