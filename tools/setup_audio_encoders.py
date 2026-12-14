"""Download or verify the pinned default Dasheng, CLAP, and BEATs resources."""

import argparse

from models.encoder_specs import encoder_spec
from models.pretrained_resources import ENCODER_ARTIFACTS, PRETRAINED_ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoder", action="append", choices=tuple(ENCODER_ARTIFACTS),
        help="Repeat for multiple encoders; the default is all three.",
    )
    parser.add_argument("--check", action="store_true", help="Verify files without downloading.")
    args = parser.parse_args(argv)

    issues = 0
    for encoder in dict.fromkeys(args.encoder or ENCODER_ARTIFACTS):
        spec = encoder_spec(encoder)
        identity = f"{spec['model_name']}@{spec['revision']}" if encoder != "beats" else "BEATs_iter3_plus_AS2M"
        print(f"[{encoder}] {identity}")
        for artifact in ENCODER_ARTIFACTS[encoder]:
            name = artifact.path.relative_to(PRETRAINED_ROOT.parent)
            try:
                if args.check:
                    status = artifact.status()
                else:
                    artifact.acquire()
                    status = "available"
            except (OSError, ValueError, RuntimeError) as exc:
                status = f"unavailable ({exc})"
            issues += status != "available"
            print(f"  {status}: {name}", flush=True)
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
