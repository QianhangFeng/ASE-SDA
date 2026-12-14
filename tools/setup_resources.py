"""Set up or verify Clotho, the default audio encoders, and caption scoring."""

import argparse

from tools import setup_audio_encoders, setup_caption_evaluation, setup_clotho


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without downloading or repairing.")
    parser.add_argument(
        "--encoder", action="append", choices=("dasheng", "clap", "beats"),
        help="Repeat to select encoders; the default is all three.",
    )
    parser.add_argument("--system-java", action="store_true", help="Skip installing the bundled Java.")
    args = parser.parse_args(argv)

    common_args = ["--check"] if args.check else []
    encoder_args = [argument for name in args.encoder or [] for argument in ("--encoder", name)]
    java_args = ["--system-java"] if args.system_java else []
    components = (
        ("Clotho v2.1", setup_clotho.main, []),
        ("Pretrained audio encoders", setup_audio_encoders.main, encoder_args),
        ("Caption scoring", setup_caption_evaluation.main, java_args),
    )
    failed = []
    for name, setup, options in components:
        print(f"\n{name}", flush=True)
        try:
            status = setup(common_args + options)
        except SystemExit as error:
            status = error.code
        if status:
            failed.append(name)
    if failed:
        print(f"\nSetup or verification failed: {', '.join(failed)}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
