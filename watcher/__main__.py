"""CLI entry: python3 -m watcher [--once] [--serve] [--json]"""

import argparse
import json
import sys

from .core import load_config, sweep
from .judge import explain_events
from .notify import send_test


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python3 -m watcher",
        description="Hearth Watcher: local watchmen for the Hearth. Sweeps the machine, reports events; web UI via python3 -m watcher.webapp.",
    )
    parser.add_argument("--once", action="store_true", help="Run one sweep, print the report, exit.")
    parser.add_argument("--json", action="store_true", help="With --once: print raw JSON.")
    parser.add_argument("--no-judge", action="store_true", help="Skip the small-model explanation.")
    parser.add_argument("--test-notify", action="store_true", help="Send one test alert by email/SMS and exit.")
    parser.add_argument("--config", default=None, help="Config path (default ~/.config/hearth-watcher/config.json).")
    parser.add_argument("--host", default=None, help="Web UI host.")
    parser.add_argument("--port", type=int, default=None, help="Web UI port.")
    args = parser.parse_args(argv)

    config = load_config(args.config) if args.config else load_config()

    if args.test_notify:
        if send_test(config):
            print("Test alert sent. Check the inbox/phone.")
        else:
            print("Nothing sent. Is notify enabled and filled in in "
                  "~/.config/hearth-watcher/config.json?")
        return 0

    report = sweep(config)
    if args.once:
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(f"Sweep {report['ts']}: overall {report['overall']} ({report['elapsed']}s)")
            for watchman, state in report["watchmen"].items():
                print(f"  {watchman}: {state['status']}")
            if report["events"]:
                print("Events:")
                for event in report["events"]:
                    print(f"  [{event['level']}] {event['watchman']}: {event['text']}")
            else:
                print("Events: none.")
            if not args.no_judge:
                verdict = explain_events(config, report["events"])
                if verdict:
                    print("Watch officer:\n" + verdict)
        return 0

    from . import webapp
    argv = []
    if args.host:
        argv += ["--host", args.host]
    if args.port:
        argv += ["--port", str(args.port)]
    webapp.main(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
