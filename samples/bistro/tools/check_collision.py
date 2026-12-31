"""Run the authored proxy route at 30/60/120 Hz; this does not replace visual Play acceptance."""
import argparse
import json
from pathlib import Path
import subprocess

PROJECT = Path(__file__).resolve().parents[1]


def check(executable: Path, output: Path) -> None:
    route = json.loads((PROJECT / 'Authoring/Walkthrough.json').read_text())
    if route['formatVersion'] != 1 or not route['waypoints']:
        raise ValueError('Unsupported or empty route')
    points = [str(number) for point in route['waypoints'] for number in point]
    runs = []
    for fps in [30, 60, 120]:
        result = subprocess.run([str(executable.resolve()),
            str(PROJECT / 'Content/Collision/exterior.arccollision'),
            str(PROJECT / 'Content/Collision/interior.arccollision'), str(fps), *points],
            capture_output=True, text=True, timeout=300)
        runs.append({'fps': fps, 'exitCode': result.returncode,
                     'waypoints': [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')],
                     'error': result.stderr.strip()})
        print(f'{fps} Hz: {"passed" if result.returncode == 0 else result.stderr.strip()}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump({'formatVersion': 1, 'kind': 'headless-authored-collision-route', 'runs': runs}, stream, indent=2)
        stream.write('\n')
    if any(run['exitCode'] for run in runs):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    check(args.executable, args.output)
