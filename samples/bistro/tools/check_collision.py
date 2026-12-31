"""Run the authored proxy route at 30/60/120 Hz; this does not replace visual Play acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

PROJECT = Path(__file__).resolve().parents[1]


def check(executable: Path, output: Path, loops: int) -> None:
    if output.exists():
        raise FileExistsError(output)
    if not 1 <= loops <= 20:
        raise ValueError('Expected 1 to 20 route loops')
    route = json.loads((PROJECT / 'Authoring/Walkthrough.json').read_text())
    if route['formatVersion'] != 1 or not route['waypoints']:
        raise ValueError('Unsupported or empty route')
    points = [str(number) for point in route['waypoints'] * loops for number in point]
    sources = {}
    for name in ['Content/Collision/exterior.arccollision', 'Content/Collision/interior.arccollision',
                 'Config/Player.json', 'Authoring/Walkthrough.json']:
        with (PROJECT / name).open('rb') as stream:
            sources[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    runs = []
    for fps in [30, 60, 120]:
        result = subprocess.run([str(executable.resolve()),
            str(PROJECT / 'Content/Collision/exterior.arccollision'),
            str(PROJECT / 'Content/Collision/interior.arccollision'), str(fps), *points],
            capture_output=True, text=True, timeout=300)
        waypoints = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
        complete = len(waypoints) == len(route['waypoints']) * loops and all(p['reached'] and p['grounded'] for p in waypoints)
        runs.append({'fps': fps, 'exitCode': result.returncode, 'complete': complete,
                     'waypoints': waypoints,
                     'error': result.stderr.strip()})
        status = 'passed' if result.returncode == 0 and complete else result.stderr.strip() or 'incomplete route report'
        print(f'{fps} Hz: {status}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump({'formatVersion': 1, 'kind': 'headless-authored-collision-route', 'loops': loops,
                   'sourceSha256': sources, 'runs': runs}, stream, indent=2)
        stream.write('\n')
    if any(run['exitCode'] or not run['complete'] for run in runs):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--loops', type=int, default=3)
    args = parser.parse_args()
    check(args.executable, args.output, args.loops)
