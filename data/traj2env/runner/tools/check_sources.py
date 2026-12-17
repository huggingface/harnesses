import json
from pathlib import Path

from harbor.models.trajectories.trajectory import Trajectory as H
from repo2rlenv.pipelines.trajectory.families.repair import Repair
from repo2rlenv.pipelines.trajectory.gate import scan_trajectory
from repo2rlenv.pipelines.trajectory.trajectory import Trajectory

for path in sorted(Path("private/inputs").glob("*.json")):
    if path.name == "manifest.json":
        continue
    data = json.loads(path.read_bytes())
    try:
        H.model_validate(data)
    except ValueError as e:
        print("schema error", type(e).__name__)
        continue
    t = Trajectory.load(path)
    print(path.name, scan_trajectory(path))
    choices = Repair().find_candidates(t)
    print(len(choices), "repair(s)")
    for c in choices:
        print(
            c.project_root,
            sorted(c.files_at_failure),
            c.changed_files,
            c.setup_commands,
            c.failing_run.lost_files,
        )
        print("test", c.passing_run.command)
        print(c.failing_run.output[-180:], c.passing_run.output[-100:])
