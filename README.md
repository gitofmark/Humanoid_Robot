# Camera line following with fork selection

The supplied six-slice line follower is in `line_follower.py`. `fork_tracker.py`
traces connected white pixels in its cleaned line mask from the bottom upward.
When the line splits, it follows the selected left, straight, or right path.
It compares candidate paths across frames to maintain that selection instead of
reselecting a branch on every frame.
Directions are relative to the camera image. A fork is a split in the physical
line, not a Git branch.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python line_follower.py --source 0 --branch left
python line_follower.py --source path/to/video.mp4 --branch right
python line_follower.py --demo
python -m unittest discover -s tests -v
```

The command-line selection is fixed until changed; for multiple junctions,
onboard route/marker logic can call `follower.fork_tracker.set_direction(...)`
before the next fork. Pass `None` to require a new decision. The existing
`process_frame()` return values are unchanged. After each frame inspect
`follower.fork_detected`, `follower.needs_branch_decision`, and
`follower.tracking_uncertain`, and `follower.state.in_recovery`. An unresolved
fork or uncertain match sets steering to zero, but
**the motor/gait controller must separately command a stop**; steering zero is
not a stop command. Changing preference during a fork affects the next fork, not the locked one.
The lock is cleared automatically only after the junction reaches the lower
image and a single path remains stable. If the lock cannot be recovered, stop
the robot and call `follower.fork_tracker.reset()` only when it is safe to
start tracking anew. A missing/lost line outside a fork triggers the original recovery steering;
it is not an obstacle or fall-safety system.

## Competition limitations

The supplied Robofest guidelines require autonomous selection using visual
markers, but do not specify marker appearance or its mapping to directions.
No marker recognition is implemented here. A fixed `--branch` is for testing,
not a complete autonomous competition solution. Marker detection and route
mapping, motor control, obstacle avoidance, destination stopping, and independent
safety systems remain to be implemented. Test with motors disabled first and
calibrate thresholding, camera position and lighting on the actual ~5 cm black
line. The row-run method assumes a visible, connected incoming line and branches;
sharp horizontal junctions, occlusion, touching noise, and perspective can cause
missed or incorrect decisions. It does not guarantee separation at a junction
where branches overlap in the image, nor does it maintain a physical branch
identity across occlusion. Path matching uses image coordinates without camera
motion compensation; gait motion, similar branches, glare or occlusion can
cause a false match or a stop. Do not rely on it alone to prevent leaving the
track. Verify on recorded video and on the actual robot with motors disabled.
