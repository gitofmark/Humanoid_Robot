# Camera line following with fork selection

The supplied six-slice line follower is in `line_follower.py`. `fork_tracker.py`
traces connected white pixels in its cleaned line mask from the bottom upward.
When the incoming path splits into separate runs, the tracker confirms the fork
over two frames, selects a left, straight, or right outgoing path, and matches
that path in later frames. It does not reselect the preference every frame.
Directions are relative to the camera image. A fork is a split in the physical
line, not a Git branch.
The camera window overlays all detected line pixels in green and draws the
selected path in cyan with yellow slice points. Its banner always shows the
next preference, the locked branch (if any), and the tracking state. During
uncertainty no selected path is drawn; green alone does not mean a branch was
selected. The second window remains the binary mask.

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
fork or uncertain path sets steering to zero, but
**the motor/gait controller must separately command a stop**; steering zero is
not a stop command. A missing line outside a fork triggers the original recovery steering;
it is not an obstacle or fall-safety system. While a fork is pending or locked,
the controller must stop on uncertainty. The lock is retained on loss and can
reacquire the same path; `follower.fork_tracker.reset()` explicitly discards it
and should be called only after the robot has stopped and its route is known.
Changing the preference during a lock affects the next fork, not the current one.
After five frames with one matching full-length path, the lock is released.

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
missed or incorrect decisions. Matching uses fixed image-space thresholds, not
odometry or IMU compensation. It can stop on normal camera motion, mistakenly
match another visually similar line, or release too soon if the other arm is
briefly hidden for the five-frame clear period. It cannot guarantee physical
branch identity through occlusion or when paths overlap in the image. Validate
on recorded video and the actual robot; do not rely on it alone to prevent
leaving the track.
