# Recording protocol (own data, via the app)

## File format (one CSV per session)
Name: `subject-<ID>_session-<N>.csv`
Columns: `t_ms, ch0, ch1, ..., chK, gesture_id`
Optional later: `ax, ay, az, gx, gy, gz` (IMU) for click stabilization.
`gesture_id` follows `configs/gestures.yaml`; 0 = rest.

## Session script (suggested)
1. Rest 5 s
2. For each gesture: 5-10 repetitions, ~2 s hold, ~2 s rest between
3. Repeat with the arm moving (cursor-like motion) - public datasets are static
4. Repeat on another day / after re-wearing the band (placement shift)
5. Record normal activity (typing, reaching, idle) with NO gestures: needed to measure false activations

## Notes
- Record several people. Test only on people not seen in training.
- Write down band placement and electrode condition in a notes file per session.
