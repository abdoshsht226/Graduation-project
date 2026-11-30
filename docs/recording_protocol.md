# Recording protocol (own data, via the app)

## File format (one CSV per session)
Name: `subject-<ID>_session-<N>.csv`
Columns: `t_ms, ch0, ch1, ..., chK, gesture_id`
Optional later: `ax, ay, az, gx, gy, gz` (IMU) for click stabilization.
`gesture_id` follows `configs/gestures.yaml`; 0 = rest, 1 = grip, 2 = abduction (spread fingers),
3 = adduction (fingers together). Write the id of the gesture the app is ASKING for at that moment
(the prompt shown on screen); the training cuts 0.3 s from both ends of each prompt for reaction time.
`t_ms` is used to check the sampling rate, so write the band's timestamps, not the computer's.
Channel order must stay the same in recording and in live use.

## Minimum for a weekend demo (one person)
- Start every session with 5 s of relaxed hand (this is the calibration).
- At least 5 holds of each gesture (2 s hold, 2 s rest); 10 is better. About 3 minutes per session.
- Two sessions are better than one, ideally taking the band off and on in between.
- Train: `python -m src.training.train_actions --config configs/own_band.yaml` (set `fs` there first).

## Session script (suggested)
1. Rest 5 s
2. For each gesture: 5-10 repetitions, ~2 s hold, ~2 s rest between
3. Repeat with the arm moving (cursor-like motion) - public datasets are static
4. Repeat on another day / after re-wearing the band (placement shift)
5. Record normal activity (typing, reaching, idle) with NO gestures: needed to measure false activations

## Notes
- Record several people. Test only on people not seen in training.
- Write down band placement and electrode condition in a notes file per session.
