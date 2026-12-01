# Interface contract (agree this with the team first)

## Input to the ML part
- EMG samples: shape (n_samples, n_channels), n_channels in {4, 6}
- Sampling rate (Hz): 1000 (the TAVE band; the model is trained at this rate)
- Units / ADC scaling: TODO
- Timestamps in ms from the band clock
- Optional later: IMU (6 axes) with the same clock, needed for click stabilization

## Output from the ML part
```json
{"gesture_id": 1, "confidence": 0.92, "timestamp_ms": 123456}
```
- `gesture_id` comes from `configs/gestures.yaml`; 0 = rest / no action.
- The ML part knows nothing about actions. The app/firmware maps gesture_id -> action.

## Latency budget (TODO: agree numbers)
- Fast path (click-like gestures): ___ ms from gesture onset to output
- Slow path (other gestures): ___ ms

## Open decisions
- Where the model runs: on the band (needs a tiny model) or on the computer
- Where the gesture->action mapping lives: band firmware (keeps plain HID) or desktop app
