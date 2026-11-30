# Making the TAVE band's signal match the training data

The action model is trained on the Mendeley data: 4 gel electrodes on the forearm, lab equipment,
2000 samples per second. The TAVE band uses dry sensors. The steps below make the band's signal as
close as possible to the training data. They reduce the gap; they do not remove it.

## What the code already handles

| Difference | What fixes it | Where |
|---|---|---|
| Signal strength (dry sensors are weaker or stronger) | Relaxed-hand calibration: every feature is rescaled with the user's own rest signal | `GesturePredictor.calibrate` |
| Sampling rate | Retrain at the band's rate: set `resample_to: <band rate>` in `configs/actions_mendeley.yaml`, then run `train_actions`. The predictor refuses a stream whose rate differs from the model's | `src/pipeline.py`, `GesturePredictor(fs=...)` |
| Mains hum (dry sensors pick up more) | `notch_hz: 50` (60 in the Americas) removes it in training and live in the same way | `src/pipeline.py`, `LiveFilter` |
| Filtering | The live filter has the same frequency response as the training filter | `LiveFilter` |
| A new user or a new device | Gesture calibration: 2-3 short holds of each gesture (about 30 s), see results below | `GesturePredictor.calibrate_gestures` |

The band's rate must be at least about 1000 samples per second: the training data uses frequencies up to
450 Hz, and a lower rate cannot carry them (half of the features would then be empty).

## What the team has to do on the band

1. **Same channel order.** Band channel 1 must sit over the same muscle as dataset channel 1, and so on.
   Check the electrode positions in the dataset's description (Mendeley dataset ckwc76xr2z) and place the
   band's sensors as close to them as the band allows. Keep that order fixed in the firmware and the app.
2. **Same place on the arm.** The dataset was recorded on the forearm. A band worn at the wrist hears other
   muscles; expect much lower accuracy there, and rely on gesture calibration.
3. **Good contact.** Dry sensors need a snug fit; wait about a minute after putting the band on (sweat
   improves contact), then do the relaxed-hand calibration.
4. **Calibrate every time the band is put on.** Its position changes slightly each time.

## What calibration cannot fix

- A different position on the arm (different muscles under the sensors).
- Motion artifacts and contact noise of dry sensors when the band shifts; the training data has almost none.
- The training data is static (arm resting on a table). Moving the arm to move the cursor changes the signal.
