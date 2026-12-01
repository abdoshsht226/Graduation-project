# Making the TAVE band's signal match the training data

The action model is trained on the Mendeley data: 4 gel electrodes on the forearm, lab equipment,
2000 samples per second. The TAVE band uses dry sensors and samples at 1000 per second. The steps below make the band's signal as
close as possible to the training data. They reduce the gap; they do not remove it.

## What the code already handles

| Difference | What fixes it | Where |
|---|---|---|
| Signal strength (dry sensors are weaker or stronger) | Relaxed-hand calibration: every feature is rescaled with the user's own rest signal | `GesturePredictor.calibrate` |
| Sampling rate | Done: the model is trained at the band's 1000 Hz (`resample_to: 1000` in `configs/actions_mendeley.yaml`; the dataset is resampled from 2000 Hz). Accuracy is unchanged (0.741 vs 0.742 at 2000 Hz). The predictor refuses a stream at any other rate | `src/pipeline.py`, `GesturePredictor(fs=...)` |
| Mains hum (dry sensors pick up more) | `notch_hz: 50` (60 in the Americas) removes it in training and live in the same way | `src/pipeline.py`, `LiveFilter` |
| Filtering | The live filter has the same frequency response as the training filter | `LiveFilter` |
| A new user or a new device | Gesture calibration: 2-3 short holds of each gesture (about 30 s), see results below | `GesturePredictor.calibrate_gestures` |

1000 samples per second is enough: the features use frequencies up to 450 Hz, below the 500 Hz limit of a
1000 Hz signal. A lower rate could not carry them.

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
