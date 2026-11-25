# Realtime Random Forest Authentication Prototype

This is a separate Tkinter prototype. It never trains or modifies the stored model.
It reuses the existing AA 01 pressure packet parser, the offline RF model loader,
and the original Sequence Statistics feature extractor.

## Run the UI

From the repository root:

```powershell
& ".\.conda\python.exe" .\run_realtime_authentication.py
```

Select an existing 50-frame dataset CSV, choose **Software simulation**, and start
the system. Use **Simulate person near / away** to test the one-shot distance
trigger and rearm behavior. This mode replays the selected pressure recording.

Choose **Pressure serial + simulated ultrasonic** only when testing the real
pressure device. The default pressure port is COM4; the original SerialProfile
packet and byte order are reused. The app must be the only process reading that
port; stop the existing desktop collector first. This mode still uses a manual
near/away control and is not a complete ultrasonic hardware integration.

The separate headless simulation can be run with:

```powershell
& ".\.conda\python.exe" -m realtime_authentication.simulation `
  .\dataset\666\20260930_151031_190074.csv `
  --output-dir "$env:TEMP\realtime-authentication-simulation"
```

## Data and decision rules

The distance trigger defaults to 10 cm. It triggers once, then rearms only after
distance is at least 20 cm for 2 seconds. Invalid, non-finite, zero, negative,
or out-of-configured-range readings cannot trigger.

The prototype grip detector takes the first five pressure frames after a trigger
as its baseline. It detects contact from positive summed sensor deltas at 20,000
for two consecutive frames, then release below 10,000 for three consecutive
frames. These are configurable prototype settings informed by the current
recorded dataset; they are not certified hardware calibration. Baseline values
are used only for grip segmentation. Raw pressure values sent to the RF remain
unmodified.

Only a completed 50-frame grip is passed to the existing RF pipeline. Other
lengths are saved as raw CSV and marked as not recognized; the prototype does not
pad, truncate, or resample. The CSV keeps `label`, `frame_index`, `value_0` through
`value_15`, and adds receive timestamps. Recognition uses the EER operating
threshold as an experimental setting only, not as a deployment security
threshold.

Recordings and `recognition_events.jsonl` are written under
`realtime_authentication/records` by default, or to the selected simulation
output directory. No original dataset or experiment outputs are overwritten.

## Hardware status and known limitations

The repository currently configures the pressure adapter for COM4 at 115200
baud. Its packets are 35 bytes: `AA 01`, 32 bytes of little-endian uint16 values
(16 sensors), and one trailing byte that the existing parser discards. The
current firmware documentation does not identify a checksum or sequence number,
and the CSVs do not contain timestamps. Therefore the exact sensor sample rate
and packet-loss count cannot be verified from this repository. For 35-byte UART
8N1 packets, the wire-time lower bound is approximately 3.04 ms per frame; this
is not a measured acquisition interval. The realtime writer timestamps each
successfully decoded frame and counts empty/incomplete parser reads.

No COM3 use was found in the current non-legacy Python sources. The
Online Grip Detector and Background Noise Model source files are absent; only
compiled Python cache files remain. This prototype therefore uses an explicit,
small hysteresis-based pressure detector and does not apply background
compensation to RF features. Its thresholds must be validated on the actual
door hardware.

Ultrasonic model, wiring, controller, transport, and protocol are not known.
Only the `UltrasonicDistanceSource` interface and manual simulator are supplied;
there is no physical ultrasonic adapter or claim of completed hardware
integration. When hardware is selected, implement that interface for the
confirmed device and wire it into the app's source factory. Keep its port,
protocol, and range settings in `config.py`; do not change the recognition
feature pipeline.
