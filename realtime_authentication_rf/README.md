# Realtime Average EER RF Authentication

## Launch

From the repository root:

```powershell
& ".\.conda\python.exe" .\run_realtime_authentication_rf.py
```

Choose **Temporal Split** or **Random Split** and select **CSV Replay** or
**Hardware**. The selected model, metadata and threshold stay paired.

The Offline Recognizer validates each model against its saved All Unknowns
average-EER summary and average FAR/FRR curve. Both files must exist at the
paths recorded in the model metadata. If they are missing, the GUI shows the
error and keeps recognition disabled; it does not substitute a threshold.

## CSV Replay

1. Select **CSV Replay**.
2. Click **選擇 CSV** and choose a valid 50-frame, 16-sensor recording.
3. Click **開始辨識**. The CSV is read in the background, one frame at a time.
4. After frame 50, the shared sequence-recognition function automatically runs
   the Offline Recognizer and shows identity, confidence, threshold and result.
5. Click **開始辨識** again to replay the same file for another test.

Choosing a file does not start capture or recognition. A malformed or
incomplete CSV displays an error and is not submitted to the model.

## Hardware

1. Select **Hardware**.
2. Click **連接 Serial** to open the existing COM4 pressure source.
3. Click **開始辨識**. The receiver collects exactly 50 valid packets and then
   automatically runs the same sequence-recognition function as CSV Replay.
4. Click **停止辨識** to discard an incomplete capture, or **中斷 Serial** to
   close the port.
5. Click **開始辨識** again for the next capture.

The pressure source reuses the established packet parser: COM4, 115200 baud,
AA 01 header, 35-byte packets and 16 little-endian uint16 values. Invalid,
incomplete or timed-out reads are not counted as frames. The serial port is
read by one worker thread; UI updates are delivered through a queue.

## Recognition and records

Both sources use one collector and `recognize_sequence()` entry point. It
checks the exact 50x16 shape, confirms the saved CSV matches the collected
sequence, then calls the Offline Recognizer's `recognize_csv()` for the
existing 67-dimensional Sequence Statistics features and threshold decision.
The capture stops at frame 50; no extra frame enters the current prediction.

Complete and failed captures are logged under this package's `records/`
directory, separate from training data and experiment outputs. Stopping a
capture discards its unfinished frames and does not send them to the model.
**清除結果** only clears displayed recognition results; it does not disconnect
the sensor or change the model.

This is an eight-class confidence gate, not a guarantee that every unknown
person will be rejected. Thresholds came from seven-class All Unknowns
experiments and have not been independently calibrated for the eight-class
models. No physical sensor test is claimed.
