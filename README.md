# Flask ECG Monitoring

Flask web app that streams a simulated two-lead ECG signal to the browser and classifies it in real time with a PyTorch LSTM.

## Features

- Live ECG plot (two channels, sliding 50-sample window) rendered with Plotly and updated through Server-Sent Events.
- Real-time classification into three classes: Sinus Rhythm, Ventricular Ectopic Beat, Atrial Arrhythmia, with per-class probabilities shown in the UI.
- Browser alarm logic (`mixkit-classic-alarm-995.mp3`) intended to play on arrhythmia or ventricular predictions (see Limitations).
- Replay of recorded ECG sequences from `ecg_test_data.csv` to mimic a live feed.

## How it works

1. On start-up `app.py` loads the LSTM weights (`model_state_dict.pth`) and the test sequences from `ecg_test_data.csv` (each row holds two 50-sample ECG arrays).
2. `GET /ecg_stream` replays samples one at a time (0.1 s apart, treated as 50 Hz) into plot and prediction buffers.
3. Once 50 samples are buffered, the model (2-layer LSTM, hidden size 64, 2 input channels, 3 output classes) predicts on the latest window; the softmax probabilities, prediction and Plotly figure are sent as JSON events.
4. `templates/index.html` consumes the stream with `EventSource`, updates the plot and probabilities, and triggers the alarm.

## Tech stack

Python, Flask, PyTorch, NumPy, Plotly, pandas (CSV conversion script), JavaScript (Server-Sent Events).

## Setup & run

```bash
pip install flask torch numpy plotly pandas
python app.py
```

Open http://127.0.0.1:5000. No environment variables are needed. `index.html` loads Plotly from a CDN, so internet access is required in the browser.

## Project structure

```
app.py                  # Flask app, LSTM model definition, SSE stream, Plotly figure
templates/index.html    # dashboard UI and alarm logic
static/                 # CSS, JS, icons
model_state_dict.pth    # trained model weights
ecg_test_data.csv       # sample ECG sequences used for the simulated stream
convert_csv_json        # helper script: CSV -> JSON sequences (writes test_ecg_data.json)
```

## Limitations / Notes

- The data is replayed from a file; there is no connection to ECG hardware.
- The streaming state is global, so the demo is intended for a single viewer.
- The training code and dataset are not included, and no accuracy figures are claimed. This is a demonstration, not a medical device.
- Patient details in the UI are static placeholders.
- The alarm check in `index.html` compares the prediction with `'Arrhythmia'` / `'Ventricular'`, while the backend sends `'Atrial Arrhythmia'` / `'Ventricular Ectopic Beat'`, so the alarm does not currently trigger; the labels need to be aligned.
