# from flask import Flask, render_template, Response
# import numpy as np
# import plotly.graph_objects as go
# import random
# import time  # Import the time module for sleep

# app = Flask(__name__)

# def generate_ecg_data():
#     t = np.linspace(0, 1, 100)
#     ecg1 = 0.5 * np.sin(2 * np.pi * 5 * t) + np.random.normal(0, 0.1, 100)
#     ecg2 = 0.5 * np.cos(2 * np.pi * 5 * t) + np.random.normal(0, 0.1, 100)
#     return t, ecg1, ecg2

# def plot_ecg(t, ecg1, ecg2, prediction):
#     # Ensure fig is created properly
#     if t is None or ecg1 is None or ecg2 is None:
#         return None

#     fig = go.Figure()

#     # Adding ECG1 trace with a glow-like effect
#     fig.add_trace(go.Scatter(
#         x=t, 
#         y=ecg1, 
#         mode='lines', 
#         name='ECG 1',
#         line=dict(color='lime', width=2)
#     ))

#     # Adding ECG2 trace with a glow-like effect
#     fig.add_trace(go.Scatter(
#         x=t, 
#         y=ecg2, 
#         mode='lines', 
#         name='ECG 2',
#         line=dict(color='red', width=2,)
#     ))
#     # Customizing the layout for aesthetics
#     fig.update_layout(
    
#         xaxis_title="Time (s)",
#         yaxis_title="Amplitude (mV)",
#         font=dict(
#             family="Arial, sans-serif",
#             size=14,
#             color="black"
#         ),
       
#         paper_bgcolor='rgba(240, 240, 240, 0.8)',
#         plot_bgcolor='black',  # Dark green mixed with black
#         height=700,
#         width=1200
#     )

#     return fig

# @app.route('/')
# def index():
#     return render_template('index.html')
# @app.route('/ecg_stream')
# def ecg_stream():
#     def stream():
#         while True:
#             t, ecg1, ecg2 = generate_ecg_data()
#             prediction = random.choice(['Normal', 'Abnormal'])
#             fig = plot_ecg(t, ecg1, ecg2, prediction)
            
#             if fig is not None:
#                 output = fig.to_json()
#                 yield f"data:{output}\n\n"
#             else:
#                 yield f"data:{{'error': 'Could not generate ECG plot'}}\n\n"

#             time.sleep(1)
#     return Response(stream(), mimetype='text/event-stream')


# if __name__ == '__main__':
#     app.run(debug=True)
from flask import Flask, render_template, Response
import numpy as np
import plotly.graph_objects as go
import time
import torch
import torch.nn as nn
import json
from collections import deque
import logging
import csv

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model parameters
sequence_length = 50  # Must match training sequence length
input_size = 2
hidden_size = 64
num_layers = 2
num_classes = 3

# Define your model class
class ECG_PINN_LSTM(nn.Module):
    def __init__(self, input_size=2, hidden_size=64, num_layers=2, num_classes=3):
        super(ECG_PINN_LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

# Load the trained model
model = ECG_PINN_LSTM(input_size, hidden_size, num_layers, num_classes)
model_path = 'model_state_dict.pth'  # Path to your model's state dict
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
try:
    model.load_state_dict(torch.load(model_path, map_location=device))
    logger.info("Model loaded successfully.")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    exit(1)
model.eval()  # Set model to evaluation mode

# CSV file path
csv_file_path = 'ecg_test_data.csv'

def load_ecg_data_from_csv(csv_file_path):
    """
    Reads ECG data from CSV and returns a list of sequences with 50 data points each.
    """
    sequences = []
    with open(csv_file_path, 'r') as csvfile:
        csvreader = csv.reader(csvfile)
        next(csvreader)  # Skip the header

        for row in csvreader:
            try:
                # Convert strings of ECG1 and ECG2 into float arrays
                ecg1 = np.fromstring(row[0].replace('[', '').replace(']', ''), sep=' ')
                ecg2 = np.fromstring(row[1].replace('[', '').replace(']', ''), sep=' ')
                
                if len(ecg1) == sequence_length and len(ecg2) == sequence_length:
                    # Pair the sequences into (ecg1, ecg2) tuples
                    sequence = np.column_stack((ecg1, ecg2))
                    sequences.append(sequence)
                else:
                    logger.warning(f"Skipping row due to incorrect sequence length: {len(ecg1)}, {len(ecg2)}")
            except Exception as e:
                logger.error(f"Error parsing row: {e}")
                continue
    return sequences

# Load the ECG data from the CSV file
ecg_sequences = load_ecg_data_from_csv(csv_file_path)

# Global buffers
ecg_data_buffer = deque(maxlen=1000)  # Buffer to store all ECG data points
plot_buffer = deque(maxlen=50)       # Buffer for plotting (latest 50 points)
prediction_buffer = deque(maxlen=50) # Buffer for prediction (latest 50 points)
current_time = 0                      # To track time progression

def generate_ecg_data():
    """
    Generator that yields ECG data points one by one from pre-loaded CSV data to simulate real-time streaming.
    """
    global current_time  # To keep track of time progression
    for sequence in ecg_sequences:
        for data_point in sequence:
            # Simulate real-time streaming with a delay
            time.sleep(0.1)  # 50ms delay to mimic real-time data arrival
            
            # Append new data point to buffers
            ecg_data_buffer.append(data_point)
            plot_buffer.append(data_point)
            prediction_buffer.append(data_point)
            
            # Increment time (assuming 50 Hz sampling rate, so 0.02s per data point)
            current_time += 0.02
            yield (current_time, data_point)

def plot_ecg(t, ecg1, ecg2, prediction):
    """
    Generates a Plotly figure with ECG1 and ECG2 traces using a sliding window effect.
    """
    fig = go.Figure()

    # Adding ECG1 trace
    fig.add_trace(go.Scatter(
        x=t, 
        y=ecg1, 
        mode='lines', 
        name='ECG Lead 1',
        line=dict(color='lime', width=2)
    ))

    # Adding ECG2 trace
    fig.add_trace(go.Scatter(
        x=t, 
        y=ecg2, 
        mode='lines', 
        name='ECG Lead 2',
        line=dict(color='red', width=2)
    ))

    # Customizing the layout for sliding effect
    fig.update_layout(

        xaxis_title="Time (s)",
        yaxis_title="Amplitude (mV)",
        font=dict(
            family="Arial, sans-serif",
            size=14,
            color="White"
        ),
        xaxis=dict(range=[t[0], t[-1]]),  # Keep the x-axis sliding
        paper_bgcolor='black',
        plot_bgcolor='black',
        height=700,
        width=1000
    )

    return fig

@app.route('/')
def index():
    """
    Renders the main page.
    """
    return render_template('index.html')

@app.route('/ecg_stream')
def ecg_stream():
    """
    Streams ECG data and predictions to the frontend using Server-Sent Events (SSE).
    """
    def stream():
        generator = generate_ecg_data()
        for current_time, data_point in generator:
            # Prepare for plotting
            plot_buffer.append(data_point)
            plot_times = np.linspace(current_time - (sequence_length * 0.02), current_time, sequence_length)
            plot_ecg1 = np.array(plot_buffer)[:, 0]
            plot_ecg2 = np.array(plot_buffer)[:, 1]
            
            # Prepare for prediction
            prediction_buffer.append(data_point)
            if len(prediction_buffer) == sequence_length:
                sequence_array = np.array(prediction_buffer)
                sequence_tensor = torch.tensor(sequence_array, dtype=torch.float32).unsqueeze(0).to(device)  # Shape: (1, 50, 2)
                logger.debug(f"Sequence Tensor Shape: {sequence_tensor.shape}")
                
                # Pass through the model
                with torch.no_grad():
                    outputs = model(sequence_tensor)
                    probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                    predicted_class = np.argmax(probabilities)
                
                # Map predicted_class to label
                label_mapping = {0: 'Sinus Rhythm', 1: 'Ventricular Ectopic Beat', 2: 'Atrial Arrhythmia'}
                prediction = label_mapping.get(predicted_class, "Unknown")
                logger.info(f"Predicted Label: {prediction}")
                
                # Prepare probabilities for frontend
                probabilities_dict = {
                    'normal': f"{probabilities[0]*100:.1f}",
                    'ventricular': f"{probabilities[1]*100:.1f}",
                    'arrhythmia': f"{probabilities[2]*100:.1f}",
                }
            else:
                prediction = "Waiting for more data..."
                probabilities_dict = {
                    'normal': "0.0",
                    'ventricular': "0.0",
                    'arrhythmia': "0.0",
                }
            
            # Generate plot
            fig = plot_ecg(plot_times, plot_ecg1, plot_ecg2, prediction)
            
            if fig is not None:
                # Include prediction and probabilities in the output
                output = {
                    'plot': fig.to_json(),
                    'prediction': prediction,
                    'probabilities': probabilities_dict
                }
                yield f"data:{json.dumps(output)}\n\n"
            else:
                error_output = {'error': 'Could not generate ECG plot'}
                logger.error("Could not generate ECG plot.")
                yield f"data:{json.dumps(error_output)}\n\n"
    
    return Response(stream(), mimetype='text/event-stream')

if __name__ == '__main__':
    app.run(debug=True)
