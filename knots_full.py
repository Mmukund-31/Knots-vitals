# knots_full.py
# Full prototype: real-time 3D vitals dashboard with:
# - Personalized baseline learning (EMAs saved in SQLite)
# - Health Stability Index (HSI)
# - Short-term linear forecasting + predicted traces
# - 3D "knot signature" via curvature (segment coloring)
# - Anomaly detection + alert history + CSV download
# - Simulated remote alert send
#
# Requirements:
#   py -m pip install dash plotly numpy pandas

import sqlite3
import os
import datetime
from math import acos
import numpy as np
import pandas as pd
from dash import Dash, dcc, html, Input, Output, State
import plotly.graph_objs as go
import plotly.express as px
import json

DB_FILE = "vitals.db"

# -----------------------------
# Database helpers (SQLite)
# -----------------------------


def init_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS patients (
                    patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE,
                    created_at TEXT
                )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id INTEGER,
                    timestamp TEXT,
                    idx INTEGER,
                    systolic REAL,
                    diastolic REAL,
                    hr REAL,
                    spo2 REAL,
                    temp REAL,
                    FOREIGN KEY(patient_id) REFERENCES patients(patient_id)
                )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS baselines (
                    patient_id INTEGER PRIMARY KEY,
                    ema_systolic REAL,
                    ema_diastolic REAL,
                    ema_hr REAL,
                    ema_spo2 REAL,
                    ema_temp REAL,
                    last_updated TEXT,
                    FOREIGN KEY(patient_id) REFERENCES patients(patient_id)
                )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id INTEGER,
                    timestamp TEXT,
                    message TEXT,
                    FOREIGN KEY(patient_id) REFERENCES patients(patient_id)
                )""")
    conn.commit()
    conn.close()


def add_patient(name):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    try:
        cur.execute("INSERT INTO patients (name, created_at) VALUES (?, ?)",
                    (name, datetime.datetime.now().isoformat()))
        conn.commit()
    except sqlite3.IntegrityError:
        pass
    cur.execute("SELECT patient_id FROM patients WHERE name = ?", (name,))
    pid = cur.fetchone()[0]
    conn.close()
    return pid


def get_patients():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql("SELECT * FROM patients", conn)
    conn.close()
    return df


def get_patient_id_by_name(name):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT patient_id FROM patients WHERE name = ?", (name,))
    row = cur.fetchone()
    conn.close()
    return row[0] if row else None


def save_reading(patient_id, idx, systolic, diastolic, hr, spo2, temp):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""INSERT INTO readings (patient_id, timestamp, idx, systolic, diastolic, hr, spo2, temp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (patient_id, datetime.datetime.now().isoformat(), idx, systolic, diastolic, hr, spo2, temp))
    conn.commit()
    conn.close()


def fetch_readings(patient_id):
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql(
        "SELECT * FROM readings WHERE patient_id = ? ORDER BY idx ASC", conn, params=(patient_id,))
    conn.close()
    return df


def save_baseline(patient_id, ema_dict):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("REPLACE INTO baselines (patient_id, ema_systolic, ema_diastolic, ema_hr, ema_spo2, ema_temp, last_updated) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (patient_id, ema_dict['systolic'], ema_dict['diastolic'], ema_dict['hr'], ema_dict['spo2'], ema_dict['temp'], datetime.datetime.now().isoformat()))
    conn.commit()
    conn.close()


def load_baseline(patient_id):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT ema_systolic, ema_diastolic, ema_hr, ema_spo2, ema_temp FROM baselines WHERE patient_id = ?", (patient_id,))
    r = cur.fetchone()
    conn.close()
    if r:
        return {'systolic': r[0], 'diastolic': r[1], 'hr': r[2], 'spo2': r[3], 'temp': r[4]}
    else:
        return None


def log_alert(patient_id, message):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("INSERT INTO alerts (patient_id, timestamp, message) VALUES (?, ?, ?)",
                (patient_id, datetime.datetime.now().isoformat(), message))
    conn.commit()
    conn.close()


def fetch_alerts(patient_id, limit=50):
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql("SELECT * FROM alerts WHERE patient_id = ? ORDER BY id DESC LIMIT ?",
                     conn, params=(patient_id, limit))
    conn.close()
    return df

# -----------------------------
# Small signal processing utilities
# -----------------------------


def ema(current_ema, value, alpha=0.2):
    if current_ema is None:
        return value
    return alpha * value + (1 - alpha) * current_ema


def compute_stability_index(values_dict, baseline_dict):
    """
    Simple Health Stability Index:
    - For each vital compute normalized deviation from baseline: abs(val - baseline)/scale
    - Volatility measured by recent std dev
    - Aggregate into a 0-100 index (100 = very stable)
    """
    # scales (rough): systolic 40, diastolic 30, hr 40, spo2 5, temp 2
    scales = {'systolic': 40.0, 'diastolic': 30.0,
              'hr': 40.0, 'spo2': 5.0, 'temp': 2.0}
    dev_score = 0.0
    count = 0
    for k in ['systolic', 'diastolic', 'hr', 'spo2', 'temp']:
        if baseline_dict.get(k) is None:
            # not enough history: default stable
            continue
        diff = abs(values_dict[k] - baseline_dict[k]) / scales[k]
        dev_score += diff
        count += 1
    if count == 0:
        return 100  # unknown baseline => assume stable until data collected
    # normalize: bigger dev_score -> lower stability
    dev_norm = dev_score / count  # typical 0.. maybe >1 for very abnormal
    # convert to index
    hsi = max(0, min(100, 100 - dev_norm * 100))  # simple mapping
    return round(hsi, 1)


def linear_forecast(series, n_future=5):
    """
    Simple linear forecasting using least squares (polyfit degree 1)
    series: 1D list or np.array of values in time order
    returns list of predicted values (n_future)
    """
    if len(series) < 3:
        return [series[-1]] * n_future
    x = np.arange(len(series))
    y = np.array(series)
    # linear fit
    p = np.polyfit(x, y, 1)
    fn = np.poly1d(p)
    future_x = np.arange(len(series), len(series)+n_future)
    return list(fn(future_x))


def compute_curve_curvature_3d(xs, ys, zs):
    """
    Approximate curvature-like metric along a 3D polyline.
    We'll compute angles between consecutive segments and use sum(abs(angle))
    Higher total angle -> more 'knotty' local shape.
    Returns per-segment curvature array (len = len(points)-2) and total knotness
    """
    pts = np.vstack([xs, ys, zs]).T
    if len(pts) < 3:
        return [], 0.0
    curvatures = []
    for i in range(1, len(pts)-1):
        v1 = pts[i] - pts[i-1]
        v2 = pts[i+1] - pts[i]
        # avoid zero-length
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            angle = 0.0
        else:
            cosang = np.dot(v1, v2) / (n1*n2)
            cosang = max(-1.0, min(1.0, cosang))
            angle = acos(cosang)
        curvatures.append(angle)
    total = float(np.sum(np.abs(curvatures)))
    return curvatures, total


# -----------------------------
# Dash app
# -----------------------------
init_db()
app = Dash(__name__)
app.title = "Advanced Real-Time 3D Vitals Monitor"

# Helper to load patient list for dropdown


def patient_options():
    df = get_patients()
    return [{"label": row['name'], "value": row['patient_id']} for _, row in df.iterrows()]


# Layout
app.layout = html.Div([
    html.H2("Advanced Real-Time 3D Vitals Monitor",
            style={"textAlign": "center"}),
    html.Div(style={"display": "flex", "justifyContent": "center", "gap": "10px", "marginBottom": "10px"}, children=[
        dcc.Input(id="new_patient_name",
                  placeholder="New patient name...", type="text"),
        html.Button("Create patient", id="create_patient"),
        dcc.Dropdown(id="patient_select", options=patient_options(),
                     placeholder="Select patient", style={"width": "300px"}),
        html.Button("Refresh patients", id="refresh_patients")
    ]),
    html.Div(id="patient_info", style={
             "textAlign": "center", "fontWeight": "bold", "marginTop": "6px"}),
    html.Hr(),
    html.Div(style={"display": "flex", "gap": "30px", "alignItems": "flex-start"}, children=[
        # Left column: inputs + alerts + controls
        html.Div(style={"width": "360px"}, children=[
            html.H4("Enter vitals (manual)"),
            html.Label("Systolic (mmHg)"),
            dcc.Input(id="sys_in", type="number", step=0.1),
            html.Br(),
            html.Label("Diastolic (mmHg)"),
            dcc.Input(id="dia_in", type="number", step=0.1),
            html.Br(),
            html.Label("Heart Rate (bpm)"),
            dcc.Input(id="hr_in", type="number", step=0.1),
            html.Br(),
            html.Label("SpO₂ (%)"),
            dcc.Input(id="spo2_in", type="number", step=0.1),
            html.Br(),
            html.Label("Temperature (°C)"),
            dcc.Input(id="temp_in", type="number", step=0.1),
            html.Br(),
            html.Button("Add Reading", id="add_reading",
                        style={"marginTop": "8px"}),
            html.Button("Download CSV", id="download_csv",
                        style={"marginLeft": "8px"}),
            html.Button("Send Alert (simulate)", id="send_alert",
                        style={"marginLeft": "8px"}),
            html.Br(), html.Br(),
            html.Div(id="banner_alert", style={
                     "color": "red", "fontWeight": "bold", "minHeight": "24px"}),
            html.H4("Health Stability Index (HSI)"),
            dcc.Graph(id="hsi_gauge", config={
                      "displayModeBar": False}, style={"height": "220px"}),
            html.H4("Knotness (curvature)"),
            html.Div(id="knotness_display", style={"fontWeight": "bold"})
        ]),
        # Right column: 3D plot + alert history + forecast table
        html.Div(style={"flex": 1}, children=[
            dcc.Graph(id="vitals_3d", style={"height": "720px"}),
            html.Div(style={"display": "flex", "gap": "20px", "alignItems": "flex-start"}, children=[
                html.Div(style={"flex": 1}, children=[
                    html.H4("Alert history"),
                    html.Div(id="alert_history", style={
                             "height": "160px", "overflowY": "scroll", "border": "1px solid #ddd", "padding": "6px", "backgroundColor": "#fff"})
                ]),
                html.Div(style={"width": "320px"}, children=[
                    html.H4("Forecast (next 5 readings)"),
                    html.Div(id="forecast_table", style={
                             "fontFamily": "monospace", "whiteSpace": "pre"})
                ])
            ])
        ])
    ]),
    # hidden divs for download
    dcc.Download(id="download-dataframe-csv"),
    dcc.Store(id="patient_store"),  # stores patient_id locally
])

# Callback: create patient


@app.callback(
    Output("patient_select", "options"),
    Output("patient_select", "value"),
    Output("patient_store", "data"),
    Input("create_patient", "n_clicks"),
    State("new_patient_name", "value"),
    Input("refresh_patients", "n_clicks"),
    prevent_initial_call=True
)
def create_patient_cb(n_clicks, new_name, refresh_click):
    # If new_name provided, create patient and select it
    if new_name and new_name.strip() != "":
        pid = add_patient(new_name.strip())
        opts = patient_options()
        return opts, pid, {"patient_id": pid}
    # else just refresh list (triggered by refresh button)
    opts = patient_options()
    return opts, None, {}

# Utility to get next index for patient


def next_index_for_patient(pid):
    df = fetch_readings(pid)
    if df.empty:
        return 0
    return int(df['idx'].max()) + 1

# Main callback: add reading, update plots, alerts, forecasts, HSI


@app.callback(
    Output("vitals_3d", "figure"),
    Output("banner_alert", "children"),
    Output("alert_history", "children"),
    Output("hsi_gauge", "figure"),
    Output("knotness_display", "children"),
    Output("forecast_table", "children"),
    Input("add_reading", "n_clicks"),
    State("patient_select", "value"),
    State("sys_in", "value"),
    State("dia_in", "value"),
    State("hr_in", "value"),
    State("spo2_in", "value"),
    State("temp_in", "value"),
    prevent_initial_call=True
)
def add_and_update(n_clicks, patient_id, sys_v, dia_v, hr_v, spo2_v, temp_v):
    if not patient_id:
        return go.Figure(), "Select or create a patient first.", "", {}, "", ""
    # validate
    if any(v is None for v in [sys_v, dia_v, hr_v, spo2_v, temp_v]):
        return go.Figure(), "Please enter all vitals.", "", {}, "", ""
    # compute idx
    idx = next_index_for_patient(patient_id)
    # save reading
    save_reading(patient_id, idx, float(sys_v), float(dia_v),
                 float(hr_v), float(spo2_v), float(temp_v))
    # update baseline via EMA
    baseline = load_baseline(patient_id) or {
        'systolic': None, 'diastolic': None, 'hr': None, 'spo2': None, 'temp': None}
    baseline['systolic'] = ema(baseline['systolic'], float(sys_v))
    baseline['diastolic'] = ema(baseline['diastolic'], float(dia_v))
    baseline['hr'] = ema(baseline['hr'], float(hr_v))
    baseline['spo2'] = ema(baseline['spo2'], float(spo2_v))
    baseline['temp'] = ema(baseline['temp'], float(temp_v))
    save_baseline(patient_id, baseline)

    # anomaly detection thresholds (these can be personalized using baseline)
    alerts = []
    if float(sys_v) > 140 or float(sys_v) < 90:
        alerts.append("BP Systolic abnormal")
    if float(dia_v) > 90 or float(dia_v) < 60:
        alerts.append("BP Diastolic abnormal")
    if float(hr_v) > 100 or float(hr_v) < 60:
        alerts.append("HR out of range")
    if float(spo2_v) < 95:
        alerts.append("Low SpO2")
    if float(temp_v) > 37.5 or float(temp_v) < 36:
        alerts.append("Temp abnormal")

    if alerts:
        banner = " | ".join(["🚨 " + a for a in alerts])
        for a in alerts:
            log_alert(patient_id, a)
    else:
        banner = "✅ All vitals within normal range."

    # fetch readings to plot
    df = fetch_readings(patient_id)
    times = list(df['idx'].values)
    syst = list(df['systolic'].values)
    dias = list(df['diastolic'].values)
    hrs = list(df['hr'].values)
    sps = list(df['spo2'].values)
    temps = list(df['temp'].values)

    # predict next 5 points for each vital
    n_future = 5
    pred_syst = linear_forecast(syst, n_future)
    pred_dias = linear_forecast(dias, n_future)
    pred_hrs = linear_forecast(hrs, n_future)
    pred_sps = linear_forecast(sps, n_future)
    pred_temps = linear_forecast(temps, n_future)
    future_x = list(range(times[-1]+1, times[-1]+1 + n_future))

    # create 3D plot: x=time, y=offset, z=value
    traces = []
    # we'll color segments by curvature later; for now use base colors
    traces.append(go.Scatter3d(x=times, y=[
                  0]*len(times), z=syst, mode='lines+markers', name='Systolic', line=dict(color='red', width=6)))
    traces.append(go.Scatter3d(x=future_x, y=[0]*len(future_x), z=pred_syst, mode='lines',
                  name='Systolic (pred)', line=dict(color='red', width=3, dash='dash')))
    traces.append(go.Scatter3d(x=times, y=[
                  1]*len(times), z=dias, mode='lines+markers', name='Diastolic', line=dict(color='orange', width=6)))
    traces.append(go.Scatter3d(x=future_x, y=[1]*len(future_x), z=pred_dias, mode='lines',
                  name='Diastolic (pred)', line=dict(color='orange', width=3, dash='dash')))
    traces.append(go.Scatter3d(x=times, y=[
                  2]*len(times), z=hrs, mode='lines+markers', name='HR', line=dict(color='green', width=6)))
    traces.append(go.Scatter3d(x=future_x, y=[
                  2]*len(future_x), z=pred_hrs, mode='lines', name='HR (pred)', line=dict(color='green', width=3, dash='dash')))
    traces.append(go.Scatter3d(x=times, y=[
                  3]*len(times), z=sps, mode='lines+markers', name='SpO2', line=dict(color='blue', width=6)))
    traces.append(go.Scatter3d(x=future_x, y=[
                  3]*len(future_x), z=pred_sps, mode='lines', name='SpO2 (pred)', line=dict(color='blue', width=3, dash='dash')))
    traces.append(go.Scatter3d(x=times, y=[
                  4]*len(times), z=temps, mode='lines+markers', name='Temp', line=dict(color='purple', width=6)))
    traces.append(go.Scatter3d(x=future_x, y=[4]*len(future_x), z=pred_temps, mode='lines',
                  name='Temp (pred)', line=dict(color='purple', width=3, dash='dash')))

    # compute knotness for a combined 3D curve (HR, SpO2, mean BP) for topological signature
    combined_x = np.array(hrs)
    combined_y = np.array(sps)
    combined_z = np.array([(a+b)/2.0 for a, b in zip(syst, dias)])  # mean BP
    curvatures, total_knot = compute_curve_curvature_3d(
        combined_x, combined_y, combined_z)
    knot_text = f"Total knotness (curvature sum): {total_knot:.3f}"

    # Color segments of HR trace by local curvature mapped into 0..1 -> color scale
    # We'll create a segmented line for HR with color per segment (if enough points)
    if len(hrs) >= 3 and len(curvatures) > 0:
        # build segment traces for HR colored by curvature
        norm = np.array(curvatures)
        if np.max(norm) > 0:
            norm = norm / np.max(norm)
        else:
            norm = norm
        # For plotting per-seg color, we'll make small traces per segment
        hr_color_traces = []
        for i in range(1, len(hrs)-1):
            seg_x = [times[i-1], times[i], times[i+1]]
            seg_y = [2, 2, 2]
            seg_z = [hrs[i-1], hrs[i], hrs[i+1]]
            c = norm[i-1]
            color = px.colors.sample_colorscale("Hot", c)[0]
            hr_color_traces.append(go.Scatter3d(x=seg_x, y=seg_y, z=seg_z, mode='lines', line=dict(
                color=color, width=8), showlegend=False))
        # remove original HR trace from traces and append colored ones
        traces = [t for t in traces if t.name != 'HR']
        traces.extend(hr_color_traces)

    # build layout
    layout = go.Layout(
        title=f"3D Vitals (Patient ID {patient_id})",
        scene=dict(
            xaxis=dict(title="Time index"),
            yaxis=dict(title="Vital index (0=Systolic,1=Diastolic,2=HR,3=SpO2,4=Temp)", tickvals=[
                       0, 1, 2, 3, 4], ticktext=['Sys', 'Dia', 'HR', 'SpO2', 'Temp']),
            zaxis=dict(title="Value")
        ),
        height=720,
        margin=dict(l=0, r=0, b=0, t=40)
    )
    fig = go.Figure(data=traces, layout=layout)

    # HSI gauge
    latest_vals = {'systolic': syst[-1], 'diastolic': dias[-1],
                   'hr': hrs[-1], 'spo2': sps[-1], 'temp': temps[-1]}
    hsi = compute_stability_index(latest_vals, baseline)
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=hsi,
        gauge={'axis': {'range': [0, 100]}, 'bar': {'color': "darkblue"}},
        title={'text': "HSI"}
    ))
    gauge.update_layout(height=220, margin=dict(l=20, r=20, b=20, t=40))

    # alert history
    alerts_df = fetch_alerts(patient_id, limit=50)
    alert_lines = []
    for _, row in alerts_df.iterrows():
        ts = row['timestamp']
        msg = row['message']
        alert_lines.append(html.Div(f"[{ts}] {msg}"))

    # forecast table (text)
    def fmt_list(lst):
        return ", ".join(f"{v:.1f}" for v in lst)
    forecast_text = f"Systolic: {fmt_list(pred_syst)}\nDiastolic: {fmt_list(pred_dias)}\nHR: {fmt_list(pred_hrs)}\nSpO2: {fmt_list(pred_sps)}\nTemp: {fmt_list(pred_temps)}"

    return fig, banner, alert_lines, gauge, knot_text, forecast_text

# CSV download callback


@app.callback(
    Output("download-dataframe-csv", "data"),
    Input("download_csv", "n_clicks"),
    State("patient_select", "value"),
    prevent_initial_call=True
)
def download_csv_cb(n_clicks, patient_id):
    if not patient_id:
        return None
    df = fetch_readings(patient_id)
    if df.empty:
        return None
    # convert timestamp to readable
    df2 = df[['idx', 'timestamp', 'systolic',
              'diastolic', 'hr', 'spo2', 'temp']].copy()
    return dcc.send_data_frame(df2.to_csv, f"patient_{patient_id}_readings.csv", index=False)

# Simulated send alert (placeholder)


@app.callback(
    Output("send_alert", "children"),
    Input("send_alert", "n_clicks"),
    State("patient_select", "value"),
    prevent_initial_call=True
)
def send_alert_sim(n_clicks, patient_id):
    if not patient_id:
        return "Send Alert (select patient)"
    # In real app: call Twilio / SMTP / push-notification here.
    # We'll log an alert and return a visual confirmation.
    log_alert(patient_id, "Remote alert triggered (simulated)")
    return "Alert Sent (simulated)"

# patient_info display


@app.callback(
    Output("patient_info", "children"),
    Input("patient_select", "value")
)
def show_patient_info(pid):
    if not pid:
        return "No patient selected."
    df = get_patients()
    row = df[df['patient_id'] == pid]
    if row.empty:
        return "Unknown patient."
    name = row.iloc[0]['name']
    return f"Selected patient: {name} (ID {pid})"


# Run server
if __name__ == "__main__":
    app.run(debug=True)
