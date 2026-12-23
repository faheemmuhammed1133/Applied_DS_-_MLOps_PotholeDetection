"""Streamlit interface for live inference, dataset ranking, and human review."""

from __future__ import annotations

import os

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st


API_URL = os.getenv("ROADGUARD_API_URL", "http://localhost:8000").rstrip("/")
PRIORITIES = ["Critical", "Medium", "Low", "No pothole detected"]

st.set_page_config(page_title="RoadGuard AI", page_icon="🛣️", layout="wide")
st.title("RoadGuard AI")
st.caption("Pothole detection with transparent, illustrative repair prioritisation")


def api_get(path: str, **params):
    response = requests.get(f"{API_URL}{path}", params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def api_post(path: str, **kwargs):
    response = requests.post(f"{API_URL}{path}", timeout=180, **kwargs)
    response.raise_for_status()
    return response.json()


page = st.sidebar.radio("RoadGuard", ["Inspect an image", "RDD2022 priority registry", "Reviews", "Model & monitoring"])

if page == "Inspect an image":
    st.subheader("Upload a road image")
    st.info("Priority scores are illustrative. Add measured road metadata for a score; blank metadata returns detections without a priority.")
    upload = st.file_uploader("Road image", type=["jpg", "jpeg", "png", "webp"])
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        traffic = c1.number_input("Traffic (vehicles/day)", min_value=0.0, value=None, step=100.0, placeholder="Optional")
        rainfall = c2.number_input("Annual rainfall (mm)", min_value=0.0, value=None, step=10.0, placeholder="Optional")
        road_age = c3.number_input("Road age (years)", min_value=0.0, value=None, step=1.0, placeholder="Optional")
        confidence = st.slider("Detection confidence threshold", min_value=0.01, max_value=0.90, value=0.15, step=0.01)
        submitted = st.form_submit_button("Detect and score", type="primary", disabled=upload is None)

    if submitted and upload is not None:
        files = {"file": (upload.name, upload.getvalue(), upload.type or "application/octet-stream")}
        data = {"confidence": confidence}
        if any(value is not None for value in (traffic, rainfall, road_age)):
            data.update({"traffic_vehicles_day": traffic, "annual_rainfall_mm": rainfall, "road_age_years": road_age})
        try:
            result = api_post("/predict", files=files, data=data)
        except requests.HTTPError as exc:
            st.error(f"Prediction request failed: {exc.response.text}")
            result = None
        except requests.RequestException as exc:
            st.error(f"Cannot reach the RoadGuard API at {API_URL}: {exc}")
            result = None
        if result:
            image = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            for detection in result["detections"]:
                x1, y1, x2, y2 = [round(v) for v in detection["box"]]
                cv2.rectangle(image, (x1, y1), (x2, y2), (65, 210, 120), 2)
                cv2.putText(image, f"pothole {detection['confidence']:.2f}", (x1, max(20, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (65, 210, 120), 2, cv2.LINE_AA)
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=upload.name, use_container_width=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Potholes", result["detection_count"])
            m2.metric("Repair priority", result["priority"])
            m3.metric("Priority score", "—" if result["priority_score"] is None else f"{result['priority_score']:.1f}/100")
            if result["priority"] == "Metadata required":
                st.warning("Enter traffic, annual rainfall, and road age together to calculate a repair priority.")
            if result.get("rule_baseline_score") is not None:
                st.caption(f"Transparent formula baseline: {result['rule_baseline_score']:.1f}/100. The displayed model score can differ.")
            if result.get("explanation"):
                st.subheader("Why the baseline changed")
                st.json(result["explanation"])
            st.caption(f"Saved prediction ID: {result['id']}")

    st.subheader("Recent predictions")
    try:
        history = api_get("/predictions", limit=20)
        if history:
            st.dataframe(pd.DataFrame(history)[["created_at", "image_name", "detection_count", "priority_score", "priority", "reviewed_priority"]],
                         use_container_width=True, hide_index=True)
        else:
            st.caption("No predictions have been saved yet.")
    except requests.RequestException:
        st.caption("Start the API service to load prediction history.")

elif page == "RDD2022 priority registry":
    st.subheader("RDD2022 India reference ranking")
    st.warning("These rows use pothole boxes from the dataset annotations and simulated road metadata. They are reference scores, not YOLO predictions or engineering assessments.")
    limit = st.selectbox("Rows to load", [1000, 3000, 8000], index=2)
    priority = st.selectbox("Priority filter", ["All", *PRIORITIES])
    try:
        rows = api_get("/registry", limit=limit, priority=None if priority == "All" else priority)
        frame = pd.DataFrame(rows)
        if not frame.empty:
            columns = [c for c in ("image_id", "split", "pothole_count", "priority_score", "priority", "metadata_source") if c in frame]
            st.dataframe(frame[columns], use_container_width=True, hide_index=True)
            selected = st.selectbox("Inspect a dataset image", frame["image_id"].tolist())
            record = next((row for row in rows if row["image_id"] == selected), None)
            if record:
                st.json(record["details"])
                path = record["image_path"]
                if os.path.isfile(path):
                    st.image(path, caption=selected, use_container_width=True)
        else:
            st.info("No registry rows yet. Generate the feature table first.")
    except requests.RequestException as exc:
        st.error(f"Cannot load the registry: {exc}")

elif page == "Reviews":
    st.subheader("Human review queue")
    try:
        rows = api_get("/predictions", limit=200)
        if not rows:
            st.info("No prediction history is available yet.")
        else:
            choices = {f"{row['created_at']} | {row['image_name']} | {row['priority']} | {row['id'][:8]}": row for row in rows}
            label = st.selectbox("Prediction", list(choices))
            item = choices[label]
            st.json({"priority": item["priority"], "score": item["priority_score"], "detections": item["detections"], "review": item["reviewed_priority"]})
            with st.form("review_form"):
                reviewed_priority = st.selectbox("Reviewed priority", PRIORITIES)
                reason = st.text_area("Review reason", max_chars=2000)
                reviewer = st.text_input("Reviewer", value="road-maintenance-reviewer")
                save = st.form_submit_button("Save review")
            if save:
                try:
                    review_result = api_post(f"/predictions/{item['id']}/review", json={
                        "reviewed_priority": reviewed_priority, "reason": reason, "reviewed_by": reviewer,
                    })
                    st.success(f"Review saved: {review_result['id']}")
                except requests.HTTPError as exc:
                    st.error(f"Review was not saved: {exc.response.text}")
    except requests.RequestException as exc:
        st.error(f"Cannot load prediction history: {exc}")

else:
    st.subheader("Model card and monitoring")
    try:
        model_metrics = api_get("/metrics")
        st.json(model_metrics)
        st.subheader("Prediction and review summary")
        st.json(api_get("/monitoring/summary"))
        st.subheader("Input drift")
        drift = api_get("/monitoring/drift")
        st.json(drift)
        st.caption("A drift alert is a prompt for review, not an automatic model replacement.")
    except requests.RequestException as exc:
        st.error(f"Cannot load model or monitoring data: {exc}")
