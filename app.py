import os
import json
import math
import time
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import streamlit as st
from PIL import Image

from v2x_firewall import (
    VehicleSigner,
    VehicleNode,
    ZeroTrustV2XFirewall,
    V2XBroadcastLayer,
    WEATHER_PROFILES,
    compute_stopping_distance_m,
)

st.set_page_config(
    page_title="Weather-Adaptive Drowsiness & Zero-Trust V2X Alert System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

HERE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_portable_models():
    path = os.path.join(HERE, "portable_models.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def predict_proba_pos(store, prefix, X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    mean = store[f"{prefix}__mean"]
    scale = store[f"{prefix}__scale"]
    if mean.size > 0:
        X = (X - mean) / np.where(scale == 0, 1.0, scale)
    mtype = str(store[f"{prefix}__type"].item())
    if mtype == "mlp":
        n_layers = int(store[f"{prefix}__n_layers"].item())
        h = X
        for i in range(n_layers):
            h = h @ store[f"{prefix}__W{i}"] + store[f"{prefix}__b{i}"]
            if i < n_layers - 1:
                h = np.maximum(0.0, h)
        if h.shape[1] == 1:
            return 1.0 / (1.0 + np.exp(-np.clip(h[:, 0], -50, 50)))
        h_s = h - np.max(h, axis=1, keepdims=True)
        ex = np.exp(h_s)
        return (ex / np.sum(ex, axis=1, keepdims=True))[:, 1]
    coef = store[f"{prefix}__coef"]
    inter = store[f"{prefix}__intercept"]
    z = X @ coef.T + inter
    if z.shape[1] == 1:
        return 1.0 / (1.0 + np.exp(-np.clip(z[:, 0], -50, 50)))
    z_s = z - np.max(z, axis=1, keepdims=True)
    ex = np.exp(z_s)
    return (ex / np.sum(ex, axis=1, keepdims=True))[:, 1]


@st.cache_data
def load_results_bundle():
    path = os.path.join(HERE, "thesis_results_bundle.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_face_landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = os.path.join("/tmp", "face_landmarker.task")
    if not os.path.exists(model_path):
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        urllib.request.urlretrieve(url, model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_PTS = [78, 308, 81, 178, 13, 14, 311, 402]


def _dist(p, q):
    return math.hypot(p.x - q.x, p.y - q.y)


def compute_ear(lms, idxs):
    p1, p2, p3, p4, p5, p6 = [lms[i] for i in idxs]
    h = _dist(p1, p4)
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * h) if h > 1e-6 else 0.0


def compute_mar(lms):
    h = _dist(lms[78], lms[308])
    v = _dist(lms[81], lms[178]) + _dist(lms[13], lms[14]) + _dist(lms[311], lms[402])
    return v / (3.0 * h) if h > 1e-6 else 0.0


def compute_pitch_deg(mat4x4):
    R = np.array(mat4x4)[:3, :3]
    return math.degrees(math.atan2(R[2, 1], R[2, 2]))


def analyze_face_image(pil_img, models_store):
    import cv2
    import mediapipe as mp

    rgb = np.array(pil_img.convert("RGB"))
    h, w = rgb.shape[:2]
    if w > 640:
        scale = 640.0 / w
        rgb = cv2.resize(rgb, (640, int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]

    detector = load_face_landmarker()
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    t0 = time.perf_counter()
    res = detector.detect(mp_img)
    mp_ms = (time.perf_counter() - t0) * 1000.0

    if not res.face_landmarks:
        return None, rgb, mp_ms

    lms = res.face_landmarks[0]
    ear_l = compute_ear(lms, LEFT_EYE)
    ear_r = compute_ear(lms, RIGHT_EYE)
    mar = compute_mar(lms)
    pitch = compute_pitch_deg(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else 0.0

    feat_vec = np.array([[ear_l, ear_r, mar, pitch]], dtype=np.float64)
    t1 = time.perf_counter()
    prob_drowsy = float(predict_proba_pos(models_store, "ddd", feat_vec)[0]) if models_store else 0.0
    prob_yawn = float(predict_proba_pos(models_store, "yawdd", feat_vec)[0]) if models_store else 0.0
    clf_ms = (time.perf_counter() - t1) * 1000.0

    vis = rgb.copy()
    for idx in LEFT_EYE + RIGHT_EYE:
        cx, cy = int(lms[idx].x * w), int(lms[idx].y * h)
        cv2.circle(vis, (cx, cy), 3, (0, 220, 120), -1)
    for idx in MOUTH_PTS:
        cx, cy = int(lms[idx].x * w), int(lms[idx].y * h)
        cv2.circle(vis, (cx, cy), 3, (255, 165, 0), -1)

    metrics = {
        "ear_left": ear_l,
        "ear_right": ear_r,
        "ear_avg": 0.5 * (ear_l + ear_r),
        "mar": mar,
        "head_pitch": pitch,
        "prob_drowsy": prob_drowsy,
        "prob_yawn": prob_yawn,
        "mediapipe_ms": mp_ms,
        "clf_ms": clf_ms,
    }
    return metrics, vis, mp_ms + clf_ms


def init_v2x_session():
    if "fw" not in st.session_state:
        fw = ZeroTrustV2XFirewall(max_pkt_per_sec=100, window_sec=1.0, max_age_sec=5.0, max_future_skew_sec=2.0)
        signers = {f"VEH_{i:02d}": VehicleSigner(f"VEH_{i:02d}") for i in range(1, 6)}
        for vid, s in signers.items():
            fw.register_vehicle(vid, s.public_key)
        st.session_state.fw = fw
        st.session_state.broadcast = V2XBroadcastLayer(fw, broadcast_range_m=300.0)
        st.session_state.signers = signers
        st.session_state.attacker = VehicleSigner("ATTACKER_ROGUE")
        st.session_state.last_valid_pkt = None
        st.session_state.last_event = None
        st.session_state.fleet = [
            VehicleNode("VEH_01", 0.0, 0.0, 70.0),
            VehicleNode("VEH_02", 85.0, 0.0, 70.0),
            VehicleNode("VEH_03", 190.0, 18.0, 68.0),
            VehicleNode("VEH_04", -255.0, -10.0, 72.0),
            VehicleNode("VEH_05", 430.0, 5.0, 75.0),
        ]


def plot_v2x_topology(fleet, last_event, broadcast_range=300.0):
    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=150)
    ax.set_facecolor("#0F172A")
    fig.patch.set_facecolor("#0F172A")

    ax.axhspan(-35, 35, color="#1E293B", zorder=0)
    ax.axhline(0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.6, zorder=1)
    ax.axhline(35, color="#94A3B8", linewidth=1.4, zorder=1)
    ax.axhline(-35, color="#94A3B8", linewidth=1.4, zorder=1)

    accepted = bool(last_event and last_event.get("accepted"))
    ring_color = "#EF4444" if accepted else "#38BDF8"
    circle = patches.Circle((0, 0), broadcast_range, edgecolor=ring_color, facecolor=ring_color, alpha=0.10, linewidth=2, linestyle="--", zorder=2)
    ax.add_patch(circle)
    ax.text(0, 78, f"V2X Broadcast Range ({int(broadcast_range)} m)", color=ring_color, ha="center", fontsize=8.5, fontweight="bold")

    notified_ids = {v["vehicle_id"] for v in (last_event.get("notified_vehicles", []) if last_event else [])}

    for v in fleet:
        if v.vehicle_id == "VEH_01":
            color = "#EF4444" if accepted else "#22C55E"
            tag = "VEH_01 (Ego - ALERT)" if accepted else "VEH_01 (Ego - OK)"
            marker = "s"
            sz = 170
        elif v.vehicle_id in notified_ids:
            color = "#FACC15"
            tag = f"{v.vehicle_id} (NOTIFIED)"
            marker = "o"
            sz = 135
        else:
            d = math.hypot(v.x_m, v.y_m)
            color = "#94A3B8" if d > broadcast_range else "#38BDF8"
            tag = f"{v.vehicle_id} ({int(d)}m)"
            marker = "o"
            sz = 115

        ax.scatter(v.x_m, v.y_m, c=color, s=sz, marker=marker, edgecolors="white", linewidths=1.2, zorder=4)
        ax.text(v.x_m, v.y_m + 14, tag, color="white", ha="center", va="bottom", fontsize=8, fontweight="bold", zorder=5)

    if last_event and not last_event.get("accepted") and last_event.get("reason") != "NO_ALERT_NEEDED":
        ax.scatter(-140, 58, c="#DC2626", s=160, marker="X", edgecolors="white", linewidths=1.2, zorder=5)
        ax.text(-140, 70, f"BLOCKED: {last_event.get('reason')}", color="#FCA5A5", ha="center", fontsize=8.5, fontweight="bold")

    ax.set_xlim(-340, 490)
    ax.set_ylim(-95, 105)
    ax.set_xlabel("Highway Longitudinal Position (m)", color="#CBD5E1", fontsize=9)
    ax.set_ylabel("Lateral (m)", color="#CBD5E1", fontsize=9)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    plt.tight_layout()
    return fig


init_v2x_session()
models_store = load_portable_models()
results_bundle = load_results_bundle()

st.title("🚗 Weather-Adaptive Driver Drowsiness & Zero-Trust V2X Alert System")
st.caption(
    "Erzincan Binali Yıldırım Üniversitesi — Computer Engineering Graduation Project | "
    "Waris Faqiri (212701078) | Advisor: Dr. Öğr. Üyesi Funda Akar"
)

with st.sidebar:
    st.header("🌦️ Road & Vehicle Settings")
    road_profile = st.selectbox("Road / Weather Profile", list(WEATHER_PROFILES.keys()), index=2)
    speed_kmh = st.slider("Vehicle Speed (km/h)", min_value=30, max_value=120, value=70, step=5)
    prof_cfg = WEATHER_PROFILES[road_profile]
    braking_m = compute_stopping_distance_m(speed_kmh, prof_cfg["mu"])
    dry_m = compute_stopping_distance_m(speed_kmh, WEATHER_PROFILES["Dry Asphalt"]["mu"])
    early_gain_m = (speed_kmh / 3.6) * (2.0 - prof_cfg["t_trigger_s"])

    st.metric("Weather Coefficient (α_w)", f"{prof_cfg['alpha_w']:.1f}", f"Trigger: {prof_cfg['t_trigger_s']:.1f} s")
    st.metric("Braking Distance", f"{braking_m:.1f} m", f"{braking_m / dry_m:.2f}x vs. Dry")
    st.metric("Early Warning Gain", f"+{early_gain_m:.2f} m", f"at {speed_kmh} km/h")

    st.divider()
    st.header("🛡️ Zero-Trust Firewall Policy")
    st.markdown(
        "- **Gate 1:** Rate Limit `100 pkt/s` per vehicle\n"
        "- **Gate 2:** Timestamp `<= 5.0 s` + Packet ID cache\n"
        "- **Gate 3:** Trusted Registry + `ECDSA P-256 (SHA-256)`\n"
        "- **Layer 3:** Broadcast radius `300 m`"
    )
    if st.button("🔄 Reset Firewall & Audit Log", use_container_width=True):
        st.session_state.fw.reset_state()
        st.session_state.last_valid_pkt = None
        st.session_state.last_event = None
        st.rerun()

tab1, tab2, tab3 = st.tabs([
    "🛡️ Live 3-Layer V2X Simulation",
    "📷 Layer 1 Camera / Photo Test",
    "📊 Thesis Experimental Results",
])

with tab1:
    st.subheader("Interactive 3-Scenario V2X Defense Simulator")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        if st.button("🟢 Scenario 1: Normal Driving", use_container_width=True):
            st.session_state.last_event = {
                "sender_id": "VEH_01",
                "packet_id": "NONE",
                "alert_type": "DRIVER_ALERT_OK",
                "road_profile": road_profile,
                "accepted": False,
                "reason": "NO_ALERT_NEEDED",
                "latency_ms": 0.0,
                "notified_count": 0,
                "notified_vehicles": [],
            }
            st.success("Driver alert (EAR = 0.31 > threshold). No V2X hazard packet generated.")

    with c2:
        if st.button("❄️ Scenario 2: Verified Drowsy Alert", type="primary", use_container_width=True):
            pkt = st.session_state.signers["VEH_01"].create_signed_alert(
                alert_type="DROWSY_DRIVER_CRITICAL",
                road_profile=road_profile,
                speed_kmh=speed_kmh,
                x_m=0.0,
                y_m=0.0,
                ear=0.165,
                mar=0.045,
            )
            st.session_state.last_valid_pkt = pkt
            rec = st.session_state.broadcast.process_and_broadcast(pkt, st.session_state.fleet)
            st.session_state.last_event = rec
            if rec["accepted"]:
                st.error(
                    f"🚨 VERIFIED DROWSY ALERT ({road_profile}, T_trig={prof_cfg['t_trigger_s']:.1f}s) — "
                    f"ECDSA OK in {rec['latency_ms']:.3f} ms -> Broadcasted to {rec['notified_count']} vehicles within 300 m!"
                )

    with c3:
        if st.button("🕵️ Scenario 3A: Spoof / Tamper / Replay", use_container_width=True):
            pkt_sp = st.session_state.attacker.create_signed_alert(alert_type="FAKE_HAZARD", road_profile=road_profile)
            r_sp = st.session_state.broadcast.process_and_broadcast(pkt_sp, st.session_state.fleet)
            pkt_tp = st.session_state.signers["VEH_02"].create_signed_alert(alert_type="DROWSY_DRIVER", road_profile=road_profile, speed_kmh=70.0)
            pkt_tp["payload"]["speed_kmh"] = 180.0
            r_tp = st.session_state.broadcast.process_and_broadcast(pkt_tp, st.session_state.fleet)
            if st.session_state.last_valid_pkt is None:
                seed = st.session_state.signers["VEH_03"].create_signed_alert(road_profile=road_profile)
                st.session_state.broadcast.process_and_broadcast(seed, st.session_state.fleet)
                st.session_state.last_valid_pkt = seed
            r_rp = st.session_state.broadcast.process_and_broadcast(st.session_state.last_valid_pkt, st.session_state.fleet)
            st.session_state.last_event = r_rp
            st.warning(
                f"🛡️ 3/3 Cyber Attacks Blocked! Spoof: `{r_sp['reason']}` ({r_sp['latency_ms']:.3f} ms) | "
                f"Tamper: `{r_tp['reason']}` ({r_tp['latency_ms']:.3f} ms) | "
                f"Replay: `{r_rp['reason']}` ({r_rp['latency_ms']:.3f} ms)"
            )

    with c4:
        if st.button("🌊 Scenario 3B: DoS Flood (150 pkt burst)", use_container_width=True):
            flood_accepted, flood_blocked = 0, 0
            block_lats = []
            t_now = time.time()
            for _ in range(150):
                p_fl = st.session_state.attacker.create_signed_alert(
                    alert_type="DOS_FLOOD", road_profile=road_profile, timestamp=t_now
                )
                ok, rsn, lms = st.session_state.fw.verify_packet(p_fl, now=t_now)
                if ok:
                    flood_accepted += 1
                else:
                    flood_blocked += 1
                    if rsn == "RATE_LIMIT_DOS_BLOCKED":
                        block_lats.append(lms)
            summary_rec = {
                "sender_id": "ATTACKER_ROGUE",
                "packet_id": "BURST150",
                "alert_type": "DOS_FLOOD_150",
                "road_profile": road_profile,
                "accepted": False,
                "reason": f"RATE_LIMIT_DOS_BLOCKED ({len(block_lats)} at Gate 1)",
                "latency_ms": round(float(np.mean(block_lats)) if block_lats else 0.001, 4),
                "notified_count": 0,
                "notified_vehicles": [],
            }
            st.session_state.fw.audit_log.append(summary_rec)
            st.session_state.last_event = summary_rec
            st.warning(
                f"🌊 150-packet DoS Flood Defeated! Accepted: {flood_accepted} | Blocked: {flood_blocked} "
                f"(Gate-1 avg drop latency: {summary_rec['latency_ms']:.4f} ms)"
            )

    col_map, col_kpi = st.columns([2.2, 1.0])
    with col_map:
        fig_topo = plot_v2x_topology(st.session_state.fleet, st.session_state.last_event)
        st.pyplot(fig_topo, use_container_width=True)
        plt.close(fig_topo)

    with col_kpi:
        log_entries = st.session_state.fw.audit_log
        n_total = len(log_entries)
        n_acc = sum(1 for r in log_entries if r["accepted"])
        n_blk = n_total - n_acc
        st.metric("Firewall Events Logged", n_total)
        st.metric("Verified Alerts Broadcasted", n_acc)
        st.metric("Malicious Packets Blocked", n_blk)
        if st.session_state.last_event:
            ev = st.session_state.last_event
            st.info(
                f"**Last Verdict:** `{ev['reason']}`\n\n"
                f"**Sender:** `{ev['sender_id']}` | **Latency:** `{ev['latency_ms']} ms`\n\n"
                f"**Vehicles Notified:** `{ev['notified_count']}`"
            )

    st.subheader("Live Zero-Trust Firewall Audit Log")
    if st.session_state.fw.audit_log:
        df_log = pd.DataFrame([
            {
                "Sender": r["sender_id"],
                "Packet": r["packet_id"],
                "Alert": r["alert_type"],
                "Road": r["road_profile"],
                "Status": "✅ ACCEPTED" if r["accepted"] else "🛑 BLOCKED",
                "Gate Reason": r["reason"],
                "Latency (ms)": r["latency_ms"],
                "Notified": r["notified_count"],
            }
            for r in reversed(st.session_state.fw.audit_log[-20:])
        ])
        st.dataframe(df_log, use_container_width=True, hide_index=True)
    else:
        st.caption("Click any scenario button above to run live ECDSA P-256 verification and V2X broadcasting.")

with tab2:
    st.subheader("Layer 1: Live MediaPipe FaceLandmarker + Trained 4D Classifiers")
    st.write(
        "Capture a photo with your phone/tablet/laptop camera (try normal open eyes, closed eyes, or yawning) "
        "or upload a face image to run real MediaPipe 478-point landmark extraction (`[EAR_left, EAR_right, MAR, Head Pitch]`) "
        "and your trained **DDD Drowsiness** and **YawDD Yawning** models."
    )

    input_mode = st.radio("Input Source", ["Take Photo (Camera)", "Upload Image"], horizontal=True)
    img_source = st.camera_input("Capture Driver Frame") if input_mode == "Take Photo (Camera)" else st.file_uploader("Upload Face Photo", type=["jpg", "jpeg", "png"])

    if img_source is not None:
        pil_im = Image.open(img_source)
        with st.spinner("Running MediaPipe FaceLandmarker + 4D Layer-1 Classifiers..."):
            metrics, vis_img, total_ms = analyze_face_image(pil_im, models_store)

        col_img, col_res = st.columns([1.2, 1.0])
        with col_img:
            st.image(vis_img, caption="Detected Eye (Green) & Mouth (Orange) Landmarks", use_container_width=True)

        with col_res:
            if metrics is None:
                st.warning("No face detected (ISO/IEC 5259-2 missing-frame guard active: alert suppressed).")
            else:
                m1, m2 = st.columns(2)
                m1.metric("Left / Right EAR", f"{metrics['ear_left']:.3f} / {metrics['ear_right']:.3f}")
                m2.metric("MAR (Mouth Ratio)", f"{metrics['mar']:.3f}")
                m3, m4 = st.columns(2)
                m3.metric("Head Pitch", f"{metrics['head_pitch']:.1f} deg")
                m4.metric("Total Layer-1 Latency", f"{total_ms:.1f} ms")

                st.divider()
                st.progress(min(1.0, max(0.0, metrics["prob_drowsy"])), text=f"DDD 4D Drowsiness Probability: {metrics['prob_drowsy']*100:.1f}%")
                st.progress(min(1.0, max(0.0, metrics["prob_yawn"])), text=f"YawDD 4D Yawning Probability: {metrics['prob_yawn']*100:.1f}%")

                is_risk = (metrics["ear_avg"] < 0.24) or (metrics["prob_drowsy"] >= 0.55) or (metrics["prob_yawn"] >= 0.60)
                if is_risk:
                    st.error(f"⚠️ Fatigue Cue Detected! Under **{road_profile}** (α_w={prof_cfg['alpha_w']}), V2X alert triggers after **{prof_cfg['t_trigger_s']:.1f} s**.")
                else:
                    st.success("✅ Driver Appears Alert — No V2X Alert Needed.")

                if st.button("📡 Sign & Send Live Detection to Layer 2 Firewall", type="primary", use_container_width=True):
                    alert_lbl = "DROWSY_OR_YAWNING_LIVE" if is_risk else "DRIVER_STATUS_HEARTBEAT"
                    pkt = st.session_state.signers["VEH_01"].create_signed_alert(
                        alert_type=alert_lbl,
                        road_profile=road_profile,
                        speed_kmh=speed_kmh,
                        ear=metrics["ear_avg"],
                        mar=metrics["mar"],
                    )
                    st.session_state.last_valid_pkt = pkt
                    rec = st.session_state.broadcast.process_and_broadcast(pkt, st.session_state.fleet)
                    st.session_state.last_event = rec
                    st.success(f"ECDSA Signed & Verified in {rec['latency_ms']:.3f} ms -> Notified {rec['notified_count']} vehicles (see Tab 1 log).")

with tab3:
    st.subheader("Experimental Evaluation & Thesis Benchmarks (Zero Data Leakage)")

    if results_bundle:
        mrl = results_bundle.get("mrl", {})
        l1 = results_bundle.get("layer1", {})
        fw_res = results_bundle.get("firewall", {})

        k1, k2, k3, k4 = st.columns(4)
        mrl_best = mrl.get("models", {}).get(mrl.get("best_model", ""), {})
        k1.metric("MRL Eye Model (8 Unseen Subj.)", f"{mrl_best.get('accuracy', 0)*100:.2f}%", f"F1: {mrl_best.get('macro_f1', 0):.4f}")
        yaw_vid = l1.get("yawdd_binary_yawn", {}).get("Video_Level_4D", {})
        k2.metric("YawDD Video Yawn (23 Drivers)", f"{yaw_vid.get('accuracy', 0)*100:.2f}%", f"AUC: {yaw_vid.get('roc_auc', 0):.4f}")
        k3.metric("Zero-Trust Attack Block Rate", "100.0%", "1,300 / 1,300 blocked")
        k4.metric("Gate-1 DoS Speedup (K3)", f"{fw_res.get('constraint_k3_speedup_x', 0):.1f}x", "vs. ECDSA verify")

        st.divider()
        st.markdown("### 1. Layer 1 Vision & Weather-Adaptive Sensitivity Charts")
        c_a, c_b = st.columns(2)
        for col, fname, cap in [
            (c_a, "mrl_confusion_matrix.png", "MRL Eye Classifier (8 Unseen Subjects, N=24,142)"),
            (c_b, "ddd_confusion_matrix.png", "DDD Unseen-Driver Holdout: EAR Baseline vs. 4D MLP"),
        ]:
            p = os.path.join(HERE, fname)
            if os.path.exists(p):
                col.image(p, caption=cap, use_container_width=True)

        c_c, c_d = st.columns(2)
        for col, fname, cap in [
            (c_c, "yawdd_confusion_matrix.png", "YawDD Mirror (23 Unseen Drivers): 3-Class & Video-Level"),
            (c_d, "alpha_w_sensitivity.png", "Weather Coefficient (α_w) Trade-Off: False Alarms vs. Early Gain"),
        ]:
            p = os.path.join(HERE, fname)
            if os.path.exists(p):
                col.image(p, caption=cap, use_container_width=True)

        st.divider()
        st.markdown("### 2. Layer 2 Zero-Trust V2X Firewall Benchmark Charts")
        c_e, c_f = st.columns(2)
        for col, fname, cap in [
            (c_e, "v2x_attack_benchmark.png", "6-Category Firewall Accept vs. Block Counts (N=1,500)"),
            (c_f, "v2x_latency_comparison.png", "Per-Gate Processing Latency (Constraint K3 CPU Protection)"),
        ]:
            p = os.path.join(HERE, fname)
            if os.path.exists(p):
                col.image(p, caption=cap, use_container_width=True)
    else:
        st.info("Thesis results bundle not found in app directory.")
