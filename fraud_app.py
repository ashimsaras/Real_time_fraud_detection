"""
================================================================
 Streamlit App — Real-Time Hindi Fraud Call Detector
 Run: streamlit run fraud_app.py
================================================================
"""

import os, json, time, tempfile, io, base64, threading, queue
import streamlit as st
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import joblib
import requests
import openai
from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase
import av

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Hindi Fraud Call Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
    .fraud-box   { background:#fee2e2; border-left:5px solid #ef4444;
                   padding:16px; border-radius:8px; margin:8px 0; }
    .genuine-box { background:#dcfce7; border-left:5px solid #22c55e;
                   padding:16px; border-radius:8px; margin:8px 0; }
    .layer-card  { background:#f8fafc; border:1px solid #e2e8f0;
                   padding:14px; border-radius:8px; margin:6px 0; }
    .signal-tag  { background:#fef3c7; color:#92400e; padding:3px 10px;
                   border-radius:12px; font-size:0.82em; margin:2px;
                   display:inline-block; }
    .metric-val  { font-size:1.8em; font-weight:700; }
    .stProgress > div > div { border-radius:6px; }

    /* Realtime tab styles */
    .rt-header { background: linear-gradient(135deg,#0f172a,#1e293b);
                 color:white; padding:20px 24px; border-radius:12px;
                 margin-bottom:16px; }
    .rt-live-badge { background:#ef4444; color:white; padding:4px 12px;
                     border-radius:20px; font-size:0.78em; font-weight:700;
                     letter-spacing:0.05em; display:inline-block;
                     animation: pulse-red 1.4s infinite; }
    @keyframes pulse-red {
        0%,100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.5); }
        50%      { box-shadow: 0 0 0 8px rgba(239,68,68,0); }
    }
    .transcript-box { background:#0f172a; color:#e2e8f0; font-family:monospace;
                      padding:16px; border-radius:8px; min-height:120px;
                      border:1px solid #334155; font-size:0.92em;
                      white-space:pre-wrap; overflow-y:auto; max-height:220px; }
    .chunk-row { border-bottom:1px solid #e2e8f0; padding:8px 0;
                 font-size:0.88em; }
    .score-pill-fraud   { background:#fee2e2; color:#dc2626; border-radius:12px;
                          padding:2px 10px; font-weight:700; font-size:0.85em; }
    .score-pill-genuine { background:#dcfce7; color:#16a34a; border-radius:12px;
                          padding:2px 10px; font-weight:700; font-size:0.85em; }
    .alert-banner { background:#fef2f2; border:2px solid #ef4444; border-radius:10px;
                    padding:14px 18px; animation: shake 0.4s ease; }
    @keyframes shake {
        0%,100% { transform:translateX(0); }
        25%      { transform:translateX(-6px); }
        75%      { transform:translateX(6px); }
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — API Keys & Config
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.image("https://img.icons8.com/color/96/security-checked.png", width=64)
    st.title("🔐 Configuration")

    st.subheader("API Keys")
    sarvam_key  = st.text_input("Sarvam AI API Key",
                                value=os.getenv("SARVAM_API_KEY", ""),
                                type="password",
                                placeholder="Enter Sarvam API key...")
    openai_key  = st.text_input("OpenAI API Key",
                                value=os.getenv("OPENAI_API_KEY", ""),
                                type="password",
                                placeholder="Enter OpenAI API key...")

    st.subheader("Model")
    model_path  = st.text_input("XGBoost Model Path",
                                value="model_output_v4/fraud_detector_v4.joblib")
    meta_path   = st.text_input("Model Meta Path",
                                value="model_output_v4/model_meta_v4.json")

    st.subheader("Fusion Weights")
    w_nlp       = st.slider("NLP (OpenAI)",      0.0, 1.0, 0.55, 0.05)
    w_acoustic  = st.slider("Acoustic (XGBoost)", 0.0, 1.0, 0.30, 0.05)
    w_sarvam    = st.slider("STT (Sarvam)",       0.0, 1.0, 0.15, 0.05)
    total_w     = w_nlp + w_acoustic + w_sarvam
    if abs(total_w - 1.0) > 0.01:
        st.warning(f"Weights sum to {total_w:.2f} — they will be normalized")

    threshold   = st.slider("Fraud Threshold", 0.3, 0.8, 0.50, 0.05)

    st.markdown("---")
    st.caption("**Sarvam AI** — Hindi STT (saarika:v2.5)\n\n**OpenAI** — GPT-4o-mini\n\n**XGBoost** — 103 acoustic features")

# ══════════════════════════════════════════════════════════════════════════════
# CORE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

SR = 16000

@st.cache_resource
def load_xgb_model(model_p, meta_p):
    if not os.path.exists(model_p):
        return None, None
    model = joblib.load(model_p)
    with open(meta_p, encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def extract_features(y, sr=SR):
    if len(y) < sr * 0.3:
        return None
    duration = librosa.get_duration(y=y, sr=sr)
    mfccs    = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    chroma   = librosa.feature.chroma_stft(y=y, sr=sr)
    try:
        f0  = librosa.yin(y, fmin=80, fmax=300, sr=sr)
        f0v = f0[f0 > 0]
        pitch_mean  = float(f0v.mean()) if f0v.size > 0 else 0.0
        pitch_std   = float(f0v.std())  if f0v.size > 0 else 0.0
        voiced_frac = len(f0v) / len(f0)
    except:
        pitch_mean = pitch_std = voiced_frac = 0.0
    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo = float(tempo)
    except:
        tempo = 0.0

    feat = {
        "duration_sec":   round(duration, 3),
        "rms_energy":     round(float(librosa.feature.rms(y=y).mean()), 6),
        "zcr":            round(float(librosa.feature.zero_crossing_rate(y).mean()), 6),
        "spec_centroid":  round(float(librosa.feature.spectral_centroid(y=y, sr=sr).mean()), 2),
        "spec_bandwidth": round(float(librosa.feature.spectral_bandwidth(y=y, sr=sr).mean()), 2),
        "spec_rolloff":   round(float(librosa.feature.spectral_rolloff(y=y, sr=sr).mean()), 2),
        "spec_flatness":  round(float(librosa.feature.spectral_flatness(y=y).mean()), 6),
        "pitch_mean_hz":  round(pitch_mean, 2),
        "pitch_std_hz":   round(pitch_std, 2),
        "voiced_ratio":   round(voiced_frac, 4),
        "tempo_bpm":      round(tempo, 2),
    }
    for i, v in enumerate(mfccs.mean(axis=1)):
        feat[f"mfcc_mean_{i+1}"] = round(float(v), 4)
    for i, v in enumerate(mfccs.std(axis=1)):
        feat[f"mfcc_std_{i+1}"]  = round(float(v), 4)
    for i, v in enumerate(chroma.mean(axis=1)):
        feat[f"chroma_{i+1}"]    = round(float(v), 4)
    return feat


def sarvam_stt(wav_bytes: bytes) -> dict:
    if not sarvam_key:
        return {"transcript": "", "confidence": 0.0, "error": True,
                "detail": "Sarvam API key not set"}
    try:
        resp = requests.post(
            "https://api.sarvam.ai/speech-to-text",
            headers={"api-subscription-key": sarvam_key},
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            data={"language_code": "hi-IN", "model": "saarika:v2.5"},
            timeout=30,
        )
        if resp.status_code == 200:
            r = resp.json()
            return {"transcript": r.get("transcript",""),
                    "confidence": r.get("confidence", 1.0), "error": False}
        return {"transcript": "", "confidence": 0.0, "error": True,
                "detail": f"HTTP {resp.status_code}: {resp.text[:200]}"}
    except Exception as e:
        return {"transcript": "", "confidence": 0.0, "error": True, "detail": str(e)}


FRAUD_PROMPT = """You are an expert fraud detection analyst for Hindi telephone scams in India.

Analyze the transcript and return ONLY valid JSON (no markdown):
{
  "is_fraud": true/false,
  "fraud_score": 0.0-1.0,
  "fraud_type": "type or null",
  "confidence": "HIGH/MEDIUM/LOW",
  "key_signals": ["signal1","signal2"],
  "urgency_detected": true/false,
  "credential_request": true/false,
  "impersonation_detected": true/false,
  "financial_demand": true/false,
  "reasoning": "brief English explanation"
}

Common fraud patterns: OTP/PIN requests, CBI/police impersonation, fake prizes, upfront fees, urgency threats, crypto/stock tips, AnyDesk requests, PM scheme scams."""


def openai_nlp(transcript: str) -> dict:
    if not openai_key:
        return {"fraud_score": 0.5, "is_fraud": False, "fraud_type": None,
                "confidence": "LOW", "key_signals": ["OpenAI key not set"],
                "urgency_detected": False, "credential_request": False,
                "impersonation_detected": False, "financial_demand": False,
                "reasoning": "OpenAI API key not configured", "error": True}
    if not transcript or len(transcript.strip()) < 5:
        return {"fraud_score": 0.3, "is_fraud": False, "fraud_type": None,
                "confidence": "LOW", "key_signals": ["No transcript"],
                "urgency_detected": False, "credential_request": False,
                "impersonation_detected": False, "financial_demand": False,
                "reasoning": "Empty transcript", "error": True}
    try:
        client = openai.OpenAI(api_key=openai_key)
        resp = client.chat.completions.create(
            model="gpt-4o-mini", temperature=0.1, max_tokens=400,
            messages=[
                {"role": "system", "content": FRAUD_PROMPT},
                {"role": "user",   "content": f"Transcript:\n{transcript}"},
            ],
        )
        raw = resp.choices[0].message.content.strip().replace("```json","").replace("```","")
        result = json.loads(raw)
        result["error"] = False
        return result
    except Exception as e:
        return {"fraud_score": 0.4, "is_fraud": False, "fraud_type": None,
                "confidence": "LOW", "key_signals": [str(e)[:80]],
                "urgency_detected": False, "credential_request": False,
                "impersonation_detected": False, "financial_demand": False,
                "reasoning": str(e), "error": True}


def fuse(acoustic_score, nlp_score, sarvam_score, wt_a, wt_n, wt_s):
    total = wt_a + wt_n + wt_s or 1.0
    wt_a, wt_n, wt_s = wt_a/total, wt_n/total, wt_s/total
    return float(np.clip(wt_a*acoustic_score + wt_n*nlp_score + wt_s*sarvam_score, 0, 1))


# ══════════════════════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════════════════════

st.title("🔍 Real-Time Hindi Fraud Call Detector")
st.caption("Multi-modal detection: Sarvam AI (STT) + OpenAI GPT-4o-mini (NLP) + XGBoost (Acoustics)")
st.markdown("---")

tab0, tab1, tab2, tab3 = st.tabs(["🎙 Live Voice", "📤 Upload & Analyze", "📊 Batch Analysis", "ℹ️ About"])

# ─── TAB 0: REAL-TIME VOICE CAPTURE ───────────────────────────
with tab0:
    st.markdown("""
    <div class="rt-header">
        <span class="rt-live-badge">● LIVE</span>
        <h2 style='margin:8px 0 4px;font-size:1.4em'>Real-Time Fraud Detection</h2>
        <p style='margin:0;opacity:0.7;font-size:0.9em'>
            Microphone → Sarvam AI (Hindi STT) → OpenAI GPT-4o-mini → Fraud Score
        </p>
    </div>
    """, unsafe_allow_html=True)

    if not sarvam_key:
        st.error("⚠️ Please enter your **Sarvam AI API Key** in the sidebar to use live detection.")
    if not openai_key:
        st.warning("⚠️ OpenAI API Key not set — NLP analysis will be skipped.")

    # Session state init
    for k, v in {
        "rt_chunks": [],          # list of {transcript, nlp, score, ts}
        "rt_transcript_full": "", # rolling full transcript
        "rt_running": False,
        "rt_audio_buffer": [],    # raw PCM frames
        "rt_chunk_count": 0,
        "rt_fraud_alerts": 0,
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ── Controls ─────────────────────────────────────────────
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1, 1, 2])
    with col_ctrl1:
        chunk_sec = st.selectbox("Chunk size (seconds)", [5, 8, 10, 15], index=1,
                                 help="How often audio is sent to Sarvam for transcription")
    with col_ctrl2:
        rt_threshold = st.number_input("Alert threshold", 0.3, 0.9,
                                       float(threshold), 0.05,
                                       help="Score above this triggers a fraud alert")
    with col_ctrl3:
        st.caption(" ")
        st.info(f"💡 Speak in **Hindi**. Audio is processed every **{chunk_sec}s** via Sarvam AI.")

    st.markdown("---")

    # ── WebRTC Audio Streamer ─────────────────────────────────
    SAMPLE_RATE_RT = 16000

    class FraudAudioProcessor(AudioProcessorBase):
        """Collects audio frames; analysis done in the Streamlit main thread via session state."""
        def __init__(self):
            self._buffer = []
            self._lock = threading.Lock()
            self._sample_rate = SAMPLE_RATE_RT

        def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
            pcm = frame.to_ndarray()
            # Flatten to mono float32
            if pcm.ndim > 1:
                pcm = pcm.mean(axis=0)
            pcm = pcm.astype(np.float32) / 32768.0
            with self._lock:
                self._buffer.extend(pcm.tolist())
            return frame

        def get_and_clear(self):
            with self._lock:
                data = list(self._buffer)
                self._buffer.clear()
            return np.array(data, dtype=np.float32)

    webrtc_ctx = webrtc_streamer(
        key="fraud-detector-live",
        mode=WebRtcMode.SENDONLY,
        audio_processor_factory=FraudAudioProcessor,
        media_stream_constraints={"audio": True, "video": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True,
    )

    st.markdown("---")

    # ── Live Dashboard Placeholders ───────────────────────────
    col_live1, col_live2 = st.columns([3, 2])

    with col_live1:
        st.markdown("#### 📝 Live Transcript")
        transcript_ph = st.empty()
        transcript_ph.markdown(
            '<div class="transcript-box">Waiting for audio…</div>',
            unsafe_allow_html=True
        )

    with col_live2:
        st.markdown("#### ⚡ Live Fraud Score")
        gauge_ph = st.empty()
        gauge_ph.progress(0.0)
        score_label_ph = st.empty()
        score_label_ph.markdown("**Score:** —")
        alert_ph = st.empty()

    st.markdown("#### 📋 Chunk History")
    history_ph = st.empty()

    # ── Processing Loop ───────────────────────────────────────
    if webrtc_ctx.state.playing:
        st.session_state.rt_running = True
        last_process_time = time.time()
        pending_pcm = []

        status_bar = st.empty()
        status_bar.info("🔴 Recording… Speak in Hindi. First analysis starts after first chunk.")

        while webrtc_ctx.state.playing:
            time.sleep(0.5)

            if webrtc_ctx.audio_processor:
                new_pcm = webrtc_ctx.audio_processor.get_and_clear()
                if len(new_pcm) > 0:
                    pending_pcm.extend(new_pcm.tolist())

            elapsed = time.time() - last_process_time
            if elapsed >= chunk_sec and len(pending_pcm) > SAMPLE_RATE_RT * 1:
                # -- have a chunk to process --
                chunk_audio = np.array(pending_pcm, dtype=np.float32)
                pending_pcm = []
                last_process_time = time.time()

                st.session_state.rt_chunk_count += 1
                chunk_idx = st.session_state.rt_chunk_count
                status_bar.info(f"⚙️ Processing chunk #{chunk_idx}…")

                # Convert to WAV bytes for Sarvam
                buf = io.BytesIO()
                sf.write(buf, chunk_audio, SAMPLE_RATE_RT, format="WAV", subtype="PCM_16")
                wav_bytes = buf.getvalue()

                # Sarvam STT
                stt_res = sarvam_stt(wav_bytes)
                chunk_transcript = stt_res.get("transcript", "").strip()

                # Accumulate full transcript
                if chunk_transcript:
                    st.session_state.rt_transcript_full += " " + chunk_transcript

                # NLP on rolling transcript (last 1000 chars for recency)
                rolling = st.session_state.rt_transcript_full[-1000:].strip()
                nlp_res = openai_nlp(rolling) if rolling and openai_key else {
                    "fraud_score": 0.3, "is_fraud": False, "key_signals": [],
                    "fraud_type": None, "confidence": "LOW",
                    "urgency_detected": False, "credential_request": False,
                    "impersonation_detected": False, "financial_demand": False,
                    "reasoning": "OpenAI key not configured", "error": True
                }

                chunk_score = float(nlp_res.get("fraud_score", 0.3))
                is_chunk_fraud = chunk_score >= rt_threshold

                if is_chunk_fraud:
                    st.session_state.rt_fraud_alerts += 1

                # Save chunk record
                st.session_state.rt_chunks.append({
                    "chunk": chunk_idx,
                    "ts": time.strftime("%H:%M:%S"),
                    "transcript": chunk_transcript or "(no speech detected)",
                    "score": chunk_score,
                    "fraud": is_chunk_fraud,
                    "signals": nlp_res.get("key_signals", []),
                    "fraud_type": nlp_res.get("fraud_type") or "—",
                })

                # ── Update UI ──
                # Transcript box
                display_text = st.session_state.rt_transcript_full.strip() or "Listening…"
                transcript_ph.markdown(
                    f'<div class="transcript-box">{display_text[-1200:]}</div>',
                    unsafe_allow_html=True
                )

                # Gauge
                gauge_ph.progress(min(chunk_score, 1.0))
                color = "#ef4444" if is_chunk_fraud else "#22c55e"
                verdict = "🚨 FRAUD" if is_chunk_fraud else "✅ GENUINE"
                score_label_ph.markdown(
                    f"**Score:** <span style='color:{color};font-size:1.4em;font-weight:700'>"
                    f"{chunk_score:.0%}</span> &nbsp; {verdict}",
                    unsafe_allow_html=True
                )

                # Alert banner
                if is_chunk_fraud:
                    signals_str = ", ".join(nlp_res.get("key_signals", [])[:3])
                    alert_ph.markdown(f"""
                    <div class="alert-banner">
                        <b>🚨 FRAUD ALERT — Chunk #{chunk_idx}</b><br>
                        Type: <b>{nlp_res.get('fraud_type') or 'Unknown'}</b><br>
                        Signals: {signals_str or '—'}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    alert_ph.empty()

                # Chunk history table
                chunks = st.session_state.rt_chunks
                rows_html = "".join([
                    f"""<div class="chunk-row">
                        <b>#{c['chunk']}</b> [{c['ts']}] &nbsp;
                        <span class="{'score-pill-fraud' if c['fraud'] else 'score-pill-genuine'}">
                            {c['score']:.0%}
                        </span> &nbsp;
                        <i>{c['transcript'][:80]}{'…' if len(c['transcript'])>80 else ''}</i>
                    </div>"""
                    for c in reversed(chunks[-10:])
                ])
                history_ph.markdown(
                    f'<div style="max-height:280px;overflow-y:auto">{rows_html}</div>',
                    unsafe_allow_html=True
                )

                status_bar.info(
                    f"🔴 Recording… Chunks: {chunk_idx} | "
                    f"Fraud alerts: {st.session_state.rt_fraud_alerts}"
                )

        # Session ended
        status_bar.success("⏹ Recording stopped.")
        if st.session_state.rt_chunks:
            scores = [c["score"] for c in st.session_state.rt_chunks]
            avg_score = np.mean(scores)
            peak_score = max(scores)
            st.markdown("### 📊 Session Summary")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Total Chunks", len(st.session_state.rt_chunks))
            s2.metric("Fraud Alerts", st.session_state.rt_fraud_alerts)
            s3.metric("Avg Score", f"{avg_score:.0%}")
            s4.metric("Peak Score", f"{peak_score:.0%}")

            verdict_final = "🚨 FRAUD CALL" if st.session_state.rt_fraud_alerts > 0 else "✅ GENUINE CALL"
            box_cls = "fraud-box" if st.session_state.rt_fraud_alerts > 0 else "genuine-box"
            st.markdown(
                f'<div class="{box_cls}"><h2>{verdict_final}</h2>'
                f'<p>Based on {len(st.session_state.rt_chunks)} chunks analyzed during this call.</p></div>',
                unsafe_allow_html=True
            )

        if st.button("🔄 Reset Session"):
            for k in ["rt_chunks", "rt_audio_buffer"]:
                st.session_state[k] = []
            for k in ["rt_transcript_full"]:
                st.session_state[k] = ""
            for k in ["rt_running", "rt_chunk_count", "rt_fraud_alerts"]:
                st.session_state[k] = 0 if k != "rt_running" else False
            st.rerun()

    elif not webrtc_ctx.state.playing and not st.session_state.rt_running:
        st.markdown("""
        <div style='text-align:center;padding:40px;color:#64748b'>
            <div style='font-size:3em;margin-bottom:12px'>🎙️</div>
            <h3>Click <b>START</b> above to begin live recording</h3>
            <p>Your browser will ask for microphone permission.</p>
            <p>Speak in Hindi — audio is chunked and analyzed every few seconds.</p>
        </div>
        """, unsafe_allow_html=True)


# ─── TAB 1: Upload & Analyze ───────────────────────────────────
with tab1:
    uploaded = st.file_uploader(
        "Upload a call recording (WAV or MP3)",
        type=["wav", "mp3"],
        help="Upload any Hindi call audio. The system will transcribe, analyze, and classify it."
    )

    if uploaded:
        wav_bytes = uploaded.read()
        st.audio(wav_bytes, format="audio/wav")

        # Load audio
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav_bytes)
            tmp_path = tmp.name
        y, _ = librosa.load(tmp_path, sr=SR, mono=True)

        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            analyze_btn = st.button("🚀 Analyze Call", type="primary", use_container_width=True)
        with col_info:
            dur = librosa.get_duration(y=y, sr=SR)
            st.info(f"📁 {uploaded.name} | ⏱ {dur:.1f}s | 🎵 {SR//1000}kHz mono")

        if analyze_btn:
            t_start = time.time()
            progress = st.progress(0, text="Starting analysis...")

            # Layer 1: Sarvam STT
            progress.progress(10, "🎙 Sarvam AI — Transcribing Hindi audio...")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
                sf.write(wf.name, y, SR, subtype="PCM_16")
                with open(wf.name, "rb") as rf:
                    sarvam_wav_bytes = rf.read()
            sarvam_res = sarvam_stt(sarvam_wav_bytes)
            transcript = sarvam_res.get("transcript", "")

            # Layer 2: OpenAI NLP
            progress.progress(40, "🤖 OpenAI GPT-4o-mini — Analyzing fraud intent...")
            nlp_res = openai_nlp(transcript)

            # Layer 3: XGBoost
            progress.progress(70, "📊 XGBoost — Extracting acoustic features...")
            model, meta = load_xgb_model(model_path, meta_path)
            feats = extract_features(y)
            if model and meta and feats:
                X = np.array([[feats.get(c, 0.0) for c in meta["feature_cols"]]])
                acoustic_score = float(model.predict_proba(X)[0][1])
            else:
                acoustic_score = 0.5

            # Layer 4: Fusion
            progress.progress(90, "⚡ Computing fusion score...")
            sarvam_signal = 1.0 - sarvam_res.get("confidence", 0.5)
            fused_score = fuse(acoustic_score, nlp_res.get("fraud_score", 0.5),
                               sarvam_signal, w_acoustic, w_nlp, w_sarvam)
            is_fraud = fused_score >= threshold
            risk = "HIGH" if fused_score >= 0.75 else "MEDIUM" if fused_score >= 0.50 else "LOW"

            progress.progress(100, "✅ Analysis complete!")
            time.sleep(0.3)
            progress.empty()

            elapsed = round(time.time() - t_start, 2)

            # ── VERDICT BANNER ─────────────────────────────────
            st.markdown("### 🎯 Detection Result")
            if is_fraud:
                st.markdown(f"""<div class="fraud-box">
                    <h2 style='color:#dc2626;margin:0'>🚨 FRAUD DETECTED</h2>
                    <p style='margin:4px 0'>Risk Level: <b>{risk}</b> &nbsp;|&nbsp;
                    Confidence Score: <b>{fused_score:.2%}</b> &nbsp;|&nbsp;
                    Analyzed in <b>{elapsed}s</b></p>
                    {'<p style="margin:4px 0">Fraud Type: <b>' + str(nlp_res.get("fraud_type","Unknown")) + '</b></p>' if nlp_res.get("fraud_type") else ''}
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="genuine-box">
                    <h2 style='color:#16a34a;margin:0'>✅ GENUINE CALL</h2>
                    <p style='margin:4px 0'>Risk Level: <b>{risk}</b> &nbsp;|&nbsp;
                    Score: <b>{fused_score:.2%}</b> &nbsp;|&nbsp;
                    Analyzed in <b>{elapsed}s</b></p>
                </div>""", unsafe_allow_html=True)

            # ── LAYER BREAKDOWN ────────────────────────────────
            st.markdown("### 📊 Layer Analysis")
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown('<div class="layer-card">', unsafe_allow_html=True)
                st.markdown("**🎙 L1 — Sarvam AI (STT)**")
                if sarvam_res.get("error"):
                    st.error(f"Error: {sarvam_res.get('detail','')[:100]}")
                else:
                    st.metric("STT Confidence", f"{sarvam_res['confidence']:.0%}")
                    st.caption(f"Transcript ({len(transcript)} chars):")
                    st.info(transcript[:300] + ("..." if len(transcript)>300 else "") or "—")
                st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                st.markdown('<div class="layer-card">', unsafe_allow_html=True)
                st.markdown("**🤖 L2 — OpenAI GPT NLP**")
                if nlp_res.get("error"):
                    st.warning(f"Error: {nlp_res.get('reasoning','')[:100]}")
                else:
                    nlp_col = "inverse" if nlp_res.get("is_fraud") else "normal"
                    st.metric("NLP Fraud Score",
                              f"{nlp_res.get('fraud_score',0):.0%}",
                              delta=nlp_res.get("confidence","—"))
                    st.progress(float(nlp_res.get("fraud_score", 0)))
                    st.caption("Key signals detected:")
                    signals_html = " ".join(
                        f'<span class="signal-tag">{s}</span>'
                        for s in nlp_res.get("key_signals", [])[:5]
                    )
                    st.markdown(signals_html or "—", unsafe_allow_html=True)
                    st.caption(f"Reasoning: {nlp_res.get('reasoning','')[:150]}")
                st.markdown('</div>', unsafe_allow_html=True)

            with col3:
                st.markdown('<div class="layer-card">', unsafe_allow_html=True)
                st.markdown("**📊 L3 — XGBoost (Acoustic)**")
                st.metric("Acoustic Score", f"{acoustic_score:.0%}")
                st.progress(float(acoustic_score))
                if feats:
                    st.caption("Audio features:")
                    st.write({
                        "Pitch (Hz)"    : feats.get("pitch_mean_hz"),
                        "Duration (s)"  : feats.get("duration_sec"),
                        "Voiced ratio"  : f"{feats.get('voiced_ratio',0):.0%}",
                        "Tempo (BPM)"   : feats.get("tempo_bpm"),
                    })
                st.markdown('</div>', unsafe_allow_html=True)

            # ── FUSION GAUGE ───────────────────────────────────
            st.markdown("### ⚡ Fusion Score")
            score_col = "🔴" if is_fraud else "🟡" if risk == "MEDIUM" else "🟢"
            st.markdown(f"{score_col} **{fused_score:.2%}** (threshold: {threshold:.0%})")
            st.progress(fused_score)

            # ── FRAUD INDICATORS TABLE ─────────────────────────
            if not nlp_res.get("error"):
                st.markdown("### 🚩 Fraud Indicators")
                indicators = {
                    "Urgency / Threat Detected"    : nlp_res.get("urgency_detected", False),
                    "Credential Request (OTP/PIN)"  : nlp_res.get("credential_request", False),
                    "Authority Impersonation"       : nlp_res.get("impersonation_detected", False),
                    "Financial Demand"              : nlp_res.get("financial_demand", False),
                }
                ind_df = pd.DataFrame({
                    "Indicator": list(indicators.keys()),
                    "Detected" : ["✅ YES" if v else "❌ No" for v in indicators.values()]
                })
                st.table(ind_df.set_index("Indicator"))

            # ── SCORE BREAKDOWN CHART ──────────────────────────
            st.markdown("### 📈 Score Breakdown")
            chart_data = pd.DataFrame({
                "Layer"  : ["NLP (OpenAI)", "Acoustic (XGBoost)", "STT Signal"],
                "Score"  : [nlp_res.get("fraud_score",0.5), acoustic_score, sarvam_signal],
                "Weight" : [w_nlp, w_acoustic, w_sarvam],
            })
            st.bar_chart(chart_data.set_index("Layer")["Score"])

            # ── CLEAN UP ───────────────────────────────────────
            os.remove(tmp_path)


# ─── TAB 2: Batch Analysis ─────────────────────────────────────
with tab2:
    st.subheader("Batch File Analysis")
    st.info("Upload multiple WAV files for batch fraud screening.")
    batch_files = st.file_uploader(
        "Upload multiple call recordings",
        type=["wav", "mp3"],
        accept_multiple_files=True,
    )

    if batch_files and st.button("🔄 Run Batch Analysis", type="primary"):
        results = []
        prog = st.progress(0)
        status = st.empty()

        for i, f in enumerate(batch_files):
            status.text(f"Analyzing {f.name} ({i+1}/{len(batch_files)})...")
            wav_bytes = f.read()

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(wav_bytes)
                tmp_path = tmp.name

            try:
                y, _ = librosa.load(tmp_path, sr=SR, mono=True)

                # STT
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
                    sf.write(wf.name, y, SR, subtype="PCM_16")
                    with open(wf.name, "rb") as rf:
                        sarvam_res = sarvam_stt(rf.read())

                # NLP
                nlp_res = openai_nlp(sarvam_res.get("transcript", ""))

                # Acoustic
                model, meta = load_xgb_model(model_path, meta_path)
                feats = extract_features(y)
                acoustic_score = 0.5
                if model and meta and feats:
                    X = np.array([[feats.get(c, 0.0) for c in meta["feature_cols"]]])
                    acoustic_score = float(model.predict_proba(X)[0][1])

                sarvam_signal = 1.0 - sarvam_res.get("confidence", 0.5)
                fused = fuse(acoustic_score, nlp_res.get("fraud_score", 0.5),
                             sarvam_signal, w_acoustic, w_nlp, w_sarvam)

                results.append({
                    "File"       : f.name,
                    "Verdict"    : "🚨 FRAUD" if fused >= threshold else "✅ GENUINE",
                    "Score"      : f"{fused:.2%}",
                    "Risk"       : "HIGH" if fused>=0.75 else "MEDIUM" if fused>=0.5 else "LOW",
                    "Fraud Type" : nlp_res.get("fraud_type") or "—",
                    "Transcript" : sarvam_res.get("transcript","")[:80] + "...",
                })
                os.remove(tmp_path)
            except Exception as e:
                results.append({"File": f.name, "Verdict": "⚠ ERROR",
                                 "Score": "—", "Risk": "—", "Fraud Type": str(e)[:50],
                                 "Transcript": "—"})

            prog.progress((i+1)/len(batch_files))

        status.empty()
        prog.empty()

        df = pd.DataFrame(results)
        fraud_ct = df["Verdict"].str.contains("FRAUD").sum()
        st.success(f"✅ Batch complete: **{fraud_ct}/{len(batch_files)}** fraud calls detected")
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False)
        st.download_button("⬇ Download Results CSV", csv, "fraud_batch_results.csv", "text/csv")


# ─── TAB 3: About ──────────────────────────────────────────────
with tab3:
    st.subheader("System Architecture")
    st.markdown("""
    ### Multi-Modal Fraud Detection Pipeline

    ```
    ┌─────────────────────────────────────────────────────────┐
    │  INPUT MODES                                             │
    │  🎙 Live Voice (WebRTC) ──► chunked PCM → Sarvam STT    │
    │  📤 Upload WAV/MP3      ──► librosa load → Sarvam STT   │
    └───────────────────┬─────────────────────────────────────┘
                        │
          ┌─────────────▼──────────────┐
          │ Layer 1: Sarvam AI          │  Hindi STT (saarika:v2.5)
          │ → Transcript                │
          └─────────────┬──────────────┘
          ┌─────────────▼──────────────┐
          │ Layer 2: OpenAI GPT-4o-mini │  NLP Fraud Intent
          │ → Fraud Score (0–1)         │
          └─────────────┬──────────────┘
          ┌─────────────▼──────────────┐
          │ Layer 3: XGBoost Classifier │  103 Acoustic Features
          │ → Fraud Score (0–1)         │  (upload mode only)
          └─────────────┬──────────────┘
          ┌─────────────▼──────────────┐
          │ Layer 4: Weighted Fusion    │  Final verdict
          │ 0.55×NLP + 0.30×Acoustic   │
          │ + 0.15×STT signal           │
          └────────────────────────────┘
    ```

    ### Live Voice Mode
    | Feature | Detail |
    |---|---|
    | Capture | WebRTC via `streamlit-webrtc` |
    | STT | Sarvam AI `saarika:v2.5` (Hindi) |
    | Chunk interval | 5 / 8 / 10 / 15 seconds (configurable) |
    | Analysis | Rolling transcript → GPT-4o-mini NLP |
    | Latency | ~2–4s per chunk (network dependent) |

    ### Dataset
    | Category | Scripts | Augmented Samples |
    |---|---|---|
    | Fraud (F001-F125) | 100 | ~500 |
    | Genuine (G001-G075) | 75 | ~375 |
    | **Total** | **175** | **~875** |

    ### Fraud Categories Covered
    OTP · KYC · Loan · Lottery · UPI · SIM Swap · Job · Insurance · Investment ·
    Credit Card · Digital Arrest · Gas Subsidy · Crypto · Trading Tips · CIBIL ·
    Pension · Remote Desktop · Police Impersonation · Visa Scam · Crypto Airdrop ·
    and 80+ more types

    ### Performance (v4 model, 250 samples)
    - **CV F1**: 0.84 ± 0.08
    - **CV AUC-ROC**: 0.90 ± 0.07
    - **Test Accuracy**: 96%
    - **Test AUC-ROC**: 0.9952

    ### Installation
    ```bash
    pip install streamlit streamlit-webrtc librosa soundfile openai requests joblib av
    streamlit run fraud_app.py
    ```
    """)
