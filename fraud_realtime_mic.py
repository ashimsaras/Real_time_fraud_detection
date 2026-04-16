"""
================================================================
 Hindi Fraud Call Detector — Real-Time Mic + Upload
 Run:  streamlit run fraud_realtime_mic.py

 KEY FIX: Audio accumulated at native 48kHz, resampled ONCE
 at analysis time — identical approach to the working test script.
 Per-frame resampling caused corrupted audio sent to Sarvam.
================================================================
"""
import os, io, json, time, tempfile, queue
import numpy as np
import pandas as pd
import streamlit as st
import librosa
import soundfile as sf
import joblib
import requests
import openai
import av

from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

st.set_page_config(page_title="Hindi Fraud Detector", page_icon="🎙",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
  .fraud-banner   { background:#fee2e2; border-left:6px solid #dc2626;
                    padding:18px 22px; border-radius:10px; margin:10px 0; }
  .genuine-banner { background:#dcfce7; border-left:6px solid #16a34a;
                    padding:18px 22px; border-radius:10px; margin:10px 0; }
  .idle-banner    { background:#f1f5f9; border-left:6px solid #94a3b8;
                    padding:16px 22px; border-radius:10px; margin:10px 0; }
  .layer-card     { background:#f8fafc; border:1px solid #e2e8f0;
                    padding:14px; border-radius:8px; margin:4px 0; }
  .signal-tag     { background:#fef3c7; color:#92400e; padding:2px 8px;
                    border-radius:10px; font-size:0.8em; margin:2px;
                    display:inline-block; }
</style>
""", unsafe_allow_html=True)

SR = 16000   # target sample rate for analysis

# ══════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════
_DEFAULTS = {
    "sarvam_key"    : os.getenv("SARVAM_API_KEY", ""),
    "openai_key"    : os.getenv("OPENAI_API_KEY", ""),
    "model_path"    : "model_output_v4/fraud_detector_v4.joblib",
    "meta_path"     : "model_output_v4/model_meta_v4.json",
    "window_sec"    : 10,
    "overlap_sec"   : 2,
    "w_nlp"         : 0.55,
    "w_acoustic"    : 0.30,
    "w_sarvam"      : 0.15,
    "threshold"     : 0.50,
    "rms_threshold" : 0.001,
    # Accumulate raw PCM at native WebRTC rate (48kHz)
    # Resample once at analysis time — avoids per-frame boundary artifacts
    "raw_frames"    : [],      # list of np.float32 arrays at native_sr
    "native_sr"     : None,    # detected from first valid frame
    "last_result"   : None,
    "history"       : [],
    "total_analyzed": 0,
    "fraud_count"   : 0,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/color/96/security-checked.png", width=52)
    st.title("🔐 Config")

    st.subheader("API Keys")
    st.text_input("Sarvam AI Key", key="sarvam_key", type="password",
                  placeholder="API-Subscription-Key…")
    st.text_input("OpenAI Key",    key="openai_key", type="password",
                  placeholder="sk-proj-…")
    c1, c2 = st.columns(2)
    c1.markdown("Sarvam: " + ("✅" if st.session_state.sarvam_key else "❌"))
    c2.markdown("OpenAI: " + ("✅" if st.session_state.openai_key else "❌"))

    st.subheader("Model")
    st.text_input("Model path", key="model_path")
    st.text_input("Meta path",  key="meta_path")

    st.subheader("🎙 Mic Settings")
    st.slider("Window (s)",  5, 30, key="window_sec")
    st.slider("Overlap (s)", 0,  5, key="overlap_sec")
    st.slider("Min RMS (silence gate)", 0.0001, 0.01, step=0.0001,
              format="%.4f", key="rms_threshold",
              help="Mic audio is typically RMS 0.001–0.05. Lower this if getting 'silent' warnings.")

    st.subheader("Fusion Weights")
    st.slider("NLP weight",      0.0, 1.0, step=0.05, key="w_nlp")
    st.slider("Acoustic weight", 0.0, 1.0, step=0.05, key="w_acoustic")
    st.slider("STT weight",      0.0, 1.0, step=0.05, key="w_sarvam")
    st.slider("Fraud threshold", 0.3, 0.8, step=0.05, key="threshold")
    st.markdown("---")
    st.caption("saarika:v2.5 · GPT-4o-mini · XGBoost v4")

# ══════════════════════════════════════════════════════════════
# AUDIO DRAIN — accumulate at native rate, skip invalid frames
# ══════════════════════════════════════════════════════════════
def drain_audio_receiver(audio_receiver):
    """
    Pull frames from WebRTC receiver.
    Stores raw PCM at native sample rate (usually 48kHz).
    Returns number of new samples added.
    Invalid frames (sample_rate <= 0) are silently skipped.
    """
    if audio_receiver is None:
        return 0
    added = 0
    while True:
        try:
            frames = audio_receiver.get_frames(block=False)
            for frame in frames:
                native_sr = frame.sample_rate
                if not native_sr or native_sr <= 0:
                    continue   # skip uninitialised frames

                pcm = frame.to_ndarray()
                if pcm.ndim > 1:
                    pcm = pcm.mean(axis=0)
                pcm = pcm.astype(np.float32)
                if frame.format.name in ("s16", "s16p"):
                    pcm /= 32768.0

                st.session_state.raw_frames.append(pcm)
                # Record the native SR from the first valid frame
                if st.session_state.native_sr is None:
                    st.session_state.native_sr = native_sr
                added += len(pcm)
        except Exception:
            break
    return added

def get_buffer_as_16k() -> np.ndarray:
    """
    Concatenate all accumulated native-rate frames and resample to 16kHz
    in ONE pass — same as the working test script approach.
    """
    if not st.session_state.raw_frames:
        return np.array([], dtype=np.float32)
    audio_native = np.concatenate(st.session_state.raw_frames)
    native_sr = st.session_state.native_sr or 48000
    if native_sr == SR:
        return audio_native
    return librosa.resample(audio_native, orig_sr=native_sr, target_sr=SR)

def buf_duration_sec() -> float:
    """Current buffer length in seconds (native rate)."""
    if not st.session_state.raw_frames:
        return 0.0
    total = sum(len(f) for f in st.session_state.raw_frames)
    return total / (st.session_state.native_sr or 48000)

def pop_buffer_for_analysis():
    """
    Take the current buffer for analysis, keep overlap at native rate,
    return 16kHz audio array. Identical to test script's full-buffer approach.
    """
    native_sr = st.session_state.native_sr or 48000
    overlap_samples = int(st.session_state.overlap_sec * native_sr)
    audio_native = np.concatenate(st.session_state.raw_frames)
    # Keep overlap
    if overlap_samples > 0:
        keep = audio_native[-overlap_samples:]
        st.session_state.raw_frames = [keep]
    else:
        st.session_state.raw_frames = []
    # Resample once
    if native_sr == SR:
        return audio_native
    return librosa.resample(audio_native, orig_sr=native_sr, target_sr=SR)

# ══════════════════════════════════════════════════════════════
# ML FUNCTIONS  (identical to working fraud_app.py)
# ══════════════════════════════════════════════════════════════
@st.cache_resource
def load_xgb_model(mp, mtp):
    if not os.path.exists(mp):
        return None, None
    m = joblib.load(mp)
    with open(mtp, encoding="utf-8") as f:
        meta = json.load(f)
    return m, meta

def extract_features(y, sr=SR):
    if len(y) < sr * 0.3:
        return None
    duration = librosa.get_duration(y=y, sr=sr)
    mfccs  = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    try:
        f0  = librosa.yin(y, fmin=80, fmax=300, sr=sr)
        f0v = f0[f0 > 0]
        pitch_mean  = float(f0v.mean()) if f0v.size > 0 else 0.0
        pitch_std   = float(f0v.std())  if f0v.size > 0 else 0.0
        voiced_frac = len(f0v) / len(f0)
    except Exception:
        pitch_mean = pitch_std = voiced_frac = 0.0
    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo = float(tempo)
    except Exception:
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
    """Exact same call as the working test script / fraud_app.py."""
    key = st.session_state.sarvam_key
    if not key:
        return {"transcript": "", "confidence": 0.5, "error": True,
                "detail": "Sarvam API key not set"}
    try:
        resp = requests.post(
            "https://api.sarvam.ai/speech-to-text",
            headers={"api-subscription-key": key},        # lowercase — matches test script
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            data={"language_code": "hi-IN", "model": "saarika:v2.5"},
            timeout=30,
        )
        if resp.status_code == 200:
            r = resp.json()
            return {
                "transcript": r.get("transcript", ""),
                "confidence": float(r.get("confidence", 1.0)),
                "error"     : False,
                "raw_resp"  : {k: v for k, v in r.items() if k != "transcript"},
            }
        return {"transcript": "", "confidence": 0.5, "error": True,
                "detail": f"HTTP {resp.status_code}: {resp.text[:300]}"}
    except Exception as e:
        return {"transcript": "", "confidence": 0.5, "error": True,
                "detail": str(e)[:200]}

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
Patterns: OTP/PIN requests, CBI/police impersonation, fake prizes, upfront fees,
urgency threats, crypto/stock tips, AnyDesk requests, PM scheme scams."""

def openai_nlp(transcript: str) -> dict:
    key = st.session_state.openai_key
    if not key:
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
                "reasoning": "Empty or very short transcript", "error": False}
    try:
        client = openai.OpenAI(api_key=key)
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
    return float(np.clip((wt_a*acoustic_score + wt_n*nlp_score + wt_s*sarvam_score)/total, 0, 1))

def run_analysis(y: np.ndarray) -> dict:
    """Full 4-layer analysis on a 16kHz float32 numpy array."""
    result = {
        "timestamp"   : time.strftime("%H:%M:%S"),
        "duration_sec": round(len(y) / SR, 1),
        "rms"         : float(np.sqrt(np.mean(y**2))),
    }
    # Write WAV via temp file — identical to test script approach
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
        sf.write(wf.name, y, SR, subtype="PCM_16")
        with open(wf.name, "rb") as rf:
            wav_bytes = rf.read()
    os.remove(wf.name)

    stt = sarvam_stt(wav_bytes)
    result["stt"] = stt

    nlp = openai_nlp(stt.get("transcript", ""))
    result["nlp"] = nlp

    feats = extract_features(y)
    acoustic_score = 0.5
    model, meta = load_xgb_model(st.session_state.model_path, st.session_state.meta_path)
    if model and meta and feats:
        try:
            X = np.array([[feats.get(c, 0.0) for c in meta["feature_cols"]]])
            acoustic_score = float(model.predict_proba(X)[0][1])
        except Exception:
            pass
    result["acoustic_score"] = acoustic_score
    result["feats"] = feats

    stt_signal = 1.0 - float(stt.get("confidence", 0.5))
    fused = fuse(acoustic_score, float(nlp.get("fraud_score", 0.5)),
                 stt_signal,
                 st.session_state.w_acoustic,
                 st.session_state.w_nlp,
                 st.session_state.w_sarvam)
    result["fused_score"] = fused
    result["stt_signal"]  = stt_signal
    result["is_fraud"]    = fused >= st.session_state.threshold
    result["risk"]        = "HIGH" if fused >= 0.75 else "MEDIUM" if fused >= 0.50 else "LOW"
    return result

# ══════════════════════════════════════════════════════════════
# RESULT DISPLAY
# ══════════════════════════════════════════════════════════════
def show_result(result: dict):
    thresh = st.session_state.threshold
    fused  = result["fused_score"]

    if result["is_fraud"]:
        st.markdown(f"""<div class="fraud-banner">
            <h2 style='color:#dc2626;margin:0'>🚨 FRAUD DETECTED</h2>
            <p style='margin:6px 0 0'>Risk: <b>{result['risk']}</b> &nbsp;|&nbsp;
            Score: <b>{fused:.1%}</b> &nbsp;|&nbsp;
            Duration: <b>{result['duration_sec']}s</b> &nbsp;|&nbsp;
            At: <b>{result['timestamp']}</b></p>
            {'<p style="margin:4px 0">Type: <b>' + str(result["nlp"].get("fraud_type","—")) + '</b></p>' if result["nlp"].get("fraud_type") else ''}
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""<div class="genuine-banner">
            <h2 style='color:#16a34a;margin:0'>✅ GENUINE / SAFE</h2>
            <p style='margin:6px 0 0'>Risk: <b>{result['risk']}</b> &nbsp;|&nbsp;
            Score: <b>{fused:.1%}</b> &nbsp;|&nbsp;
            Duration: <b>{result['duration_sec']}s</b> &nbsp;|&nbsp;
            At: <b>{result['timestamp']}</b></p>
        </div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown('<div class="layer-card">', unsafe_allow_html=True)
        st.markdown("**🎙 L1 — Sarvam AI (STT)**")
        stt = result["stt"]
        if stt.get("error"):
            st.error(stt.get("detail", "STT error"))
        else:
            conf = float(stt.get("confidence", 1.0))
            st.metric("STT Confidence", f"{conf:.0%}")
            t = stt.get("transcript", "")
            st.caption(f"Transcript ({len(t)} chars):")
            st.info(t[:300] + ("…" if len(t) > 300 else "") or "— (no speech detected)")
            with st.expander("API debug"):
                st.json({"raw_resp"  : stt.get("raw_resp", {}),
                         "audio_rms" : round(result.get("rms", 0), 5),
                         "native_sr" : st.session_state.native_sr})
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="layer-card">', unsafe_allow_html=True)
        st.markdown("**🤖 L2 — GPT-4o-mini (NLP)**")
        nlp = result["nlp"]
        nlp_score = float(nlp.get("fraud_score", 0.0))
        st.metric("NLP Fraud Score", f"{nlp_score:.0%}")
        st.progress(nlp_score)
        sigs = nlp.get("key_signals", [])[:5]
        if sigs:
            st.markdown(" ".join(f'<span class="signal-tag">{s}</span>'
                                 for s in sigs), unsafe_allow_html=True)
        st.caption(nlp.get("reasoning", "")[:200])
        for label, key in [("Urgency","urgency_detected"),
                            ("OTP/Credential","credential_request"),
                            ("Impersonation","impersonation_detected"),
                            ("Financial Ask","financial_demand")]:
            st.write(f"{'🔴' if nlp.get(key) else '⚪'} {label}")
        st.markdown('</div>', unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="layer-card">', unsafe_allow_html=True)
        st.markdown("**📊 L3 — XGBoost (Acoustic)**")
        acs = float(result.get("acoustic_score", 0.5))
        st.metric("Acoustic Score", f"{acs:.0%}")
        st.progress(acs)
        feats = result.get("feats") or {}
        if feats:
            st.write({
                "Pitch (Hz)":   f"{feats.get('pitch_mean_hz', 0):.0f}",
                "Duration (s)": f"{feats.get('duration_sec', 0):.1f}",
                "Voiced %":     f"{feats.get('voiced_ratio', 0):.0%}",
                "Tempo (BPM)":  f"{feats.get('tempo_bpm', 0):.0f}",
            })
        st.markdown('</div>', unsafe_allow_html=True)

    cg, cb = st.columns(2)
    with cg:
        emoji = "🔴" if fused >= thresh else "🟡" if fused >= 0.4 else "🟢"
        st.markdown(f"#### {emoji} Fusion Score: {fused:.1%}")
        st.progress(fused)
        st.caption(f"Threshold: {thresh:.0%}  |  Risk: {result['risk']}")
    with cb:
        # All values explicitly cast to float — no None crash possible
        st.bar_chart(pd.DataFrame(
            {"Score": [
                float(result["nlp"].get("fraud_score", 0.5)),
                float(result.get("acoustic_score", 0.5)),
                float(result.get("stt_signal", 0.5)),
            ]},
            index=["NLP", "Acoustic", "STT Signal"]
        ))

# ══════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════
st.title("🎙 Real-Time Hindi Fraud Call Detector")
st.caption("Live Mic or Upload → Sarvam STT → GPT-4o-mini → XGBoost → Fusion")

if not st.session_state.sarvam_key or not st.session_state.openai_key:
    missing = [n for k, n in [("sarvam_key","Sarvam"), ("openai_key","OpenAI")]
               if not st.session_state[k]]
    st.warning(f"⚠️ Missing API key(s): {', '.join(missing)} — enter in sidebar")

tab_live, tab_upload, tab_history = st.tabs(["🎙 Live Mic", "📤 Upload File", "📋 History"])

# ══════════════════════════════════════════════════════════════
# TAB 1 – LIVE MIC
# ══════════════════════════════════════════════════════════════
with tab_live:
    st.subheader("🔴 Live Microphone Detection")
    st.info(
        f"Click **START** → allow mic → speak Hindi. "
        f"Buffers **{st.session_state.window_sec}s** then auto-analyzes. "
        f"Click **Analyze Now** anytime."
    )

    ctx = webrtc_streamer(
        key="fraud-mic",
        mode=WebRtcMode.SENDONLY,
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        ),
        media_stream_constraints={"audio": True, "video": False},
        audio_receiver_size=200,
        async_processing=True,
    )

    # Drain WebRTC frames into native-rate buffer
    if ctx.state.playing:
        drain_audio_receiver(ctx.audio_receiver)

    buf_sec = buf_duration_sec()
    win     = st.session_state.window_sec

    # Status + mic level
    sc, ss = st.columns([3, 1])
    with sc:
        sr_label = f" ({st.session_state.native_sr}Hz→16kHz)" if st.session_state.native_sr else ""
        st.markdown(
            f"🔴 **RECORDING**{sr_label} — {buf_sec:.1f}s / {win}s buffered"
            if ctx.state.playing else "⚫ **STOPPED** — press START")
    with ss:
        st.caption(f"Done: **{st.session_state.total_analyzed}** | "
                   f"Fraud: **{st.session_state.fraud_count}**")

    st.progress(min(buf_sec / max(win, 1), 1.0))

    # Live mic level meter using native-rate buffer
    if ctx.state.playing and st.session_state.raw_frames:
        # Use last 1s of native audio for level check
        native_sr = st.session_state.native_sr or 48000
        recent_n  = native_sr  # 1 second worth
        recent    = np.concatenate(st.session_state.raw_frames)[-recent_n:]
        rms  = float(np.sqrt(np.mean(recent**2)))
        peak = float(np.max(np.abs(recent)))
        bar  = min(rms / 0.05, 1.0)
        thr  = st.session_state.rms_threshold
        lc, lv = st.columns([4, 1])
        with lc:
            if rms < thr:
                st.warning(f"🔇 Very quiet (RMS={rms:.4f}). Lower the Min RMS slider or speak louder.")
            elif rms < 0.01:
                st.info(f"🔈 Low level (RMS={rms:.4f}) — speak closer to mic")
            else:
                st.success(f"🎙 Good mic level (RMS={rms:.4f})")
            blocks = int(bar * 20)
            st.progress(bar, text=f"{'▓'*blocks}{'░'*(20-blocks)}")
        with lv:
            st.metric("Peak", f"{peak:.3f}")

    # Auto-analyze when window full
    if ctx.state.playing and buf_sec >= win:
        y_16k = pop_buffer_for_analysis()   # resample ONCE here
        rms_val = float(np.sqrt(np.mean(y_16k**2)))
        thr = st.session_state.rms_threshold
        if rms_val < thr:
            st.warning(f"Window skipped — silent (RMS={rms_val:.4f} < {thr}). "
                       f"Lower Min RMS in sidebar or speak louder.")
        else:
            with st.spinner(f"🔍 Analyzing {len(y_16k)/SR:.1f}s…"):
                result = run_analysis(y_16k)
            st.session_state.last_result = result
            st.session_state.history.insert(0, result)
            st.session_state.total_analyzed += 1
            if result["is_fraud"]:
                st.session_state.fraud_count += 1
            st.rerun()

    # Buttons
    b1, b2 = st.columns(2)
    with b1:
        if st.button("⚡ Analyze Now", type="primary", use_container_width=True,
                     disabled=buf_sec < 1.0):
            y_16k = pop_buffer_for_analysis()
            with st.spinner("Running analysis…"):
                result = run_analysis(y_16k)
            st.session_state.last_result = result
            st.session_state.history.insert(0, result)
            st.session_state.total_analyzed += 1
            if result["is_fraud"]:
                st.session_state.fraud_count += 1
            st.rerun()
    with b2:
        if st.button("🗑 Clear Buffer", use_container_width=True):
            st.session_state.raw_frames = []
            st.session_state.native_sr  = None
            st.rerun()

    st.markdown("---")
    if st.session_state.last_result:
        show_result(st.session_state.last_result)
    else:
        st.markdown("""<div class="idle-banner">
            <h3 style='margin:0;color:#475569'>⚡ Waiting for first analysis…</h3>
            <p style='margin:6px 0 0;color:#64748b'>
              Press START → allow mic → speak Hindi.
              Results appear after the buffer fills or you click Analyze Now.
            </p></div>""", unsafe_allow_html=True)

    # Auto-refresh every 2s to drain new mic frames
    if ctx.state.playing:
        time.sleep(2)
        st.rerun()

# ══════════════════════════════════════════════════════════════
# TAB 2 – UPLOAD  (identical to working fraud_app.py)
# ══════════════════════════════════════════════════════════════
with tab_upload:
    st.subheader("📤 Upload a Call Recording")
    uploaded = st.file_uploader("WAV or MP3", type=["wav", "mp3"])
    if uploaded:
        wav_bytes = uploaded.read()
        st.audio(wav_bytes, format="audio/wav")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav_bytes)
            tmp_path = tmp.name
        y, _ = librosa.load(tmp_path, sr=SR, mono=True)
        os.remove(tmp_path)
        dur = librosa.get_duration(y=y, sr=SR)
        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            go = st.button("🚀 Analyze Call", type="primary", use_container_width=True)
        with col_info:
            st.info(f"📁 {uploaded.name} | ⏱ {dur:.1f}s | 🎵 {SR//1000}kHz mono")
        if go:
            t0 = time.time()
            progress = st.progress(0, "Starting…")
            progress.progress(10, "🎙 Sarvam AI — transcribing…")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
                sf.write(wf.name, y, SR, subtype="PCM_16")
                with open(wf.name, "rb") as rf:
                    wav_b = rf.read()
            os.remove(wf.name)
            stt = sarvam_stt(wav_b)
            progress.progress(40, "🤖 GPT-4o-mini — NLP analysis…")
            nlp = openai_nlp(stt.get("transcript", ""))
            progress.progress(70, "📊 XGBoost — acoustic features…")
            feats = extract_features(y)
            acoustic_score = 0.5
            model, meta = load_xgb_model(st.session_state.model_path,
                                          st.session_state.meta_path)
            if model and meta and feats:
                try:
                    X = np.array([[feats.get(c, 0.0) for c in meta["feature_cols"]]])
                    acoustic_score = float(model.predict_proba(X)[0][1])
                except Exception:
                    pass
            progress.progress(90, "⚡ Fusion…")
            stt_sig = 1.0 - float(stt.get("confidence", 0.5))
            fused   = fuse(acoustic_score, float(nlp.get("fraud_score", 0.5)),
                           stt_sig,
                           st.session_state.w_acoustic,
                           st.session_state.w_nlp,
                           st.session_state.w_sarvam)
            progress.progress(100, "✅ Done!")
            time.sleep(0.3); progress.empty()
            result = {
                "timestamp"     : time.strftime("%H:%M:%S"),
                "duration_sec"  : round(dur, 1),
                "rms"           : float(np.sqrt(np.mean(y**2))),
                "stt"           : stt,
                "nlp"           : nlp,
                "acoustic_score": acoustic_score,
                "feats"         : feats,
                "fused_score"   : fused,
                "stt_signal"    : stt_sig,
                "is_fraud"      : fused >= st.session_state.threshold,
                "risk"          : "HIGH" if fused>=0.75 else "MEDIUM" if fused>=0.50 else "LOW",
            }
            st.session_state.history.insert(0, result)
            st.session_state.total_analyzed += 1
            if result["is_fraud"]:
                st.session_state.fraud_count += 1
            show_result(result)

# ══════════════════════════════════════════════════════════════
# TAB 3 – HISTORY
# ══════════════════════════════════════════════════════════════
with tab_history:
    st.subheader("📋 Session History")
    history = st.session_state.history
    if not history:
        st.info("No analyses yet.")
    else:
        total  = len(history)
        frauds = sum(1 for r in history if r["is_fraud"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", total)
        c2.metric("Fraud", frauds, delta=f"{frauds/total:.0%}")
        c3.metric("Genuine", total - frauds)
        c4.metric("Avg Score", f"{np.mean([r['fused_score'] for r in history]):.1%}")
        st.markdown("---")
        rows = [{
            "Time"      : r.get("timestamp","—"),
            "Verdict"   : "🚨 FRAUD" if r["is_fraud"] else "✅ GENUINE",
            "Score"     : f"{r['fused_score']:.1%}",
            "Risk"      : r["risk"],
            "Duration"  : f"{r.get('duration_sec','?')}s",
            "Fraud Type": r["nlp"].get("fraud_type") or "—",
            "Transcript": r["stt"].get("transcript","")[:60] + "…",
        } for r in history]
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("⬇ Export CSV", df.to_csv(index=False),
                           "fraud_history.csv", "text/csv")
        if st.button("🗑 Clear History"):
            st.session_state.update({"history":[], "last_result":None,
                                      "total_analyzed":0, "fraud_count":0})
            st.rerun()
