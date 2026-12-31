# Weather-Adaptive Driver Drowsiness Detection & Zero-Trust V2X Alert System

**Erzincan Binali Yildirim University — Computer Engineering Graduation Project**
- **Student:** Waris Faqiri (212701078)
- **Advisor:** Dr. Ogr. Uyesi Funda Akar

## Architecture
1. **Layer 1 (Vision & Adaptive Thresholding):** MediaPipe FaceLandmarker (`[EAR_left, EAR_right, MAR, Head Pitch]`) with road/weather-adaptive trigger (`T_trigger = 2.0s * alpha_w`: Dry `1.0`, Rain `0.8`, Snow/Black Ice `0.6`).
2. **Layer 2 (Zero-Trust V2X Firewall):** Gate-ordered defense (`100 pkt/s` sliding-window rate limiter -> timestamp/packet-ID replay guard -> `ECDSA P-256 / SHA-256` signature verification).
3. **Layer 3 (Verified Broadcast & Streamlit Dashboard):** 300 m range hazard broadcast and live audit logging.
