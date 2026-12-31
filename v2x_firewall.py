import json
import math
import time
import uuid
import base64
from collections import deque, defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.exceptions import InvalidSignature


# Road / weather physics profiles (matches thesis proposal)
WEATHER_PROFILES = {
    "Dry Asphalt": {"alpha_w": 1.0, "mu": 0.70, "t_trigger_s": 2.0},
    "Heavy Rain": {"alpha_w": 0.8, "mu": 0.40, "t_trigger_s": 1.6},
    "Snow / Black Ice": {"alpha_w": 0.6, "mu": 0.15, "t_trigger_s": 1.2},
}


def compute_stopping_distance_m(speed_kmh: float, mu: float, reaction_s: float = 0.0) -> float:
    v = speed_kmh / 3.6
    g = 9.81
    braking = (v * v) / (2.0 * mu * g)
    return reaction_s * v + braking


def canonical_payload_bytes(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass
class VehicleNode:
    vehicle_id: str
    x_m: float
    y_m: float
    speed_kmh: float
    is_trusted: bool = True

    def distance_to(self, other: "VehicleNode") -> float:
        return math.hypot(self.x_m - other.x_m, self.y_m - other.y_m)


class VehicleSigner:
    """Simulates a vehicle OBU holding an ECDSA P-256 (SECP256R1) private key."""

    def __init__(self, vehicle_id: str):
        self.vehicle_id = vehicle_id
        self._private_key = ec.generate_private_key(ec.SECP256R1())
        self.public_key = self._private_key.public_key()

    def public_key_pem(self) -> str:
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode("ascii")

    def create_signed_alert(
        self,
        alert_type: str = "DROWSY_DRIVER",
        road_profile: str = "Snow / Black Ice",
        speed_kmh: float = 70.0,
        x_m: float = 0.0,
        y_m: float = 0.0,
        ear: float = 0.17,
        mar: float = 0.12,
        timestamp: Optional[float] = None,
        packet_id: Optional[str] = None,
    ) -> dict:
        payload = {
            "packet_id": packet_id or str(uuid.uuid4()),
            "sender_id": self.vehicle_id,
            "timestamp": round(time.time() if timestamp is None else timestamp, 6),
            "alert_type": alert_type,
            "road_profile": road_profile,
            "speed_kmh": round(float(speed_kmh), 2),
            "pos_x_m": round(float(x_m), 2),
            "pos_y_m": round(float(y_m), 2),
            "ear": round(float(ear), 4),
            "mar": round(float(mar), 4),
        }
        sig = self._private_key.sign(canonical_payload_bytes(payload), ec.ECDSA(hashes.SHA256()))
        return {
            "payload": payload,
            "signature_b64": base64.b64encode(sig).decode("ascii"),
        }


class ZeroTrustV2XFirewall:
    """
    Layer 2 Zero-Trust V2X Firewall (inspired by IEEE Std 1609.2).
    Gate Order (Constraint K3 - CPU DoS protection):
      Gate 1: Sliding-Window Rate Limiter (max_pkt_per_sec per sender_id)
      Gate 2: Replay & Freshness Protection (signed timestamp window + packet_id cache)
      Gate 3: Cryptographic Verification (Trusted registry + ECDSA P-256 / SHA-256)
    """

    def __init__(
        self,
        max_pkt_per_sec: int = 100,
        window_sec: float = 1.0,
        max_age_sec: float = 5.0,
        max_future_skew_sec: float = 2.0,
    ):
        self.max_pkt_per_sec = max_pkt_per_sec
        self.window_sec = window_sec
        self.max_age_sec = max_age_sec
        self.max_future_skew_sec = max_future_skew_sec
        self.trusted_keys: Dict[str, object] = {}
        self._rate_windows: Dict[str, deque] = defaultdict(deque)
        self._seen_packets: Dict[str, float] = {}
        self.audit_log: List[dict] = []

    def register_vehicle(self, vehicle_id: str, public_key) -> None:
        self.trusted_keys[vehicle_id] = public_key

    def reset_state(self) -> None:
        self._rate_windows.clear()
        self._seen_packets.clear()
        self.audit_log.clear()

    def _evict_expired_seen(self, now: float) -> None:
        cutoff = now - (self.max_age_sec + self.max_future_skew_sec + 1.0)
        if len(self._seen_packets) > 2000:
            expired = [pid for pid, ts in self._seen_packets.items() if ts < cutoff]
            for pid in expired:
                del self._seen_packets[pid]

    def verify_packet(self, packet: dict, now: Optional[float] = None) -> Tuple[bool, str, float]:
        t0 = time.perf_counter()
        cur_time = time.time() if now is None else now

        payload = packet.get("payload")
        if not isinstance(payload, dict):
            lat = (time.perf_counter() - t0) * 1000.0
            return False, "MALFORMED_PAYLOAD", lat

        sender_id = str(payload.get("sender_id", "UNKNOWN"))

        # GATE 1: Sliding-Window Rate Limiter (runs BEFORE crypto to absorb DoS floods)
        win = self._rate_windows[sender_id]
        cutoff_w = cur_time - self.window_sec
        while win and win[0] <= cutoff_w:
            win.popleft()
        if len(win) >= self.max_pkt_per_sec:
            lat = (time.perf_counter() - t0) * 1000.0
            return False, "RATE_LIMIT_DOS_BLOCKED", lat
        win.append(cur_time)

        # GATE 2: Freshness & Replay Protection (Timestamp + Packet ID)
        pkt_id = payload.get("packet_id")
        pkt_ts = payload.get("timestamp")
        if not pkt_id or pkt_ts is None:
            lat = (time.perf_counter() - t0) * 1000.0
            return False, "MISSING_REPLAY_FIELDS", lat

        age = cur_time - float(pkt_ts)
        if age > self.max_age_sec or age < -self.max_future_skew_sec:
            lat = (time.perf_counter() - t0) * 1000.0
            return False, "REPLAY_EXPIRED_TIMESTAMP", lat

        self._evict_expired_seen(cur_time)
        if pkt_id in self._seen_packets:
            lat = (time.perf_counter() - t0) * 1000.0
            return False, "REPLAY_DUPLICATE_ID", lat

        # GATE 3: Cryptographic Signature & Trust Check (ECDSA P-256 / SHA-256)
        sig_b64 = packet.get("signature_b64")
        if not sig_b64:
            lat = (time.perf_counter() - t0) * 1000.0
            return False, "UNSIGNED_PACKET", lat

        pub_key = self.trusted_keys.get(sender_id)
        if pub_key is None:
            lat = (time.perf_counter() - t0) * 1000.0
            return False, "SPOOFED_UNTRUSTED_SENDER", lat

        try:
            sig_bytes = base64.b64decode(sig_b64, validate=True)
            pub_key.verify(sig_bytes, canonical_payload_bytes(payload), ec.ECDSA(hashes.SHA256()))
        except (InvalidSignature, ValueError, TypeError):
            lat = (time.perf_counter() - t0) * 1000.0
            return False, "INVALID_SIGNATURE_SPOOF_OR_TAMPER", lat

        # Record packet_id ONLY after cryptographic verification succeeds
        self._seen_packets[pkt_id] = cur_time
        lat = (time.perf_counter() - t0) * 1000.0
        return True, "VERIFIED_OK", lat


class V2XBroadcastLayer:
    """Layer 3: Broadcasts ONLY firewall-verified alerts to nearby vehicles within range."""

    def __init__(self, firewall: ZeroTrustV2XFirewall, broadcast_range_m: float = 300.0):
        self.firewall = firewall
        self.broadcast_range_m = broadcast_range_m

    def process_and_broadcast(
        self,
        packet: dict,
        nearby_vehicles: List[VehicleNode],
        now: Optional[float] = None,
    ) -> dict:
        accepted, reason, lat_ms = self.firewall.verify_packet(packet, now=now)
        payload = packet.get("payload", {}) if isinstance(packet, dict) else {}
        notified = []
        out_of_range = []

        if accepted:
            sx = float(payload.get("pos_x_m", 0.0))
            sy = float(payload.get("pos_y_m", 0.0))
            sender_id = payload.get("sender_id")
            for v in nearby_vehicles:
                if v.vehicle_id == sender_id:
                    continue
                d = math.hypot(v.x_m - sx, v.y_m - sy)
                if d <= self.broadcast_range_m:
                    notified.append({"vehicle_id": v.vehicle_id, "distance_m": round(d, 1)})
                else:
                    out_of_range.append({"vehicle_id": v.vehicle_id, "distance_m": round(d, 1)})

        record = {
            "sender_id": payload.get("sender_id", "UNKNOWN"),
            "packet_id": str(payload.get("packet_id", ""))[:8],
            "alert_type": payload.get("alert_type", "UNKNOWN"),
            "road_profile": payload.get("road_profile", "UNKNOWN"),
            "accepted": accepted,
            "reason": reason,
            "latency_ms": round(lat_ms, 4),
            "notified_count": len(notified),
            "notified_vehicles": notified,
            "out_of_range_vehicles": out_of_range,
        }
        self.firewall.audit_log.append(record)
        return record
