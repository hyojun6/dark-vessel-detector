"""
단일 선박 AIS 테스트 데이터 생성기 (의심선박 / 정상선박)

생성되는 시나리오:
  suspicious_vessel.dat - 의심선박 (높은 위험도 예상)
    · 항해 중 AIS 장기간 차단 (1~5h 갭) 3회 반복
    · 갭 발생 위치가 모두 해안선 22.2km 이내
    · 갭 전후 위치 차이가 비정상적으로 큼 (텔레포트)
    · 직선 항로 (영해 회피 우회 의심 패턴)
    · 의심 구간 저속 정선

  normal_vessel.dat - 정상선박 (낮은 위험도 예상)
    · 1분 간격 정상 위치 보고 (갭 없음)
    · 자연스러운 경로 변화 (곡선)
    · 정상 항해 속도 (8~12노트)
    · 무역 항로 (해안에서 멀어졌다 다가옴)
"""

import os
from datetime import datetime, timedelta
from pyais.encode import encode_dict


# ── AIS 라인 포맷터 ─────────────────────────────────────────

def fmt_line(payload, ts):
    """AIVDO → AIVDM 변환 + IEC01 헤더 부착."""
    nmea = payload.replace('!AIVDO', '!AIVDM')
    hdr  = f"$IEC01,VTS1008,4405501,P,0,{ts.strftime('%Y%m%d%H%M%S')}"
    return f"{hdr}|{nmea}^00"


def pos_line(mmsi, lat, lon, speed, course, ts):
    """Type 1 (위치 보고) 메시지 1줄 생성."""
    data = {
        'type'    : 1,
        'mmsi'    : mmsi,
        'lat'     : lat,
        'lon'     : lon,
        'speed'   : speed,
        'course'  : course,
        'heading' : int(course) % 360,
        'status'  : 0,
        'turn'    : 0,
        'accuracy': 1,
        'second'  : ts.second,
        'maneuver': 0,
        'raim'    : 0,
        'radio'   : 0,
    }
    encoded = encode_dict(data)[0]
    return fmt_line(encoded, ts)


def static_line(mmsi, ship_type, ts):
    """Type 5 (정적 정보) 메시지 — 선종 알리기. 다중파트로 인코딩됨."""
    data = {
        'type'        : 5,
        'mmsi'        : mmsi,
        'ais_version' : 0,
        'imo'         : 9000000 + (mmsi % 1000),
        'callsign'    : 'TEST',
        'shipname'    : 'TEST VESSEL',
        'ship_type'   : ship_type,    # 70 = cargo (화물선)
        'to_bow'      : 50,
        'to_stern'    : 50,
        'to_port'     : 8,
        'to_starboard': 8,
        'epfd'        : 1,
        'month'       : 12,
        'day'         : 31,
        'hour'        : 23,
        'minute'      : 59,
        'draught'     : 5.0,
        'destination' : 'BUSAN',
        'dte'         : 0,
    }
    encoded = encode_dict(data)  # Type 5는 보통 2파트
    return [fmt_line(p, ts) for p in encoded]


# ── 시나리오 1: 의심선박 ──────────────────────────────────

def build_suspicious(mmsi=999111222):
    """
    AIS 갭 3회 + 갭 위치 해안 근처 + 텔레포트 + 직선 항로 + 저속 정선.
    부산 인근(35.0~35.5N, 128.8~129.3E)에서 출발 → 동해 직진.
    """
    lines = []
    t0    = datetime(2020, 5, 1, 0, 0, 0)
    SHIP_TYPE = 70   # cargo

    # 선종 정보 한 번 송신
    lines.extend(static_line(mmsi, SHIP_TYPE, t0))

    t   = t0
    lat = 35.10   # 부산 남쪽 (해안 근처)
    lon = 129.10

    # ── 구간 1: 해안 근처 정상 항해 (30분, 1분 간격) ──
    for _ in range(30):
        lines.append(pos_line(mmsi, lat, lon, 8.0, 90.0, t))
        t   += timedelta(minutes=1)
        lat += 0.0005   # 동쪽으로 천천히
        lon += 0.005

    # ── 갭 #1: 해안 근처에서 2시간 AIS 차단 후 텔레포트 ──
    t   += timedelta(hours=2)
    lat += 0.30    # ~33km 북쪽 (텔레포트)
    lon += 0.20

    # 잠깐 켰다가 (의심 패턴)
    for _ in range(5):
        lines.append(pos_line(mmsi, lat, lon, 2.0, 90.0, t))   # 저속
        t   += timedelta(minutes=1)
        lat += 0.0001
        lon += 0.001

    # ── 갭 #2: 또 해안 근처에서 3시간 AIS 차단 ──
    t   += timedelta(hours=3)
    lat += 0.25
    lon += 0.30

    for _ in range(5):
        lines.append(pos_line(mmsi, lat, lon, 1.5, 90.0, t))   # 거의 정선
        t   += timedelta(minutes=1)
        lat += 0.0001
        lon += 0.0005

    # ── 갭 #3: 1.5시간 차단 ──
    t   += timedelta(hours=1, minutes=30)
    lat += 0.20
    lon += 0.25

    # ── 마지막: 직선 항로 (의심 패턴) ──
    for _ in range(20):
        lines.append(pos_line(mmsi, lat, lon, 6.0, 90.0, t))   # 동쪽 직진
        t   += timedelta(minutes=2)
        lat += 0.0     # 위도 변화 없음 = 완벽한 직선
        lon += 0.01

    return lines


# ── 시나리오 2: 정상선박 ──────────────────────────────────

def build_normal(mmsi=100222333):
    """
    1분 간격 정상 보고 + 자연스러운 경로 변화 + 정상 속도.
    부산 항구 출항 → 무역 항로.
    """
    import math
    lines = []
    t0    = datetime(2020, 5, 1, 6, 0, 0)
    SHIP_TYPE = 70   # cargo

    lines.extend(static_line(mmsi, SHIP_TYPE, t0))

    t   = t0
    lat = 35.05
    lon = 128.95

    # ── 8시간 정상 항해 (1분 간격 = 480 보고) ──
    # 자연스러운 곡선 항로
    for i in range(480):
        # 정현파로 자연스러운 항로 변화
        course = 100.0 + 15.0 * math.sin(i / 30.0)        # 85°~115° 사이
        speed  = 10.0 + 1.5 * math.sin(i / 50.0)          # 8.5~11.5kn
        lines.append(pos_line(mmsi, lat, lon, speed, course, t))
        t += timedelta(minutes=1)
        # 진행 방향(degrees)을 dlat/dlon으로 변환
        rad  = math.radians(course)
        dist = speed * 1.852 / 60.0    # km per minute
        dlat = (dist * math.cos(rad))  / 111.0
        dlon = (dist * math.sin(rad))  / (111.0 * math.cos(math.radians(lat)))
        lat += dlat
        lon += dlon

    return lines


# ── 시나리오 3: 중간 위험도 선박 (애매한 케이스) ──────────

def build_moderate(mmsi=555777888):
    """
    살짝 의심스러운 패턴 — 갭 1회만 + 약한 텔레포트 + 일부 직선.
    100점 극단치 대신 55~70점 (중위험) 정도가 나오도록 설계.
    """
    import math
    lines = []
    t0    = datetime(2020, 5, 1, 8, 0, 0)
    SHIP_TYPE = 70   # cargo

    lines.extend(static_line(mmsi, SHIP_TYPE, t0))

    t   = t0
    lat = 35.08
    lon = 129.05

    # ── 구간 1: 정상 항해 2시간 (1분 간격) ──
    for i in range(120):
        course = 110.0 + 8.0 * math.sin(i / 25.0)   # 자연스러운 곡선
        speed  = 9.5 + 1.0 * math.sin(i / 40.0)
        lines.append(pos_line(mmsi, lat, lon, speed, course, t))
        t += timedelta(minutes=1)
        rad  = math.radians(course)
        dist = speed * 1.852 / 60.0
        lat += (dist * math.cos(rad)) / 111.0
        lon += (dist * math.sin(rad)) / (111.0 * math.cos(math.radians(lat)))

    # ── 갭 1회 (1.5시간) — 해안 근처에서 발생 ──
    # 갭 전 위치는 해안 가까이로 약간 이동
    gap_lat = lat   # 갭 시작 위치 보존
    gap_lon = lon

    t   += timedelta(hours=1, minutes=30)
    # 갭 후 이동: 1.5h 동안 9kn이면 정상은 ~25km. 약한 텔레포트로 35km 이동.
    lat += 0.20    # ~22km 북쪽
    lon += 0.25    # ~22km 동쪽 → 합산 ~31km (약간 비정상)

    # ── 구간 2: 갭 후 약간 직선 패턴 (2시간) ──
    for i in range(120):
        course = 95.0 + 3.0 * math.sin(i / 50.0)    # 거의 직선
        speed  = 10.0
        lines.append(pos_line(mmsi, lat, lon, speed, course, t))
        t += timedelta(minutes=1)
        rad  = math.radians(course)
        dist = speed * 1.852 / 60.0
        lat += (dist * math.cos(rad)) / 111.0
        lon += (dist * math.sin(rad)) / (111.0 * math.cos(math.radians(lat)))

    # ── 구간 3: 짧은 저속 구간 (20분) — 약한 의심 ──
    for _ in range(20):
        lines.append(pos_line(mmsi, lat, lon, 1.8, 95.0, t))   # 저속
        t   += timedelta(minutes=1)
        lat += 0.0002
        lon += 0.0005

    # ── 구간 4: 정상 복귀 (1시간) ──
    for i in range(60):
        course = 100.0 + 10.0 * math.sin(i / 20.0)
        speed  = 9.0
        lines.append(pos_line(mmsi, lat, lon, speed, course, t))
        t += timedelta(minutes=1)
        rad  = math.radians(course)
        dist = speed * 1.852 / 60.0
        lat += (dist * math.cos(rad)) / 111.0
        lon += (dist * math.sin(rad)) / (111.0 * math.cos(math.radians(lat)))

    return lines


# ── 메인 ─────────────────────────────────────────────────

def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))

    scenarios = [
        ('suspicious_vessel.dat', build_suspicious()),
        ('moderate_vessel.dat',   build_moderate()),
        ('normal_vessel.dat',     build_normal()),
    ]
    for fname, lines in scenarios:
        path = os.path.join(out_dir, fname)
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        print(f"✅ {fname} 생성: {path} ({len(lines)}줄)")


if __name__ == '__main__':
    main()
