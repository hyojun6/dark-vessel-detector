"""
원시 AIS .dat 파일 파서
형식: $IEC01,VTS...,YYYYMMDDHHMMSS|!AIVDM,...^checksum

핵심 최적화:
  1. 타임스탬프  : strptime() → 직접 int 슬라이싱 (~5×)
  2. 파싱 순서   : 타입 체크를 ts 파싱보다 먼저 → 불필요 메시지의 ts 파싱 제거 (~50%)
  3. 메시지 필터 : 위치/선종 정보 없는 타입(4/6/7/8/9/A/D/...) 디코드 호출 자체 회피
"""
import numpy as np
import pandas as pd
from collections import defaultdict
from datetime import datetime as _dt
from pyais import decode

# 위치(1/2/3/18/19) 또는 선종(5/24) 정보가 있는 메시지 타입만 디코딩
# 나머지(기지국·안전메시지·항행보조시설·바이너리 등)는 스킵해 decode() 호출 횟수 절감
# Type 8(바이너리 브로드캐스트)은 위치/선종 정보 없음 → 제외
_USEFUL_PAYLOAD_CHARS = frozenset('1235BCH')


# AIS 선종 코드 → 카테고리 (ITU-R M.1371 기준)
def ship_type_category(code):
    code = int(code) if code else 0
    if code == 30:           return 'fishing'    # 어선
    if 60 <= code <= 69:     return 'passenger'  # 여객선
    if 70 <= code <= 79:     return 'cargo'      # 화물선
    if 80 <= code <= 89:     return 'tanker'     # 탱커
    return 'other'


def _parse_ts(t):
    """'YYYYMMDDHHMMSS' 14자 문자열을 datetime으로 직접 변환.

    strptime() 은 약 30μs/호출 → 1.6억 호출 시 약 80분.
    문자열 슬라이싱 + int() 는 약 5μs/호출 → ~16분 (5× 단축).
    """
    return _dt(int(t[0:4]),  int(t[4:6]),   int(t[6:8]),
               int(t[8:10]), int(t[10:12]), int(t[12:14]))


def parse_dat_file(filepath, verbose=False):
    """
    .dat 파일을 파싱하여 선박 위치 DataFrame 반환
    컬럼: TIME, MMSI, LAT, LON, SPEED, COURSE, SHIP_TYPE, SHIP_TYPE_CAT

    verbose=False (기본값): 파일별 "파싱 완료" 로그 출력 안 함 (다수 파일 처리 시 권장)
    verbose=True : 단일 파일을 직접 호출할 때 행수/선박수 요약 출력
    """
    records       = []
    ship_types    = {}              # MMSI → AIS 선종 코드 (Type 5/24 메시지에서 추출)
    buffer        = defaultdict(dict)  # 다중파트 메시지 임시 보관
    filtered_seqs = set()           # 스킵된 다중파트 seq_id (메모리 누수 방지)

    for enc in ['utf-8', 'euc-kr', 'cp949']:
        try:
            with open(filepath, 'r', encoding=enc, errors='ignore') as f:
                lines = f.read().splitlines()
            break
        except Exception:
            continue
    else:
        raise ValueError(f"파일 읽기 실패: {filepath}")

    for line in lines:
        if '|!' not in line:
            continue
        if 'AIVDM' not in line and 'AIVDO' not in line:
            continue

        try:
            header, nmea = line.split('|', 1)
            nmea = nmea.split('^')[0].strip()      # ^체크섬 제거

            # ─ NMEA 필드 먼저 분리 (타입 체크 우선) ──────
            n_fields = nmea.split(',')
            if len(n_fields) < 6:
                continue
            total_p    = int(n_fields[1])
            part_n     = int(n_fields[2])
            payload    = n_fields[5]
            first_char = payload[0] if payload else ''

            # ─ 단일 파트: 불필요한 타입은 즉시 스킵 (ts 파싱 회피) ─
            if total_p == 1 and first_char not in _USEFUL_PAYLOAD_CHARS:
                continue

            # ─ 헤더 파싱 (seq_id에 hdr_ts가 fallback으로 필요) ─
            h_fields = header.split(',')
            if len(h_fields) < 6:
                continue
            hdr_ts = h_fields[5]
            seq_id = n_fields[3] or f'{h_fields[2]}_{hdr_ts}'

            # ─ 다중파트: 첫 파트가 불필요한 타입이면 ts 파싱 회피 ─
            if total_p > 1:
                if part_n == 1 and first_char not in _USEFUL_PAYLOAD_CHARS:
                    filtered_seqs.add(seq_id)
                    buffer.pop(seq_id, None)
                    continue
                if seq_id in filtered_seqs:
                    continue

            # 여기 도달했으면 메시지가 유용함 → 이제 ts 파싱
            ts         = _parse_ts(hdr_ts)
            nmea_bytes = nmea.encode('ascii')

            if total_p == 1:
                _decode_and_store(nmea_bytes, ts, records, ship_types)
            else:
                buffer[seq_id][part_n] = (nmea_bytes, ts)
                if len(buffer[seq_id]) == total_p:
                    parts = [buffer[seq_id][i][0] for i in range(1, total_p + 1)]
                    _decode_and_store(parts, buffer[seq_id][1][1], records, ship_types)
                    del buffer[seq_id]

        except Exception:
            continue

    if not records:
        raise ValueError("디코드된 위치 데이터가 없습니다.")

    df = pd.DataFrame(records, columns=['TIME', 'MMSI', 'LAT', 'LON', 'SPEED', 'COURSE'])
    df = _filter_valid(df)
    # 선종 컬럼 추가 (Type 5/24 에서 수집한 정보 적용)
    df['SHIP_TYPE'] = df['MMSI'].map(ship_types).fillna(0).astype(int)
    _st = df['SHIP_TYPE'].values
    df['SHIP_TYPE_CAT'] = np.select(
        [_st == 30,
         (_st >= 60) & (_st <= 69),
         (_st >= 70) & (_st <= 79),
         (_st >= 80) & (_st <= 89)],
        ['fishing', 'passenger', 'cargo', 'tanker'],
        default='other',
    )
    n_typed = (df['SHIP_TYPE'] > 0).sum()
    if verbose:
        print(f"파싱 완료: {len(df):,}행 | 선박 {df['MMSI'].nunique()}척"
              f" (선종 확인 {n_typed:,}행)")
    # 메모리 최적화: float64→float32 (행당 32B 절감, df_all 50% 감소)
    df['LAT']       = df['LAT'].astype('float32')
    df['LON']       = df['LON'].astype('float32')
    df['SPEED']     = df['SPEED'].astype('float32')
    df['COURSE']    = df['COURSE'].astype('float32')
    df['MMSI']      = df['MMSI'].astype('int32')
    df['SHIP_TYPE'] = df['SHIP_TYPE'].astype('int16')
    return df


def _decode_and_store(nmea, ts, records, ship_types):
    """AIVDM 메시지 디코드 후 위치 records 추가, 선종 정보 수집.
    asdict() 대신 속성 직접 접근 → 20+ 필드 dict 생성 비용 절감.
    """
    msg      = decode(*nmea) if isinstance(nmea, list) else decode(nmea)
    msg_type = msg.msg_type
    mmsi     = msg.mmsi

    # Type 5 (Static & Voyage) / Type 24 (Class B Static): 선종 추출
    if msg_type in (5, 24):
        stype = int(getattr(msg, 'ship_type', 0) or 0)
        if stype and mmsi and mmsi not in ship_types:
            ship_types[int(mmsi)] = stype
        return

    lat = getattr(msg, 'lat', None)
    lon = getattr(msg, 'lon', None)
    if lat is None or lon is None:
        return
    # AIS "사용불가" 기본값 제외 (91/181)
    if abs(lat) > 90 or abs(lon) > 180:
        return
    if lat == 0.0 and lon == 0.0:
        return

    records.append((
        ts,
        mmsi,
        lat,
        lon,
        float(getattr(msg, 'speed',  0) or 0),
        float(getattr(msg, 'course', 0) or 0),
    ))


def _filter_valid(df):
    # 단일 boolean 마스크로 중간 DataFrame 복사본 생성 최소화
    mask = (
        df['LAT'].between(-90,  90)  &
        df['LON'].between(-180, 180) &
        df['SPEED'].between(0, 50)   &
        df['COURSE'].between(0, 360) &
        df['MMSI'].notna() & df['TIME'].notna() &
        df['LAT'].notna()  & df['LON'].notna()  &
        df['MMSI'].between(100_000_000, 999_999_999)
    )
    df = df[mask].drop_duplicates(subset=['MMSI', 'TIME'])
    return df.sort_values(['MMSI', 'TIME']).reset_index(drop=True)
