"""
AIS 이상 선박 탐지 Feature 추출 모듈 (최적화 버전)

핵심 최적화:
  1. 해안선 체크 [★ 최대 병목]:
       distance(수백만-vertex 경계선) O(n)
        → prep() + Python contains() 루프          (1차 개선, 약 50×)
        → shapely.prepare() + contains_xy() 벡터화 (2차 개선, 추가 5~10×)
  2. Haversine   : row-by-row .apply() → haversine_vector 벡터화         약 30×
  3. 항로 직선성 : Python 루프 → NumPy diff/hypot 벡터화                 약 10×
  4. 저속 구간   : Python 루프 → pandas run-length groupby               약 5×
"""

import threading
import numpy as np
import pandas as pd
import warnings
import geodatasets
import geopandas as gpd
import pyproj
import shapely
from haversine import haversine, haversine_vector, Unit
from shapely.ops import transform, clip_by_rect

warnings.filterwarnings('ignore')

# ── 해안선 버퍼 (최초 1회만 로드) ────────────────────────────

_coast_buf   = None
_coast_tr    = None          # 로드 확인용 (transform은 thread-local에서)
_thread_local = threading.local()  # 스레드별 독립 Transformer 보관


def _load_coast():
    """
    22.2 km (12해리) 버퍼 육지 영역을 shapely.prepare 된 Geometry로 반환.
    최초 호출 시 약 10초, 이후 캐시에서 즉시 반환.

    shapely 2.x 의 prepare() + contains_xy() 조합:
      - prepare()    : 기존 Geometry에 R-tree 인덱스 추가 (in-place)
      - contains_xy(): C 수준에서 numpy 배열로 벡터 포함 판정
    PreparedGeometry + Python 루프 대비 5~10× 더 빠름.
    """
    global _coast_buf, _coast_tr
    if _coast_buf is not None:
        return _coast_buf, _coast_tr

    print("  해안선 버퍼 계산 중 (최초 1회, ~10초)...", flush=True)
    world = gpd.read_file(geodatasets.get_path('naturalearth.land'))

    # UTM 52N은 원격 경도에서 inf 반환 → GEOS 오류
    # EPSG:3857 (Web Mercator): 전 경도에서 안정적, 유효 범위 ±85°
    tr   = pyproj.Transformer.from_crs(4326, 3857, always_xy=True)
    land = clip_by_rect(world.geometry.unary_union, -180, -85, 180, 85)
    land_merc = transform(tr.transform, land)

    # simplify는 R-tree 인덱스 사용 → inf/nan 좌표 시 GEOS 오류
    # 110m 저해상도 데이터는 simplify 없이도 buffer가 충분히 빠름
    buffered = land_merc.buffer(22_200)
    shapely.prepare(buffered)   # in-place R-tree 인덱스 추가
    _coast_buf = buffered
    _coast_tr  = tr
    print("  해안선 버퍼 완료", flush=True)
    return _coast_buf, _coast_tr


def _get_thread_tr():
    """
    스레드별 독립 pyproj.Transformer 반환.

    pyproj.Transformer는 thread-safe하지 않음 — 글로벌 인스턴스를 여러 스레드가
    동시에 transform()하면 PROJ C 라이브러리 내부에서 race condition 발생 →
    'free(): corrupted unsorted chunks' (힙 손상) 유발.
    threading.local()로 스레드마다 독립 인스턴스를 생성해 해결.
    """
    if not hasattr(_thread_local, 'tr'):
        _thread_local.tr = pyproj.Transformer.from_crs(4326, 3857, always_xy=True)
    return _thread_local.tr


def _near_coast_flags(lats, lons):
    """
    좌표 배열에 대해 해안 22.2 km 이내 여부를 bool 배열로 반환.
    - 좌표 변환: 스레드별 독립 Transformer (thread-safety)
    - 포함 판정: shapely.contains_xy → GEOS C 호출 1회로 N개 동시 처리
    """
    buf, _ = _load_coast()  # prepare된 geometry는 read-only → thread-safe
    if len(lats) == 0:
        return np.zeros(0, dtype=bool)
    tr = _get_thread_tr()
    # float64 강제 변환: float32 입력 시 PROJ C 라이브러리 내부 타입 불일치 방지
    xs, ys = tr.transform(
        np.asarray(lons, dtype=np.float64),
        np.asarray(lats, dtype=np.float64),
    )
    return shapely.contains_xy(buf, xs, ys)


# ── 시간대 정의 ──────────────────────────────────────────────

TIME_WINDOWS = {
    'dawn'   : {'hours': list(range(0,  6)),  'label': '새벽 (00~06시)', 'max_gap_h': 6.0},
    'daytime': {'hours': list(range(6,  18)), 'label': '낮   (06~18시)', 'max_gap_h': 12.0},
    'night'  : {'hours': list(range(18, 24)), 'label': '밤   (18~24시)', 'max_gap_h': 6.0},
}


def filter_to_window(df, window_name):
    hours = TIME_WINDOWS[window_name]['hours']
    return df[df['TIME'].dt.hour.isin(hours)]


def detect_dominant_window(df):
    counts = {}
    for wname, winfo in TIME_WINDOWS.items():
        counts[wname] = df['TIME'].dt.hour.isin(winfo['hours']).sum()
    dominant = max(counts, key=counts.get)
    return dominant, counts


# ── 기본 파생 컬럼 계산 ──────────────────────────────────────

def calculate_basic_features(df, max_gap_hours=None, _copy=True):
    """
    최적화:
    - ACTUAL_DIST : .apply(_haversine_row) → haversine_vector  (~30×)
    - COURSE_CHANGE: lambda apply          → NumPy where       (~5×)

    _copy=False: 호출 전 이미 copy된 df를 받을 때 중복 복사 방지 (train_model 전용).
    """
    if _copy:
        df = df.copy()
    g  = df.groupby('MMSI', sort=False)

    # 1회 groupby로 5컬럼 동시 shift (5회 개별 groupby 대비 ~5×)
    prev = g[['LAT', 'LON', 'SPEED', 'COURSE', 'TIME']].shift(1)
    df[['PREV_LAT', 'PREV_LON', 'PREV_SPEED', 'PREV_COURSE', 'PREV_TIME']] = prev
    # numpy timedelta 연산 (dt.total_seconds 대비 ~3×)
    df['TIME_DIFF'] = (df['TIME'].values - df['PREV_TIME'].values) / np.timedelta64(1, 'h')

    if max_gap_hours is not None:
        df.loc[df['TIME_DIFF'] > max_gap_hours, 'TIME_DIFF'] = np.nan

    # 벡터화 haversine (row-by-row apply 완전 제거)
    # float64 강제: float32 LAT/LON이 haversine C 확장에 들어갈 때 타입 불일치 방지
    df['ACTUAL_DIST'] = 0.0
    valid = df['PREV_LAT'].notna() & df['PREV_LON'].notna()
    if valid.any():
        arr1 = np.stack([df.loc[valid, 'LAT'].values.astype(np.float64),
                         df.loc[valid, 'LON'].values.astype(np.float64)], axis=1)
        arr2 = np.stack([df.loc[valid, 'PREV_LAT'].values.astype(np.float64),
                         df.loc[valid, 'PREV_LON'].values.astype(np.float64)], axis=1)
        df.loc[valid, 'ACTUAL_DIST'] = haversine_vector(arr1, arr2, unit=Unit.KILOMETERS)

    df['EXP_DIST'] = df['PREV_SPEED'] * df['TIME_DIFF'] * 1.852

    # 벡터화 COURSE_CHANGE: min(|Δ|, 360 - |Δ|)
    cc = (df['COURSE'] - df['PREV_COURSE']).abs()
    df['COURSE_CHANGE'] = cc.where(cc <= 180, 360 - cc).fillna(0)

    return df.dropna(subset=['PREV_LAT']).reset_index(drop=True)


# ── 선단 통계 기반 임계값 ─────────────────────────────────────

def compute_fleet_thresholds(df):
    normal_diffs = df.loc[(df['TIME_DIFF'] > 0) & (df['TIME_DIFF'] < 1), 'TIME_DIFF'].dropna()
    p99          = np.percentile(normal_diffs, 99) if len(normal_diffs) > 10 else 0.1
    gap_hours    = max(0.5, p99 * 5)

    speeds    = df.loc[df['SPEED'] > 0.1, 'SPEED'].dropna()
    low_speed = np.percentile(speeds, 15) if len(speeds) > 10 else 2.0

    slow_diffs   = df.loc[df['SPEED'] <= low_speed, 'TIME_DIFF'].dropna()
    slow_dur_thr = np.percentile(slow_diffs, 90) if len(slow_diffs) > 10 else 2.0

    thr = {
        'gap_hours'      : round(gap_hours,    3),
        'low_speed_knots': round(low_speed,    3),
        'slow_dur_hours' : round(slow_dur_thr, 3),
        'coast_km'       : 22.2,
    }
    print(f"[임계값] 갭:{thr['gap_hours']:.2f}h | "
          f"저속:{thr['low_speed_knots']:.2f}kn | "
          f"저속지속:{thr['slow_dur_hours']:.2f}h", flush=True)
    return thr


# ── Feature 추출 ──────────────────────────────────────────────

def extract_all_features(group, thresholds):
    """
    최적화:
    - 해안선 체크: per-point distance() → _near_coast_flags 배치 처리  (~100×)
    - 저속 구간 : Python 루프 → pandas run-length groupby              (~5×)
    """
    obs_hours = max(
        (group['TIME'].max() - group['TIME'].min()).total_seconds() / 3600,
        0.01
    )
    gap_thr  = thresholds['gap_hours']
    slow_thr = thresholds['low_speed_knots']
    dur_thr  = thresholds['slow_dur_hours']

    gaps      = group[group['TIME_DIFF'] > gap_thr]
    gap_count = len(gaps)

    # ── 기준 2: 영해 근처 (배치 처리) ───────────────────────
    near_coast = 0
    if gap_count > 0:
        # 갭의 이전/이후 좌표를 한 배열로 모아 한 번에 처리
        all_lats = np.concatenate([gaps['PREV_LAT'].values, gaps['LAT'].values])
        all_lons = np.concatenate([gaps['PREV_LON'].values, gaps['LON'].values])
        flags    = _near_coast_flags(all_lats, all_lons)
        near_coast = int((flags[:gap_count] | flags[gap_count:]).sum())

    # ── 기준 3: 텔레포트 ─────────────────────────────────────
    teleport_count = 0
    move_ratios    = []
    if gap_count > 0:
        eff_spd         = gaps['PREV_SPEED'].clip(lower=1.0)
        exp_adj         = eff_spd * gaps['TIME_DIFF'] * 1.852
        move_ratios_arr = gaps['ACTUAL_DIST'] / (exp_adj + 1e-3)
        max_possible_km = gaps['TIME_DIFF'] * 30.0 * 1.852
        move_ratios     = move_ratios_arr.tolist()
        teleport_count  = int(
            ((move_ratios_arr > 3.0) | (gaps['ACTUAL_DIST'] > max_possible_km)).sum()
        )

    # ── 기준 4: 항로 직선성 ──────────────────────────────────
    linearity, curvature_std = _route_linearity(group)

    # ── 기준 5: 저속 이동 (run-length 벡터화) ───────────────
    is_slow    = group['SPEED'] <= slow_thr
    slow_ratio = float(is_slow.mean())

    if is_slow.any():
        td_vals      = group['TIME_DIFF'].fillna(0).values
        is_slow_vals = is_slow.values
        # 값이 바뀔 때마다 +1 → 연속 구간별 고유 ID
        run_id    = (pd.Series(is_slow_vals) != pd.Series(is_slow_vals).shift()).cumsum().values
        bout_sums = pd.Series(td_vals[is_slow_vals]).groupby(run_id[is_slow_vals]).sum()
        bouts     = bout_sums.tolist()
    else:
        bouts = []
    abnormal_bouts = [b for b in bouts if b > dur_thr]

    total_km     = float(group['ACTUAL_DIST'].sum())
    median_speed = float(group['SPEED'].median())

    return {
        'GAP_FREQ_PER_HOUR'   : gap_count / obs_hours,
        'GAP_MAX_HOURS'       : float(gaps['TIME_DIFF'].max())  if gap_count > 0 else 0.0,
        'GAP_MEAN_HOURS'      : float(gaps['TIME_DIFF'].mean()) if gap_count > 0 else 0.0,
        'GAP_TOTAL_RATIO'     : float(gaps['TIME_DIFF'].sum()) / obs_hours if gap_count > 0 else 0.0,
        'GAP_NEAR_COAST_RATIO': near_coast / (gap_count + 1e-3),
        'GAP_MOVE_RATIO_MAX'  : max(move_ratios) if move_ratios else 0.0,
        'GAP_TELEPORT_RATE'   : teleport_count / obs_hours,
        'LINEARITY'           : linearity,
        'CURVATURE_STD'       : curvature_std,
        'SLOW_RATIO'          : slow_ratio,
        'SLOW_DURATION_MAX'   : max(bouts) if bouts else 0.0,
        'SLOW_BOUT_RATE'      : len(abnormal_bouts) / obs_hours,
        'TOTAL_KM'            : total_km,
        'MEDIAN_SPEED'        : median_speed,
        'OBS_HOURS'           : obs_hours,
    }


def _route_linearity(group):
    """
    최적화: Python 루프 → NumPy diff/hypot/arccos 벡터화 (~10×).
    float64 강제: haversine() 인자가 float32 numpy scalar면 C 레벨 타입 불일치 가능.
    """
    lats  = group['LAT'].values.astype(np.float64)
    lons  = group['LON'].values.astype(np.float64)
    n     = len(lats)

    try:
        straight = haversine((lats[0], lons[0]), (lats[-1], lons[-1]), unit=Unit.KILOMETERS)
        total_km = float(group['ACTUAL_DIST'].sum())
        lin      = float(min(straight / (total_km + 1e-3), 1.0))
    except Exception:
        lin = 0.5

    curvature_std = 0.0
    if n >= 3:
        dlat  = np.diff(lats)
        dlon  = np.diff(lons)
        # ab: (i-1)→i,  bc: i→(i+1)   i = 1..n-2
        ab_lat, ab_lon = dlat[:-1], dlon[:-1]
        bc_lat, bc_lon = dlat[1:],  dlon[1:]
        ab_m  = np.hypot(ab_lat, ab_lon)
        bc_m  = np.hypot(bc_lat, bc_lon)
        valid = (ab_m > 0) & (bc_m > 0)
        if valid.sum() > 0:
            dot   = ab_lat[valid]*bc_lat[valid] + ab_lon[valid]*bc_lon[valid]
            cos_a = np.clip(dot / (ab_m[valid] * bc_m[valid]), -1.0, 1.0)
            curvature_std = float(np.std(np.degrees(np.arccos(cos_a))))

    return lin, curvature_std


# ── Feature 컬럼 정의 ─────────────────────────────────────────

FEATURE_COLS = [
    'GAP_FREQ_PER_HOUR', 'GAP_MAX_HOURS', 'GAP_MEAN_HOURS', 'GAP_TOTAL_RATIO',
    'GAP_NEAR_COAST_RATIO',
    'GAP_MOVE_RATIO_MAX', 'GAP_TELEPORT_RATE',
    'LINEARITY', 'CURVATURE_STD',
    'SLOW_RATIO', 'SLOW_DURATION_MAX', 'SLOW_BOUT_RATE',
]

CRITERION_FEATURES = {
    'gap'     : ['GAP_FREQ_PER_HOUR', 'GAP_MAX_HOURS', 'GAP_TOTAL_RATIO'],
    'coast'   : ['GAP_NEAR_COAST_RATIO'],
    'teleport': ['GAP_MOVE_RATIO_MAX', 'GAP_TELEPORT_RATE'],
    'linear'  : ['LINEARITY'],
    'slow'    : ['SLOW_RATIO', 'SLOW_DURATION_MAX', 'SLOW_BOUT_RATE'],
}

CRITERION_NAMES = {
    'gap'     : '기준1 AIS 껐다켜짐',
    'coast'   : '기준2 영해선 근처 소실',
    'teleport': '기준3 이동거리 불일치',
    'linear'  : '기준4 직선 항로',
    'slow'    : '기준5 저속 이동',
}
