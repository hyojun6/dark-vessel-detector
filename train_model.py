"""
AIS 이상 선박 탐지 모델 학습 스크립트 (RAM 최적화 버전)

핵심 최적화:
  1. dtype 최적화 : float64→float32 (df_all RAM 50% 감소)
  2. n_estimators : 200→100 (IF 모델 RAM·속도 2× 개선)
  3. 배치 크기    : 500→200 (파싱 중 피크 RAM 2.5× 감소)
  4. 체크포인트   : feature pkl 제거 (이어받기 제거, 코드 단순화)
  5. MMSI groupby : df[df['MMSI']==x] 루프 → groupby (O(n·k) → O(n))
  6. 벡터화 SCORE : per-row apply → numpy 배열 연산

로컬 실행:
    python train_model.py /path/to/data/root
Colab 실행:
    colab_train.ipynb 참조
"""

import os
import sys
import gc
import glob
import time
import joblib
import multiprocessing
import numpy as np
import pandas as pd
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ais_parser   import parse_dat_file
from ais_features import (
    TIME_WINDOWS,
    filter_to_window,
    calculate_basic_features,
    compute_fleet_thresholds,
    extract_all_features,
    FEATURE_COLS,
    CRITERION_FEATURES,
    _load_coast,
)

warnings.filterwarnings('ignore')

MIN_VESSELS_PER_WINDOW = 20
MAX_PARSE_WORKERS      = min(4, os.cpu_count() or 1)

RISK_THRESHOLDS = {'caution': 35, 'mid': 55, 'high': 75}

SHIP_CAT_LABELS = {
    'combined' : '전체',
    'fishing'  : '어선',
    'cargo'    : '화물선',
    'tanker'   : '탱커',
    'passenger': '여객선',
}

WINDOW_SHORT = {'dawn': '새벽', 'daytime': '낮', 'night': '밤'}

# ProcessPoolExecutor에서 fork 대신 spawn 사용:
# Linux(Colab) 기본값인 fork는 C 라이브러리(pyais, numpy 등) 전역 상태를 복제 →
# 힙 구조 불일치 → 'free(): corrupted unsorted chunks' 유발.
# spawn은 새 인터프리터를 시작하므로 부모 메모리를 전혀 복제하지 않아 안전.
_SPAWN_CTX = multiprocessing.get_context('spawn')


# ── 출력 헬퍼 ────────────────────────────────────────────────

def _fmt_dur(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h: return f"{h}h {m:02d}m {s:02d}s"
    if m: return f"{m}m {s:02d}s"
    return f"{s}s"


def _mem_gb():
    """현재 프로세스 RSS 메모리(GB). psutil 없으면 0 반환."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024 ** 3
    except Exception:
        return 0.0


def _risk_dist(scores):
    arr = np.asarray(scores)
    return {
        'safe'   : int((arr <  RISK_THRESHOLDS['caution']).sum()),
        'caution': int(((arr >= RISK_THRESHOLDS['caution']) & (arr < RISK_THRESHOLDS['mid'])).sum()),
        'mid'    : int(((arr >= RISK_THRESHOLDS['mid'])     & (arr < RISK_THRESHOLDS['high'])).sum()),
        'high'   : int((arr >= RISK_THRESHOLDS['high']).sum()),
        'n'      : int(len(arr)),
    }


def _fmt_dist(d):
    n = d['n'] or 1
    return (f"정상 {d['safe']:>4d}({100*d['safe']/n:>2.0f}%) · "
            f"주의 {d['caution']:>3d}({100*d['caution']/n:>2.0f}%) · "
            f"중위험 {d['mid']:>3d}({100*d['mid']/n:>2.0f}%) · "
            f"고위험 {d['high']:>3d}({100*d['high']/n:>2.0f}%)")


# ── Colab 감지 및 저장 경로 결정 ─────────────────────────────

def _in_colab():
    try:
        import google.colab  # noqa
        return True
    except ImportError:
        return False


def _ckpt_dir():
    env_dir = os.environ.get('AIS_MODEL_DIR', '').strip()
    if env_dir:
        os.makedirs(env_dir, exist_ok=True)
        return env_dir
    if _in_colab():
        path = '/content/drive/MyDrive/ais_models'
        os.makedirs(path, exist_ok=True)
        return path
    return '.'


# ── dtype 최적화 (기존 float64 parquet 캐시 호환) ────────────

def _ensure_compact_dtypes(df):
    """
    dtype 다운캐스트로 RAM ~70% 감소.

    핵심 절감:
    - float64→float32 (LAT/LON/SPEED/COURSE): 행당 16B 절감
    - int64→int32 (MMSI):                     행당 4B 절감
    - int64→int16 (SHIP_TYPE):                행당 6B 절감
    - object→category (SHIP_TYPE_CAT):        행당 ~40B 절감 ★ 28M행 기준 ~1.3GB
    """
    for col in ('LAT', 'LON', 'SPEED', 'COURSE'):
        if col in df.columns and df[col].dtype == np.float64:
            df[col] = df[col].astype('float32')
    if 'MMSI' in df.columns and df['MMSI'].dtype == np.int64:
        df['MMSI'] = df['MMSI'].astype('int32')
    if 'SHIP_TYPE' in df.columns and df['SHIP_TYPE'].dtype not in (np.int8, np.int16):
        df['SHIP_TYPE'] = df['SHIP_TYPE'].astype('int16')
    # SHIP_TYPE_CAT은 5개 값만 가짐(fishing/passenger/cargo/tanker/other) → category로 큰 절감
    if 'SHIP_TYPE_CAT' in df.columns and str(df['SHIP_TYPE_CAT'].dtype) != 'category':
        df['SHIP_TYPE_CAT'] = df['SHIP_TYPE_CAT'].astype('category')
    return df


# ── 파일 목록 수집 ────────────────────────────────────────────

def collect_dat_files(root_dir):
    files = []
    with os.scandir(root_dir) as it:
        day_entries = sorted((e for e in it if e.is_dir()), key=lambda e: e.name)
    for day_entry in day_entries:
        with os.scandir(day_entry.path) as it:
            files.extend(sorted(e.path for e in it if e.name.endswith('.dat')))
    return files


# ── 병렬 파싱용 래퍼 ─────────────────────────────────────────

def _parse_one(fp):
    try:
        return parse_dat_file(fp, verbose=False)
    except Exception:
        return None


# ── 0~100 점수 캘리브레이션 ───────────────────────────────────

def build_calibration(features_df, if_scores):
    calib = {'if_scores_sorted': np.sort(if_scores)}
    for col in FEATURE_COLS:
        calib[f'feat_{col}'] = np.sort(features_df[col].values)
    return calib


def score_to_100(value, sorted_arr):
    n    = len(sorted_arr)
    rank = int(np.searchsorted(sorted_arr, value, side='right'))
    return min(int(round(rank / n * 100)), 100)


def _batch_rank(values, sorted_arr):
    n = len(sorted_arr)
    return np.minimum(
        (np.searchsorted(sorted_arr, values, side='right') / n * 100).round().astype(int),
        100,
    )


def _criterion_score_to_100(value, sorted_arr):
    """비선형 변환: 하위 80%=0점, 80~90th=0~50점, 90~100th=50~100점."""
    n   = len(sorted_arr)
    pct = np.searchsorted(sorted_arr, value, side='right') / n
    if pct <= 0.8:
        return 0
    elif pct <= 0.9:
        return int(round((pct - 0.8) / 0.1 * 50))
    else:
        return min(int(round(50 + (pct - 0.9) / 0.1 * 50)), 100)


def _batch_rank_criterion(values, sorted_arr):
    n    = len(sorted_arr)
    pcts = np.searchsorted(sorted_arr, values, side='right') / n
    out  = np.zeros(len(values), dtype=int)
    mid  = (pcts > 0.8) & (pcts <= 0.9)
    high = pcts > 0.9
    out[mid]  = ((pcts[mid]  - 0.8) / 0.1 * 50).round().astype(int)
    out[high] = np.minimum(
        (50 + (pcts[high] - 0.9) / 0.1 * 50).round().astype(int), 100)
    return out


def criterion_score(feat_dict, calib, criterion_key):
    scores = []
    for col in CRITERION_FEATURES[criterion_key]:
        sarr = calib.get(f'feat_{col}')
        if sarr is not None:
            scores.append(_criterion_score_to_100(feat_dict.get(col, 0), sarr))
    return max(scores) if scores else 0


def final_score(if_raw, feat_dict, calib):
    if_pct   = 100 - score_to_100(if_raw, calib['if_scores_sorted'])
    c_scores = {k: criterion_score(feat_dict, calib, k) for k in CRITERION_FEATURES}

    if feat_dict.get('GAP_FREQ_PER_HOUR', 0) == 0:
        c_scores['gap']      = 0
        c_scores['coast']    = 0
        c_scores['teleport'] = 0

    max_crit    = max(c_scores.values())
    n_triggered = sum(1 for s in c_scores.values() if s >= 60)
    bonus       = max(0, n_triggered - 1) * 5

    combined = min(100, int(round(0.6 * if_pct + 0.4 * max_crit + bonus)))
    return combined, if_pct, c_scores


# ── 단일 모델 학습 헬퍼 ───────────────────────────────────────

def _fit_model(features, label):
    n_input    = len(features)
    mask       = (features['TOTAL_KM'] < 2.0) & (features['MEDIAN_SPEED'] < 0.5)
    n_anchored = int(mask.sum())
    if n_anchored:
        features = features[~mask].copy()

    _otl = ['GAP_MAX_HOURS', 'GAP_MOVE_RATIO_MAX', 'SLOW_DURATION_MAX']
    q99s = features[_otl].quantile(0.99)
    # .copy() 추가: 이후 features['IF_RAW']=... 등 새 컬럼 할당 시 SettingWithCopyWarning 방지
    features = features[(features[_otl] <= q99s).all(axis=1)].copy()

    if len(features) < MIN_VESSELS_PER_WINDOW:
        return None

    X        = features[FEATURE_COLS].values
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=100,    # RAM 최적화: 200→100 (메모리 절반, 속도 2배)
        contamination=0.05,
        max_samples='auto',
        random_state=42,
        n_jobs=1,            # n_jobs=-1은 joblib fork로 데이터 복제 → OOM
    )
    model.fit(X_scaled)

    if_scores = model.score_samples(X_scaled)
    calib     = build_calibration(features, if_scores)

    features['IF_RAW'] = if_scores

    n_rows   = len(features)
    if_pct   = 100 - _batch_rank(features['IF_RAW'].values, calib['if_scores_sorted'])
    crit_mat = np.zeros((n_rows, len(CRITERION_FEATURES)), dtype=int)
    for i, (ckey, cols) in enumerate(CRITERION_FEATURES.items()):
        per_col = np.stack(
            [_batch_rank_criterion(features[c].values, calib[f'feat_{c}']) for c in cols],
            axis=1,
        )
        crit_mat[:, i] = per_col.max(axis=1)

    _no_gap    = features['GAP_FREQ_PER_HOUR'].values == 0.0
    _GAP_CRITS = {'gap', 'coast', 'teleport'}
    for i, ckey in enumerate(CRITERION_FEATURES.keys()):
        if ckey in _GAP_CRITS:
            crit_mat[_no_gap, i] = 0

    max_crit          = crit_mat.max(axis=1)
    n_triggered       = (crit_mat >= 60).sum(axis=1)
    bonus             = np.maximum(0, n_triggered - 1) * 5
    features['SCORE'] = np.minimum(
        100, (0.6 * if_pct + 0.4 * max_crit + bonus).round().astype(int)
    )

    stats = {
        'label'     : label,
        'n_input'   : n_input,
        'n_anchored': n_anchored,
        'n_trained' : len(features),
        'if_min'    : float(if_scores.min()),
        'if_mean'   : float(if_scores.mean()),
        'dist'      : _risk_dist(features['SCORE'].values),
        'top5'      : features.nlargest(5, 'SCORE')[
            ['MMSI', 'SCORE', 'GAP_FREQ_PER_HOUR', 'GAP_NEAR_COAST_RATIO', 'LINEARITY']
        ].copy(),
    }

    return {'model': model, 'scaler': scaler, 'calib': calib, 'stats': stats}


def _print_model_block(cat_key, stats):
    label = SHIP_CAT_LABELS.get(cat_key, cat_key)
    sep   = '─' * 64
    print(sep, flush=True)
    print(f"  [{cat_key}] {label} — {stats['n_trained']:,}척"
          + (f"  (정박/계류 {stats['n_anchored']}척 제외)" if stats['n_anchored'] else ""),
          flush=True)
    print(f"    IF score   min={stats['if_min']:+.3f}  mean={stats['if_mean']:+.3f}",
          flush=True)
    print(f"    위험도     {_fmt_dist(stats['dist'])}", flush=True)
    if len(stats['top5']) > 0:
        top_lines = [
            f"      {int(r['MMSI']):>10d}  점수 {int(r['SCORE']):>3d}  "
            f"갭 {r['GAP_FREQ_PER_HOUR']:.2f}/h  "
            f"해안 {r['GAP_NEAR_COAST_RATIO']*100:>3.0f}%  "
            f"직선 {r['LINEARITY']:.2f}"
            for _, r in stats['top5'].iterrows()
        ]
        print(f"    상위 5척:", flush=True)
        for line in top_lines:
            print(line, flush=True)


# ── 시간대별 모델 학습 ────────────────────────────────────────

def train_one_window(df_all, window_name, ckpt_dir='.'):
    winfo     = TIME_WINDOWS[window_name]
    label     = winfo['label']
    max_gap_h = winfo['max_gap_h']
    t_win     = time.time()

    print(flush=True)
    print('═' * 64, flush=True)
    print(f'  {label}', flush=True)
    print('═' * 64, flush=True)

    df_w = filter_to_window(df_all, window_name)
    vc   = df_w.groupby('MMSI').size()
    df_w = df_w[df_w['MMSI'].isin(vc[vc >= 5].index)].copy()
    n_vessels = df_w['MMSI'].nunique()

    if n_vessels < MIN_VESSELS_PER_WINDOW:
        print(f"  ⚠️  선박 수 부족 ({n_vessels} < {MIN_VESSELS_PER_WINDOW}) → 스킵", flush=True)
        return None

    # _copy=False: df_w가 위에서 이미 .copy()된 상태이므로 함수 내부에서 다시 copy 불필요
    # (시간대별 ~300MB 절감). Drive에 ais_features.py 최신 버전이 올라가 있어야 함.
    df_w       = calculate_basic_features(df_w, max_gap_hours=max_gap_h, _copy=False)
    thresholds = compute_fleet_thresholds(df_w)
    print(f"  유효 선박  {n_vessels:,}척  ·  데이터 {len(df_w):,}행", flush=True)
    print(f"  임계값     갭 {thresholds['gap_hours']:.2f}h  ·  "
          f"저속 {thresholds['low_speed_knots']:.2f}kn  ·  "
          f"저속지속 {thresholds['slow_dur_hours']:.2f}h", flush=True)

    # shapely.contains_xy를 준비된 global geometry에 여러 스레드가 동시 호출하면
    # GEOS R-tree가 내부 캐시를 업데이트하는 과정에서 힙 손상 발생 가능.
    # → ThreadPoolExecutor 완전 제거, 순차 처리로 race condition 원천 차단.
    _load_coast()

    rows     = []
    log_step = max(50, n_vessels // 20)
    done     = 0
    for mmsi, vdf in df_w.groupby('MMSI', sort=False):
        vdf  = vdf.reset_index(drop=True)
        feat = extract_all_features(vdf, thresholds)
        feat['MMSI'] = mmsi
        if 'SHIP_TYPE_CAT' in vdf.columns:
            feat['SHIP_TYPE_CAT'] = vdf['SHIP_TYPE_CAT'].iloc[-1]
        rows.append(feat)
        done += 1
        if done % log_step == 0 or done == n_vessels:
            print(f"  feature 추출 {done:,}/{n_vessels:,} ({done*100//n_vessels}%)  "
                  f"RAM {_mem_gb():.2f}GB", flush=True)

    features = pd.DataFrame(rows).fillna(0)
    if 'SHIP_TYPE_CAT' not in features.columns:
        features['SHIP_TYPE_CAT'] = 'other'

    del df_w, rows
    gc.collect()

    # ── 모델 학습 + 결과 출력 ─────────────────────────────────
    combined = _fit_model(features.copy(), 'combined')
    if combined is None:
        return None
    _print_model_block('combined', combined['stats'])

    per_cat = {}
    for cat, feat_cat in features.groupby('SHIP_TYPE_CAT'):
        if cat == 'other':
            continue
        r = _fit_model(feat_cat.copy(), cat)
        if r:
            per_cat[cat] = r
            _print_model_block(cat, r['stats'])

    print('─' * 64, flush=True)
    print(f"  ⏱  {label} 소요: {_fmt_dur(time.time() - t_win)}", flush=True)

    return {'thresholds': thresholds, 'combined': combined, 'per_cat': per_cat}


# ── 모델 저장 ─────────────────────────────────────────────────

def _save_window_now(wname, res, ckpt_dir='.'):
    for fname, obj in [
        (f'ais_model_{wname}.pkl',       res['combined']['model']),
        (f'ais_scaler_{wname}.pkl',      res['combined']['scaler']),
        (f'ais_thresholds_{wname}.pkl',  res['thresholds']),
        (f'ais_calibration_{wname}.pkl', res['combined']['calib']),
    ]:
        joblib.dump(obj, os.path.join(ckpt_dir, fname))

    cats_saved = []
    for cat, r in res['per_cat'].items():
        for fname, obj in [
            (f'ais_model_{wname}_{cat}.pkl',       r['model']),
            (f'ais_scaler_{wname}_{cat}.pkl',      r['scaler']),
            (f'ais_calibration_{wname}_{cat}.pkl', r['calib']),
        ]:
            joblib.dump(obj, os.path.join(ckpt_dir, fname))
        cats_saved.append(cat)

    n_files = 4 + len(cats_saved) * 3
    print(f"  저장 완료: {n_files}개 pkl"
          + (f"  (combined + {', '.join(cats_saved)})" if cats_saved else ""),
          flush=True)
    return cats_saved


def _print_final_summary(trained_windows, trained_cats, ckpt_dir, t_total, t_parse, t_train):
    SHIP_CATS  = ['fishing', 'cargo', 'tanker', 'passenger']
    sep        = '═' * 64
    print(flush=True)
    print(sep, flush=True)
    print('  학습 완료 요약', flush=True)
    print(sep, flush=True)
    print(f"  학습 시간대   {len(trained_windows)}/3  "
          f"({', '.join(WINDOW_SHORT.get(w, w) for w in trained_windows)})",
          flush=True)
    print(flush=True)

    header = f"  {'시간대':<13}{'전체':>6}"
    for c in SHIP_CATS:
        header += f"  {SHIP_CAT_LABELS[c]:>6}"
    print(header, flush=True)
    print('  ' + '─' * (len(header) - 2), flush=True)
    for w in trained_windows:
        cats   = set(trained_cats.get(w, []))
        wlabel = f"{WINDOW_SHORT.get(w, w)} ({TIME_WINDOWS[w]['hours'][0]:02d}~{TIME_WINDOWS[w]['hours'][-1]+1:02d})"
        row    = f"  {wlabel:<13}{'✓':>6}"
        for c in SHIP_CATS:
            row += f"  {'✓' if c in cats else '·':>6}"
        print(row, flush=True)

    pkl_files = [f for f in os.listdir(ckpt_dir) if f.endswith('.pkl')]
    pkl_total = sum(os.path.getsize(os.path.join(ckpt_dir, f)) for f in pkl_files) / 1024 / 1024

    print(flush=True)
    print(f"  생성 파일     {len(pkl_files)}개 .pkl  ({pkl_total:.1f} MB)", flush=True)
    print(f"  저장 위치     {ckpt_dir}", flush=True)
    print(f"  소요 시간     {_fmt_dur(t_total)}  "
          f"(파싱 {_fmt_dur(t_parse)} · 학습 {_fmt_dur(t_train)})",
          flush=True)
    print(sep, flush=True)


# ── 메인 ──────────────────────────────────────────────────────

def main():
    t_start = time.time()

    if len(sys.argv) > 1:
        data_root = sys.argv[1]
    else:
        data_root = input("데이터 루트 폴더 경로: ").strip()

    if not os.path.isdir(data_root):
        print(f"❌ 폴더 없음: {data_root}", flush=True)
        sys.exit(1)

    ckpt_dir = _ckpt_dir()
    print(f"모델 저장 위치: {ckpt_dir}", flush=True)

    try:
        import psutil
        avail_gb = psutil.virtual_memory().available / 1024 ** 3
        total_gb = psutil.virtual_memory().total    / 1024 ** 3
        print(f"RAM: {avail_gb:.1f}GB 사용 가능 / {total_gb:.1f}GB 전체", flush=True)
        if avail_gb < 3:
            print("⚠️  RAM 부족 경고 (3GB 미만).", flush=True)
    except ImportError:
        pass

    files = collect_dat_files(data_root)
    if not files:
        print(f"❌ {data_root} 안에 .dat 파일이 없습니다.", flush=True)
        sys.exit(1)
    print(f"총 {len(files)}개 파일\n", flush=True)

    # ── 파싱 ──────────────────────────────────────────────────
    parse_cache      = os.path.join(ckpt_dir, 'parsed_all.parquet')
    PARSE_SAVE_EVERY = 200  # RAM 최적화: 500→200 (배치당 메모리 2.5× 감소)

    if os.path.exists(parse_cache):
        print(f"[1/3] 파싱 캐시 로드 (파싱 스킵)", flush=True)
        print(f"  ⚠️  데이터 변경 시 parsed_all.parquet 삭제 후 재실행", flush=True)
        df_all = pd.read_parquet(parse_cache)
        df_all = _ensure_compact_dtypes(df_all)  # 기존 float64 캐시 자동 변환
        print(f"  캐시: {df_all['MMSI'].nunique()}척 | {len(df_all):,}행", flush=True)
    else:
        print(f"[1/3] 파일 파싱 중... ({len(files)}개, 병렬 workers={MAX_PARSE_WORKERS})",
              flush=True)

        parse_errors = []
        batch_dfs    = []
        batch_num    = 0
        n_saved      = 0

        def _save_batch(dfs, num):
            bf = os.path.join(ckpt_dir, f'parsed_batch_{num:04d}.parquet')
            pd.concat(dfs, ignore_index=True).to_parquet(bf, index=False)

        total         = len(files)
        log_step      = max(50, min(total // 20, 500))
        next_log      = log_step
        t_parse_start = time.time()

        # spawn: fork 대신 새 인터프리터 시작 → C 라이브러리 힙 상태 복제 없음
        with ProcessPoolExecutor(max_workers=MAX_PARSE_WORKERS, mp_context=_SPAWN_CTX) as pool:
            futures = {pool.submit(_parse_one, fp): fp for fp in files}
            for i, fut in enumerate(as_completed(futures), start=1):
                fp  = futures[fut]
                res = fut.result()
                if res is None:
                    parse_errors.append(os.path.basename(fp))
                else:
                    batch_dfs.append(res)

                if len(batch_dfs) >= PARSE_SAVE_EVERY:
                    _save_batch(batch_dfs, batch_num)
                    batch_num += 1
                    n_saved   += len(batch_dfs)
                    batch_dfs  = []
                    gc.collect()  # 배치 저장 후 즉시 GC → 힙 단편화 방지

                if i >= next_log or i == total:
                    elapsed = time.time() - t_parse_start
                    rate    = i / elapsed if elapsed > 0 else 0
                    eta     = (total - i) / rate if rate > 0 else 0
                    pct     = i * 100 / total
                    print(f"  파싱 {i:>5,}/{total:,} ({pct:>5.1f}%)  "
                          f"속도 {rate:>4.1f}파일/s  "
                          f"ETA {_fmt_dur(eta)}  "
                          f"배치저장 {n_saved + len(batch_dfs):,}개",
                          flush=True)
                    next_log += log_step

        if batch_dfs:
            _save_batch(batch_dfs, batch_num)

        batch_files = sorted(glob.glob(os.path.join(ckpt_dir, 'parsed_batch_*.parquet')))
        if not batch_files:
            print("❌ 파싱된 파일이 없습니다.", flush=True)
            sys.exit(1)

        # pyarrow 병합: zero-copy concat → pandas concat 대비 피크 RAM 감소
        # fallback: pyarrow 없으면 pandas concat
        print(f"  배치 병합 중 ({len(batch_files)}개)...  RAM {_mem_gb():.2f}GB", flush=True)
        try:
            import pyarrow.parquet as pq
            import pyarrow as pa
            _tables = [pq.read_table(bf) for bf in batch_files]
            _table  = pa.concat_tables(_tables)
            del _tables
            gc.collect()
            df_all = _table.to_pandas()
            del _table
            gc.collect()
        except Exception:
            _batch_dfs = [pd.read_parquet(bf) for bf in batch_files]
            df_all = pd.concat(_batch_dfs, ignore_index=True)
            del _batch_dfs
            gc.collect()

        df_all = _ensure_compact_dtypes(df_all)  # 병합 즉시 다운캐스트 → 피크 RAM 감소
        gc.collect()
        df_all.drop_duplicates(subset=['MMSI', 'TIME'], inplace=True)
        gc.collect()
        df_all.sort_values(['MMSI', 'TIME'], inplace=True)
        df_all.reset_index(drop=True, inplace=True)
        gc.collect()
        print(f"  parquet 저장 중 (Drive 쓰기, 수 분 소요)...  RAM {_mem_gb():.2f}GB",
              flush=True)
        df_all.to_parquet(parse_cache, index=False)

        for bf in batch_files:
            os.remove(bf)
        print(f"  파싱 완료: {df_all['MMSI'].nunique()}척 | {len(df_all):,}행  "
              f"RAM {_mem_gb():.2f}GB", flush=True)
        if parse_errors:
            print(f"  파싱 실패 {len(parse_errors)}개: {parse_errors[:5]}", flush=True)

    t_parse_end = time.time()
    t_parse     = t_parse_end - t_start

    print(f"[준비] 해안선 버퍼 초기화...  RAM {_mem_gb():.2f}GB", flush=True)
    _load_coast()

    print(f"전체: {df_all['MMSI'].nunique()}척 | {len(df_all):,}행  RAM {_mem_gb():.2f}GB",
          flush=True)
    if 'SHIP_TYPE_CAT' in df_all.columns:
        cat_counts = df_all.groupby('SHIP_TYPE_CAT')['MMSI'].nunique()
        cat_str = '  ·  '.join(
            f"{SHIP_CAT_LABELS.get(k, k)} {v:,}" for k, v in cat_counts.items()
        )
        print(f"선종 분포: {cat_str}", flush=True)

    print(f"\n[2/3] 시간대별 모델 학습 중... (대상: {len(TIME_WINDOWS)}개 시간대)", flush=True)
    trained_cats    = {}
    trained_windows = []
    joblib.dump(FEATURE_COLS, os.path.join(ckpt_dir, 'feature_cols.pkl'))

    for wname in TIME_WINDOWS:
        result = train_one_window(df_all, wname, ckpt_dir)
        if result:
            cats = _save_window_now(wname, result, ckpt_dir)
            trained_cats[wname] = cats
            trained_windows.append(wname)
        # 명시적 해제: result (model + scaler + calib + per_cat 모델들)는 disk 저장 완료
        # 다음 시간대 학습 전에 메모리에서 즉시 제거
        del result
        gc.collect()

    # predict_vessel.py가 읽는 메타 파일 저장
    joblib.dump(trained_windows, os.path.join(ckpt_dir, 'trained_windows.pkl'))
    joblib.dump(trained_cats,    os.path.join(ckpt_dir, 'trained_cats.pkl'))

    if not trained_windows:
        print("❌ 학습된 시간대가 없습니다.", flush=True)
        sys.exit(1)

    t_total = time.time() - t_start
    t_train = t_total - t_parse
    _print_final_summary(trained_windows, trained_cats, ckpt_dir,
                         t_total, t_parse, t_train)


if __name__ == '__main__':
    main()
