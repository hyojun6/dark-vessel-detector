"""
AIS 이상 선박 예측 스크립트 (시간대별 + 선종별 모델 사용)

입력 선박의 주요 운항 시간대와 선종을 자동 감지하고,
해당 시간대/선종 모델로 비교 · 판단합니다.

실행:
    python predict_vessel.py path/to/vessel_data.dat
"""

import sys
import os
import joblib
import numpy as np
import pandas as pd
import warnings

from ais_parser   import parse_dat_file, ship_type_category
from ais_features import (
    TIME_WINDOWS,
    filter_to_window,
    detect_dominant_window,
    calculate_basic_features,
    extract_all_features,
    FEATURE_COLS,
    CRITERION_FEATURES,
    CRITERION_NAMES,
)
from train_model import final_score, _ckpt_dir

warnings.filterwarnings('ignore')

MODEL_DIR = _ckpt_dir()

_artifacts_cache = {}  # (window_name, ship_type_cat) → artifacts dict

MIN_OBS_HOURS      = 1.0
LOW_CONF_OBS_HOURS = 6.0

SHIP_TYPE_LABELS = {
    'fishing'  : '어선',
    'cargo'    : '화물선',
    'tanker'   : '탱커',
    'passenger': '여객선',
    'other'    : '기타/미상',
    'combined' : '통합',
}


# ── 입력 로드 (파일 또는 폴더) ───────────────────────────────

def load_input(path):
    """단일 .dat 파일 또는 폴더(내부 .dat 전체) 로드"""
    if os.path.isfile(path):
        return parse_dat_file(path)

    if os.path.isdir(path):
        dfs = []
        files = sorted(f for f in os.listdir(path) if f.endswith('.dat'))
        if not files:
            print(f"❌ {path} 안에 .dat 파일이 없습니다.")
            sys.exit(1)
        # 다수 파일은 파일별 로그 끄고 요약만 출력
        for fname in files:
            try:
                dfs.append(parse_dat_file(os.path.join(path, fname), verbose=False))
            except Exception:
                continue
        if not dfs:
            print(f"❌ {path} 안에서 파싱 가능한 파일이 없습니다.")
            sys.exit(1)
        df = pd.concat(dfs, ignore_index=True)
        df = df.drop_duplicates(subset=['MMSI', 'TIME'])
        df = df.sort_values(['MMSI', 'TIME']).reset_index(drop=True)
        print(f"폴더 로드 완료: {len(files)}개 파일 | "
              f"{df['MMSI'].nunique()}척 | {len(df):,}행")
        return df

    print(f"❌ 경로를 찾을 수 없습니다: {path}")
    sys.exit(1)


# ── 모델 로드 ─────────────────────────────────────────────────

def load_window_artifacts(window_name, ship_type_cat='other'):
    """선종별 모델 우선 사용, 없으면 통합(combined) 모델 fallback.
    동일 (window, ship_type) 조합은 캐시에서 즉시 반환 (반복 disk 읽기 방지).
    """
    key = (window_name, ship_type_cat)
    if key in _artifacts_cache:
        return _artifacts_cache[key]

    prefix     = window_name
    used_label = 'combined'

    if ship_type_cat != 'other':
        cat_path = os.path.join(MODEL_DIR, f'ais_model_{window_name}_{ship_type_cat}.pkl')
        if os.path.exists(cat_path):
            prefix     = f'{window_name}_{ship_type_cat}'
            used_label = ship_type_cat

    def _load(fname):
        return joblib.load(os.path.join(MODEL_DIR, fname))

    try:
        arts = {
            'model'     : _load(f'ais_model_{prefix}.pkl'),
            'scaler'    : _load(f'ais_scaler_{prefix}.pkl'),
            'thresholds': _load(f'ais_thresholds_{window_name}.pkl'),
            'calib'     : _load(f'ais_calibration_{prefix}.pkl'),
            'feat_cols' : _load('feature_cols.pkl'),
            'used_cat'  : used_label,
        }
    except FileNotFoundError as e:
        print(f"❌ {window_name} 시간대 모델 없음: {e}")
        print("   train_model.py 를 먼저 실행하세요.")
        sys.exit(1)

    _artifacts_cache[key] = arts
    return arts


def load_trained_windows():
    try:
        return joblib.load(os.path.join(MODEL_DIR, 'trained_windows.pkl'))
    except FileNotFoundError:
        print("❌ trained_windows.pkl 없음. train_model.py 를 먼저 실행하세요.")
        sys.exit(1)


# ── 출력 ─────────────────────────────────────────────────────

def risk_label(score):
    if score >= 75: return "🔴 고위험"
    if score >= 55: return "🟡 중위험"
    if score >= 35: return "🟠 주의"
    return "🟢 정상"


def confidence_label(obs_hours):
    if obs_hours < MIN_OBS_HOURS:
        return f"⛔ 데이터 부족 ({obs_hours:.1f}h)"
    if obs_hours < LOW_CONF_OBS_HOURS:
        return f"⚠️  낮음 ({obs_hours:.1f}h 관측)"
    return f"✅ 정상 ({obs_hours:.1f}h 관측)"


def print_report(mmsi, feat, score, if_pct, c_scores,
                 obs_hours, window_name, window_counts,
                 ship_type_cat, used_model):
    sep    = '━' * 56
    wlabel = TIME_WINDOWS[window_name]['label']
    stype  = SHIP_TYPE_LABELS.get(ship_type_cat, ship_type_cat)
    mtype  = SHIP_TYPE_LABELS.get(used_model, used_model)

    print(f"\n{sep}")
    print(f"  선박 MMSI      : {mmsi}")
    print(f"  선종           : {stype}  (비교 모델: {mtype})")
    print(f"  관측 시간      : {obs_hours:.1f}시간  {confidence_label(obs_hours)}")
    print(f"  비교 시간대    : {wlabel}")

    total = sum(window_counts.values()) or 1
    parts = [f"{TIME_WINDOWS[w]['label'].split('(')[0].strip()}"
             f"({window_counts[w]/total*100:.0f}%)"
             for w in TIME_WINDOWS]
    print(f"  운항 분포      : {' | '.join(parts)}")
    print(sep)

    bar_len = 30
    filled  = int(score / 100 * bar_len)
    bar     = '█' * filled + '░' * (bar_len - filled)
    print(f"\n  최종 의심 점수  {score:>3d}/100  {risk_label(score)}")
    print(f"  [{bar}]")
    print(f"  (IF 이상 점수: {if_pct}점,  비교 대상: {wlabel} {mtype} 선단)\n")

    # 다기준 동시 발동 표시
    triggered = [k for k, s in c_scores.items() if s >= 60]
    if len(triggered) >= 2:
        bonus = (len(triggered) - 1) * 5
        print(f"  ⚠️  다기준 동시 발동 {len(triggered)}개 → +{bonus}점 보너스 적용\n")

    print(f"  {'기준':<24}{'점수':>5}   {'바':<22}")
    print(f"  {'─'*52}")
    for k, name in CRITERION_NAMES.items():
        s      = c_scores[k]
        filled = int(s / 100 * 20)
        bar    = '█' * filled + '░' * (20 - filled)
        flag   = ' ◀' if s >= 60 else ''
        print(f"  {name:<24}{s:>4d}점   [{bar}]{flag}")

    print(f"\n  {'Feature':<28}{'값':>10}")
    print(f"  {'─'*40}")
    detail = {
        'GAP_FREQ_PER_HOUR'   : f"{feat['GAP_FREQ_PER_HOUR']:.3f} 회/h",
        'GAP_MAX_HOURS'       : f"{feat['GAP_MAX_HOURS']:.2f} h",
        'GAP_TOTAL_RATIO'     : f"{feat['GAP_TOTAL_RATIO']*100:.1f} %",
        'GAP_NEAR_COAST_RATIO': f"{feat['GAP_NEAR_COAST_RATIO']*100:.1f} %",
        'GAP_MOVE_RATIO_MAX'  : f"{feat['GAP_MOVE_RATIO_MAX']:.2f} 배",
        'GAP_TELEPORT_RATE'   : f"{feat['GAP_TELEPORT_RATE']:.3f} 회/h",
        'LINEARITY'           : f"{feat['LINEARITY']:.4f}",
        'CURVATURE_STD'       : f"{feat['CURVATURE_STD']:.2f} °",
        'SLOW_RATIO'          : f"{feat['SLOW_RATIO']*100:.1f} %",
        'SLOW_DURATION_MAX'   : f"{feat['SLOW_DURATION_MAX']:.2f} h",
        'SLOW_BOUT_RATE'      : f"{feat['SLOW_BOUT_RATE']:.3f} 회/h",
        'TOTAL_KM'            : f"{feat.get('TOTAL_KM', 0):.1f} km",
        'MEDIAN_SPEED'        : f"{feat.get('MEDIAN_SPEED', 0):.2f} kn",
    }
    for k, v in detail.items():
        print(f"  {k:<28}{v:>10}")
    print(f"{sep}\n")


# ── 메인 ─────────────────────────────────────────────────────

def main():
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = input("판단할 선박 데이터 파일 또는 폴더 경로: ").strip()

    trained_windows = load_trained_windows()

    print("\n[1/3] 데이터 파싱 중...")
    df = load_input(filepath)

    vessel_groups = list(df.groupby('MMSI', sort=False))
    print(f"총 선박 수: {len(vessel_groups)}척\n")

    results = []
    for mmsi, vdf_raw in vessel_groups:
        vdf_raw = vdf_raw.reset_index(drop=True)

        if len(vdf_raw) < 5:
            print(f"⚠️  MMSI {mmsi} → 포인트 부족 ({len(vdf_raw)}개) 스킵")
            continue

        # 선종 감지
        if 'SHIP_TYPE_CAT' in vdf_raw.columns:
            ship_type_cat = vdf_raw['SHIP_TYPE_CAT'].mode()[0]
        else:
            ship_type_cat = 'other'

        # 주요 운항 시간대 감지
        dominant_window, window_counts = detect_dominant_window(vdf_raw)
        if dominant_window not in trained_windows:
            fallback = max(trained_windows, key=lambda w: window_counts.get(w, 0))
            print(f"  ℹ️  MMSI {mmsi}: {dominant_window} 미학습 → {fallback} 사용")
            dominant_window = fallback

        # 선종별/시간대 모델 로드
        arts       = load_window_artifacts(dominant_window, ship_type_cat)
        max_gap_h  = TIME_WINDOWS[dominant_window]['max_gap_h']
        thresholds = arts['thresholds']

        vdf_w = filter_to_window(vdf_raw, dominant_window)
        if len(vdf_w) < 5:
            print(f"⚠️  MMSI {mmsi} → {dominant_window} 시간대 포인트 부족 스킵")
            continue

        print(f"[2/3] MMSI {mmsi} 기본 지표 계산 중...")
        vdf_w = calculate_basic_features(vdf_w, max_gap_hours=max_gap_h)

        print(f"[3/3] MMSI {mmsi} 이상 탐지 중...")
        feat      = extract_all_features(vdf_w, thresholds)
        obs_hours = feat['OBS_HOURS']

        if obs_hours < MIN_OBS_HOURS:
            print(f"⚠️  MMSI {mmsi} → 관측 시간 부족 ({obs_hours:.2f}h) 스킵\n")
            continue

        # 정박/계류 선박 판별
        if feat['TOTAL_KM'] < 2.0 and feat['MEDIAN_SPEED'] < 0.5:
            stype = SHIP_TYPE_LABELS.get(ship_type_cat, ship_type_cat)
            print(f"  ⚓ MMSI {mmsi} [{stype}]: 정박/계류 "
                  f"(이동 {feat['TOTAL_KM']:.2f}km, 중앙속도 {feat['MEDIAN_SPEED']:.2f}kn) → 스킵")
            results.append({
                'MMSI'      : mmsi,
                'SCORE'     : '-',
                'GRADE'     : '⚓ 정박/계류',
                'SHIP_TYPE' : SHIP_TYPE_LABELS.get(ship_type_cat, ship_type_cat),
                'TIME_ZONE' : TIME_WINDOWS[dominant_window]['label'],
                'OBS_H'     : round(obs_hours, 1),
            })
            continue

        X_new    = np.array([[feat.get(c, 0) for c in arts['feat_cols']]])
        X_scaled = arts['scaler'].transform(X_new)
        if_raw   = arts['model'].score_samples(X_scaled)[0]

        score, if_pct, c_scores = final_score(if_raw, feat, arts['calib'])

        print_report(mmsi, feat, score, if_pct, c_scores,
                     obs_hours, dominant_window, window_counts,
                     ship_type_cat, arts['used_cat'])

        results.append({
            'MMSI'      : mmsi,
            'SCORE'     : score,
            'GRADE'     : risk_label(score),
            'SHIP_TYPE' : SHIP_TYPE_LABELS.get(ship_type_cat, ship_type_cat),
            'TIME_ZONE' : TIME_WINDOWS[dominant_window]['label'],
            'OBS_H'     : round(obs_hours, 1),
        })

    if results:
        scored   = [r for r in results if isinstance(r['SCORE'], int)]
        anchored = [r for r in results if r['SCORE'] == '-']

        summary = pd.DataFrame(scored).sort_values('SCORE', ascending=False)
        print('━' * 64)
        print(f' 전체 요약 (의심도 순)  — 채점 {len(scored)}척 / 정박 제외 {len(anchored)}척')
        print('━' * 64)
        print(summary.to_string(index=False))

        if anchored:
            print(f'\n⚓ 정박/계류 선박 ({len(anchored)}척): '
                  + ', '.join(str(r['MMSI']) for r in anchored[:10])
                  + ('...' if len(anchored) > 10 else ''))


if __name__ == '__main__':
    main()
