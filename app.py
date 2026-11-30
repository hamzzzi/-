import joblib
import pandas as pd


def load_artifact(filepath="co2_ndc_model.joblib"):
    """저장된 joblib 모델 및 메타데이터 로드"""
    try:
        return joblib.load(filepath)
    except FileNotFoundError:
        print(f"[오류] '{filepath}' 파일을 찾을 수 없습니다. 먼저 'model.py'를 실행해 주세요.")
        exit(1)


def get_country_inputs():
    """사용자로부터 국가 거시경제 및 에너지 지표 입력받기"""
    print("\n--- 분석 대상 국가의 거시·에너지 지표를 입력하세요 ---")
    country_name = input("1. 국가명 (예: 대한민국, 베트남, 가상국가A): ").strip() or "분석 대상국"
    gdp_billion = float(input("2. GDP [단위: 십억 달러($B), 예: 대한민국 약 2500]: "))
    pop_million = float(input("3. 인구수 [단위: 백만 명, 예: 대한민국 약 51.7]: "))
    energy_twh = float(input("4. 1차 에너지 소비량 [단위: TWh, 예: 대한민국 약 3500]: "))
    renewables_pct = float(input("5. 에너지 소비 중 재생에너지 비중 [단위: %, 예: 9.5]: "))

    return {
        "country_name": country_name,
        "gdp": gdp_billion * 1e9,
        "gdp_billion": gdp_billion,
        "population": pop_million * 1e6,
        "pop_million": pop_million,
        "primary_energy_consumption": energy_twh,
        "renewables_share_energy": renewables_pct,
    }


def predict_co2(model, features, data_dict):
    """입력 딕셔너리를 DataFrame으로 변환 후 CO2 배출량(백만 톤) 예측"""
    input_df = pd.DataFrame([{col: data_dict[col] for col in features}])
    pred = float(model.predict(input_df)[0])
    return max(pred, 0.01)


def feature_a_predict_emission(model, features):
    """[기능 A] 국가 지표 기반 연간 탄소 배출량 예측"""
    print("\n" + "=" * 60)
    print("[기능 A] 국가별 연간 이산화탄소(CO2) 배출량 예측")
    print("=" * 60)
    info = get_country_inputs()
    predicted_co2 = predict_co2(model, features, info)

    print("\n" + "-" * 60)
    print(f"▶ 분석 국가: {info['country_name']}")
    print(f"▶ 입력 조건: GDP ${info['gdp_billion']:,.1f}B | 인구 {info['pop_million']:,.1f}백만 명 | "
          f"에너지 {info['primary_energy_consumption']:,.1f} TWh | 재생에너지 {info['renewables_share_energy']:.1f}%")
    print(f"▶ 연간 예상 CO2 배출량: {predicted_co2:,.2f} 백만 톤 (Million Tonnes)")
    print("-" * 60)


def feature_b_ndc_simulation(model, features):
    """[기능 B] 국제 기후협약(NDC) 재생에너지 전환 감축 시뮬레이션"""
    print("\n" + "=" * 60)
    print("[기능 B] 국제 기후협약(NDC) 재생에너지 전환 감축 시뮬레이션")
    print("=" * 60)
    info = get_country_inputs()
    target_renewables = float(input("6. NDC 목표 재생에너지 비중 [단위: %, 현재보다 높은 값 입력]: "))
    carbon_price = float(input("7. 국제 탄소배출권 기준 가격 [단위: $/톤, 기본값 65]: ") or 65.0)

    current_co2 = predict_co2(model, features, info)

    sim_info = info.copy()
    sim_info["renewables_share_energy"] = target_renewables
    target_co2 = predict_co2(model, features, sim_info)

    reduction_mt = current_co2 - target_co2
    reduction_pct = (reduction_mt / current_co2) * 100 if current_co2 > 0 else 0
    economic_benefit_m = reduction_mt * carbon_price

    print("\n" + "-" * 60)
    print(f"▶ [{info['country_name']}] 파리협정 NDC 에너지 전환 시뮬레이션 결과")
    print(f"  • 재생에너지 비중 변화 : {info['renewables_share_energy']:.1f}%  --->  {target_renewables:.1f}%")
    print(f"  • 기존 예상 CO2 배출량 : {current_co2:,.2f} 백만 톤")
    print(f"  • 전환 후 예상 배출량  : {target_co2:,.2f} 백만 톤")
    if reduction_mt > 0:
        print(f"  • 연간 탄소 감축 효과  : {reduction_mt:,.2f} 백만 톤 감축 ({reduction_pct:.2f}% 감소)")
        print(f"  • 배출권 환산 경제편익 : 연간 약 ${economic_benefit_m:,.2f} 백만 달러 (단가 ${carbon_price}/t 기준)")
    else:
        print("  • 분석 결과: 입력된 목표 비중에서는 유의미한 감축 폭이 나타나지 않았습니다. 더 적극적인 감축 목표가 필요합니다.")
    print("-" * 60)


def feature_c_climate_responsibility(model, features, global_stats):
    """[기능 C] 1인당 배출량 및 기후 책임도(탄소 집약도) 등급 진단"""
    print("\n" + "=" * 60)
    print("[기능 C] 1인당 배출량 및 국제 기후 책임도(탄소 집약도) 진단")
    print("=" * 60)
    info = get_country_inputs()
    predicted_co2 = predict_co2(model, features, info)

    per_capita_ton = (predicted_co2 * 1e6) / info["population"]
    carbon_intensity = (predicted_co2 * 1e9) / info["gdp"]

    avg_pc = global_stats["avg_co2_per_capita"]
    avg_ci = global_stats["avg_carbon_intensity"]

    score = (per_capita_ton / avg_pc) * 0.5 + (carbon_intensity / avg_ci) * 0.5
    if score < 0.8:
        grade = "A등급 (저탄소 선도국)"
        advice = "국제사회 기후 리더십 발휘 및 개도국 대상 녹색기후기금(GCF)·기술 이전 외교 확대 권고"
    elif score < 1.3:
        grade = "B등급 (에너지 전환 양호국)"
        advice = "현행 감축 기조 유지 및 재생에너지·원전 등 무탄소 전원(CFE) 국제 협력 강화 권고"
    elif score < 2.0:
        grade = "C등급 (감축 노력 필요국)"
        advice = "화석연료 보조금 축소 및 산업 부문 탄소 집약도 개선을 위한 중기 NDC 상향 조정 필요"
    else:
        grade = "D등급 (고탄소 집중 관리국)"
        advice = "국제사회의 강력한 감축 압박 및 탄소국경조정제도(CBAM) 무역 리스크 직면, 즉각적 에너지 구조 개혁 필수"

    print("\n" + "-" * 60)
    print(f"▶ [{info['country_name']}] 국제 기후 책임도 진단 리포트 (기준연도: {global_stats['reference_year']})")
    print(f"  • 연간 예상 총 배출량   : {predicted_co2:,.2f} 백만 톤")
    print(f"  • 1인당 CO2 배출량     : {per_capita_ton:.2f} 톤/인 (세계 중앙값: {avg_pc:.2f} 톤/인)")
    print(f"  • GDP 대비 탄소 집약도 : {carbon_intensity:.2f} kg/$1,000 (세계 중앙값: {avg_ci:.2f} kg/$1,000)")
    print(f"  • 종합 기후 책임 등급  : {grade}")
    print(f"  • 기후외교 정책 권고   : {advice}")
    print("-" * 60)


def main():
    artifact = load_artifact()
    model = artifact["model"]
    features = artifact["features"]
    global_stats = artifact["global_stats"]
    r2 = artifact["metrics"]["r2"]

    while True:
        print("\n" + "=" * 60)
        print("   국제 기후외교(NDC) 탄소 배출량 예측 시뮬레이터 (CLI)")
        print(f"   [탑재 모델: Gradient Boosting Regressor | 검증 R² = {r2:.4f}]")
        print("=" * 60)
        print("  1. [기능 A] 국가 지표 기반 연간 CO2 배출량 예측")
        print("  2. [기능 B] 국제 기후협약(NDC) 재생에너지 전환 감축 시뮬레이션")
        print("  3. [기능 C] 1인당 배출량 및 기후 책임도(탄소 집약도) 등급 진단")
        print("  0. 프로그램 종료")
        print("=" * 60)

        choice = input("실행할 기능 번호를 선택하세요 (0~3): ").strip()

        if choice == "1":
            feature_a_predict_emission(model, features)
        elif choice == "2":
            feature_b_ndc_simulation(model, features)
        elif choice == "3":
            feature_c_climate_responsibility(model, features, global_stats)
        elif choice == "0":
            print("시뮬레이터를 종료합니다.")
            break
        else:
            print("[안내] 0부터 3 사이의 번호를 입력해 주세요.")


if __name__ == "__main__":
    main()