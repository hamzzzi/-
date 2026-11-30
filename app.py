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


def main():
    artifact = load_artifact()
    model = artifact["model"]
    features = artifact["features"]

    while True:
        print("\n=== 기후외교 시뮬레이터 (기능 A, B 구현 단계) ===")
        print("1. [기능 A] 연간 CO2 배출량 예측")
        print("2. [기능 B] NDC 재생에너지 전환 감축 시뮬레이션")
        print("0. 종료")
        choice = input("번호 선택: ").strip()
        if choice == "1":
            feature_a_predict_emission(model, features)
        elif choice == "2":
            feature_b_ndc_simulation(model, features)
        elif choice == "0":
            break


if __name__ == "__main__":
    main()