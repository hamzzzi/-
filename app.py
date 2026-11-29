import joblib
import pandas as pd

def load_artifact(filepath="co2_ndc_model.joblib"):
    return joblib.load(filepath)

def get_country_inputs():
    print("\n--- 분석 대상 국가의 거시·에너지 지표를 입력하세요 ---")
    country_name = input("1. 국가명 (예: 대한민국): ").strip() or "분석 대상국"
    gdp_billion = float(input("2. GDP [십억 달러($B), 예: 2500]: "))
    pop_million = float(input("3. 인구수 [백만 명, 예: 51.7]: "))
    energy_twh = float(input("4. 1차 에너지 소비량 [TWh, 예: 3500]: "))
    renewables_pct = float(input("5. 재생에너지 비중 [%, 예: 9.5]: "))
    return {
        "country_name": country_name,
        "gdp": gdp_billion * 1e9, "gdp_billion": gdp_billion,
        "population": pop_million * 1e6, "pop_million": pop_million,
        "primary_energy_consumption": energy_twh,
        "renewables_share_energy": renewables_pct,
    }

def predict_co2(model, features, data_dict):
    input_df = pd.DataFrame([{col: data_dict[col] for col in features}])
    return max(float(model.predict(input_df)[0]), 0.01)

def feature_a_predict_emission(model, features):
    print("\n[기능 A] 국가별 연간 이산화탄소(CO2) 배출량 예측")
    info = get_country_inputs()
    predicted_co2 = predict_co2(model, features, info)
    print(f"▶ [{info['country_name']}] 연간 예상 CO2 배출량: {predicted_co2:,.2f} 백만 톤")

if __name__ == "__main__":
    art = load_artifact()
    feature_a_predict_emission(art["model"], art["features"])