import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_and_prepare_data():
    """Our World in Data(OWID) 공식 CO2 및 에너지 데이터셋 수집·병합 및 정제"""
    co2_url = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
    energy_url = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"

    print("데이터셋을 불러오는 중입니다... (Our World in Data CO2 & Energy)")
    df_co2 = pd.read_csv(co2_url)
    df_energy = pd.read_csv(
        energy_url,
        usecols=["iso_code", "year", "primary_energy_consumption", "renewables_share_energy"],
    )

    # 2000년 이후 개별 주권국가 데이터만 추출 (World, Asia 등 지역 합계 행 제외)
    df_co2 = df_co2[(df_co2["year"] >= 2000) & (df_co2["iso_code"].notna())].copy()
    df_co2 = df_co2[~df_co2["iso_code"].str.startswith("OWID_", na=False)]

    # CO2 데이터와 에너지 데이터 병합
    df = pd.merge(
        df_co2[["iso_code", "year", "gdp", "population", "co2"]],
        df_energy,
        on=["iso_code", "year"],
        how="inner",
    )

    features = [
        "gdp",                        # GDP (국제 달러)
        "population",                 # 인구수 (명)
        "primary_energy_consumption", # 1차 에너지 소비량 (TWh)
        "renewables_share_energy",    # 에너지 소비 중 재생에너지 비중 (%)
    ]
    target = "co2"                    # 연간 CO2 배출량 (백만 톤)

    # 타겟 및 핵심 에너지 변수가 존재하는 행 필터링
    df_clean = df.dropna(subset=[target, "primary_energy_consumption", "renewables_share_energy"]).copy()

    X = df_clean[features]
    y = df_clean[target]

    # 기능 C(국제 평균 비교)에서 활용할 최신 연도 기준 전 세계 평균 통계 산출
    latest_year = df_clean["year"].max()
    latest_df = df_clean[df_clean["year"] == latest_year]
    global_stats = {
        "reference_year": int(latest_year),
        "avg_co2_per_capita": float((latest_df["co2"] * 1e6 / latest_df["population"]).median()),
        "avg_carbon_intensity": float((latest_df["co2"] * 1e9 / latest_df["gdp"]).median()),  # kg CO2 / $1,000
    }

    return X, y, features, global_stats


def train_and_evaluate():
    X, y, features, global_stats = load_and_prepare_data()

    # 학습/테스트 데이터 분할 (8:2)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 비교할 4가지 회귀 모델 파이프라인 정의 (결측치 중앙값 대체 + 표준화 스케일링)
    models = {
        "Linear Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]),
        "Ridge Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", RandomForestRegressor(n_estimators=150, random_state=42)),
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", GradientBoostingRegressor(random_state=42)),
        ]),
    }

    print("\n" + "=" * 65)
    print(f"{'모델명':<22} | {'R² (결정계수)':<12} | {'MAE':<10} | {'RMSE':<10}")
    print("=" * 65)

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        print(f"{name:<22} | {r2:<14.4f} | {mae:<10.2f} | {rmse:<10.2f}")

    # Gradient Boosting 모델 하이퍼파라미터 튜닝 (GridSearchCV)
    print("\n[튜닝 진행] Gradient Boosting 모델 GridSearchCV 최적화 중...")
    gb_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", GradientBoostingRegressor(random_state=42)),
    ])

    param_grid = {
        "regressor__n_estimators": [100, 200],
        "regressor__learning_rate": [0.05, 0.1],
        "regressor__max_depth": [3, 4],
    }

    grid_search = GridSearchCV(
        gb_pipeline, param_grid, cv=5, scoring="r2", n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    final_preds = best_model.predict(X_test)
    final_r2 = r2_score(y_test, final_preds)
    final_mae = mean_absolute_error(y_test, final_preds)
    final_rmse = np.sqrt(mean_squared_error(y_test, final_preds))

    print(f"최적 하이퍼파라미터: {grid_search.best_params_}")
    print(f"최종 튜닝 모델 성능 -> R²: {final_r2:.4f}, MAE: {final_mae:.2f}, RMSE: {final_rmse:.2f}")

    if final_r2 < 0.80:
        raise ValueError("모델 정확도(R²)가 0.80 미만입니다. 피처 구성을 재검토하세요.")

    # 모델과 메타데이터(피처명, 전 세계 기준 통계)를 함께 joblib으로 저장
    artifact = {
        "model": best_model,
        "features": features,
        "global_stats": global_stats,
        "metrics": {"r2": final_r2, "mae": final_mae, "rmse": final_rmse},
    }
    joblib.dump(artifact, "co2_ndc_model.joblib")
    print("\n[저장 완료] 'co2_ndc_model.joblib' 파일이 성공적으로 생성되었습니다.")


if __name__ == "__main__":
    train_and_evaluate()