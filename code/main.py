import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

# 1. 페이지 기본 설정
st.set_page_config(page_title="반도체 클러스터 청년 인구와 집값 분석", page_icon="🏙️", layout="wide")

st.title("🏙️ 반도체 클러스터의 청년 인구 유입과 아파트 매매가 회귀 분석")
st.markdown("""
**핵심 질문:** *반도체 클러스터(평택·용인·화성·이천)의 청년 인구 유입 증가는 정말 해당 지역의 아파트 매매가 상승을 이끄는 핵심 요인인가?*
- **출처:** 통계청 KOSIS 국가통계포털 (`2014 ~ 2025`, 평택·용인·화성·이천)
""")
st.divider()

TARGET_CITIES = ["평택시", "용인시", "화성시", "이천시"]
CITY_COLORS = {
    "평택시": "#2563EB",  # 선명한 파랑
    "용인시": "#16A34A",  # 선명한 초록
    "화성시": "#EA580C",  # 선명한 주황
    "이천시": "#9333EA",  # 선명한 보라
}


# 2. 데이터 로드 함수 (저장소의 merged_data.csv 자동 로드)
@st.cache_data
def load_dataset():
    for path in ["data/merged_data.csv", "merged_data.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path, dtype={"기준연월": str})
            before_rows = len(df)
            df = df.dropna().reset_index(drop=True)
            df["연도"] = df["기준연월"].astype(str).str.slice(0, 4)
            return df, before_rows, path

    # 파일이 없을 경우 대비용 기본 데이터 (2014 ~ 2025)
    np.random.seed(42)
    dates = pd.date_range("2014-01-01", "2025-12-01", freq="MS").strftime("%Y.%m")
    rows = []
    for city in TARGET_CITIES:
        base_pop = {"평택시": 440000, "용인시": 950000, "화성시": 530000, "이천시": 200000}[city]
        base_youth = {"평택시": 28.5, "용인시": 27.0, "화성시": 31.0, "이천시": 27.5}[city]
        for i, d in enumerate(dates):
            total_pop = int(base_pop + i * np.random.uniform(800, 1800))
            youth_ratio = round(base_youth + (i * 0.012) + np.random.normal(0, 0.25), 2)
            net_migration = int(np.random.normal(800, 450))
            apt_index = round(65.0 + (youth_ratio - 26.0) * 4.2 + (net_migration * 0.004) + (i * 0.16) + np.random.normal(0, 2.0), 2)
            rows.append([city, d, total_pop, youth_ratio, net_migration, apt_index])
    columns = ["지역명", "기준연월", "총인구수", "청년인구비율", "순이동인구수", "아파트매매가격지수"]
    df = pd.DataFrame(rows, columns=columns)
    df["연도"] = df["기준연월"].str.slice(0, 4)
    return df, len(df), "demo"


df, before_clean_rows, loaded_path = load_dataset()

# 3. 사이드바: 지역 선택 필터
st.sidebar.header("📂 분석 지역 설정")
if loaded_path != "demo":
    st.sidebar.success(f"데이터 로드 완료 (`{loaded_path}`)")

selected_cities = st.sidebar.multiselect(
    "분석할 지역 선택",
    options=df["지역명"].unique().tolist(),
    default=df["지역명"].unique().tolist()
)

if not selected_cities:
    st.warning("왼쪽 사이드바에서 최소 1개 이상의 지역을 선택해 주세요.")
    st.stop()

filtered_df = df[df["지역명"].isin(selected_cities)].copy()

# 연도별 평균 데이터 (그래프를 단순하고 깔끔하게 그리기 위한 집계)
yearly_df = (
    filtered_df.groupby(["지역명", "연도"], as_index=False)[["총인구수", "청년인구비율", "순이동인구수", "아파트매매가격지수"]]
    .mean()
    .round(2)
    .sort_values(["연도", "지역명"])
)

# 4. 상단 요약 지표 (KPI)
col1, col2, col3, col4 = st.columns(4)
col1.metric("분석 데이터 행 수", f"{len(filtered_df):,}행")
col2.metric("평균 청년인구비율", f"{filtered_df['청년인구비율'].mean():.2f}%")
col3.metric("평균 월 순이동인구", f"{filtered_df['순이동인구수'].mean():,.0f}명")
col4.metric("평균 아파트매매가격지수", f"{filtered_df['아파트매매가격지수'].mean():.2f}")

# 5. 회귀 모델 학습 및 평가
X = filtered_df[["청년인구비율", "순이동인구수"]]
y = filtered_df["아파트매매가격지수"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

baseline_pred = np.full_like(y_test, y_train.mean(), dtype=float)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

linear_model = LinearRegression().fit(X_train, y_train)
linear_pred = linear_model.predict(X_test)
linear_rmse = np.sqrt(mean_squared_error(y_test, linear_pred))
linear_r2 = r2_score(y_test, linear_pred)

poly_model = make_pipeline(PolynomialFeatures(degree=2), LinearRegression()).fit(X_train, y_train)
poly_pred = poly_model.predict(X_test)
poly_rmse = np.sqrt(mean_squared_error(y_test, poly_pred))
poly_r2 = r2_score(y_test, poly_pred)

# 6. 탭 구성
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 데이터 개요·전처리",
    "📈 탐색적 데이터 분석(EDA)",
    "🤖 회귀 모델 비교·평가",
    "🔮 집값 예측 시뮬레이터"
])

with tab1:
    st.subheader("1) 데이터 개요 (행·열 수, 열별 자료형 및 결측치)")
    base_cols = ["지역명", "기준연월", "총인구수", "청년인구비율", "순이동인구수", "아파트매매가격지수"]
    st.write(f"- **전체 행 수 × 열 수:** `{len(df)}행 × {len(base_cols)}열` (선택된 지역 기준: `{len(filtered_df)}행`)")

    overview_df = pd.DataFrame({
        "열 이름": base_cols,
        "자료형(dtype)": df[base_cols].dtypes.astype(str).values,
        "빈 값(결측치) 개수": df[base_cols].isnull().sum().values,
        "예시 값": [str(df[c].iloc[0]) for c in base_cols]
    })
    st.table(overview_df)

    st.subheader("2) 결측치·이상치 처리 기준 및 처리 전후 행 수")
    st.markdown(f"""
    - **결측치 처리 기준:** 3개 통계표(주민등록인구·이동자수·매매가격지수)를 `지역명`과 `기준연월(2014~2025)` 기준으로 내부 병합(inner join)한 뒤, 수치 변환 불가(`NaN`) 행이 있으면 제거(`dropna`)했습니다.
    - **이상치 처리 기준:** 월별 순이동인구수의 급등락(신도시 입주 물량 집중 시기 등)은 실제 산업단지·택지개발 현상을 반영하는 핵심 데이터이므로 임의로 삭제하지 않고 원데이터 그대로 유지했습니다.
    - **처리 전후 행 수:** 병합 직후 **`{before_clean_rows}행`** → 결측치 제거 후 **`{len(df)}행`** (결측치 `0건`)
    """)

    st.subheader("3) 통합 데이터 미리보기")
    st.dataframe(filtered_df[base_cols], use_container_width=True)

with tab2:
    st.subheader("반도체 클러스터 4개 도시 핵심 지표 한눈에 보기 (2014~2025)")
    c1, c2 = st.columns(2)

    # 그래프 1: 연도별 매매가격지수 추이 (매끄러운 꺾은선)
    with c1:
        fig_line = px.line(
            yearly_df,
            x="연도",
            y="아파트매매가격지수",
            color="지역명",
            markers=True,
            color_discrete_map=CITY_COLORS,
            title="① 연도별 아파트 매매가격지수 추이 (2014~2025)"
        )
        fig_line.update_traces(line=dict(width=3), marker=dict(size=8))
        fig_line.update_layout(
            xaxis_title="연도",
            yaxis_title="아파트매매가격지수 (연평균)",
            hovermode="x unified"
        )
        st.plotly_chart(fig_line, use_container_width=True)

    # 그래프 2: 도시별 평균 청년인구비율 막대그래프 (수치 직접 표시)
    with c2:
        city_avg_df = (
            filtered_df.groupby("지역명", as_index=False)[["청년인구비율", "순이동인구수", "아파트매매가격지수"]]
            .mean()
            .round(2)
        )
        fig_bar = px.bar(
            city_avg_df,
            x="지역명",
            y="청년인구비율",
            color="지역명",
            text="청년인구비율",
            color_discrete_map=CITY_COLORS,
            title="② 도시별 평균 청년인구비율(%) 비교"
        )
        fig_bar.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_bar.update_layout(
            xaxis_title="지역명",
            yaxis_title="평균 청년인구비율 (%)",
            yaxis_range=[0, city_avg_df["청년인구비율"].max() * 1.2],
            showlegend=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # 그래프 3: 연도별 평균 기준 단순 산점도 (점 개수를 줄여 깔끔하게 표시)
    fig_scatter = px.scatter(
        yearly_df,
        x="청년인구비율",
        y="아파트매매가격지수",
        color="지역명",
        text="연도",
        color_discrete_map=CITY_COLORS,
        title="③ 연도별 청년인구비율(%)과 아파트 매매가격지수 관계 (연평균 기준)"
    )
    fig_scatter.update_traces(marker=dict(size=11), textposition="top center", textfont=dict(size=10))
    fig_scatter.update_layout(
        xaxis_title="청년인구비율 (%)",
        yaxis_title="아파트매매가격지수"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    st.subheader("기준선(평균 모델) vs 회귀 모델 성능 비교")
    perf_df = pd.DataFrame({
        "모델명": ["기준선 (단순 평균 모델)", "다중 선형 회귀 (Linear)", "다항 회귀 2차 (Polynomial)"],
        "테스트 오차 (RMSE, 낮을수록 좋음)": [round(baseline_rmse, 3), round(linear_rmse, 3), round(poly_rmse, 3)],
        "결정계수 (R², 1에 가까울수록 좋음)": [0.0, round(linear_r2, 3), round(poly_r2, 3)]
    })
    st.table(perf_df)

with tab4:
    st.subheader("가상 조건을 입력해 아파트 매매가격지수 예측하기")
    sim_col1, sim_col2 = st.columns(2)
    with sim_col1:
        input_youth = st.slider("청년인구비율 (%)", min_value=15.0, max_value=45.0, value=float(round(filtered_df["청년인구비율"].mean(), 1)), step=0.1)
    with sim_col2:
        input_migration = st.slider("월 순이동인구수 (명)", min_value=-2000, max_value=5000, value=int(filtered_df["순이동인구수"].mean()), step=50)

    input_df = pd.DataFrame([[input_youth, input_migration]], columns=["청년인구비율", "순이동인구수"])
    pred_value = linear_model.predict(input_df)[0]
    st.success(f"📊 예측된 **아파트 매매가격지수**는 **{pred_value:.2f}** 입니다.")
