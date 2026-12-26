
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# -----------------------------
# 기본 설정
# -----------------------------
st.set_page_config(
    page_title="균근균-식물 공생 시뮬레이터",
    page_icon="🌱",
    layout="wide"
)


# -----------------------------
# 변수 및 지표 설정
# -----------------------------
FEATURES = [
    "phosphorus",
    "moisture",
    "carbon",
    "connectivity"
]

TARGETS = [
    "p_transfer",
    "carbon_transfer",
    "growth"
]

TARGET_LABELS = [
    "균근균을 통한 인 공급 지표",
    "식물의 탄소 제공 지표",
    "생장 반응 지표"
]


# -----------------------------
# 가상 데이터 생성 및 AI 모델 학습
# -----------------------------
@st.cache_resource
def train_model():

    rng = np.random.default_rng(42)
    n = 3000

    df = pd.DataFrame({
        "phosphorus": rng.uniform(0, 100, n),
        "moisture": rng.uniform(0, 100, n),
        "carbon": rng.uniform(0, 100, n),
        "connectivity": rng.uniform(0, 100, n)
    })

    fungal_activity = (
        (0.25 + 0.75 * df["moisture"] / 100)
        * (0.35 + 0.65 * df["carbon"] / 100)
        * (0.40 + 0.60 * df["connectivity"] / 100)
    )

    df["p_transfer"] = (
        100
        * (1 - df["phosphorus"] / 100)
        * fungal_activity
    )

    df["carbon_transfer"] = (
        df["carbon"]
        * (0.30 + 0.70 * (1 - df["phosphorus"] / 100))
        * (0.50 + 0.50 * df["connectivity"] / 100)
        * (0.25 + 0.75 * df["moisture"] / 100)
    )

    df["growth"] = (
        20
        + 0.35 * df["phosphorus"]
        + 0.45 * df["p_transfer"]
        + 0.15 * df["moisture"]
        - 0.20 * df["carbon_transfer"]
    ).clip(0, 100)

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES],
        df[TARGETS],
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=120,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = []

    for i, label in enumerate(TARGET_LABELS):
        metrics.append({
            "지표": label,
            "MAE": mean_absolute_error(
                y_test.iloc[:, i],
                predictions[:, i]
            ),
            "R²": r2_score(
                y_test.iloc[:, i],
                predictions[:, i]
            )
        })

    return model, pd.DataFrame(metrics), df


model, metrics_df, training_data = train_model()


# -----------------------------
# 제목 및 설명
# -----------------------------
st.title("🌱 균근균과 식물의 공생 시뮬레이터")

st.write(
    "토양 환경과 공생 네트워크 조건을 조절하고, "
    "가상 데이터로 학습한 모델이 물질 교환 관련 지표를 "
    "어떻게 추정하는지 살펴보는 프로그램입니다."
)

st.info(
    "주의: 현재 모델은 실제 실험·관측 자료가 아닌 "
    "임의의 가상 데이터와 가정식으로 학습됩니다. "
    "결과는 실제 물질 이동량이 아니라 "
    "프로그램에서 정의한 상대적 시뮬레이션 지표입니다."
)


# -----------------------------
# 환경 조건 조절
# -----------------------------
st.sidebar.header("환경 조건 조절")

phosphorus = st.sidebar.slider(
    "이용 가능한 인산염 수준",
    0, 100, 50, 5
)

moisture = st.sidebar.slider(
    "토양 수분 수준",
    0, 100, 60, 5
)

carbon = st.sidebar.slider(
    "식물의 탄소 공급 수준",
    0, 100, 70, 5
)

connectivity = st.sidebar.slider(
    "공생 네트워크 연결 정도",
    0, 100, 60, 5
)


# -----------------------------
# AI 모델 예측
# -----------------------------
input_df = pd.DataFrame([{
    "phosphorus": phosphorus,
    "moisture": moisture,
    "carbon": carbon,
    "connectivity": connectivity
}])

pred = model.predict(input_df)[0]

p_transfer, carbon_transfer, growth = [
    float(x) for x in pred
]


# -----------------------------
# 현재 환경 조건
# -----------------------------
st.subheader("현재 환경 조건")

c1, c2, c3, c4 = st.columns(4)

c1.metric("인산염 수준", phosphorus)
c2.metric("토양 수분", moisture)
c3.metric("탄소 공급", carbon)
c4.metric("네트워크 연결", connectivity)


# -----------------------------
# 예측 결과
# -----------------------------
st.subheader("AI 모델의 시뮬레이션 결과")

r1, r2, r3 = st.columns(3)

r1.metric(
    "인 공급 지표",
    f"{p_transfer:.1f} / 100"
)

r2.metric(
    "탄소 제공 지표",
    f"{carbon_transfer:.1f} / 100"
)

r3.metric(
    "생장 반응 지표",
    f"{growth:.1f} / 100"
)


# -----------------------------
# 네트워크 시각화
# -----------------------------
st.subheader("식물-균근균 공생 네트워크")

st.caption(
    "연결 구조는 연결 정도를 시각화하기 위한 예시이며, "
    "실제 토양에서 관찰한 균사 연결 자료는 아닙니다."
)

plants = [
    "식물 1",
    "식물 2",
    "식물 3",
    "식물 4"
]

fungi = [
    "균근균 A",
    "균근균 B",
    "균근균 C"
]

possible_edges = [
    ("식물 1", "균근균 A"),
    ("식물 1", "균근균 B"),
    ("식물 2", "균근균 A"),
    ("식물 2", "균근균 C"),
    ("식물 3", "균근균 B"),
    ("식물 3", "균근균 C"),
    ("식물 4", "균근균 A"),
    ("식물 4", "균근균 B"),
    ("식물 4", "균근균 C")
]

edge_count = int(round(1 + 8 * connectivity / 100))
selected_edges = possible_edges[:edge_count]

positions = {
    "식물 1": (0, 3),
    "식물 2": (0, 2),
    "식물 3": (0, 1),
    "식물 4": (0, 0),
    "균근균 A": (2, 2.7),
    "균근균 B": (2, 1.5),
    "균근균 C": (2, 0.3)
}

edge_x = []
edge_y = []

for source, target in selected_edges:
    x0, y0 = positions[source]
    x1, y1 = positions[target]

    edge_x.extend([x0, x1, None])
    edge_y.extend([y0, y1, None])

fig_network = go.Figure()

# 연결선
fig_network.add_trace(
    go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(
            width=3,
            color="#64748B"
        ),
        hoverinfo="none",
        showlegend=False
    )
)

# 식물 노드
fig_network.add_trace(
    go.Scatter(
        x=[positions[p][0] for p in plants],
        y=[positions[p][1] for p in plants],
        mode="markers+text",
        text=plants,
        textposition="middle center",
        textfont=dict(
            size=16,
            color="#123B25"
        ),
        marker=dict(
            size=48,
            color="#A8E6B0",
            line=dict(
                width=3,
                color="#26733B"
            )
        ),
        name="식물",
        hovertemplate="%{text}<extra></extra>"
    )
)

# 균근균 노드
fig_network.add_trace(
    go.Scatter(
        x=[positions[f][0] for f in fungi],
        y=[positions[f][1] for f in fungi],
        mode="markers+text",
        text=fungi,
        textposition="middle center",
        textfont=dict(
            size=16,
            color="#173B63"
        ),
        marker=dict(
            size=48,
            color="#A9D7FF",
            line=dict(
                width=3,
                color="#28639A"
            )
        ),
        name="균근균",
        hovertemplate="%{text}<extra></extra>"
    )
)

fig_network.update_layout(
    title=dict(
        text="식물과 균근균 사이의 공생 연결 구조",
        font=dict(
            size=21,
            color="#222222"
        )
    ),
    xaxis=dict(
        visible=False,
        range=[-0.8, 2.8]
    ),
    yaxis=dict(
        visible=False,
        range=[-0.6, 3.6]
    ),
    height=500,
    plot_bgcolor="#FFFFFF",
    paper_bgcolor="#FFFFFF",
    legend=dict(
        orientation="h",
        y=-0.12,
        font=dict(
            size=15,
            color="#222222"
        )
    ),
    margin=dict(
        l=40,
        r=40,
        t=80,
        b=65
    )
)

st.plotly_chart(
    fig_network,
    use_container_width=True,
    config={"displayModeBar": False}
)

st.write(
    f"현재 네트워크 연결 수: {len(selected_edges)}개"
)


# -----------------------------
# 예측 결과 막대그래프
# -----------------------------
st.subheader("예측 지표 비교")

result_df = pd.DataFrame({
    "지표": [
        "인 공급",
        "탄소 제공",
        "생장 반응"
    ],
    "예측값": [
        p_transfer,
        carbon_transfer,
        growth
    ]
})

fig_bar = go.Figure()

fig_bar.add_trace(
    go.Bar(
        x=result_df["지표"],
        y=result_df["예측값"],
        text=[f"{v:.1f}" for v in result_df["예측값"]],
        textposition="outside",
        marker_color=[
            "#77B5A3",
            "#82A9D9",
            "#E8BD76"
        ],
        textfont=dict(
            color="#222222",
            size=14
        )
    )
)

fig_bar.update_layout(
    title=dict(
        text="현재 환경 조건에서의 예측 결과",
        font=dict(size=21, color="#222222")
    ),
    xaxis_title="예측 지표",
    yaxis_title="상대적 지표값",
    yaxis=dict(
        range=[0, 115],
        tickfont=dict(color="#222222")
    ),
    xaxis=dict(
        tickfont=dict(color="#222222")
    ),
    height=420,
    showlegend=False,
    plot_bgcolor="#FFFFFF",
    paper_bgcolor="#FFFFFF"
)

st.plotly_chart(
    fig_bar,
    use_container_width=True,
    config={"displayModeBar": False}
)


# -----------------------------
# 인산염 수준 변화 비교
# -----------------------------
st.subheader("환경 조건 변화에 따른 결과 비교")

st.write(
    "현재 조건을 기준으로 인산염 수준만 바꾸어 "
    "예측 결과를 비교할 수 있습니다."
)

comparison_p = st.slider(
    "비교할 인산염 수준",
    0, 100, 80, 5,
    key="comparison_p"
)

comparison_input = input_df.copy()
comparison_input.loc[0, "phosphorus"] = comparison_p

comparison_pred = model.predict(
    comparison_input
)[0]

comparison_df = pd.DataFrame({
    "지표": [
        "인 공급",
        "탄소 제공",
        "생장 반응"
    ],
    "현재 조건": pred,
    "비교 조건": comparison_pred
})

fig_compare = go.Figure()

fig_compare.add_trace(
    go.Bar(
        name="현재 조건",
        x=comparison_df["지표"],
        y=comparison_df["현재 조건"],
        marker_color="#82A9D9"
    )
)

fig_compare.add_trace(
    go.Bar(
        name="비교 조건",
        x=comparison_df["지표"],
        y=comparison_df["비교 조건"],
        marker_color="#E8BD76"
    )
)

fig_compare.update_layout(
    title=dict(
        text="현재 조건과 인산염 변경 조건 비교",
        font=dict(size=21, color="#222222")
    ),
    xaxis_title="예측 지표",
    yaxis_title="상대적 지표값",
    barmode="group",
    height=430,
    plot_bgcolor="#FFFFFF",
    paper_bgcolor="#FFFFFF",
    font=dict(color="#222222")
)

st.plotly_chart(
    fig_compare,
    use_container_width=True,
    config={"displayModeBar": False}
)

st.dataframe(
    comparison_df.set_index("지표").round(2),
    use_container_width=True
)


# -----------------------------
# AI 모델 성능 확인
# -----------------------------
with st.expander("AI 모델 성능 및 학습 데이터 확인"):

    st.write(
        "아래 성능은 가상 데이터를 학습용과 평가용으로 "
        "나누어 평가한 결과입니다. 실제 자연현상에 대한 "
        "예측 정확도를 의미하지 않습니다."
    )

    st.dataframe(
        metrics_df.round(3),
        use_container_width=True
    )

    st.write("가상 학습 데이터 일부")

    st.dataframe(
        training_data.head(10),
        use_container_width=True
    )


# -----------------------------
# 계산 원리와 한계
# -----------------------------
with st.expander("계산 원리와 해석상 주의점"):

    st.markdown("""
    **1. 인 공급 지표**

    이용 가능한 인산염 수준이 낮고, 토양 수분과
    탄소 공급 및 네트워크 연결 정도가 높을수록
    커지도록 가정했습니다.

    **2. 탄소 제공 지표**

    식물의 탄소 공급 수준과 인산염, 수분,
    네트워크 연결 정도를 반영하도록 단순화했습니다.

    **3. 생장 반응 지표**

    인산염 수준, 인 공급 지표, 토양 수분,
    탄소 제공 지표를 임의의 가중치로 결합했습니다.

    **4. 모델의 한계**

    위 계산식은 실제 생태계에서 검증된 정량 법칙이 아닙니다.
    교육용 시뮬레이션을 위해 설정한 가정입니다.

    실제 연구 결과와 비교하려면 논문이나 공개 실험 자료를 확보하고,
    변수 정의와 계산식을 근거에 맞게 수정해야 합니다.
    """)


# -----------------------------
# 마무리
# -----------------------------
st.caption(
    "교육·탐구용 시뮬레이션 | 실제 생태계의 물질 이동량을 "
    "측정하거나 확정적으로 예측하는 도구가 아닙니다."
)
