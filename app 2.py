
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

# 화면 전체 글씨 가독성 개선
st.markdown("""
<style>
html, body, [class*="css"] {
    color: #172033 !important;
}
h1, h2, h3 {
    color: #14213D !important;
    font-weight: 800 !important;
}
p, label, span {
    color: #263449;
}
[data-testid="stMetricValue"] {
    color: #123B2D !important;
    font-weight: 800 !important;
}
[data-testid="stMetricLabel"] {
    color: #263449 !important;
    font-size: 16px !important;
}
</style>
""", unsafe_allow_html=True)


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
# AI 모델 학습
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
        100 * (1 - df["phosphorus"] / 100)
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
# 화면 제목
# -----------------------------
st.title("🌱 균근균과 식물의 공생 시뮬레이터")

st.write(
    "토양 환경과 공생 네트워크 조건을 조절하고, "
    "가상 데이터로 학습한 모델이 물질 교환 관련 지표를 "
    "어떻게 추정하는지 살펴보는 프로그램입니다."
)

st.info(
    "주의: 현재 모델은 실제 실험·관측 자료가 아닌 "
    "가상 데이터와 가정식으로 학습됩니다. "
    "따라서 결과는 실제 토양의 물질 이동량이나 식물 생장량이 아닌 "
    "상대적 시뮬레이션 지표입니다."
)


# -----------------------------
# 환경 변수 설정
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
# 현재 설정
# -----------------------------
st.subheader("현재 설정")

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

r1.metric("인 공급 지표", f"{p_transfer:.1f} / 100")
r2.metric("탄소 제공 지표", f"{carbon_transfer:.1f} / 100")
r3.metric("생장 반응 지표", f"{growth:.1f} / 100")


# -----------------------------
# 공통 그래프 디자인
# -----------------------------
GRAPH_FONT = dict(
    family="Arial, sans-serif",
    size=17,
    color="#172033"
)

GRID_COLOR = "#D5DCE5"


# -----------------------------
# 네트워크 시각화
# -----------------------------
st.subheader("식물-균근균 공생 네트워크")

st.caption(
    "아래 연결 구조는 연결 정도를 보여주기 위한 예시 네트워크이며, "
    "실제 특정 토양에서 관찰한 균사 연결 자료는 아닙니다."
)

plants = [
    "식물 1", "식물 2", "식물 3", "식물 4"
]

fungi = [
    "균근균 A", "균근균 B", "균근균 C"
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

positions = {
    "식물 1": (0, 3),
    "식물 2": (0, 2),
    "식물 3": (0, 1),
    "식물 4": (0, 0),
    "균근균 A": (2, 2.7),
    "균근균 B": (2, 1.5),
    "균근균 C": (2, 0.3)
}

edge_count = int(round(1 + 8 * connectivity / 100))
selected_edges = possible_edges[:edge_count]

fig_net = go.Figure()

# 연결선
for start, end in selected_edges:

    x0, y0 = positions[start]
    x1, y1 = positions[end]

    fig_net.add_trace(go.Scatter(
        x=[x0, x1],
        y=[y0, y1],
        mode="lines",
        line=dict(
            color="#64748B",
            width=3
        ),
        hoverinfo="none",
        showlegend=False
    ))

# 식물 노드
fig_net.add_trace(go.Scatter(
    x=[positions[p][0] for p in plants],
    y=[positions[p][1] for p in plants],
    mode="markers+text",
    text=plants,
    textposition="middle center",
    textfont=dict(
        size=16,
        color="#FFFFFF",
        family="Arial, sans-serif"
    ),
    marker=dict(
        size=48,
        color="#247A45",
        line=dict(
            color="#14532D",
            width=3
        )
    ),
    name="식물",
    hoverinfo="text"
))

# 균근균 노드
fig_net.add_trace(go.Scatter(
    x=[positions[f][0] for f in fungi],
    y=[positions[f][1] for f in fungi],
    mode="markers+text",
    text=fungi,
    textposition="middle center",
    textfont=dict(
        size=16,
        color="#FFFFFF",
        family="Arial, sans-serif"
    ),
    marker=dict(
        size=48,
        color="#2463A6",
        line=dict(
            color="#173B63",
            width=3
        )
    ),
    name="균근균",
    hoverinfo="text"
))

fig_net.update_layout(
    title=dict(
        text=f"공생 네트워크 연결 구조 ({len(selected_edges)}개 연결)",
        font=dict(size=22, color="#111827")
    ),
    font=GRAPH_FONT,
    height=530,
    plot_bgcolor="#FFFFFF",
    paper_bgcolor="#FFFFFF",
    margin=dict(l=40, r=40, t=80, b=40),
    xaxis=dict(
        visible=False,
        range=[-0.8, 2.8]
    ),
    yaxis=dict(
        visible=False,
        range=[-0.6, 3.6],
        scaleanchor="x",
        scaleratio=1
    ),
    legend=dict(
        font=dict(size=16, color="#172033"),
        orientation="h",
        y=-0.08
    ),
    showlegend=True
)

st.plotly_chart(
    fig_net,
    use_container_width=True,
    config={"displayModeBar": False}
)


# -----------------------------
# 예측 결과 막대그래프
# -----------------------------
st.subheader("예측 지표 비교")

labels = [
    "인 공급",
    "탄소 제공",
    "생장 반응"
]

values = [
    p_transfer,
    carbon_transfer,
    growth
]

fig_bar = go.Figure()

fig_bar.add_trace(go.Bar(
    x=labels,
    y=values,
    marker=dict(
        color=["#247A45", "#2463A6", "#C47A19"],
        line=dict(
            color=["#14532D", "#173B63", "#854D0E"],
            width=2
        )
    ),
    text=[f"{v:.1f}" for v in values],
    textposition="outside",
    textfont=dict(
        size=19,
        color="#111827"
    ),
    cliponaxis=False
))

fig_bar.update_layout(
    title=dict(
        text="현재 환경 조건에서의 예측 결과",
        font=dict(size=22, color="#111827")
    ),
    font=GRAPH_FONT,
    height=480,
    plot_bgcolor="#FFFFFF",
    paper_bgcolor="#FFFFFF",
    margin=dict(l=65, r=35, t=90, b=85),
    showlegend=False,
    xaxis=dict(
        title=dict(
            text="예측 지표",
            font=dict(size=19, color="#111827")
        ),
        tickfont=dict(size=17, color="#111827"),
        showline=True,
        linecolor="#475569",
        linewidth=2
    ),
    yaxis=dict(
        title=dict(
            text="상대적 지표값",
            font=dict(size=19, color="#111827")
        ),
        tickfont=dict(size=16, color="#111827"),
        range=[0, 115],
        dtick=20,
        gridcolor=GRID_COLOR,
        showline=True,
        linecolor="#475569",
        linewidth=2,
        zeroline=False
    )
)

st.plotly_chart(
    fig_bar,
    use_container_width=True,
    config={"displayModeBar": False}
)


# -----------------------------
# 인산염 수준 비교
# -----------------------------
st.subheader("환경 조건 변화에 따른 결과 비교")

st.write(
    "현재 조건을 기준으로 인산염 수준만 바꾸어 "
    "예측 결과가 어떻게 달라지는지 비교합니다."
)

comparison_p = st.slider(
    "비교할 인산염 수준",
    0, 100, 80, 5,
    key="comparison_p"
)

comparison_input = input_df.copy()
comparison_input.loc[0, "phosphorus"] = comparison_p

comparison_pred = model.predict(comparison_input)[0]

comparison_df = pd.DataFrame({
    "지표": TARGET_LABELS,
    "현재 조건": pred,
    "비교 조건": comparison_pred
})

st.dataframe(
    comparison_df.set_index("지표").round(2),
    use_container_width=True
)


# -----------------------------
# 조건 비교 그래프
# -----------------------------
fig_compare = go.Figure()

fig_compare.add_trace(go.Bar(
    x=TARGET_LABELS,
    y=pred,
    name="현재 조건",
    marker_color="#2463A6",
    text=[f"{v:.1f}" for v in pred],
    textposition="outside",
    textfont=dict(size=16, color="#111827"),
    cliponaxis=False
))

fig_compare.add_trace(go.Bar(
    x=TARGET_LABELS,
    y=comparison_pred,
    name="비교 조건",
    marker_color="#C47A19",
    text=[f"{v:.1f}" for v in comparison_pred],
    textposition="outside",
    textfont=dict(size=16, color="#111827"),
    cliponaxis=False
))

fig_compare.update_layout(
    title=dict(
        text="현재 조건과 비교 조건",
        font=dict(size=22, color="#111827")
    ),
    font=GRAPH_FONT,
    height=540,
    barmode="group",
    plot_bgcolor="#FFFFFF",
    paper_bgcolor="#FFFFFF",
    margin=dict(l=65, r=35, t=100, b=140),
    legend=dict(
        font=dict(size=17, color="#111827"),
        orientation="h",
        y=1.08,
        x=0
    ),
    xaxis=dict(
        title=dict(
            text="예측 지표",
            font=dict(size=19, color="#111827")
        ),
        tickfont=dict(size=15, color="#111827"),
        tickangle=0,
        showline=True,
        linecolor="#475569",
        linewidth=2
    ),
    yaxis=dict(
        title=dict(
            text="상대적 지표값",
            font=dict(size=19, color="#111827")
        ),
        tickfont=dict(size=16, color="#111827"),
        range=[0, 115],
        dtick=20,
        gridcolor=GRID_COLOR,
        showline=True,
        linecolor="#475569",
        linewidth=2,
        zeroline=False
    )
)

st.plotly_chart(
    fig_compare,
    use_container_width=True,
    config={"displayModeBar": False}
)


# -----------------------------
# 모델 성능 확인
# -----------------------------
with st.expander("AI 모델 성능 및 학습 데이터 확인"):

    st.write(
        "학습 데이터는 가상 수식으로 생성되었으며, "
        "아래 성능은 해당 가상 데이터의 일부를 나누어 평가한 값입니다."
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
    - **인 공급 지표:** 이용 가능한 인산염 수준이 낮고,
      수분·탄소 공급·연결 정도가 높을수록 커지도록 가정했습니다.

    - **탄소 제공 지표:** 식물의 탄소 공급 수준과
      수분·연결 정도 등을 반영하도록 단순화했습니다.

    - **생장 반응 지표:** 인산염 수준, 인 공급 지표,
      수분, 탄소 제공 지표를 임의의 가중치로 결합했습니다.

    - 위 식들은 실제 생태계에서 검증된 정량 법칙이 아닙니다.
      교육용 시뮬레이션을 위해 설정한 가정입니다.

    - 실제 연구 결과와 비교하려면 논문이나 공개 실험 자료를 확보하고,
      변수 정의와 계산식을 근거에 맞게 수정해야 합니다.
    """)


st.caption(
    "교육·탐구용 시뮬레이션 | 실제 생태계의 물질 이동량을 "
    "측정하거나 확정적으로 예측하는 도구가 아닙니다."
)
