
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import networkx as nx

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
# 한글 폰트 설정
# -----------------------------
def set_korean_font():
    candidates = [
        "NanumGothic",
        "Noto Sans CJK KR",
        "Malgun Gothic",
        "AppleGothic"
    ]

    installed_fonts = {
        font.name for font in fm.fontManager.ttflist
    }

    for font in candidates:
        if font in installed_fonts:
            plt.rcParams["font.family"] = font
            break

    plt.rcParams["axes.unicode_minus"] = False


set_korean_font()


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
# 프로그램 제목 및 설명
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
    "따라서 결과는 실제 토양의 물질 이동량이나 식물 생장량이 아니라 "
    "프로그램 안에서 정의한 상대적 시뮬레이션 지표입니다."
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
# 현재 환경 조건 표시
# -----------------------------
st.subheader("현재 설정")

c1, c2, c3, c4 = st.columns(4)

c1.metric("인산염 수준", phosphorus)
c2.metric("토양 수분", moisture)
c3.metric("탄소 공급", carbon)
c4.metric("네트워크 연결", connectivity)


# -----------------------------
# 예측 결과 표시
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
# 식물-균근균 네트워크 시각화
# -----------------------------
st.subheader("식물-균근균 공생 네트워크")

st.caption(
    "아래 연결 구조는 연결 정도를 보여주기 위한 예시이며, "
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

G = nx.Graph()

G.add_nodes_from(plants, kind="plant")
G.add_nodes_from(fungi, kind="fungus")

edge_count = int(
    round(1 + 8 * connectivity / 100)
)

G.add_edges_from(
    possible_edges[:edge_count]
)

positions = {
    "식물 1": (0, 3),
    "식물 2": (0, 2),
    "식물 3": (0, 1),
    "식물 4": (0, 0),
    "균근균 A": (2, 2.7),
    "균근균 B": (2, 1.5),
    "균근균 C": (2, 0.3)
}

fig_net, ax_net = plt.subplots(figsize=(8, 4.5))

nx.draw_networkx_nodes(
    G,
    positions,
    nodelist=plants,
    node_color="#9bd49b",
    node_size=1700,
    edgecolors="#397a39",
    ax=ax_net,
    label="식물"
)

nx.draw_networkx_nodes(
    G,
    positions,
    nodelist=fungi,
    node_color="#9bc8ed",
    node_size=1700,
    edgecolors="#356b99",
    ax=ax_net,
    label="균근균"
)

nx.draw_networkx_edges(
    G,
    positions,
    width=2,
    edge_color="#777777",
    ax=ax_net
)

nx.draw_networkx_labels(
    G,
    positions,
    font_size=9,
    ax=ax_net
)

ax_net.set_title(
    f"연결된 관계: {G.number_of_edges()}개"
)

ax_net.legend()
ax_net.axis("off")

st.pyplot(fig_net, use_container_width=True)

plt.close(fig_net)


# -----------------------------
# 예측 결과 막대그래프
# -----------------------------
st.subheader("예측 지표 비교")

fig_bar, ax_bar = plt.subplots(figsize=(8, 4))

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

bars = ax_bar.bar(labels, values)

ax_bar.set_ylim(0, 110)
ax_bar.set_ylabel("상대적 지표값")
ax_bar.set_title("현재 환경 조건에서의 예측 결과")
ax_bar.grid(axis="y", alpha=0.25)

for bar, value in zip(bars, values):

    ax_bar.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.1f}",
        ha="center"
    )

st.pyplot(fig_bar, use_container_width=True)

plt.close(fig_bar)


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
    "지표": TARGET_LABELS,
    "현재 조건": pred,
    "비교 조건": comparison_pred
}).set_index("지표")

st.dataframe(
    comparison_df.round(2),
    use_container_width=True
)

fig_compare, ax_compare = plt.subplots(figsize=(8, 4))

comparison_df.plot(
    kind="bar",
    ax=ax_compare
)

ax_compare.set_ylabel("상대적 지표값")
ax_compare.set_title("현재 조건과 비교 조건")
ax_compare.tick_params(
    axis="x",
    rotation=0
)

ax_compare.grid(
    axis="y",
    alpha=0.25
)

st.pyplot(fig_compare, use_container_width=True)

plt.close(fig_compare)


# -----------------------------
# AI 모델 성능 확인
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
# 계산 원리 및 한계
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


# -----------------------------
# 마무리 안내
# -----------------------------
st.caption(
    "교육·탐구용 시뮬레이션 | 실제 생태계의 물질 이동량을 "
    "측정하거나 확정적으로 예측하는 도구가 아닙니다."
)
