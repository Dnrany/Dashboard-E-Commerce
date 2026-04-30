import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

sns.set_style("whitegrid")


st.set_page_config(
    page_title="E-Commerce SMART Dashboard",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "all_data.csv")
RATIO_PATH = os.path.join(BASE_DIR, "customer_seller_ratio_2017.csv")


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    df["order_purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"],
        errors="coerce"
    )

    df["purchase_year"] = df["order_purchase_timestamp"].dt.year
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month
    df["purchase_date"] = df["order_purchase_timestamp"].dt.date
    df["year_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)

    if os.path.exists(RATIO_PATH):
        ratio_df = pd.read_csv(RATIO_PATH)
    else:
        ratio_df = pd.DataFrame()

    return df, ratio_df


df, ratio_df = load_data()

st.sidebar.title("📌 Filter Dashboard")

min_date = df["order_purchase_timestamp"].min().date()
max_date = df["order_purchase_timestamp"].max().date()

start_date, end_date = st.sidebar.date_input(
    "Rentang Tanggal",
    min_value=min_date,
    max_value=max_date,
    value=[min_date, max_date]
)

state_options = sorted(df["customer_state"].dropna().unique())

selected_states = st.sidebar.multiselect(
    "Pilih State",
    options=state_options,
    default=[]
)

status_options = sorted(df["order_status"].dropna().unique())

selected_status = st.sidebar.multiselect(
    "Pilih Order Status",
    options=status_options,
    default=[]
)

filtered_df = df[
    (df["order_purchase_timestamp"].dt.date >= start_date) &
    (df["order_purchase_timestamp"].dt.date <= end_date)
].copy()

if selected_states:
    filtered_df = filtered_df[filtered_df["customer_state"].isin(selected_states)]

if selected_status:
    filtered_df = filtered_df[filtered_df["order_status"].isin(selected_status)]

st.title("📊 E-Commerce Public Dataset Dashboard")

st.markdown(
    """
    Dashboard ini dibuat berdasarkan analisis **SMART** pada E-Commerce Public Dataset.

    **Pertanyaan bisnis:**
    1. Pada tahun 2017, state mana yang memiliki jumlah order tertinggi dan kontribusi terbesar?
    2. Pada tahun 2017, state mana yang memiliki rata-rata review score di bawah 4 dan bagaimana rata-rata payment value-nya?
    3. Pada tahun 2017, state mana yang memiliki rasio customer terhadap seller paling tinggi?
    """
)

if filtered_df.empty:
    st.warning("Data tidak ditemukan berdasarkan filter yang dipilih.")
    st.stop()

total_orders = filtered_df["order_id"].nunique()
total_customers = filtered_df["customer_unique_id"].nunique()
total_revenue = filtered_df["payment_value"].sum()
avg_review = filtered_df["review_score"].mean()
avg_payment = filtered_df["payment_value"].mean()

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Orders", f"{total_orders:,}")
col2.metric("Total Customers", f"{total_customers:,}")
col3.metric("Total Revenue", f"R$ {total_revenue:,.2f}")
col4.metric("Average Review", f"{avg_review:.2f}")
col5.metric("Average Payment", f"R$ {avg_payment:,.2f}")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📍 Order per State",
        "⭐ Review & Payment",
        "👥 Customer vs Seller",
        "📈 Tren Bulanan",
        "📄 Dataset",
    ]
)

with tab1:
    st.header("📍 Pertanyaan 1: Order Tertinggi per State Tahun 2017")

    order_by_state = (
        filtered_df.groupby("customer_state")
        .agg(total_order=("order_id", "nunique"))
        .reset_index()
    )

    total_order_filtered = order_by_state["total_order"].sum()
    order_by_state["order_contribution_percent"] = (
        order_by_state["total_order"] / total_order_filtered * 100
    )

    order_by_state = order_by_state.sort_values("total_order", ascending=False)
    top_order_state = order_by_state.head(10)

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Top 10 State Berdasarkan Jumlah Order")

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=top_order_state, x="customer_state", y="total_order", ax=ax)
        ax.set_title("Top 10 State Berdasarkan Jumlah Order")
        ax.set_xlabel("State")
        ax.set_ylabel("Jumlah Order")
        st.pyplot(fig)

    with col_b:
        st.subheader("Kontribusi Order per State")

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=top_order_state,
            x="customer_state",
            y="order_contribution_percent",
            ax=ax
        )
        ax.set_title("Kontribusi Order terhadap Total Order")
        ax.set_xlabel("State")
        ax.set_ylabel("Kontribusi (%)")
        st.pyplot(fig)

    st.subheader("Tabel Order per State")
    st.dataframe(order_by_state, use_container_width=True)

    top_state = order_by_state.iloc[0]
    st.info(
        f"State dengan order tertinggi adalah **{top_state['customer_state']}** "
        f"dengan **{int(top_state['total_order']):,} order** "
        f"atau sekitar **{top_state['order_contribution_percent']:.2f}%** dari total order."
    )

with tab2:
    st.header("⭐ Pertanyaan 2: Review Score dan Payment Value per State Tahun 2017")

    min_order = st.slider(
        "Minimum jumlah order agar state masuk analisis",
        min_value=1,
        max_value=500,
        value=100,
        step=10
    )

    state_performance = (
        filtered_df.groupby("customer_state")
        .agg(
            total_order=("order_id", "nunique"),
            avg_review_score=("review_score", "mean"),
            avg_payment_value=("payment_value", "mean")
        )
        .reset_index()
    )

    state_performance = state_performance.sort_values(
        "avg_review_score",
        ascending=True
    )

    low_review_states = state_performance[
        (state_performance["avg_review_score"] < 4) &
        (state_performance["total_order"] >= min_order)
    ].copy()

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("10 State dengan Review Score Terendah")

        bottom_review = state_performance.head(10)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=bottom_review,
            x="customer_state",
            y="avg_review_score",
            ax=ax
        )
        ax.axhline(4, color="red", linestyle="--", label="Batas Review Score 4")
        ax.set_title("Rata-Rata Review Score Terendah")
        ax.set_xlabel("State")
        ax.set_ylabel("Average Review Score")
        ax.set_ylim(0, 5)
        ax.legend()
        st.pyplot(fig)

    with col_b:
        st.subheader("Payment Value pada State Review < 4")

        if not low_review_states.empty:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(
                data=low_review_states,
                x="customer_state",
                y="avg_payment_value",
                ax=ax
            )
            ax.set_title("Avg Payment Value pada State Review < 4")
            ax.set_xlabel("State")
            ax.set_ylabel("Average Payment Value")
            st.pyplot(fig)
        else:
            st.warning(
                "Tidak ada state dengan rata-rata review score di bawah 4 "
                "berdasarkan minimum order yang dipilih."
            )

    st.subheader("Tabel Performa State")
    st.dataframe(state_performance, use_container_width=True)

    st.subheader("State dengan Review Score di Bawah 4")
    st.dataframe(low_review_states, use_container_width=True)

with tab3:
    st.header("👥 Pertanyaan 3: Rasio Customer terhadap Seller Tahun 2017")

    if ratio_df.empty:
        st.warning(
            "File customer_seller_ratio_2017.csv tidak ditemukan. "
            "Jalankan notebook analisis terlebih dahulu untuk membuat file ini."
        )
    else:
        ratio_filtered = ratio_df.copy()

        if selected_states:
            ratio_filtered = ratio_filtered[
                ratio_filtered["customer_state"].isin(selected_states)
            ]

        ratio_filtered = ratio_filtered.dropna(
            subset=["customer_per_seller_ratio"]
        ).sort_values("customer_per_seller_ratio", ascending=False)

        top_ratio = ratio_filtered.head(10)

        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Top 10 Rasio Customer per Seller")

            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(
                data=top_ratio,
                x="customer_state",
                y="customer_per_seller_ratio",
                ax=ax
            )
            ax.set_title("Rasio Customer per Seller Tertinggi")
            ax.set_xlabel("State")
            ax.set_ylabel("Customer per Seller")
            st.pyplot(fig)

        with col_b:
            st.subheader("Perbandingan Customer dan Seller")

            x = np.arange(len(top_ratio))
            width = 0.4

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.bar(x - width / 2, top_ratio["total_customers"], width, label="Customers")
            ax.bar(x + width / 2, top_ratio["total_sellers"], width, label="Sellers")
            ax.set_xticks(x)
            ax.set_xticklabels(top_ratio["customer_state"])
            ax.set_title("Customers vs Sellers")
            ax.set_xlabel("State")
            ax.set_ylabel("Jumlah")
            ax.legend()
            st.pyplot(fig)

        st.subheader("Tabel Rasio Customer terhadap Seller")
        st.dataframe(ratio_filtered, use_container_width=True)

with tab4:
    st.header("📈 Tren Bulanan Tahun 2017")

    monthly_orders = (
        filtered_df.groupby("year_month")
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("payment_value", "sum"),
            avg_review=("review_score", "mean")
        )
        .reset_index()
        .sort_values("year_month")
    )

    st.subheader("Tren Jumlah Order per Bulan")

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.lineplot(
        data=monthly_orders,
        x="year_month",
        y="total_orders",
        marker="o",
        ax=ax
    )
    ax.set_title("Tren Jumlah Order per Bulan")
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Jumlah Order")
    plt.xticks(rotation=45)
    st.pyplot(fig)

    st.subheader("Tren Revenue per Bulan")

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.lineplot(
        data=monthly_orders,
        x="year_month",
        y="total_revenue",
        marker="o",
        ax=ax
    )
    ax.set_title("Tren Revenue per Bulan")
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Revenue")
    plt.xticks(rotation=45)
    st.pyplot(fig)

    st.subheader("Tabel Tren Bulanan")
    st.dataframe(monthly_orders, use_container_width=True)

with tab5:
    st.header("📄 Dataset")

    st.subheader("Preview Dataset Terfilter")
    st.dataframe(filtered_df.head(100), use_container_width=True)

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Dataset Terfilter",
        data=csv,
        file_name="filtered_ecommerce_2017.csv",
        mime="text/csv"
    )

st.caption("Dashboard dibuat menggunakan Streamlit berdasarkan analisis SMART E-Commerce Public Dataset.")