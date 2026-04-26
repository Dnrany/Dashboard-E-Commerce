import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

sns.set_style("whitegrid")

st.set_page_config(
    page_title="E-Commerce Dashboard",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "all_data.csv")

df = pd.read_csv(DATA_PATH)

df["order_purchase_timestamp"] = pd.to_datetime(
    df["order_purchase_timestamp"],
    errors="coerce"
)

df["purchase_year"] = df["order_purchase_timestamp"].dt.year
df["purchase_month"] = df["order_purchase_timestamp"].dt.month
df["purchase_date"] = df["order_purchase_timestamp"].dt.date
df["year_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)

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
    "Pilih State (opsional)",
    options=state_options,
    default=[]
)

status_options = sorted(df["order_status"].dropna().unique())

selected_status = st.sidebar.multiselect(
    "Pilih Order Status (opsional)",
    options=status_options,
    default=[]
)

filtered_df = df[
    (df["order_purchase_timestamp"].dt.date >= start_date) &
    (df["order_purchase_timestamp"].dt.date <= end_date)
]

if selected_states:
    filtered_df = filtered_df[
        filtered_df["customer_state"].isin(selected_states)
    ]

if selected_status:
    filtered_df = filtered_df[
        filtered_df["order_status"].isin(selected_status)
    ]

st.title("📊 E-Commerce Public Dataset Dashboard")
st.write(
    "Dashboard ini menampilkan performa order, customer, revenue, review, "
    "payment, dan distribusi transaksi e-commerce."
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
col4.metric("Average Review", round(avg_review, 2))
col5.metric("Average Payment", f"R$ {avg_payment:,.2f}")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📈 Order & Revenue",
        "👥 Customer",
        "⭐ Review",
        "💳 Payment",
        "📄 Dataset",
    ]
)

with tab1:
    st.subheader("Tren Jumlah Order per Bulan")

    monthly_orders = (
        filtered_df.groupby("year_month")
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("payment_value", "sum"),
        )
        .reset_index()
        .sort_values("year_month")
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    sns.lineplot(
        data=monthly_orders,
        x="year_month",
        y="total_orders",
        marker="o",
        ax=ax,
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
        ax=ax,
    )
    ax.set_title("Tren Revenue per Bulan")
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Revenue")
    plt.xticks(rotation=45)
    st.pyplot(fig)

    st.subheader("Distribusi Order Status")

    order_status = filtered_df["order_status"].value_counts().reset_index()
    order_status.columns = ["order_status", "total"]

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=order_status, x="order_status", y="total", ax=ax)
    ax.set_title("Distribusi Order Status")
    ax.set_xlabel("Order Status")
    ax.set_ylabel("Jumlah")
    plt.xticks(rotation=45)
    st.pyplot(fig)

with tab2:
    st.subheader("Top 10 State Berdasarkan Jumlah Customer")

    customer_state = (
        filtered_df.groupby("customer_state")["customer_unique_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    customer_state.columns = ["state", "total_customers"]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=customer_state, x="state", y="total_customers", ax=ax)
    ax.set_title("Top 10 State Customer")
    ax.set_xlabel("State")
    ax.set_ylabel("Jumlah Customer")
    st.pyplot(fig)

    st.subheader("Top 10 State Berdasarkan Jumlah Order")

    order_state = (
        filtered_df.groupby("customer_state")["order_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    order_state.columns = ["state", "total_orders"]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=order_state, x="state", y="total_orders", ax=ax)
    ax.set_title("Top 10 State Order")
    ax.set_xlabel("State")
    ax.set_ylabel("Jumlah Order")
    st.pyplot(fig)

with tab3:
    st.subheader("Distribusi Review Score")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.countplot(data=filtered_df, x="review_score", ax=ax)
    ax.set_title("Distribusi Review Score")
    ax.set_xlabel("Review Score")
    ax.set_ylabel("Jumlah")
    st.pyplot(fig)

    st.subheader("Rata-rata Review per State")

    review_state = (
        filtered_df.groupby("customer_state")["review_score"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    review_state.columns = ["state", "avg_review"]

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=review_state, x="state", y="avg_review", ax=ax)
    ax.set_title("Top 10 State dengan Review Tertinggi")
    ax.set_xlabel("State")
    ax.set_ylabel("Average Review")
    st.pyplot(fig)

with tab4:
    st.subheader("Distribusi Payment Value")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(
        filtered_df["payment_value"].dropna(),
        bins=50,
        kde=True,
        ax=ax,
    )
    ax.set_title("Distribusi Nilai Pembayaran")
    ax.set_xlabel("Payment Value")
    ax.set_ylabel("Frekuensi")
    st.pyplot(fig)

    if "payment_type" in filtered_df.columns:
        st.subheader("Metode Pembayaran")

        payment_type = filtered_df["payment_type"].value_counts().reset_index()
        payment_type.columns = ["payment_type", "total"]

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=payment_type, x="payment_type", y="total", ax=ax)
        ax.set_title("Jumlah Penggunaan Metode Pembayaran")
        ax.set_xlabel("Payment Type")
        ax.set_ylabel("Jumlah")
        plt.xticks(rotation=45)
        st.pyplot(fig)

with tab5:
    st.subheader("Preview Dataset")

    st.dataframe(filtered_df.head(100))

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Dataset Terfilter",
        data=csv,
        file_name="filtered_ecommerce_data.csv",
        mime="text/csv",
    )

st.caption("Dashboard dibuat menggunakan Streamlit")