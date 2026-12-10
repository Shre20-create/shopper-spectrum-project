import streamlit as st
import pandas as pd
import pickle
import os
import numpy as np
import plotly.express as px


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Shopper Spectrum")
st.subheader("Customer Segmentation & Product Recommendations")

MODEL_DIR = "shopper_spectrum_models"


# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

    with open(os.path.join(MODEL_DIR, "kmeans_model.pkl"), "rb") as f:
        kmeans = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "product_similarity.pkl"), "rb") as f:
        similarity = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "product_mapping.pkl"), "rb") as f:
        product_mapping = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "product_codes.pkl"), "rb") as f:
        product_codes = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "segment_mapping.pkl"), "rb") as f:
        segment_mapping = pickle.load(f)

    return (
        kmeans,
        scaler,
        similarity,
        product_mapping,
        product_codes,
        segment_mapping
    )


# ==========================================
# LOAD CUSTOMER DATA
# ==========================================

@st.cache_data
def load_segments():

    return pd.read_csv(
        os.path.join(MODEL_DIR, "customer_segments.csv")
    )


# ==========================================
# PRODUCT HELPER FUNCTIONS
# ==========================================

def get_product_codes(product_codes, similarity):

    if isinstance(similarity, pd.DataFrame):
        return list(similarity.index)

    if isinstance(product_codes, dict):
        codes = list(product_codes.keys())
    else:
        codes = list(product_codes)

    if len(codes) != similarity.shape[0]:
        codes = list(range(similarity.shape[0]))

    return codes


def get_product_name(code, product_mapping):

    if isinstance(product_mapping, dict):

        if code in product_mapping:
            return str(product_mapping[code])

        for key, value in product_mapping.items():
            if value == code:
                return str(key)

    return str(code)


# ==========================================
# LOAD APPLICATION DATA
# ==========================================

try:

    (
        kmeans,
        scaler,
        similarity,
        product_mapping,
        product_codes,
        segment_mapping
    ) = load_models()

    segments = load_segments()

    st.success("Models and customer data loaded successfully!")

    # ======================================
    # CREATE TABS
    # ======================================

    tab1, tab2, tab3 = st.tabs([
        "📊 Dashboard",
        "👥 Customer Segmentation",
        "🛍️ Product Recommendations"
    ])


    # ======================================
    # DASHBOARD
    # ======================================

    with tab1:

        st.header("📊 Business Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Customers",
            len(segments)
        )

        col2.metric(
            "Customer Segments",
            kmeans.n_clusters
        )

        col3.metric(
            "Available Products",
            similarity.shape[0]
        )

        st.divider()

        st.subheader("Customer Segment Distribution")

        if "Cluster" in segments.columns:

            segments["Segment"] = segments["Cluster"].map(
                lambda x: segment_mapping.get(
                    int(x),
                    f"Cluster {x}"
                )
            )

            segment_counts = segments["Segment"].value_counts()

            col1, col2 = st.columns(2)

            # BAR CHART

            with col1:

                st.subheader("Customer Distribution")

                st.bar_chart(segment_counts)

            # PIE CHART

            with col2:

                st.subheader("Customer Segment Pie Chart")

                fig = px.pie(
                    names=segment_counts.index,
                    values=segment_counts.values,
                    title="Customer Segment Distribution",
                    hole=0.4
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.divider()

            # CUSTOMER SUMMARY

            st.subheader("Customer Segment Summary")

            summary = pd.DataFrame({
                "Customers": segment_counts,
                "Percentage": (
                    segment_counts / len(segments) * 100
                ).round(2)
            })

            st.dataframe(
                summary,
                use_container_width=True
            )

            # DOWNLOAD REPORT

            st.download_button(
                label="📥 Download Customer Report",
                data=segments.to_csv(index=False),
                file_name="customer_segment_report.csv",
                mime="text/csv"
            )

        else:

            st.warning("Cluster column not found.")

            st.dataframe(segments.head(20))


    # ======================================
    # CUSTOMER SEGMENTATION
    # ======================================

    with tab2:

        st.header("👥 Customer Segmentation")

        st.write(
            "Enter customer RFM details to predict the customer segment."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            recency = st.number_input(
                "Recency (Days)",
                min_value=0,
                value=30
            )

        with col2:

            frequency = st.number_input(
                "Frequency (Purchases)",
                min_value=0,
                value=5
            )

        with col3:

            monetary = st.number_input(
                "Monetary Value (£)",
                min_value=0.0,
                value=500.0
            )

        if st.button("🔍 Predict Customer Segment"):

            input_data = np.array([[
                recency,
                frequency,
                monetary
            ]])

            scaled_data = scaler.transform(input_data)

            prediction = kmeans.predict(scaled_data)

            cluster_id = int(prediction[0])

            customer_segment = segment_mapping.get(
                cluster_id,
                f"Cluster {cluster_id}"
            )

            st.divider()

            st.success(
                f"Predicted Customer Segment: {customer_segment}"
            )

            st.info(
                f"Cluster ID: {cluster_id}"
            )

            # SEGMENT DESCRIPTION

            descriptions = {

                "High-Value":
                    "These customers spend more and purchase frequently. "
                    "Focus on loyalty rewards and premium offers.",

                "Regular":
                    "These customers purchase regularly. "
                    "Encourage repeat purchases through personalized offers.",

                "Occasional":
                    "These customers purchase occasionally. "
                    "Use engagement campaigns to increase purchase frequency.",

                "At-Risk":
                    "These customers may stop purchasing. "
                    "Use retention campaigns and special discounts."
            }

            st.subheader("Business Recommendation")

            st.write(
                descriptions.get(
                    customer_segment,
                    "Analyze customer purchasing behavior and create a suitable marketing strategy."
                )
            )


    # ======================================
    # PRODUCT RECOMMENDATIONS
    # ======================================

    with tab3:

        st.header("🛍️ Product Recommendations")

        st.write(
            "Select a product to discover similar products."
        )

        available_codes = get_product_codes(
            product_codes,
            similarity
        )

        product_options = {}

        for code in available_codes:

            product_name = get_product_name(
                code,
                product_mapping
            )

            label = f"{product_name} ({code})"

            product_options[label] = code

        if product_options:

            selected_product = st.selectbox(
                "Select a Product",
                list(product_options.keys())
            )

            if st.button("✨ Get Recommendations"):

                selected_code = product_options[selected_product]

                # GET SIMILARITY SCORES

                if isinstance(similarity, pd.DataFrame):

                    scores = similarity.loc[selected_code]

                    scores = scores.drop(
                        selected_code,
                        errors="ignore"
                    )

                    scores = scores.sort_values(
                        ascending=False
                    ).head(5)

                    recommendations = [
                        (code, score)
                        for code, score in scores.items()
                    ]

                else:

                    if isinstance(similarity, np.ndarray):
                        similarity_matrix = similarity
                    else:
                        similarity_matrix = np.asarray(similarity)

                    selected_index = available_codes.index(
                        selected_code
                    )

                    scores = similarity_matrix[selected_index]

                    top_indices = np.argsort(scores)[::-1]

                    recommendations = []

                    for index in top_indices:

                        if index == selected_index:
                            continue

                        recommendations.append(
                            (
                                available_codes[index],
                                scores[index]
                            )
                        )

                        if len(recommendations) == 5:
                            break

                # DISPLAY RECOMMENDATIONS

                st.divider()

                st.subheader("🎯 Recommended Products")

                if recommendations:

                    for i, (code, score) in enumerate(
                        recommendations,
                        start=1
                    ):

                        product_name = get_product_name(
                            code,
                            product_mapping
                        )

                        st.write(
                            f"**{i}. {product_name}**"
                        )

                        st.write(
                            f"Product Code: {code}"
                        )

                        st.write(
                            f"Similarity Score: {float(score):.4f}"
                        )

                        st.progress(
                            max(
                                0.0,
                                min(1.0, float(score))
                            )
                        )

                        st.divider()

                else:

                    st.warning(
                        "No similar products found."
                    )

        else:

            st.warning(
                "No product codes available."
            )


# ==========================================
# ERROR HANDLING
# ==========================================

except Exception as e:

    st.error(
        f"Application Error: {e}"
    )

    st.info(
        "Please check that all model files are available "
        "inside the shopper_spectrum_models folder."
    )