import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json


st.set_page_config(
    page_title="Global Conflict Risk Predictor",
    layout="wide"
)



@st.cache_data
def load_data():
    predictions = pd.read_csv('data/predictions_2025.csv')
    historical = pd.read_csv('data/country_year_features.csv')
    if 'conflicts' in historical.columns:
        historical = historical.rename(columns={'conflicts': 'conflict'})
    return predictions, historical

try:
    predictions, historical = load_data()
except FileNotFoundError as e:
    st.error(f"Data file not found: {e.filename}. Run the notebooks first to generate the data files.")
    st.stop()
except Exception as e:
    st.error(f"Failed to load data: {e}")
    st.stop()


st.title("Global Conflict Risk Predictor")
st.markdown("**2025 conflict risk assessments for 75 countries across the Middle East, Africa, and South Asia**")
st.markdown("*Built using ACLED event data (2015-2024) and XGBoost machine learning.*")

st.divider()


col1, col2, col3, col4 = st.columns(4)

high_risk = predictions[predictions['risk_level'] == 'HIGH']
medium_risk = predictions[predictions['risk_level'] == 'MEDIUM']
low_risk = predictions[predictions['risk_level'] == 'LOW']

with col1:
    st.metric("Countries Assessed", len(predictions))
with col2:
    st.metric("High Risk", len(high_risk), delta="2025 forecast")
with col3:
    st.metric("Medium Risk", len(medium_risk), delta="2025 forecast")
with col4:
    st.metric("Low Risk", len(low_risk), delta="2025 forecast")

st.divider()


st.subheader("2025 Global Conflict Risk Map")

color_map = {'HIGH': '#d32f2f', 'MEDIUM': '#f57c00', 'LOW': '#388e3c'}

fig_map = px.choropleth(
    predictions,
    locations='country',
    locationmode='country names',
    color='conflict_probability',
    hover_name='country',
    hover_data={
        'conflict_probability': ':.1%',
        'risk_level': True,
        'fatalities_last_year': True
    },
    color_continuous_scale=[
        [0, '#388e3c'],
        [0.4, '#f57c00'],
        [0.75, '#d32f2f'],
        [1, '#7f0000']
    ],
    range_color=[0, 1],
    title='Predicted Conflict Probability 2025'
)

fig_map.update_layout(
    height=500,
    coloraxis_colorbar=dict(
        title="Risk",
        tickvals=[0, 0.4, 0.75, 1],
        ticktext=['Low', 'Medium', 'High', 'Critical']
    )
)

st.plotly_chart(fig_map, use_container_width=True)


st.subheader("Country Risk Rankings")

col_left, col_right = st.columns([1, 2])

with col_left:
    risk_filter = st.selectbox(
        "Filter by risk level:",
        ['All', 'HIGH', 'MEDIUM', 'LOW']
    )

    if risk_filter == 'All':
        filtered = predictions
    else:
        filtered = predictions[predictions['risk_level'] == risk_filter]

    
    display_df = filtered[['country', 'conflict_probability', 'risk_level']].copy()
    display_df['conflict_probability'] = display_df['conflict_probability'].apply(lambda x: f"{x:.1%}")
    display_df.columns = ['Country', 'Risk Probability', 'Risk Level']

    st.dataframe(display_df, hide_index=True, height=400)

with col_right:
    top_20 = predictions.nlargest(20, 'conflict_probability')

    fig_bar = px.bar(
        top_20,
        x='conflict_probability',
        y='country',
        orientation='h',
        color='conflict_probability',
        color_continuous_scale=['#f57c00', '#d32f2f', '#7f0000'],
        title='Top 20 Highest Risk Countries - 2025',
        labels={
            'conflict_probability': 'Conflict Probability',
            'country': 'Country'
        }
    )
    fig_bar.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        height=500,
        showlegend=False,
        coloraxis_showscale=False
    )
    st.plotly_chart(fig_bar, use_container_width=True)



st.divider()
st.subheader("Country Deep Dive")

selected_country = st.selectbox(
    "Select a country to explore:",
    sorted(predictions['country'].tolist())
)

country_pred = predictions[predictions['country'] == selected_country].iloc[0]
country_hist = historical[historical['country'] == selected_country].sort_values('year')

col_a, col_b, col_c = st.columns(3)

with col_a:
    risk_color = {'HIGH': '#d32f2f', 'MEDIUM': '#f57c00', 'LOW': '#388e3c'}
    level = country_pred['risk_level']
    st.markdown("**2025 Risk Level**")
    st.markdown(
        f"<h2 style='color:{risk_color[level]}; margin:0;'>{level}</h2>"
        f"<span style='color:gray; font-size:0.85em;'>{country_pred['conflict_probability']:.1%} probability</span>",
        unsafe_allow_html=True
    )

with col_b:
    st.metric(
        "2024 Fatalities",
        f"{int(country_pred['fatalities_last_year']):,}"
    )

with col_c:
    st.metric(
        "2024 Violent Events",
        f"{int(country_pred['violent_events_last_year']):,}"
    )


if len(country_hist) > 0:
    fig_hist = px.line(
        country_hist,
        x='year',
        y='fatalities',
        title=f'{selected_country} - Conflict Fatalities 2015-2024',
        labels={'fatalities': 'Annual Fatalities', 'year': 'Year'},
        markers=True
    )
    fig_hist.add_hrect(
        y0=100, y1=country_hist['fatalities'].max() * 1.1,
        fillcolor='red', opacity=0.1,
        annotation_text="Conflict threshold (100+ fatalities)"
    )
    fig_hist.update_layout(height=350)
    st.plotly_chart(fig_hist, use_container_width=True)


st.divider()
st.subheader("Methodology")

with st.expander("How this works"):
    st.markdown("""
    **Data Source:** ACLED (Armed Conflict Location & Event Data) - 947,000+ conflict events across 76 countries (2015-2024)

    **Model:** XGBoost classifier trained on country-year observations
    - Training data: 2015-2021 (375 observations)
    - Test data: 2022-2024 (225 observations)
    - 2015 rows excluded due to lack of prior-year data for lagged features (77 observations)

    **Test Set Performance (XGBoost):**
    | | Precision | Recall | F1-Score |
    |---|---|---|---|
    | No Conflict | 0.98 | 0.97 | 0.98 |
    | Conflict | 0.96 | 0.98 | 0.97 |
    | **Overall Accuracy** | | | **97.3%** |

    *Conflict base rate is ~40%, so a naive "always predict majority class" baseline would only reach 60% accuracy.
    The model's 96-98% precision/recall across both classes confirms it is learning real patterns, not exploiting class imbalance.*

    **Conflict Definition:** Country-year with 100+ conflict fatalities

    **Key Predictive Features (by importance):**
    1. Fatalities in previous year (63.5%)
    2. Fatality trend — increasing/decreasing (21.5%)
    3. Volume of violent events (6.3%)
    4. Intensity of violence — fatalities per event (4.1%)
    5. Civilian targeting rate (2.7%)
    6. Protest activity (1.7%)
    7. Neighbor country conflict status (0.2%)

    **Limitations:**
    - Based on historical patterns only — does not account for sudden political changes
    - 6 misclassifications on test set, all in the Middle East (Israel, Lebanon, Palestine, Saudi Arabia, Turkey)
    - Small dataset (600 observations) relative to global scope
    - Predictions should be used alongside qualitative analysis
    """)

st.caption("Built with ACLED data | XGBoost | Python")
