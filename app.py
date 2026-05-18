import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Fraud Detection Dashboard',
    page_icon='🔍',
    layout='wide',
    initial_sidebar_state='expanded'
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 16px 20px;
        border-left: 5px solid #378ADD;
        margin-bottom: 10px;
    }
    .fraud-card  { border-left-color: #E24B4A; }
    .warn-card   { border-left-color: #EF9F27; }
    .safe-card   { border-left-color: #1D9E75; }
    .metric-label { font-size: 13px; color: #6c757d; margin-bottom: 4px; }
    .metric-value { font-size: 28px; font-weight: 700; color: #1a1a2e; }
</style>
""", unsafe_allow_html=True)

# ── Load artifacts ─────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    try:
        with open('model.pkl', 'rb') as f:
            artifacts = pickle.load(f)
        results = pd.read_csv('results.csv')
        return artifacts, results
    except FileNotFoundError:
        return None, None

artifacts, df_results = load_artifacts()

# ── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.image('https://img.icons8.com/color/96/000000/fraud.png', width=60)
st.sidebar.title('Fraud Detection')
st.sidebar.markdown('**IEEE-CIS Fraud Detection**')
st.sidebar.markdown('---')

page = st.sidebar.radio(
    'Navigate',
    ['Overview', 'Transaction Explorer', 'SHAP Explainer'],
    index=0
)

st.sidebar.markdown('---')
st.sidebar.markdown('### Filters')

if df_results is not None:
    tier_filter = st.sidebar.multiselect(
        'Risk Tier',
        options=['Critical Risk', 'Suspicious', 'Clear'],
        default=['Critical Risk', 'Suspicious', 'Clear']
    )
    prob_range = st.sidebar.slider(
        'Fraud Probability Range',
        min_value=0.0, max_value=1.0,
        value=(0.0, 1.0), step=0.01
    )
else:
    tier_filter = ['Critical Risk', 'Suspicious', 'Clear']
    prob_range  = (0.0, 1.0)

st.sidebar.markdown('---')
st.sidebar.caption('Internship Capstone | Week 4')

# ── Helper: tier color ─────────────────────────────────────────────────────
def tier_color(tier):
    return {'Critical Risk': '#E24B4A', 'Suspicious': '#EF9F27', 'Clear': '#1D9E75'}.get(tier, '#999')

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == 'Overview':
    st.title('🔍 Fraud Detection — Operations Overview')
    st.markdown('Real-time fraud monitoring powered by LightGBM + SHAP explainability.')

    if df_results is None:
        st.warning('⚠️ Run analysis.ipynb first to generate model artifacts.')
        st.stop()

    # Apply filters
    df_view = df_results[
        (df_results['risk_tier'].isin(tier_filter)) &
        (df_results['fraud_probability'] >= prob_range[0]) &
        (df_results['fraud_probability'] <= prob_range[1])
    ]

    total_txns   = len(df_results)
    total_fraud  = int(df_results['actual_fraud'].sum())
    detection_rt = df_results['actual_fraud'].mean() * 100
    avg_prob     = df_results[df_results['actual_fraud'] == 1]['fraud_probability'].mean()
    critical     = (df_results['risk_tier'] == 'Critical Risk').sum()

    # ── KPI cards ─────────────────────────────────────────────────────────
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Transactions</div>
            <div class="metric-value">{total_txns:,}</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card fraud-card">
            <div class="metric-label">Total Fraud Cases</div>
            <div class="metric-value" style="color:#E24B4A">{total_fraud:,}</div>
        </div>""", unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card warn-card">
            <div class="metric-label">Detection Rate</div>
            <div class="metric-value" style="color:#EF9F27">{detection_rt:.2f}%</div>
        </div>""", unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card fraud-card">
            <div class="metric-label">Critical Risk Txns</div>
            <div class="metric-value" style="color:#E24B4A">{critical:,}</div>
        </div>""", unsafe_allow_html=True)

    with col5:
        st.markdown(f"""
        <div class="metric-card safe-card">
            <div class="metric-label">Avg Fraud Probability</div>
            <div class="metric-value" style="color:#1D9E75">{avg_prob:.3f}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('---')

    # ── Charts row 1 ──────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        tier_counts = df_view['risk_tier'].value_counts().reindex(
            ['Critical Risk', 'Suspicious', 'Clear']
        ).fillna(0)

        fig = go.Figure(go.Pie(
            labels=tier_counts.index,
            values=tier_counts.values,
            hole=0.55,
            marker_colors=['#E24B4A', '#EF9F27', '#1D9E75'],
            textinfo='percent+label',
            hovertemplate='%{label}<br>Count: %{value:,}<br>%{percent}<extra></extra>'
        ))
        fig.update_layout(
            title='Risk Tier Distribution',
            showlegend=False,
            height=350,
            margin=dict(t=40, b=0, l=0, r=0)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        if 'HourOfDay' in df_view.columns:
            hourly = df_view.groupby('HourOfDay')['actual_fraud'].mean() * 100
            fig2 = px.bar(
                x=hourly.index, y=hourly.values,
                labels={'x': 'Hour of Day', 'y': 'Fraud Rate (%)'},
                title='Fraud Rate by Hour of Day',
                color=hourly.values,
                color_continuous_scale=['#378ADD', '#EF9F27', '#E24B4A'],
                template='plotly_white'
            )
            fig2.update_coloraxes(showscale=False)
            fig2.update_layout(height=350, margin=dict(t=40, b=0, l=0, r=0))
            st.plotly_chart(fig2, use_container_width=True)

    # ── Charts row 2 ──────────────────────────────────────────────────────
    col_c, col_d = st.columns(2)

    with col_c:
        fig3 = px.histogram(
            df_view, x='fraud_probability',
            color='risk_tier',
            color_discrete_map={'Critical Risk': '#E24B4A', 'Suspicious': '#EF9F27', 'Clear': '#1D9E75'},
            nbins=50,
            title='Fraud Probability Distribution',
            labels={'fraud_probability': 'Fraud Probability'},
            template='plotly_white',
            barmode='overlay',
            opacity=0.7
        )
        fig3.update_layout(height=350, margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        tier_fraud = df_view.groupby('risk_tier').agg(
            Transactions=('actual_fraud', 'count'),
            Actual_Fraud=('actual_fraud', 'sum'),
            Fraud_Rate=('actual_fraud', 'mean')
        ).reindex(['Critical Risk', 'Suspicious', 'Clear']).reset_index()
        tier_fraud['Fraud_Rate_Pct'] = (tier_fraud['Fraud_Rate'] * 100).round(2)

        fig4 = px.bar(
            tier_fraud, x='risk_tier', y='Fraud_Rate_Pct',
            color='risk_tier',
            color_discrete_map={'Critical Risk': '#E24B4A', 'Suspicious': '#EF9F27', 'Clear': '#1D9E75'},
            title='Actual Fraud Rate per Risk Tier',
            labels={'risk_tier': 'Risk Tier', 'Fraud_Rate_Pct': 'Fraud Rate (%)'},
            template='plotly_white',
            text='Fraud_Rate_Pct'
        )
        fig4.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig4.update_layout(showlegend=False, height=350, margin=dict(t=40, b=0, l=0, r=0))
        st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — TRANSACTION EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'Transaction Explorer':
    st.title('🔎 Transaction Explorer')
    st.markdown('Search, filter, and inspect individual transactions with live risk scores.')

    if df_results is None:
        st.warning('⚠️ Run analysis.ipynb first to generate model artifacts.')
        st.stop()

    # Apply sidebar filters
    df_view = df_results[
        (df_results['risk_tier'].isin(tier_filter)) &
        (df_results['fraud_probability'] >= prob_range[0]) &
        (df_results['fraud_probability'] <= prob_range[1])
    ].copy()

    # ── Search bar ────────────────────────────────────────────────────────
    col_search, col_sort = st.columns([3, 1])
    with col_search:
        search_id = st.text_input(
            '🔍 Search by row index',
            placeholder='Enter row index (e.g. 42)',
            label_visibility='collapsed'
        )
    with col_sort:
        sort_by = st.selectbox('Sort by', ['fraud_probability', 'actual_fraud'], label_visibility='collapsed')

    df_display = df_view.sort_values(sort_by, ascending=False).reset_index(drop=True)

    # Highlight matching row if search provided
    if search_id.strip().isdigit():
        idx = int(search_id.strip())
        if idx < len(df_display):
            match_row = df_display.iloc[[idx]]
            st.success(f'Transaction at index {idx}:')
            prob    = match_row['fraud_probability'].values[0]
            tier    = match_row['risk_tier'].values[0]
            actual  = '🔴 FRAUD' if match_row['actual_fraud'].values[0] == 1 else '🟢 Legitimate'

            m1, m2, m3 = st.columns(3)
            m1.metric('Fraud Probability', f'{prob:.4f}')
            m2.metric('Risk Tier', tier)
            m3.metric('Actual Label', actual)
            st.markdown('---')

    # ── Colour-coded table ────────────────────────────────────────────────
    st.markdown(f'**Showing {len(df_display):,} transactions** (filtered)')

    display_cols = ['risk_tier', 'fraud_probability', 'actual_fraud']
    if 'HourOfDay' in df_display.columns:
        display_cols.append('HourOfDay')
    if 'TransactionAmt' in df_display.columns:
        display_cols.append('TransactionAmt')

    def color_tier(val):
        colors = {'Critical Risk': 'background-color: #fde8e8', 'Suspicious': 'background-color: #fff3cd', 'Clear': 'background-color: #d4edda'}
        return colors.get(val, '')

    styled = (
        df_display[display_cols]
        .head(500)
        .style
        .applymap(color_tier, subset=['risk_tier'])
        .format({'fraud_probability': '{:.4f}'})
    )
    st.dataframe(styled, use_container_width=True, height=400)

    # ── Interactive scatter ────────────────────────────────────────────────
    st.markdown('---')
    st.subheader('Interactive Scatter — Fraud Probability Landscape')

    if 'HourOfDay' in df_display.columns and 'TransactionAmt' in df_display.columns:
        scatter_data = df_display.sample(min(3000, len(df_display)), random_state=42)
        fig5 = px.scatter(
            scatter_data,
            x='HourOfDay',
            y='TransactionAmt',
            color='fraud_probability',
            color_continuous_scale=['#1D9E75', '#EF9F27', '#E24B4A'],
            opacity=0.6,
            hover_data=['risk_tier', 'actual_fraud'],
            title='TransactionAmt vs Hour — Colored by Fraud Probability',
            labels={'HourOfDay': 'Hour of Day', 'TransactionAmt': 'Transaction Amount'},
            template='plotly_white'
        )
        fig5.update_traces(marker=dict(size=5))
        fig5.update_layout(height=450)
        st.plotly_chart(fig5, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — SHAP EXPLAINER
# ══════════════════════════════════════════════════════════════════════════════
elif page == 'SHAP Explainer':
    st.title('🧠 SHAP Explainer')
    st.markdown('Understand exactly why the model flagged or cleared a transaction.')

    if artifacts is None:
        st.warning('⚠️ Run analysis.ipynb first to generate model artifacts.')
        st.stop()

    shap_vals    = artifacts['shap_values']
    X_shap       = artifacts['X_shap']
    proba_sample = artifacts['proba_sample']
    model        = artifacts['model']
    threshold    = artifacts['best_threshold']

    # ── SHAP Global Summary ───────────────────────────────────────────────
    st.subheader('Global Feature Importance (SHAP)')
    mean_shap    = np.abs(shap_vals).mean(axis=0)
    feat_df      = pd.DataFrame({
        'Feature'   : X_shap.columns,
        'Mean |SHAP|': mean_shap
    }).sort_values('Mean |SHAP|', ascending=False).head(20)

    fig_imp = px.bar(
        feat_df[::-1], x='Mean |SHAP|', y='Feature',
        orientation='h',
        title='Top 20 Features by Mean |SHAP Value|',
        template='plotly_white',
        color='Mean |SHAP|',
        color_continuous_scale=['#378ADD', '#E24B4A']
    )
    fig_imp.update_coloraxes(showscale=False)
    fig_imp.update_layout(height=500, margin=dict(t=40, b=0))
    st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown('---')

    # ── Per-transaction explainer ─────────────────────────────────────────
    st.subheader('Transaction-Level Explanation')

    col_in, col_info = st.columns([1, 2])
    with col_in:
        txn_idx = st.number_input(
            'Enter sample index (0 to 1999)',
            min_value=0, max_value=len(X_shap) - 1,
            value=0, step=1
        )

    prob = proba_sample[txn_idx]
    pred = 'FRAUD' if prob >= threshold else 'LEGITIMATE'
    pred_color = '#E24B4A' if pred == 'FRAUD' else '#1D9E75'

    if prob >= 0.75:
        tier = '🔴 Critical Risk'
    elif prob >= 0.40:
        tier = '🟡 Suspicious'
    else:
        tier = '🟢 Clear'

    with col_info:
        st.markdown(f"""
        <div style="background:#f8f9fa; padding:16px; border-radius:10px; margin-top:10px">
            <b>Fraud Probability:</b> <span style="color:{pred_color}; font-size:22px; font-weight:700">{prob:.4f}</span><br>
            <b>Model Decision:</b> <span style="color:{pred_color}; font-weight:600">{pred}</span>
            &nbsp;&nbsp;|&nbsp;&nbsp;<b>Risk Tier:</b> {tier}<br>
            <b>Decision Threshold:</b> {threshold:.2f}
        </div>
        """, unsafe_allow_html=True)

    # SHAP waterfall
    st.markdown('**SHAP Waterfall — Feature Contributions**')
    explainer = shap.TreeExplainer(model)
    shap_exp  = explainer(X_shap)

    if hasattr(shap_exp, 'values') and len(shap_exp.values.shape) == 3:
        shap_exp_fraud = shap.Explanation(
            values=shap_exp.values[:, :, 1],
            base_values=shap_exp.base_values[:, 1],
            data=shap_exp.data,
            feature_names=shap_exp.feature_names
        )
    else:
        shap_exp_fraud = shap_exp

    fig_wf, ax_wf = plt.subplots(figsize=(10, 5))
    shap.waterfall_plot(shap_exp_fraud[int(txn_idx)], max_display=12, show=False)
    plt.title(f'Transaction {txn_idx} — SHAP Contributions', fontsize=11)
    plt.tight_layout()
    st.pyplot(fig_wf, use_container_width=True)
    plt.close()

    # Plain-English explanation
    st.markdown('---')
    st.subheader('Plain-English Explanation')

    top_features = pd.Series(
        shap_vals[txn_idx], index=X_shap.columns
    ).abs().sort_values(ascending=False).head(3).index.tolist()

    if pred == 'FRAUD':
        explanation = f"""
        🔴 **This transaction was flagged as likely FRAUD** (probability: {prob:.3f}).

        The model's top reasons for this decision:
        - **{top_features[0]}**: This feature's value pushed the prediction strongly toward fraud.
        - **{top_features[1]}**: The pattern in this feature is inconsistent with typical legitimate transactions.
        - **{top_features[2]}**: Combined with the above, this further increased the fraud probability.

        **Recommendation:** Hold this transaction for manual review or trigger step-up authentication.
        """
    elif prob >= 0.40:
        explanation = f"""
        🟡 **This transaction is borderline** (probability: {prob:.3f}).

        The model sees mixed signals:
        - **{top_features[0]}**: This feature shows some risk characteristics.
        - **{top_features[1]}**: Partially resembles fraud patterns but not conclusively.
        - **{top_features[2]}**: Adds a small amount of uncertainty.

        **Recommendation:** Flag for analyst review before processing large amounts.
        """
    else:
        explanation = f"""
        🟢 **This transaction appears LEGITIMATE** (probability: {prob:.3f}).

        The model's reasoning:
        - **{top_features[0]}**: Consistent with typical legitimate transaction behaviour.
        - **{top_features[1]}**: No unusual patterns detected.
        - **{top_features[2]}**: All major signals push toward legitimate.

        **Recommendation:** Allow transaction to proceed normally.
        """

    st.markdown(explanation)
