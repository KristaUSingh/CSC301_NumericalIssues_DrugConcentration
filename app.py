"""
CSC 301 – Numerical Issues in Scientific Programming
SCR-003 Clinical Data: Drug Concentration Modeling
Interactive Streamlit App
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.optimize import curve_fit
import time

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CSC 301 · Drug PK Modeling",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600&family=Space+Grotesk:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
.stApp { background: #08080f; color: #d0d0e8; }

.main-header {
    background: linear-gradient(135deg, #0d0d1f 0%, #111128 100%);
    border: 1px solid #2a2a5a;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
}
.main-header h1 { 
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.8rem; 
    color: #c77dff;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.main-header p { color: #8888aa; margin: 0; font-size: 0.95rem; }

.metric-card {
    background: #0d0d1f;
    border: 1px solid #2a2a5a;
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.metric-card .val { font-size: 1.8rem; font-weight: 700; color: #c77dff; font-family: 'JetBrains Mono', monospace; }
.metric-card .lbl { font-size: 0.78rem; color: #7777aa; text-transform: uppercase; letter-spacing: 1px; margin-top: 0.2rem; }

.method-tag {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 4px;
    font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    margin: 0.2rem;
}
.euler-tag  { background: #ff6b6b22; color: #ff6b6b; border: 1px solid #ff6b6b55; }
.heun-tag   { background: #ffd93d22; color: #ffd93d; border: 1px solid #ffd93d55; }
.rk4-tag    { background: #6bcb7722; color: #6bcb77; border: 1px solid #6bcb7755; }
.analytical-tag { background: #c77dff22; color: #c77dff; border: 1px solid #c77dff55; }

.section-header {
    border-left: 3px solid #c77dff;
    padding-left: 1rem;
    margin: 2rem 0 1rem 0;
}
.section-header h2 { color: #e0e0ff; font-size: 1.3rem; margin: 0; }
.section-header p { color: #7777aa; margin: 0.3rem 0 0 0; font-size: 0.88rem; }

code { background: #1a1a3a; color: #c77dff; padding: 0.1rem 0.4rem; border-radius: 4px; font-family: 'JetBrains Mono', monospace; }

.iter-table { font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.stTabs [data-baseweb="tab"] { color: #8888aa; }
.stTabs [aria-selected="true"] { color: #c77dff; }

div[data-testid="stSidebar"] {
    background: #0a0a18;
    border-right: 1px solid #1e1e3a;
}
</style>
""", unsafe_allow_html=True)

# ─── Load & Cache Data ────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/SCR-003_Clinical_Data.csv")
    # Moxifloxacin
    moxi_raw = df[(df['MOXI'].notna()) & (df['MOXI'] > 0) & (df['BASELINE'] == 'N')].copy()
    moxi_mean = moxi_raw.groupby('TPT')['MOXI'].agg(['mean','sem','count']).reset_index()
    moxi_mean.columns = ['time_h', 'conc_mean', 'conc_sem', 'n']
    moxi_mean = moxi_mean.sort_values('time_h').reset_index(drop=True)
    return df, moxi_raw, moxi_mean

@st.cache_data
def fit_pk_model(t_obs, C_obs):
    def pk_model(t, A, ka, ke):
        return A * (np.exp(-ke * t) - np.exp(-ka * t))
    p0 = [15000, 1.5, 0.05]
    popt, pcov = curve_fit(pk_model, t_obs, C_obs, p0=p0,
                           bounds=([0, 0.01, 0.001], [100000, 20, 2]), maxfev=10000)
    return popt, np.sqrt(np.diag(pcov))

df, moxi_raw, moxi_mean = load_data()
t_obs = moxi_mean['time_h'].values
C_obs = moxi_mean['conc_mean'].values
popt, perr = fit_pk_model(t_obs, C_obs)
A_fit, ka_fit, ke_fit = popt

def pk_analytical(t, A=A_fit, ka=ka_fit, ke=ke_fit):
    return A * (np.exp(-ke * t) - np.exp(-ka * t))

def f_ode(t, C, A=A_fit, ka=ka_fit, ke=ke_fit):
    return A * ka * ke * np.exp(-ka * t) - ke * C

# ─── IVP Solvers ─────────────────────────────────────────────────────────────
def euler(f, t0, C0, h, t_end):
    t_vals, C_vals = [t0], [C0]
    t, C = t0, C0
    while t < t_end - 1e-10:
        h_s = min(h, t_end - t)
        C += h_s * f(t, C)
        t += h_s
        t_vals.append(t); C_vals.append(C)
    return np.array(t_vals), np.array(C_vals)

def modified_euler(f, t0, C0, h, t_end):
    t_vals, C_vals = [t0], [C0]
    t, C = t0, C0
    while t < t_end - 1e-10:
        h_s = min(h, t_end - t)
        k1 = f(t, C)
        C_p = C + h_s * k1
        k2 = f(t + h_s, C_p)
        C += h_s * (k1 + k2) / 2
        t += h_s
        t_vals.append(t); C_vals.append(C)
    return np.array(t_vals), np.array(C_vals)

def runge_kutta4(f, t0, C0, h, t_end):
    t_vals, C_vals = [t0], [C0]
    t, C = t0, C0
    while t < t_end - 1e-10:
        h_s = min(h, t_end - t)
        k1 = f(t,         C)
        k2 = f(t + h_s/2, C + h_s*k1/2)
        k3 = f(t + h_s/2, C + h_s*k2/2)
        k4 = f(t + h_s,   C + h_s*k3)
        C += (h_s/6) * (k1 + 2*k2 + 2*k3 + k4)
        t += h_s
        t_vals.append(t); C_vals.append(C)
    return np.array(t_vals), np.array(C_vals)

# ─── Root Finding ─────────────────────────────────────────────────────────────
def bisection_method(g, a, b, tol=1e-8, max_iter=100):
    if g(a) * g(b) >= 0:
        return None, []
    history = []
    for i in range(max_iter):
        c = (a + b) / 2.0
        err = abs(b - a) / 2.0
        history.append({'Iter': i+1, 'a': round(a,6), 'b': round(b,6),
                        'Midpoint c': round(c,6), 'g(c)': round(g(c),4), '|Error|': f'{err:.2e}'})
        if err < tol or abs(g(c)) < 1e-12:
            break
        if g(a) * g(c) < 0:
            b = c
        else:
            a = c
    return c, history

def newton_raphson_method(g, g_prime, x0, tol=1e-8, max_iter=50):
    history = []
    x = x0
    for i in range(max_iter):
        gx = g(x)
        gpx = g_prime(x)
        if abs(gpx) < 1e-15:
            break
        x_new = x - gx / gpx
        err = abs(x_new - x)
        history.append({'Iter': i+1, 'xₙ': round(x,6), 'g(xₙ)': round(gx,4),
                        "g'(xₙ)": round(gpx,4), 'xₙ₊₁': round(x_new,6), '|Error|': f'{err:.2e}'})
        x = x_new
        if err < tol:
            break
    return x, history

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚗️ CSC 301 Controls")
    st.markdown("---")

    st.markdown("**🧪 Drug Selection**")
    drug = st.selectbox("Drug", ["Moxifloxacin (MOXI)"], index=0,
                        help="Moxifloxacin is selected for its clean PK profile")

    st.markdown("---")
    st.markdown("**🔢 IVP Solver Settings**")
    h_step = st.slider("Step size h (hours)", 0.05, 2.0, 0.5, 0.05,
                       help="Smaller h = more accurate but slower")
    t_end = st.slider("Simulate until (hours)", 6.0, 24.0, 24.0, 1.0)

    show_euler = st.checkbox("Show Euler", value=True)
    show_heun  = st.checkbox("Show Modified Euler (Heun)", value=True)
    show_rk4   = st.checkbox("Show RK4", value=True)

    st.markdown("---")
    st.markdown("**🎯 Root Finding**")
    C_threshold = st.slider("Concentration threshold (ng/mL)", 3000, 8000, 7000, 100,
                            help="Find when concentration crosses this level")

    st.markdown("---")
    st.markdown("**📊 Fitted PK Parameters**")
    st.markdown(f"""
    <div style='font-family:JetBrains Mono,monospace;font-size:0.78rem;color:#8888cc;line-height:2'>
    A  = {A_fit:,.0f} ng/mL<br>
    kₐ = {ka_fit:.4f} hr⁻¹<br>
    kₑ = {ke_fit:.4f} hr⁻¹<br>
    t½ = {np.log(2)/ke_fit:.2f} hr
    </div>
    """, unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class='main-header'>
  <h1>⚗️ SCR-003 Drug Concentration Modeling</h1>
  <p>CSC 301 · Numerical Issues in Scientific Programming · Final Project &nbsp;|&nbsp; 
     Applying IVP solvers and root-finding to real clinical pharmacokinetic data</p>
</div>
""", unsafe_allow_html=True)

# ─── KPI Row ──────────────────────────────────────────────────────────────────
t_dense = np.linspace(0.01, 24, 5000)
C_dense = pk_analytical(t_dense)

def g_thresh(t):
    return pk_analytical(t) - C_threshold

t_sign = np.where(np.diff(np.sign(np.array([g_thresh(tt) for tt in t_dense]))))[0]
t1_approx = t_dense[t_sign[0]] if len(t_sign) > 0 else None
t2_approx = t_dense[t_sign[1]] if len(t_sign) > 1 else None

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.markdown(f"""<div class='metric-card'>
    <div class='val'>{C_dense.max()/1000:.1f}k</div>
    <div class='lbl'>Peak (ng/mL)</div></div>""", unsafe_allow_html=True)
with col2:
    tmax = t_dense[np.argmax(C_dense)]
    st.markdown(f"""<div class='metric-card'>
    <div class='val'>{tmax:.1f}h</div>
    <div class='lbl'>Tmax</div></div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""<div class='metric-card'>
    <div class='val'>{np.log(2)/ke_fit:.1f}h</div>
    <div class='lbl'>Half-Life</div></div>""", unsafe_allow_html=True)
with col4:
    val = f"{t1_approx:.1f}h" if t1_approx else "N/A"
    st.markdown(f"""<div class='metric-card'>
    <div class='val'>{val}</div>
    <div class='lbl'>Reach {C_threshold//1000}k ng/mL</div></div>""", unsafe_allow_html=True)
with col5:
    if t1_approx and t2_approx:
        dur = t2_approx - t1_approx
        st.markdown(f"""<div class='metric-card'>
        <div class='val'>{dur:.1f}h</div>
        <div class='lbl'>Above threshold</div></div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""<div class='metric-card'>
        <div class='val'>—</div>
        <div class='lbl'>Above threshold</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 IVP Solvers", "📉 Convergence Analysis", "🎯 Root Finding", "🔬 Raw Data"
])

COLORS = {
    'euler': '#ff6b6b', 'heun': '#ffd93d', 'rk4': '#6bcb77',
    'data': '#4d96ff', 'fit': '#c77dff', 'threshold': '#ff9f43'
}

# ═══ TAB 1: IVP Solvers ═══════════════════════════════════════════════════════
with tab1:
    st.markdown("""<div class='section-header'>
    <h2>Initial Value Problem Solvers</h2>
    <p>dC/dt = A·kₐ·kₑ·e^(−kₐt) − kₑ·C &nbsp;|&nbsp; C(0) = 0</p>
    </div>""", unsafe_allow_html=True)

    t0, C0 = 0.01, 0.0

    # Run solvers
    t_e, C_e   = euler(f_ode,         t0, C0, h_step, t_end)
    t_he, C_he = modified_euler(f_ode, t0, C0, h_step, t_end)
    t_rk, C_rk = runge_kutta4(f_ode,  t0, C0, h_step, t_end)

    t_ref = np.linspace(t0, t_end, 2000)
    C_ref = pk_analytical(t_ref)

    fig = make_subplots(rows=2, cols=1, row_heights=[0.65, 0.35],
                        vertical_spacing=0.06,
                        subplot_titles=["Concentration vs. Time", "Absolute Error vs. Analytical Solution"])

    fig.add_trace(go.Scatter(x=t_ref, y=C_ref, name='Analytical',
        line=dict(color=COLORS['fit'], width=3), mode='lines'), row=1, col=1)

    if show_euler:
        fig.add_trace(go.Scatter(x=t_e, y=C_e, name=f'Euler (h={h_step})',
            line=dict(color=COLORS['euler'], width=2, dash='dash'), mode='lines'), row=1, col=1)
        err_e = np.abs(C_e - pk_analytical(t_e))
        fig.add_trace(go.Scatter(x=t_e, y=err_e, name='Euler error',
            line=dict(color=COLORS['euler'], width=1.5), mode='lines', showlegend=False), row=2, col=1)

    if show_heun:
        fig.add_trace(go.Scatter(x=t_he, y=C_he, name=f'Modified Euler (h={h_step})',
            line=dict(color=COLORS['heun'], width=2, dash='dot'), mode='lines'), row=1, col=1)
        err_he = np.abs(C_he - pk_analytical(t_he))
        fig.add_trace(go.Scatter(x=t_he, y=err_he, name='Heun error',
            line=dict(color=COLORS['heun'], width=1.5), mode='lines', showlegend=False), row=2, col=1)

    if show_rk4:
        fig.add_trace(go.Scatter(x=t_rk, y=C_rk, name=f'RK4 (h={h_step})',
            line=dict(color=COLORS['rk4'], width=2, dash='dashdot'), mode='lines'), row=1, col=1)
        err_rk = np.abs(C_rk - pk_analytical(t_rk))
        fig.add_trace(go.Scatter(x=t_rk, y=err_rk, name='RK4 error',
            line=dict(color=COLORS['rk4'], width=1.5), mode='lines', showlegend=False), row=2, col=1)

    # Observed data
    fig.add_trace(go.Scatter(x=t_obs, y=C_obs, name='Observed (SCR-003 mean)',
        mode='markers', marker=dict(color=COLORS['data'], size=9, line=dict(color='white', width=1))), row=1, col=1)

    # Threshold line
    fig.add_hline(y=C_threshold, line=dict(color=COLORS['threshold'], dash='dash', width=1.5),
                  annotation_text=f"Threshold: {C_threshold:,} ng/mL", row=1, col=1)

    fig.update_layout(
        height=580,
        paper_bgcolor='#0f0f1a', plot_bgcolor='#0f0f1a',
        font=dict(color='#c8c8e8', family='JetBrains Mono'),
        legend=dict(bgcolor='#1a1a3a', bordercolor='#3a3a6a', borderwidth=1),
        margin=dict(t=40, b=20, l=20, r=20)
    )
    fig.update_xaxes(gridcolor='#2a2a4a', showgrid=True, title_text="Time post-dose (hours)", row=2, col=1)
    fig.update_xaxes(gridcolor='#2a2a4a', showgrid=True, row=1, col=1)
    fig.update_yaxes(gridcolor='#2a2a4a', showgrid=True, title_text="MOXI (ng/mL)", row=1, col=1)
    fig.update_yaxes(gridcolor='#2a2a4a', showgrid=True, title_text="|Error| (ng/mL)", row=2, col=1)

    st.plotly_chart(fig, use_container_width=True)

    # Error summary table
    st.markdown("**Error Summary at h = " + str(h_step) + " hr**")
    rows = []
    if show_euler:
        e = np.abs(C_e - pk_analytical(t_e))
        rows.append({"Method": "Euler", "Max Error": f"{e.max():,.1f}", "Mean Error": f"{e.mean():,.1f}", "Final C (ng/mL)": f"{C_e[-1]:,.1f}", "Steps": len(t_e)-1})
    if show_heun:
        e = np.abs(C_he - pk_analytical(t_he))
        rows.append({"Method": "Modified Euler (Heun)", "Max Error": f"{e.max():,.1f}", "Mean Error": f"{e.mean():,.1f}", "Final C (ng/mL)": f"{C_he[-1]:,.1f}", "Steps": len(t_he)-1})
    if show_rk4:
        e = np.abs(C_rk - pk_analytical(t_rk))
        rows.append({"Method": "RK4", "Max Error": f"{e.max():,.1f}", "Mean Error": f"{e.mean():,.1f}", "Final C (ng/mL)": f"{C_rk[-1]:,.1f}", "Steps": len(t_rk)-1})
    ref_val = pk_analytical(t_end)
    rows.append({"Method": "Analytical (reference)", "Max Error": "—", "Mean Error": "—", "Final C (ng/mL)": f"{ref_val:,.1f}", "Steps": "∞"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.info(f"💡 **Try it:** Drag the step size `h` slider in the sidebar from **2.0 → 0.05** and watch Euler's error collapse while RK4 stays accurate throughout.")

# ═══ TAB 2: Convergence ═══════════════════════════════════════════════════════
with tab2:
    st.markdown("""<div class='section-header'>
    <h2>Convergence Analysis</h2>
    <p>Log-log plot of max error vs. step size — confirms theoretical O(h), O(h²), O(h⁴) orders</p>
    </div>""", unsafe_allow_html=True)

    with st.spinner("Computing convergence across step sizes..."):
        step_sizes = [2.0, 1.5, 1.0, 0.75, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01]
        errs = {'Euler': [], 'Modified Euler': [], 'RK4': []}
        t0c, C0c, t_endc = 0.01, 0.0, 24.0

        for h_t in step_sizes:
            te, Ce   = euler(f_ode,         t0c, C0c, h_t, t_endc)
            the, Che = modified_euler(f_ode, t0c, C0c, h_t, t_endc)
            trk, Crk = runge_kutta4(f_ode,  t0c, C0c, h_t, t_endc)
            errs['Euler'].append(np.abs(Ce - pk_analytical(te)).max())
            errs['Modified Euler'].append(np.abs(Che - pk_analytical(the)).max())
            errs['RK4'].append(np.abs(Crk - pk_analytical(trk)).max())

    h_arr = np.array(step_sizes)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=step_sizes, y=errs['Euler'],   name='Euler',
        mode='lines+markers', line=dict(color=COLORS['euler'], width=2.5),
        marker=dict(size=8, symbol='circle')))
    fig2.add_trace(go.Scatter(x=step_sizes, y=errs['Modified Euler'], name='Modified Euler (Heun)',
        mode='lines+markers', line=dict(color=COLORS['heun'], width=2.5),
        marker=dict(size=8, symbol='square')))
    fig2.add_trace(go.Scatter(x=step_sizes, y=errs['RK4'], name='RK4',
        mode='lines+markers', line=dict(color=COLORS['rk4'], width=2.5),
        marker=dict(size=8, symbol='triangle-up')))

    # Reference lines
    fig2.add_trace(go.Scatter(x=step_sizes, y=4000*h_arr**1, name='O(h¹)',
        mode='lines', line=dict(color='#555577', width=1.5, dash='dash')))
    fig2.add_trace(go.Scatter(x=step_sizes, y=3000*h_arr**2, name='O(h²)',
        mode='lines', line=dict(color='#666688', width=1.5, dash='dot')))
    fig2.add_trace(go.Scatter(x=step_sizes, y=800*h_arr**4, name='O(h⁴)',
        mode='lines', line=dict(color='#7777aa', width=1.5, dash='dashdot')))

    fig2.update_layout(
        xaxis=dict(type='log', title='Step size h (hours)', gridcolor='#2a2a4a'),
        yaxis=dict(type='log', title='Max |Error| (ng/mL)', gridcolor='#2a2a4a'),
        paper_bgcolor='#0f0f1a', plot_bgcolor='#0f0f1a',
        font=dict(color='#c8c8e8', family='JetBrains Mono'),
        legend=dict(bgcolor='#1a1a3a', bordercolor='#3a3a6a', borderwidth=1),
        title='Convergence: Max Error vs. Step Size (log-log)',
        height=480, margin=dict(t=50, b=20, l=20, r=20)
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Empirical orders
    st.markdown("**Empirical Convergence Orders**")
    order_rows = []
    for name in ['Euler', 'Modified Euler', 'RK4']:
        e_arr = np.array(errs[name])
        slope, _ = np.polyfit(np.log(h_arr), np.log(e_arr), 1)
        theory = {'Euler': 1, 'Modified Euler': 2, 'RK4': 4}[name]
        order_rows.append({
            "Method": name,
            "Empirical Order": f"{slope:.2f}",
            "Theoretical Order": str(theory),
            "Match?": "✅" if abs(slope - theory) < 0.3 else "⚠️"
        })
    st.dataframe(pd.DataFrame(order_rows), use_container_width=True, hide_index=True)

# ═══ TAB 3: Root Finding ══════════════════════════════════════════════════════
with tab3:
    st.markdown("""<div class='section-header'>
    <h2>Root Finding — Threshold Crossing Times</h2>
    <p>Find t₁, t₂ such that C(t) = threshold using Bisection and Newton–Raphson</p>
    </div>""", unsafe_allow_html=True)

    def g(t):
        return pk_analytical(t) - C_threshold

    def g_prime(t):
        C_t = pk_analytical(t)
        return f_ode(t, C_t)

    # Find brackets from sign changes
    t_test = np.linspace(0.01, 24, 50000)
    g_test = np.array([g(t) for t in t_test])
    sc_idx = np.where(np.diff(np.sign(g_test)))[0]

    if len(sc_idx) >= 2:
        a1, b1 = t_test[sc_idx[0]], t_test[sc_idx[0]+1]
        a2, b2 = t_test[sc_idx[1]], t_test[sc_idx[1]+1]

        root1_bis, hist1_bis = bisection_method(g, a1, b1)
        root1_nr,  hist1_nr  = newton_raphson_method(g, g_prime, x0=(a1+b1)/2)
        root2_bis, hist2_bis = bisection_method(g, a2, b2)
        root2_nr,  hist2_nr  = newton_raphson_method(g, g_prime, x0=(a2+b2)/2)

        # Plot
        t_plot = np.linspace(0.01, 24, 2000)
        C_plot = pk_analytical(t_plot)

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=t_plot, y=C_plot, name='PK Model',
            line=dict(color=COLORS['fit'], width=3), mode='lines'))
        fig3.add_trace(go.Scatter(x=t_obs, y=C_obs, name='Observed data',
            mode='markers', marker=dict(color=COLORS['data'], size=9, line=dict(color='white', width=1))))

        # Shade therapeutic window
        mask = C_plot >= C_threshold
        fig3.add_trace(go.Scatter(
            x=np.concatenate([t_plot[mask], t_plot[mask][::-1]]),
            y=np.concatenate([C_plot[mask], np.full(mask.sum(), C_threshold)]),
            fill='toself', fillcolor='rgba(107,203,119,0.1)',
            line=dict(color='rgba(0,0,0,0)'), name='Therapeutic window', showlegend=True))

        fig3.add_hline(y=C_threshold, line=dict(color=COLORS['threshold'], dash='dash', width=2),
                      annotation_text=f"Threshold: {C_threshold:,} ng/mL")

        if root1_nr:
            fig3.add_vline(x=root1_nr, line=dict(color=COLORS['rk4'], dash='dot', width=1.5),
                           annotation_text=f"t₁ = {root1_nr:.3f} hr")
        if root2_nr:
            fig3.add_vline(x=root2_nr, line=dict(color=COLORS['rk4'], dash='dot', width=1.5),
                           annotation_text=f"t₂ = {root2_nr:.3f} hr")

        fig3.update_layout(
            height=420, paper_bgcolor='#0f0f1a', plot_bgcolor='#0f0f1a',
            font=dict(color='#c8c8e8', family='JetBrains Mono'),
            xaxis=dict(gridcolor='#2a2a4a', title='Time post-dose (hours)'),
            yaxis=dict(gridcolor='#2a2a4a', title='MOXI (ng/mL)'),
            legend=dict(bgcolor='#1a1a3a', bordercolor='#3a3a6a', borderwidth=1),
            margin=dict(t=20, b=20, l=20, r=20)
        )
        st.plotly_chart(fig3, use_container_width=True)

        # Root 1 and Root 2 results
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.markdown(f"**Root 1 — Concentration ↑ crosses {C_threshold:,} ng/mL**")
            st.markdown(f"""
            | Method | Root (hours) | Iterations |
            |--------|-------------|------------|
            | Bisection | `{root1_bis:.8f}` | {len(hist1_bis)} |
            | Newton–Raphson | `{root1_nr:.8f}` | {len(hist1_nr)} |
            """)
        with col_r2:
            st.markdown(f"**Root 2 — Concentration ↓ drops below {C_threshold:,} ng/mL**")
            st.markdown(f"""
            | Method | Root (hours) | Iterations |
            |--------|-------------|------------|
            | Bisection | `{root2_bis:.8f}` | {len(hist2_bis)} |
            | Newton–Raphson | `{root2_nr:.8f}` | {len(hist2_nr)} |
            """)

        st.markdown(f"**⏱ Time above threshold: `{root2_nr - root1_nr:.2f}` hours "
                    f"({(root2_nr - root1_nr)*60:.0f} minutes)**")

        # Convergence plot
        fig_conv = make_subplots(rows=1, cols=2,
            subplot_titles=["Root 1 Convergence", "Root 2 Convergence"])

        for col_idx, (hist_b, hist_n, label) in enumerate(
                [(hist1_bis, hist1_nr, "Root 1"), (hist2_bis, hist2_nr, "Root 2")], start=1):
            e_b = [float(h['|Error|']) for h in hist_b]
            e_n = [float(h['|Error|']) for h in hist_n]
            fig_conv.add_trace(go.Scatter(y=e_b, name='Bisection' if col_idx==1 else 'Bisection ',
                mode='lines+markers', line=dict(color=COLORS['euler'], width=2),
                marker=dict(size=7)), row=1, col=col_idx)
            fig_conv.add_trace(go.Scatter(y=e_n, name='Newton–Raphson' if col_idx==1 else 'Newton–Raphson ',
                mode='lines+markers', line=dict(color=COLORS['rk4'], width=2),
                marker=dict(size=7)), row=1, col=col_idx)

        fig_conv.update_yaxes(type='log', gridcolor='#2a2a4a', title_text='|Error|')
        fig_conv.update_xaxes(gridcolor='#2a2a4a', title_text='Iteration')
        fig_conv.update_layout(
            height=360, paper_bgcolor='#0f0f1a', plot_bgcolor='#0f0f1a',
            font=dict(color='#c8c8e8', family='JetBrains Mono'),
            legend=dict(bgcolor='#1a1a3a', bordercolor='#3a3a6a', borderwidth=1),
            margin=dict(t=40, b=20, l=20, r=20)
        )
        st.plotly_chart(fig_conv, use_container_width=True)

        # Iteration tables
        with st.expander("📋 View iteration tables"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Bisection — Root 1**")
                st.dataframe(pd.DataFrame(hist1_bis), use_container_width=True, hide_index=True)
            with c2:
                st.markdown("**Newton–Raphson — Root 1**")
                st.dataframe(pd.DataFrame(hist1_nr), use_container_width=True, hide_index=True)
    else:
        st.warning(f"The concentration curve never crosses {C_threshold:,} ng/mL. Try lowering the threshold slider.")

# ═══ TAB 4: Raw Data ══════════════════════════════════════════════════════════
with tab4:
    st.markdown("""<div class='section-header'>
    <h2>SCR-003 Raw Data Explorer</h2>
    <p>Individual subject Moxifloxacin concentration profiles from the clinical trial</p>
    </div>""", unsafe_allow_html=True)

    fig4 = go.Figure()
    for subj in moxi_raw['RANDID'].unique():
        sub = moxi_raw[moxi_raw['RANDID'] == subj].sort_values('TPT')
        fig4.add_trace(go.Scatter(x=sub['TPT'], y=sub['MOXI'],
            mode='lines+markers', name=f"Subject {subj}",
            line=dict(width=1.2), marker=dict(size=4), opacity=0.6,
            showlegend=True))

    fig4.add_trace(go.Scatter(x=t_obs, y=C_obs, name='<b>Population Mean</b>',
        mode='lines+markers', line=dict(color='white', width=3),
        marker=dict(size=10, color='white', line=dict(color=COLORS['fit'], width=2))))

    fig4.update_layout(
        height=500, paper_bgcolor='#0f0f1a', plot_bgcolor='#0f0f1a',
        font=dict(color='#c8c8e8', family='JetBrains Mono'),
        xaxis=dict(gridcolor='#2a2a4a', title='Time post-dose (hours)'),
        yaxis=dict(gridcolor='#2a2a4a', title='Moxifloxacin concentration (ng/mL)'),
        legend=dict(bgcolor='#1a1a3a', bordercolor='#3a3a6a', borderwidth=1,
                    font=dict(size=9), itemsizing='constant'),
        margin=dict(t=20, b=20, l=20, r=20)
    )
    st.plotly_chart(fig4, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Mean Curve Data**")
        st.dataframe(moxi_mean.rename(columns={
            'time_h': 'Time (hr)', 'conc_mean': 'Mean (ng/mL)',
            'conc_sem': 'SEM', 'n': 'N subjects'
        }).round(2), use_container_width=True, hide_index=True)
    with c2:
        st.markdown("**Dataset Summary**")
        st.markdown(f"""
        | Field | Value |
        |-------|-------|
        | Total records | {len(df):,} |
        | Unique subjects | {df['RANDID'].nunique()} |
        | Treatments | {df['TRTA'].nunique()} |
        | MOXI records | {df['MOXI'].notna().sum()} |
        | MOXI subjects | {moxi_raw['RANDID'].nunique()} |
        | Timepoints | {moxi_raw['TPT'].nunique()} |
        """)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#555577;font-size:0.82rem;font-family:JetBrains Mono,monospace;padding:1rem'>
CSC 301 · Numerical Issues in Scientific Programming · SCR-003 Clinical Data Analysis<br>
Methods: Euler · Modified Euler (Heun's) · Runge–Kutta 4 · Bisection · Newton–Raphson
</div>
""", unsafe_allow_html=True)
