"""Streamlit web dashboard for the bus fleet transition optimiser.
Run with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from fleet_transition import Config, FleetModel, run_optimisation

st.set_page_config(page_title="Bus Fleet Transition Planner", page_icon="🚌", layout="wide")
st.title("🚌 Electric vs Diesel Bus Fleet Transition Planner")
st.caption("Multi-objective optimisation (NSGA-II): cost vs CO₂ vs operational risk")

# ---------------- Sidebar inputs ----------------
with st.sidebar:
    st.header("Inputs")
    fleet = st.number_input("Fleet size (buses)", 20, 2000, 200, step=10)
    budget = st.slider("Annual capex budget ($M)", 2.0, 40.0, 12.0, 0.5)
    target = st.slider("Min EV share by final year (%)", 0, 100, 30, 5)
    ev_price = st.number_input("EV bus price ($)", 200_000, 900_000, 450_000, step=10_000)
    subsidy = st.number_input("Subsidy per EV ($)", 0, 300_000, 60_000, step=5_000)
    diesel_price = st.number_input("Diesel price ($/L)", 0.3, 4.0, 1.10, step=0.05)
    elec_price = st.number_input("Electricity price ($/kWh)", 0.02, 0.60, 0.12, step=0.01)
    grid_ef = st.number_input("Grid emissions (kg CO₂/kWh)", 0.0, 1.2, 0.70, step=0.05)
    st.subheader("Solver")
    gens = st.slider("Generations", 50, 600, 200, 50)
    pop = st.slider("Population", 50, 300, 120, 10)
    run = st.button("▶ Run optimisation", type="primary", width="stretch")


@st.cache_data(show_spinner="Optimising…")
def solve(params: dict):
    cfg = Config(**params)
    model, res = run_optimisation(cfg)
    base = model.evaluate(np.zeros((1, cfg.horizon)))
    order = np.argsort(res.F[:, 0])
    return res.X[order].astype(int), res.F[order], float(base["cost"][0]), float(base["co2"][0])


params = dict(fleet_size=int(fleet), annual_budget=budget * 1e6, min_ev_share_final=target / 100,
              ev_price_start=float(ev_price), ev_subsidy=float(subsidy),
              diesel_price_start=float(diesel_price), elec_price_start=float(elec_price),
              grid_ef_start=float(grid_ef), generations=int(gens), pop_size=int(pop),
              max_buses_per_year=max(10, int(fleet) // 5))

if "first" not in st.session_state or run:
    st.session_state["first"] = True
X, F, base_cost, base_co2 = solve(params)
cfg = Config(**params)
model = FleetModel(cfg)
years = cfg.start_year + np.arange(cfg.horizon)

if len(F) == 0:
    st.error("No feasible plan. Relax the budget or lower the EV target.")
    st.stop()

# ---------------- Choose a plan ----------------
st.subheader("1. Set your priorities")
c1, c2, c3, c4 = st.columns(4)
wc = c1.slider("Lower cost", 0, 10, 5)
we = c2.slider("Lower CO₂", 0, 10, 5)
wr = c3.slider("Lower risk", 0, 10, 5)
Fn = (F - F.min(0)) / (F.max(0) - F.min(0) + 1e-12)
score = wc * Fn[:, 0] + we * Fn[:, 1] + wr * Fn[:, 2]
auto = int(score.argmin())
idx = c4.number_input("…or pick plan # (0 = cheapest)", 0, len(F) - 1, auto)
i = int(idx)

r = model.evaluate(X[i:i + 1])
ev = r["ev_fleet"][0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("NPV cost", f"${F[i,0]:.1f}M", f"{F[i,0]-base_cost:+.1f}M vs all-diesel", delta_color="inverse")
k2.metric("CO₂ emitted", f"{F[i,1]:.0f} kt", f"{-100*(1-F[i,1]/base_co2):.1f}% vs diesel", delta_color="inverse")
k3.metric("EVs bought", int(X[i].sum()), f"final share {100*ev[-1]/cfg.fleet_size:.0f}%")
k4.metric("Risk index", f"{F[i,2]:.2f}")

# ---------------- Charts ----------------
st.subheader("2. Pareto front")
fig = go.Figure()
fig.add_trace(go.Scatter(x=F[:, 0], y=F[:, 1], mode="markers", name="Plans",
                         marker=dict(color=F[:, 2], colorscale="RdYlGn_r", showscale=True,
                                     colorbar=dict(title="Risk"), size=8),
                         text=[f"Plan {k}" for k in range(len(F))]))
fig.add_trace(go.Scatter(x=[F[i, 0]], y=[F[i, 1]], mode="markers", name="Selected",
                         marker=dict(symbol="star", size=20, color="black")))
fig.add_trace(go.Scatter(x=[base_cost], y=[base_co2], mode="markers", name="All diesel",
                         marker=dict(symbol="diamond", size=13, color="gray")))
fig.update_layout(xaxis_title="NPV cost ($M)", yaxis_title="CO₂ (kt)", height=430)
st.plotly_chart(fig, width="stretch")

st.subheader("3. Rollout of the selected plan")
fig2 = make_subplots(specs=[[{"secondary_y": True}]])
fig2.add_bar(x=years, y=X[i], name="EVs bought", marker_color="#1a9e5c")
fig2.add_scatter(x=years, y=100 * ev / cfg.fleet_size, name="EV share %",
                 mode="lines+markers", secondary_y=True)
fig2.update_yaxes(title_text="Buses per year", secondary_y=False)
fig2.update_yaxes(title_text="EV share %", range=[0, 100], secondary_y=True)
fig2.update_layout(height=380)
st.plotly_chart(fig2, width="stretch")

sched = pd.DataFrame({"EVs bought": X[i], "EVs in fleet": ev.astype(int),
                      "Diesel left": r["diesel_fleet"][0].astype(int),
                      "EV share %": (100 * ev / cfg.fleet_size).round(0)}, index=years).T
st.dataframe(sched, width="stretch")

st.download_button("⬇ Download all Pareto plans (CSV)",
                   pd.DataFrame(X, columns=years).assign(cost_M=F[:, 0], co2_kt=F[:, 1], risk=F[:, 2])
                   .to_csv(index=False), "pareto_front.csv", "text/csv")