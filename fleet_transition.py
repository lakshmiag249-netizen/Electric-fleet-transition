"""
Electric vs Diesel Bus Fleet Transition Planning
Multi-objective optimisation with NSGA-II (pymoo)

Decision   : how many diesel buses to replace with electric buses in each year
Objectives : (1) minimise total cost (NPV, $M)
             (2) minimise cumulative CO2 emissions (kilotonnes)
             (3) minimise operational risk index (range limits + rollout shock)
Constraints: yearly capex budget, fleet size, minimum EV share by final year

All numbers are ASSUMPTIONS - replace them with your agency's real data
in the `Config` class below.
"""
import os
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")                      # works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination


# ----------------------------------------------------------------------
# 1. INPUT DATA (edit these)
# ----------------------------------------------------------------------
@dataclass
class Config:
    start_year: int = 2026
    horizon: int = 15                 # 2026 ... 2040
    fleet_size: int = 200             # all diesel today
    km_per_bus_year: float = 60_000
    discount_rate: float = 0.07
    bus_life_years: int = 12

    # Diesel bus
    diesel_l_per_km: float = 0.38
    diesel_price_start: float = 1.10          # $/L
    diesel_price_growth: float = 0.02         # per year
    diesel_maint_per_km: float = 0.18
    diesel_maint_growth: float = 0.03         # ageing fleet
    co2_kg_per_litre: float = 2.68
    diesel_salvage: float = 30_000            # sale of retired diesel bus

    # Electric bus
    ev_price_start: float = 450_000
    ev_price_decline: float = 0.04            # per year (battery learning)
    ev_subsidy: float = 60_000                # per bus
    charger_cost_per_bus: float = 35_000
    ev_kwh_per_km: float = 1.20
    elec_price_start: float = 0.12            # $/kWh
    elec_price_growth: float = 0.015
    ev_maint_per_km: float = 0.10
    grid_ef_start: float = 0.70               # kg CO2 / kWh
    grid_ef_decline: float = 0.04             # grid decarbonises

    # Constraints
    annual_budget: float = 12_000_000         # max capex per year ($)
    max_buses_per_year: int = 40              # upper bound of decision var
    min_ev_share_final: float = 0.30          # policy target by final year

    # Risk model weights
    risk_range_weight: float = 1.0            # (EV share)^2
    risk_shock_weight: float = 10.0           # (yearly additions / fleet)^2

    # NSGA-II settings
    pop_size: int = 150
    generations: int = 300
    seed: int = 1


# ----------------------------------------------------------------------
# 2. FLEET MODEL  (vectorised: X has shape [n_solutions, horizon])
# ----------------------------------------------------------------------
class FleetModel:
    def __init__(self, cfg: Config):
        self.c = cfg
        t = np.arange(cfg.horizon)
        self.t = t
        self.df = 1 / (1 + cfg.discount_rate) ** t
        self.diesel_price = cfg.diesel_price_start * (1 + cfg.diesel_price_growth) ** t
        self.diesel_maint = cfg.diesel_maint_per_km * (1 + cfg.diesel_maint_growth) ** t
        self.ev_price = cfg.ev_price_start * (1 - cfg.ev_price_decline) ** t
        self.elec_price = cfg.elec_price_start * (1 + cfg.elec_price_growth) ** t
        self.grid_ef = cfg.grid_ef_start * (1 - cfg.grid_ef_decline) ** t
        # residual value of an EV bought in year t, measured at the end of horizon
        age_at_end = cfg.horizon - t
        self.residual_frac = np.clip(1 - age_at_end / cfg.bus_life_years, 0, 1)

    def evaluate(self, X):
        c = self.c
        X = np.asarray(X, dtype=float)
        ev_fleet = np.minimum(np.cumsum(X, axis=1), c.fleet_size)   # EVs in service
        diesel_fleet = c.fleet_size - ev_fleet
        km = c.km_per_bus_year

        # --- capex (per year) ---
        unit_ev = self.ev_price + c.charger_cost_per_bus - c.ev_subsidy - c.diesel_salvage
        capex = X * unit_ev

        # --- opex (per year) ---
        diesel_opex = diesel_fleet * km * (c.diesel_l_per_km * self.diesel_price + self.diesel_maint)
        ev_opex = ev_fleet * km * (c.ev_kwh_per_km * self.elec_price + c.ev_maint_per_km)

        # --- residual value of EVs at the end ---
        residual = (X * self.ev_price * self.residual_frac).sum(axis=1) * self.df[-1]

        npv_cost = ((capex + diesel_opex + ev_opex) * self.df).sum(axis=1) - residual

        # --- emissions (kg -> kilotonnes) ---
        co2_diesel = diesel_fleet * km * c.diesel_l_per_km * c.co2_kg_per_litre
        co2_ev = ev_fleet * km * c.ev_kwh_per_km * self.grid_ef
        co2_kt = (co2_diesel + co2_ev).sum(axis=1) / 1e6

        # --- operational risk index ---
        share = ev_fleet / c.fleet_size
        shock = X / c.fleet_size
        risk = (c.risk_range_weight * share ** 2 + c.risk_shock_weight * shock ** 2).sum(axis=1)

        return dict(cost=npv_cost / 1e6, co2=co2_kt, risk=risk,
                    capex=capex, ev_fleet=ev_fleet, diesel_fleet=diesel_fleet)


# ----------------------------------------------------------------------
# 3. OPTIMISATION PROBLEM
# ----------------------------------------------------------------------
class TransitionProblem(Problem):
    def __init__(self, model: FleetModel):
        self.m = model
        c = model.c
        super().__init__(n_var=c.horizon, n_obj=3, n_ieq_constr=3,
                         xl=np.zeros(c.horizon), xu=np.full(c.horizon, c.max_buses_per_year),
                         vtype=int)

    def _evaluate(self, X, out, *args, **kwargs):
        c = self.m.c
        r = self.m.evaluate(X)
        out["F"] = np.column_stack([r["cost"], r["co2"], r["risk"]])
        total = X.sum(axis=1)
        g1 = total - c.fleet_size                                   # cannot exceed fleet
        g2 = c.min_ev_share_final * c.fleet_size - total            # policy target
        g3 = r["capex"].max(axis=1) - c.annual_budget               # yearly budget
        out["G"] = np.column_stack([g1, g2, g3 / 1e6])              # G <= 0 means feasible


def run_optimisation(cfg: Config):
    model = FleetModel(cfg)
    problem = TransitionProblem(model)
    algorithm = NSGA2(
        pop_size=cfg.pop_size,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
        mutation=PM(eta=20, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True,
    )
    res = minimize(problem, algorithm, get_termination("n_gen", cfg.generations),
                   seed=cfg.seed, verbose=False)
    return model, res


# ----------------------------------------------------------------------
# 4. DECISION SUPPORT: pick compromise solutions
# ----------------------------------------------------------------------
def pick_solutions(F):
    """Return indices of: min cost, min CO2, min risk, and a balanced 'knee' solution."""
    Fn = (F - F.min(0)) / (F.max(0) - F.min(0) + 1e-12)
    balanced = np.argmin(np.linalg.norm(Fn, axis=1))               # closest to ideal point
    return {"Lowest cost": int(F[:, 0].argmin()),
            "Lowest CO2": int(F[:, 1].argmin()),
            "Lowest risk": int(F[:, 2].argmin()),
            "Balanced (recommended)": int(balanced)}


# ----------------------------------------------------------------------
# 5. REPORTING (tables + PNG charts, used when running this file directly)
# ----------------------------------------------------------------------
def make_outputs(cfg, model, res, outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    X, F = res.X.astype(int), res.F
    years = cfg.start_year + model.t
    picks = pick_solutions(F)

    base = model.evaluate(np.zeros((1, cfg.horizon)))
    print(f"\nBaseline (all diesel): cost = {base['cost'][0]:.1f} $M | "
          f"CO2 = {base['co2'][0]:.1f} kt | risk = {base['risk'][0]:.2f}")
    print(f"Pareto-optimal plans found: {len(F)}\n")

    rows, schedules = [], {}
    for name, i in picks.items():
        r = model.evaluate(X[i:i + 1])
        schedules[name] = X[i]
        rows.append({"Strategy": name, "EV buses bought": int(X[i].sum()),
                     "Final EV share %": round(100 * r["ev_fleet"][0, -1] / cfg.fleet_size, 1),
                     "NPV cost $M": round(F[i, 0], 1),
                     "CO2 kt": round(F[i, 1], 1),
                     "CO2 saved vs diesel %": round(100 * (1 - F[i, 1] / base["co2"][0]), 1),
                     "Risk index": round(F[i, 2], 2)})
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))

    summary.to_csv(f"{outdir}/summary.csv", index=False)
    pd.DataFrame(X, columns=years).assign(
        cost_M=F[:, 0], co2_kt=F[:, 1], risk=F[:, 2]).to_csv(f"{outdir}/pareto_front.csv", index=False)
    pd.DataFrame(schedules, index=years).T.to_csv(f"{outdir}/recommended_schedules.csv")

    # ---- Plot 1: Pareto front ----
    fig = plt.figure(figsize=(15, 4.6))
    pairs = [(0, 1, "Cost ($M)", "CO2 (kt)"), (0, 2, "Cost ($M)", "Risk index"),
             (1, 2, "CO2 (kt)", "Risk index")]
    for k, (a, b, la, lb) in enumerate(pairs, 1):
        ax = fig.add_subplot(1, 3, k)
        sc = ax.scatter(F[:, a], F[:, b], c=X.sum(1), cmap="viridis", s=22)
        bi = picks["Balanced (recommended)"]
        ax.scatter(F[bi, a], F[bi, b], c="red", s=140, marker="*", label="Balanced pick", zorder=5)
        ax.set_xlabel(la); ax.set_ylabel(lb); ax.grid(alpha=.3)
        if k == 1: ax.legend()
    fig.colorbar(sc, ax=fig.axes, label="Total EVs bought", shrink=.9)
    fig.suptitle("Pareto front: Electric vs Diesel fleet transition")
    fig.savefig(f"{outdir}/pareto_front.png", dpi=150, bbox_inches="tight")

    # ---- Plot 2: rollout of recommended plan ----
    bi = picks["Balanced (recommended)"]
    r = model.evaluate(X[bi:bi + 1])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].bar(years, X[bi], color="tab:green")
    ax[0].set_title("EV purchases per year (balanced plan)")
    ax[0].set_ylabel("Buses"); ax[0].grid(alpha=.3)
    ax[1].stackplot(years, r["ev_fleet"][0], r["diesel_fleet"][0],
                    labels=["Electric", "Diesel"], colors=["tab:green", "tab:gray"])
    ax[1].set_title("Fleet composition"); ax[1].legend(loc="center left"); ax[1].set_ylabel("Buses")
    fig.savefig(f"{outdir}/recommended_rollout.png", dpi=150, bbox_inches="tight")

    # ---- Plot 3: compare the four strategies ----
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, s in schedules.items():
        ax.plot(years, np.cumsum(s) / cfg.fleet_size * 100, marker="o", ms=3, label=name)
    ax.set_ylabel("EV share of fleet (%)"); ax.set_title("Transition pathways")
    ax.grid(alpha=.3); ax.legend()
    fig.savefig(f"{outdir}/pathways.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved tables and plots to ./{outdir}/")


if __name__ == "__main__":
    cfg = Config()
    model, res = run_optimisation(cfg)
    make_outputs(cfg, model, res)