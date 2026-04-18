"""
================================================================================
  Laminar-to-Turbulent Flow Transition in Water Pipe Systems
  Energy Efficiency Analysis Using Reynolds Number,
  Poiseuille's Law, and the Darcy–Weisbach Equation
================================================================================

Author      : Rajdeep Paul

Description
-----------
This script reproduces all simulation results, tables, and figures from the
research paper:
    "How the Laminar-to-Turbulent Transition Affects Energy Efficiency
     in Water Pipe Systems: A Computational Study"

Two simulation scenarios are run:
    Scenario A — Fixed pipe diameter (D = 0.05 m), varying flow velocity
    Scenario B — Fixed volumetric flow rate (Q = 0.01 m³/s), varying diameter

Outputs (saved to ./outputs/ folder):
    - sim1_velocity_results.csv
    - sim2_diameter_results.csv
    - fig1_velocity_vs_headloss.png
    - fig2_diameter_vs_headloss.png
    - fig3_moody_friction.png
    - fig4_pumping_power.png

Requirements
------------
    Python >= 3.7
    numpy
    pandas
    matplotlib

Install with:
    pip install numpy pandas matplotlib

Usage
-----
    python pipe_flow_simulation.py

References
----------
    Reynolds, O. (1883). Phil. Trans. Royal Soc. London, 174, 935–982.
    Moody, L.F. (1944). Trans. ASME, 66(8), 671–684.
    Munson et al. (2013). Fundamentals of Fluid Mechanics, 7th ed. Wiley.
    White, F.M. (2016). Fluid Mechanics, 8th ed. McGraw-Hill.
================================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings

matplotlib.use("Agg")           # non-interactive backend — safe for all systems
warnings.filterwarnings("ignore")

# ── Output directory ───────────────────────────────────────────────────────────
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================================================================
# SECTION 1 — PHYSICAL CONSTANTS
# ==============================================================================
# Water at 20 °C
RHO   = 1000.0   # density,              kg/m³
MU    = 0.001    # dynamic viscosity,    Pa·s
G     = 9.81     # gravitational accel., m/s²
L     = 100.0    # pipe length,          m

# Reynolds number regime boundaries (standard engineering thresholds)
RE_LAMINAR_MAX      = 2300
RE_TURBULENT_MIN    = 4000

# Scenario B fixed flow rate
Q_FIXED = 0.01   # m³/s


# ==============================================================================
# SECTION 2 — CORE PHYSICS FUNCTIONS
# ==============================================================================

def reynolds_number(v: float, D: float) -> float:
    """
    Compute the dimensionless Reynolds number.

    Parameters
    ----------
    v : float — mean flow velocity [m/s]
    D : float — pipe internal diameter [m]

    Returns
    -------
    float — Reynolds number Re = ρvD/μ
    """
    return (RHO * v * D) / MU


def flow_regime(Re: float) -> str:
    """
    Classify flow regime based on Reynolds number.

    Parameters
    ----------
    Re : float — Reynolds number

    Returns
    -------
    str — 'Laminar', 'Transitional', or 'Turbulent'
    """
    if Re < RE_LAMINAR_MAX:
        return "Laminar"
    elif Re <= RE_TURBULENT_MIN:
        return "Transitional"
    else:
        return "Turbulent"


def friction_factor(Re: float) -> float:
    """
    Compute the Darcy–Weisbach friction factor for a smooth pipe.

    - Laminar  (Re < 2300)  : f = 64 / Re          [exact, from Hagen–Poiseuille]
    - Turbulent (Re > 4000) : f = 0.316 × Re^-0.25  [Blasius, valid Re < 1×10⁵]
    - Transitional           : returns np.nan (excluded from analysis)

    Parameters
    ----------
    Re : float — Reynolds number

    Returns
    -------
    float — friction factor f, or np.nan if transitional
    """
    if Re < RE_LAMINAR_MAX:
        return 64.0 / Re
    elif Re > RE_TURBULENT_MIN:
        return 0.316 * Re ** (-0.25)
    else:
        return np.nan


def head_loss(v: float, D: float, f: float) -> float:
    """
    Compute frictional head loss using the Darcy–Weisbach equation.

        h_f = f × (L/D) × (v²/2g)

    Parameters
    ----------
    v : float — mean flow velocity [m/s]
    D : float — pipe internal diameter [m]
    f : float — Darcy–Weisbach friction factor

    Returns
    -------
    float — head loss h_f [m], or np.nan if f is nan
    """
    if np.isnan(f):
        return np.nan
    return f * (L / D) * (v ** 2) / (2.0 * G)


def pumping_power(Q: float, hf: float) -> float:
    """
    Compute ideal (shaft) pumping power.

        P = ρ g Q h_f

    Parameters
    ----------
    Q  : float — volumetric flow rate [m³/s]
    hf : float — head loss [m]

    Returns
    -------
    float — power P [W], or np.nan if hf is nan
    """
    if np.isnan(hf):
        return np.nan
    return RHO * G * Q * hf


def mean_velocity(Q: float, D: float) -> float:
    """
    Compute mean velocity from flow rate and pipe diameter.

        v = Q / A = Q / (π D² / 4)

    Parameters
    ----------
    Q : float — volumetric flow rate [m³/s]
    D : float — pipe internal diameter [m]

    Returns
    -------
    float — mean velocity v [m/s]
    """
    A = np.pi * (D / 2.0) ** 2
    return Q / A


# ==============================================================================
# SECTION 3 — SIMULATION A: FIXED DIAMETER, VARYING VELOCITY
# ==============================================================================

def run_scenario_a() -> pd.DataFrame:
    """
    Scenario A — Fixed D = 0.05 m, varying flow velocity.

    Velocities tested: [0.01, 0.05, 0.10, 0.50, 1.00, 2.00, 5.00] m/s

    Returns
    -------
    pd.DataFrame with columns:
        Velocity (m/s), Reynolds No., Regime, Friction Factor f,
        Head Loss hf (m), Pumping Power (W)
    """
    D = 0.05   # m — fixed pipe diameter
    velocities = np.array([0.01, 0.05, 0.10, 0.50, 1.00, 2.00, 5.00])

    rows = []
    for v in velocities:
        Re    = reynolds_number(v, D)
        reg   = flow_regime(Re)
        f     = friction_factor(Re)
        hf    = head_loss(v, D, f)
        # Use cross-sectional area to get consistent Q for power calc
        A     = np.pi * (D / 2.0) ** 2
        Q_val = v * A
        P     = pumping_power(Q_val, hf)

        rows.append({
            "Velocity (m/s)"    : round(v, 3),
            "Reynolds No."      : int(round(Re)),
            "Regime"            : reg,
            "Friction Factor f" : round(f, 5) if not np.isnan(f) else "N/A",
            "Head Loss hf (m)"  : round(hf, 4) if not np.isnan(hf) else "N/A",
            "Pumping Power (W)" : round(P, 2)  if not np.isnan(P)  else "N/A",
        })

    df = pd.DataFrame(rows)
    return df


# ==============================================================================
# SECTION 4 — SIMULATION B: FIXED FLOW RATE, VARYING DIAMETER
# ==============================================================================

def run_scenario_b() -> pd.DataFrame:
    """
    Scenario B — Fixed Q = 0.01 m³/s, varying pipe diameter.

    Diameters tested: [0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20] m

    Returns
    -------
    pd.DataFrame with columns:
        Diameter (m), Velocity (m/s), Reynolds No., Regime,
        Friction Factor f, Head Loss hf (m), Pumping Power (W)
    """
    diameters = np.array([0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20])

    rows = []
    for D in diameters:
        v   = mean_velocity(Q_FIXED, D)
        Re  = reynolds_number(v, D)
        reg = flow_regime(Re)
        f   = friction_factor(Re)
        hf  = head_loss(v, D, f)
        P   = pumping_power(Q_FIXED, hf)

        rows.append({
            "Diameter (m)"      : round(D, 3),
            "Velocity (m/s)"    : round(v, 3),
            "Reynolds No."      : int(round(Re)),
            "Regime"            : reg,
            "Friction Factor f" : round(f, 5) if not np.isnan(f) else "N/A",
            "Head Loss hf (m)"  : round(hf, 3) if not np.isnan(hf) else "N/A",
            "Pumping Power (W)" : round(P, 1)  if not np.isnan(P)  else "N/A",
        })

    df = pd.DataFrame(rows)
    return df


# ==============================================================================
# SECTION 5 — FIGURE 1: HEAD LOSS vs VELOCITY (fixed D = 0.05 m)
# ==============================================================================

def plot_fig1_velocity_vs_headloss():
    """
    Figure 1 — Log–log plot of head loss vs. flow velocity for D = 0.05 m.
    Regime regions shaded. Critical Re values annotated.
    """
    D = 0.05

    # Critical velocities at Re = 2300 and Re = 4000
    v_crit_lam  = RE_LAMINAR_MAX   * MU / (RHO * D)   # 0.046 m/s
    v_crit_turb = RE_TURBULENT_MIN * MU / (RHO * D)   # 0.080 m/s

    # Build continuous curves — skip transitional gap
    v_lam  = np.linspace(0.001, v_crit_lam, 400)
    v_turb = np.linspace(v_crit_turb, 12.0, 600)

    hf_lam  = [head_loss(v, D, friction_factor(reynolds_number(v, D))) for v in v_lam]
    hf_turb = [head_loss(v, D, friction_factor(reynolds_number(v, D))) for v in v_turb]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Regime background shading
    ax.axvspan(0.001,        v_crit_lam,  alpha=0.13, color="#3498DB", label="Laminar (Re < 2,300)")
    ax.axvspan(v_crit_lam,  v_crit_turb, alpha=0.13, color="#E67E22", label="Transitional (2,300–4,000)")
    ax.axvspan(v_crit_turb, 12.0,         alpha=0.10, color="#E74C3C", label="Turbulent (Re > 4,000)")

    # Curves
    ax.loglog(v_lam,  hf_lam,  color="#2980B9", lw=2.8, zorder=5)
    ax.loglog(v_turb, hf_turb, color="#C0392B", lw=2.8, zorder=5)

    # Critical vertical lines
    ax.axvline(v_crit_lam,  color="#E67E22", ls="--", lw=1.6)
    ax.axvline(v_crit_turb, color="#C0392B", ls="--", lw=1.6)

    # Annotations
    ax.annotate(
        f"Re = 2,300\n(v = {v_crit_lam:.3f} m/s)",
        xy=(v_crit_lam, 0.005), xytext=(0.002, 0.012),
        fontsize=9, color="#E67E22",
        arrowprops=dict(arrowstyle="->", color="#E67E22", lw=1.2)
    )
    ax.annotate(
        f"Re = 4,000\n(v = {v_crit_turb:.3f} m/s)",
        xy=(v_crit_turb, 0.018), xytext=(0.20, 0.004),
        fontsize=9, color="#C0392B",
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2)
    )

    ax.set_xlabel("Flow Velocity,  v  (m/s)", fontsize=13)
    ax.set_ylabel("Head Loss,  hf  (m)",      fontsize=13)
    ax.set_title(
        "Head Loss vs. Flow Velocity  —  Fixed Pipe Diameter\n"
        r"$D = 0.05\ \mathrm{m},\quad L = 100\ \mathrm{m}$",
        fontsize=14, fontweight="bold"
    )
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlim(0.001, 12)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig1_velocity_vs_headloss.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ==============================================================================
# SECTION 6 — FIGURE 2: HEAD LOSS vs DIAMETER (fixed Q = 0.01 m³/s)
# ==============================================================================

def plot_fig2_diameter_vs_headloss(df_b: pd.DataFrame):
    """
    Figure 2 — Semi-log plot of head loss vs. pipe diameter for Q = 0.01 m³/s.
    Annotates each simulated point with hf value and Reynolds number.

    Parameters
    ----------
    df_b : pd.DataFrame — output of run_scenario_b()
    """
    # Continuous curve
    D_range = np.linspace(0.015, 0.25, 600)
    hf_curve = []
    for D in D_range:
        v  = mean_velocity(Q_FIXED, D)
        Re = reynolds_number(v, D)
        f  = friction_factor(Re)
        hf_curve.append(head_loss(v, D, f))
    hf_curve = np.array(hf_curve)

    # Simulated scatter points (exclude N/A rows)
    df_valid = df_b[df_b["Head Loss hf (m)"] != "N/A"].copy()
    D_pts  = df_valid["Diameter (m)"].values.astype(float)
    hf_pts = df_valid["Head Loss hf (m)"].values.astype(float)
    re_pts = df_valid["Reynolds No."].values

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.semilogy(D_range * 100, hf_curve, color="#1A5276", lw=2.5, label="Continuous model")
    ax.scatter(D_pts * 100, hf_pts, color="#E74C3C", s=90, zorder=6, label="Simulated points")

    # Annotate each point
    offsets = {0.02: (2.5, 4.0), 0.03: (2.5, 1.8), 0.05: (2.5, 1.2),
               0.08: (2.0, 1.3), 0.10: (1.5, 1.4), 0.15: (1.0, 1.8), 0.20: (0.5, 1.5)}
    for D_val, hf_val, Re_val in zip(D_pts, hf_pts, re_pts):
        dx, dy = offsets.get(round(D_val, 2), (2.0, 1.5))
        ax.annotate(
            f"hf = {hf_val} m\nRe = {Re_val:,}",
            xy=(D_val * 100, hf_val),
            xytext=(D_val * 100 + dx, hf_val * dy),
            fontsize=7.5, color="#333333",
            arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8)
        )

    ax.set_xlabel("Pipe Diameter,  D  (cm)",  fontsize=13)
    ax.set_ylabel("Head Loss,  hf  (m)",       fontsize=13)
    ax.set_title(
        "Head Loss vs. Pipe Diameter  —  Fixed Flow Rate\n"
        r"$Q = 0.01\ \mathrm{m^3/s},\quad L = 100\ \mathrm{m}$",
        fontsize=14, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.text(
        0.5, 0.01,
        "All cases turbulent (Re > 4,000). Larger diameter → lower velocity → dramatically lower loss.",
        ha="center", transform=ax.transAxes, fontsize=9, color="#555555"
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    path = os.path.join(OUTPUT_DIR, "fig2_diameter_vs_headloss.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ==============================================================================
# SECTION 7 — FIGURE 3: MOODY DIAGRAM (friction factor vs Re, smooth pipe)
# ==============================================================================

def plot_fig3_moody_friction():
    """
    Figure 3 — Friction factor vs. Reynolds number for a smooth pipe.
    Covers laminar (f = 64/Re) and turbulent Blasius regimes.
    Transitional zone shaded.
    """
    Re_lam  = np.linspace(100,   RE_LAMINAR_MAX,  300)
    Re_turb = np.linspace(RE_TURBULENT_MIN, 1e6, 600)

    f_lam  = 64.0 / Re_lam
    f_turb = 0.316 * Re_turb ** (-0.25)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.loglog(Re_lam,  f_lam,  color="#2980B9", lw=2.8,
              label=r"Laminar: $f = 64/Re$")
    ax.loglog(Re_turb, f_turb, color="#C0392B", lw=2.8,
              label=r"Turbulent (Blasius): $f = 0.316\,Re^{-0.25}$")

    ax.axvspan(RE_LAMINAR_MAX, RE_TURBULENT_MIN,
               alpha=0.18, color="#F39C12", label="Transitional zone")
    ax.axvline(RE_LAMINAR_MAX,  color="#27AE60", ls=":", lw=1.8)
    ax.axvline(RE_TURBULENT_MIN, color="#C0392B", ls=":", lw=1.8)

    # Labels on vertical lines
    ax.text(RE_LAMINAR_MAX * 1.05,  0.20, "Re = 2,300", fontsize=8.5,
            color="#27AE60", rotation=90, va="top")
    ax.text(RE_TURBULENT_MIN * 1.05, 0.20, "Re = 4,000", fontsize=8.5,
            color="#C0392B", rotation=90, va="top")

    ax.set_xlabel("Reynolds Number,  Re",                   fontsize=13)
    ax.set_ylabel("Darcy–Weisbach Friction Factor,  f",     fontsize=13)
    ax.set_title(
        "Friction Factor vs. Reynolds Number\n"
        "Moody Diagram  —  Smooth Pipe (Hydraulically Smooth)",
        fontsize=14, fontweight="bold"
    )
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlim(100, 1e6)
    ax.set_ylim(0.008, 0.70)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig3_moody_friction.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ==============================================================================
# SECTION 8 — FIGURE 4: PUMPING POWER BAR CHART (fixed Q)
# ==============================================================================

def plot_fig4_pumping_power(df_b: pd.DataFrame):
    """
    Figure 4 — Bar chart of required pumping power vs. pipe diameter for
    fixed Q = 0.01 m³/s. Bars coloured by loss severity.

    Parameters
    ----------
    df_b : pd.DataFrame — output of run_scenario_b()
    """
    df_valid = df_b[df_b["Pumping Power (W)"] != "N/A"].copy()
    diams_cm = (df_valid["Diameter (m)"].values.astype(float) * 100).astype(int)
    powers   =  df_valid["Pumping Power (W)"].values.astype(float)

    # Colour by magnitude
    def bar_colour(P):
        if P > 50000:  return "#E74C3C"   # red — very high loss
        if P > 1000:   return "#E67E22"   # orange — moderate
        if P > 100:    return "#F1C40F"   # yellow — low-moderate
        return "#2ECC71"                   # green — optimal

    colors = [bar_colour(P) for P in powers]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        [f"{d} cm" for d in diams_cm],
        powers, color=colors, edgecolor="white", linewidth=1.0
    )

    # Value labels on bars
    for bar, P in zip(bars, powers):
        label = f"{P:,.0f} W" if P < 1000 else f"{P/1000:,.1f} kW"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.04,
            label, ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    ax.set_yscale("log")
    ax.set_xlabel("Pipe Diameter",           fontsize=13)
    ax.set_ylabel("Pumping Power (W) — log scale", fontsize=13)
    ax.set_title(
        "Required Pumping Power vs. Pipe Diameter\n"
        r"$Q = 0.01\ \mathrm{m^3/s},\quad L = 100\ \mathrm{m}$",
        fontsize=14, fontweight="bold"
    )

    legend_handles = [
        mpatches.Patch(color="#E74C3C", label="Very high loss  (> 50 kW)"),
        mpatches.Patch(color="#E67E22", label="Moderate loss   (1–50 kW)"),
        mpatches.Patch(color="#F1C40F", label="Low loss        (0.1–1 kW)"),
        mpatches.Patch(color="#2ECC71", label="Optimal range   (< 100 W)"),
    ]
    ax.legend(handles=legend_handles, fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.set_ylim(1, powers.max() * 8)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig4_pumping_power.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ==============================================================================
# SECTION 9 — PRINT FORMATTED RESULTS TABLE
# ==============================================================================

def print_results(df: pd.DataFrame, title: str):
    """Print a formatted results table to stdout."""
    sep = "=" * 90
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    print(df.to_string(index=False))
    print(sep)


# ==============================================================================
# SECTION 10 — MAIN ENTRY POINT
# ==============================================================================

def main():
    print("\n" + "=" * 60)
    print("  PIPE FLOW ENERGY EFFICIENCY SIMULATION")
    print("  Laminar-to-Turbulent Transition Analysis")
    print("=" * 60)
    print(f"\n  Physical constants (water at 20 °C):")
    print(f"    ρ = {RHO} kg/m³")
    print(f"    μ = {MU}  Pa·s")
    print(f"    g = {G}  m/s²")
    print(f"    L = {L}  m  (pipe length)")
    print(f"\n  Regime boundaries:")
    print(f"    Laminar      : Re < {RE_LAMINAR_MAX}")
    print(f"    Transitional : {RE_LAMINAR_MAX} ≤ Re ≤ {RE_TURBULENT_MIN}  (excluded from analysis)")
    print(f"    Turbulent    : Re > {RE_TURBULENT_MIN}")

    # ── Run simulations ────────────────────────────────────────────────────────
    print("\n[1/4] Running Scenario A (fixed D = 0.05 m, varying velocity)...")
    df_a = run_scenario_a()
    print_results(df_a, "SCENARIO A  —  Fixed D = 0.05 m, varying velocity")

    print("\n[2/4] Running Scenario B (fixed Q = 0.01 m³/s, varying diameter)...")
    df_b = run_scenario_b()
    print_results(df_b, "SCENARIO B  —  Fixed Q = 0.01 m³/s, varying diameter")

    # ── Save CSVs ──────────────────────────────────────────────────────────────
    path_a = os.path.join(OUTPUT_DIR, "sim1_velocity_results.csv")
    path_b = os.path.join(OUTPUT_DIR, "sim2_diameter_results.csv")
    df_a.to_csv(path_a, index=False)
    df_b.to_csv(path_b, index=False)
    print(f"\n  CSV saved: {path_a}")
    print(f"  CSV saved: {path_b}")

    # ── Key statistics ─────────────────────────────────────────────────────────
    valid_b = df_b[df_b["Head Loss hf (m)"] != "N/A"]
    hf_vals = valid_b["Head Loss hf (m)"].astype(float).values
    pw_vals = valid_b["Pumping Power (W)"].astype(float).values
    print("\n  ── Key Results (Scenario B) ──────────────────────────────────────")
    print(f"  Head loss range : {hf_vals.min():.3f} m  →  {hf_vals.max():,.1f} m")
    print(f"  Power range     : {pw_vals.min():.1f} W  →  {pw_vals.max():,.0f} W")
    reduction = (1 - hf_vals.min() / hf_vals.max()) * 100
    print(f"  Loss reduction (D=0.02→0.20 m) : {reduction:.2f}%")

    # ── Generate figures ───────────────────────────────────────────────────────
    print("\n[3/4] Generating figures...")
    plot_fig1_velocity_vs_headloss()
    plot_fig2_diameter_vs_headloss(df_b)
    plot_fig3_moody_friction()
    plot_fig4_pumping_power(df_b)

    print("\n[4/4] Done.")
    print(f"\n  All outputs saved to: ./{OUTPUT_DIR}/")
    print("  Files generated:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        size_kb = os.path.getsize(os.path.join(OUTPUT_DIR, f)) // 1024
        print(f"    {f:<40}  {size_kb:>4} KB")

    print("\n" + "=" * 60)
    print("  Simulation complete. Reproduce paper results by")
    print("  running:  python pipe_flow_simulation.py")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
