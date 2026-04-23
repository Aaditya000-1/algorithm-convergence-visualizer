# ================================================================
#   ALGORITHM CONVERGENCE VISUALIZER — Enhanced Dual-Section App
#   Sections: Polynomial + Transcendental Equation Analysis
#   Run: streamlit run app.py
#   Dependencies: streamlit, numpy, matplotlib
# ================================================================

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import warnings
warnings.filterwarnings("ignore")

# ── PAGE CONFIG ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Convergence Visualizer Pro",
    page_icon="⚛",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── GLOBAL STYLES ───────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Outfit:wght@300;400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
    background-color: #07090f;
    color: #e2e8f0;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2.5rem 4rem; max-width: 1300px; }

/* ── Hero ── */
.hero {
    text-align: center;
    padding: 2rem 0 1.5rem;
    border-bottom: 1px solid #151c2c;
    margin-bottom: 0.5rem;
}
.hero h1 {
    font-family: 'Outfit', sans-serif;
    font-weight: 800;
    font-size: 2.4rem;
    letter-spacing: -0.5px;
    background: linear-gradient(100deg, #38bdf8 0%, #818cf8 50%, #f472b6 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0 0 0.3rem;
}
.hero p { color: #3d5175; font-size: 0.85rem; letter-spacing: 0.5px; margin: 0; font-family: 'IBM Plex Mono', monospace; }

/* ── Section banners ── */
.sec-poly {
    background: linear-gradient(135deg, rgba(56,189,248,0.08) 0%, rgba(14,22,40,0) 60%);
    border: 1px solid rgba(56,189,248,0.2);
    border-left: 4px solid #38bdf8;
    border-radius: 10px;
    padding: 1rem 1.4rem 0.6rem;
    margin-bottom: 1rem;
}
.sec-poly h2 { color: #38bdf8; font-weight: 700; font-size: 1.3rem; margin: 0 0 0.2rem; }
.sec-poly p  { color: #3d5175; font-size: 0.75rem; margin: 0; font-family: 'IBM Plex Mono', monospace; }

.sec-trans {
    background: linear-gradient(135deg, rgba(167,139,250,0.08) 0%, rgba(14,22,40,0) 60%);
    border: 1px solid rgba(167,139,250,0.2);
    border-left: 4px solid #a78bfa;
    border-radius: 10px;
    padding: 1rem 1.4rem 0.6rem;
    margin-bottom: 1rem;
}
.sec-trans h2 { color: #a78bfa; font-weight: 700; font-size: 1.3rem; margin: 0 0 0.2rem; }
.sec-trans p  { color: #3d5175; font-size: 0.75rem; margin: 0; font-family: 'IBM Plex Mono', monospace; }

/* ── Labels ── */
.tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem; letter-spacing: 3px; text-transform: uppercase;
    margin-bottom: 0.5rem; display: block;
}
.tag-poly  { color: #38bdf8; }
.tag-trans { color: #a78bfa; }

/* ── Input card ── */
.input-card {
    background: #0d1320;
    border: 1px solid #151c2c;
    border-radius: 10px;
    padding: 1.1rem 1.4rem 1.4rem;
    margin-bottom: 1rem;
}

/* ── Input overrides ── */
.stTextInput > div > div > input,
.stNumberInput > div > div > input {
    background: #080d18 !important;
    border: 1px solid #1e2d47 !important;
    border-radius: 7px !important;
    color: #e2e8f0 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.88rem !important;
}
.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 2px rgba(56,189,248,0.12) !important;
}
.stTextInput label, .stNumberInput label {
    color: #3d5175 !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.4px;
    font-family: 'IBM Plex Mono', monospace !important;
}

/* ── Buttons ── */
.stButton > button {
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.92rem !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.62rem 1.8rem !important;
    width: 100% !important;
}

/* ── Comparison table ── */
.ctable { width:100%; border-collapse:collapse; font-family:'IBM Plex Mono',monospace; font-size:0.8rem; margin-bottom:1rem; }
.ctable th { background:#0a111e; color:#3d5175; text-transform:uppercase; letter-spacing:1.5px; font-size:0.62rem; padding:0.55rem 0.9rem; text-align:left; border-bottom:1px solid #151c2c; }
.ctable td { padding:0.6rem 0.9rem; border-bottom:1px solid #0d1320; color:#e2e8f0; }
.ctable tr:last-child td { border-bottom:none; }
.ctable tr:hover td { background:#0d1320; }
.pill { display:inline-block; padding:2px 9px; border-radius:20px; font-size:0.66rem; font-weight:600; }
.p1 { background:rgba(239,68,68,.12);  color:#f87171; }
.p2 { background:rgba(56,189,248,.12); color:#38bdf8; }
.p3 { background:rgba(251,191,36,.12); color:#fbbf24; }
.p4 { background:rgba(52,211,153,.12); color:#34d399; }

/* ── Console ── */
.console { background:#040810; border:1px solid #151c2c; border-radius:8px; padding:0.7rem 1rem; font-family:'IBM Plex Mono',monospace; font-size:0.72rem; color:#4a6a8a; line-height:1.9; white-space:pre; overflow-x:auto; margin-bottom:1rem; }

/* ── Insights ── */
.ig { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:1rem; }
.ic { background:#0d1320; border:1px solid #151c2c; border-radius:9px; padding:0.8rem 1rem; }
.ic .lb { font-size:0.62rem; color:#3d5175; font-family:'IBM Plex Mono',monospace; text-transform:uppercase; letter-spacing:1px; }
.ic .vl { font-size:0.9rem; font-weight:700; color:#e2e8f0; margin-top:3px; }
.ic .nt { font-size:0.7rem; color:#3d5175; margin-top:2px; }

/* ── Banners ── */
.ok-poly  { background:rgba(56,189,248,.07);  border:1px solid rgba(56,189,248,.25);  border-radius:8px; padding:0.55rem 1rem; color:#38bdf8; font-family:'IBM Plex Mono',monospace; font-size:0.75rem; margin-bottom:1rem; }
.ok-trans { background:rgba(167,139,250,.07); border:1px solid rgba(167,139,250,.25); border-radius:8px; padding:0.55rem 1rem; color:#a78bfa; font-family:'IBM Plex Mono',monospace; font-size:0.75rem; margin-bottom:1rem; }
.err-box  { background:rgba(239,68,68,.07);   border:1px solid rgba(239,68,68,.3);   border-radius:8px; padding:0.55rem 1rem; color:#f87171; font-family:'IBM Plex Mono',monospace; font-size:0.75rem; margin-bottom:0.6rem; }

/* ── Divider ── */
.div-line { border:none; border-top:1px solid #151c2c; margin:2rem 0; }

/* ── Section divider strip ── */
.section-sep { display:flex; align-items:center; gap:14px; margin:2.5rem 0 2rem; }
.section-sep .line { flex:1; height:1px; background:linear-gradient(90deg,#151c2c,transparent); }
.section-sep .line.right { background:linear-gradient(270deg,#151c2c,transparent); }
.section-sep .badge { font-family:'IBM Plex Mono',monospace; font-size:0.68rem; letter-spacing:2px; text-transform:uppercase; padding:4px 14px; border-radius:20px; border:1px solid #1e2d47; color:#3d5175; background:#0d1320; white-space:nowrap; }

/* ── Quick example buttons ── */
.stButton > button[kind="secondary"] { background:#0d1320 !important; border:1px solid #1e2d47 !important; color:#a78bfa !important; font-size:0.78rem !important; padding:0.35rem 0.6rem !important; border-radius:6px !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  SAFE FUNCTION BUILDER
# ══════════════════════════════════════════════════════════════
_NS = {
    "__builtins__": {},
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "exp": np.exp, "log": np.log, "log10": np.log10,
    "sqrt": np.sqrt, "abs": np.abs,
    "pi": np.pi, "e": np.e,
}

def make_f(expr: str):
    """Convert expression string to callable f(x) and numerical f′(x)."""
    def f(x):
        ns = _NS.copy(); ns["x"] = x
        return eval(expr, ns)
    def df(x, h=1e-7):
        return (f(x + h) - f(x - h)) / (2 * h)
    f(1.0)  # validate syntax
    return f, df


# ══════════════════════════════════════════════════════════════
#  NUMERICAL METHODS  (shared by both sections)
# ══════════════════════════════════════════════════════════════
def bisection(f, a, b, tol, max_iter):
    """Bisection: bracket halving, guaranteed convergence, linear order."""
    if f(a) * f(b) > 0:
        raise ValueError("f(x0)·f(x1) > 0 — opposite signs required.")
    roots, errors = [], []
    for _ in range(max_iter):
        mid = (a + b) / 2.0
        roots.append(mid)
        err = abs(b - a) / 2.0
        errors.append(err)
        if err < tol or f(mid) == 0:
            break
        if f(a) * f(mid) < 0:
            b = mid
        else:
            a = mid
    return roots, errors


def newton_raphson(f, df, x0, tol, max_iter):
    """Newton-Raphson: tangent-line method, quadratic convergence."""
    roots, errors = [], []
    x = x0
    for _ in range(max_iter):
        fx, dfx = f(x), df(x)
        if abs(dfx) < 1e-12:
            raise ZeroDivisionError("Derivative ≈ 0 — try a different x0.")
        x_new = x - fx / dfx
        roots.append(x_new)
        errors.append(abs(x_new - x))
        if abs(x_new - x) < tol:
            break
        x = x_new
    return roots, errors


def secant(f, x0, x1, tol, max_iter):
    """Secant: two-point derivative approximation, order ≈ 1.618."""
    roots, errors = [], []
    xa, xb = x0, x1
    for _ in range(max_iter):
        fa, fb = f(xa), f(xb)
        if abs(fb - fa) < 1e-12:
            raise ZeroDivisionError("f(x0) ≈ f(x1) — try different guesses.")
        x_new = xb - fb * (xb - xa) / (fb - fa)
        roots.append(x_new)
        errors.append(abs(x_new - xb))
        if abs(x_new - xb) < tol:
            break
        xa, xb = xb, x_new
    return roots, errors


def regula_falsi(f, a, b, tol, max_iter):
    """Regula-Falsi: false-position interpolation within bracket."""
    if f(a) * f(b) > 0:
        raise ValueError("f(x0)·f(x1) > 0 — opposite signs required.")
    roots, errors = [], []
    for _ in range(max_iter):
        fa, fb = f(a), f(b)
        c = b - fb * (b - a) / (fb - fa)
        roots.append(c)
        err = abs(f(c))
        errors.append(err)
        if err < tol:
            break
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    return roots, errors


def run_all(f, df, x0, x1, tol, max_iter):
    """Execute all four methods; return (results_dict, error_list)."""
    METHODS = {
        "Bisection":      lambda: bisection(f, x0, x1, tol, max_iter),
        "Newton-Raphson": lambda: newton_raphson(f, df, x0, tol, max_iter),
        "Secant":         lambda: secant(f, x0, x1, tol, max_iter),
        "Regula-Falsi":   lambda: regula_falsi(f, x0, x1, tol, max_iter),
    }
    results, err_log = {}, []
    for name, fn in METHODS.items():
        try:
            roots, errors = fn()
            results[name] = {"roots": roots, "errors": errors,
                             "final_root": roots[-1], "iters": len(roots)}
        except Exception as ex:
            err_log.append(f"{name}: {ex}")
    return results, err_log


# ══════════════════════════════════════════════════════════════
#  CHART HELPERS
# ══════════════════════════════════════════════════════════════
COLORS  = {"Bisection": "#ef4444", "Newton-Raphson": "#38bdf8",
           "Secant": "#fbbf24", "Regula-Falsi": "#34d399"}
MARKERS = {"Bisection": "o", "Newton-Raphson": "s",
           "Secant": "^", "Regula-Falsi": "D"}
BG, PANEL, GRID = "#07090f", "#0d1320", "#111827"
MUTED, TXT = "#1e3a5f", "#e2e8f0"

def _style(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(TXT)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
    ax.grid(True, color=GRID, linewidth=0.7, linestyle="--")


def fig_root(results, tag):
    """Graph 1 — Root vs Iteration."""
    fig, ax = plt.subplots(figsize=(6.2, 4))
    fig.patch.set_facecolor(BG)
    _style(ax)
    for name, d in results.items():
        ax.plot(range(1, d["iters"] + 1), d["roots"],
                color=COLORS[name], marker=MARKERS[name],
                markersize=4, linewidth=1.8, label=name, alpha=0.9)
    ref = list(results.values())[0]["final_root"]
    ax.axhline(y=ref, color="#fff", lw=0.7, ls="--", alpha=0.15, label="Converged root")
    ax.set_title(f"Root Convergence  [{tag}]", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Iteration"); ax.set_ylabel("Approximate Root  x̂")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TXT, fontsize=8, framealpha=0.9)
    plt.tight_layout(pad=0.7)
    return fig


def fig_error(results, tol, tag):
    """Graph 2 — Error vs Iteration (log scale)."""
    fig, ax = plt.subplots(figsize=(6.2, 4))
    fig.patch.set_facecolor(BG)
    _style(ax)
    for name, d in results.items():
        errs = [max(e, 1e-16) for e in d["errors"]]
        ax.semilogy(range(1, len(errs) + 1), errs,
                    color=COLORS[name], marker=MARKERS[name],
                    markersize=4, linewidth=1.8, label=name, alpha=0.9)
    ax.axhline(y=tol, color="#fff", lw=0.85, ls=":", alpha=0.28,
               label=f"Tolerance ({tol:.0e})")
    ax.set_title(f"Error vs Iteration  [{tag}]", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Iteration"); ax.set_ylabel("Error (log scale)")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TXT, fontsize=8, framealpha=0.9)
    ax.yaxis.set_minor_locator(ticker.LogLocator(subs="all"))
    ax.grid(True, which="both", color=GRID, lw=0.6, ls="--")
    plt.tight_layout(pad=0.7)
    return fig


# ══════════════════════════════════════════════════════════════
#  SHARED RESULT RENDERER
# ══════════════════════════════════════════════════════════════
PILL = {"Bisection": "p1", "Newton-Raphson": "p2",
        "Secant": "p3", "Regula-Falsi": "p4"}

def render(results, err_log, tol, tag, ok_cls, lbl_cls):
    """Render table, console, insights, and both graphs for one section."""

    for e in err_log:
        st.markdown(f'<div class="err-box">⚠ {e}</div>', unsafe_allow_html=True)

    if not results:
        st.markdown('<div class="err-box">No methods converged — check inputs.</div>',
                    unsafe_allow_html=True)
        return

    fastest = min(results, key=lambda n: results[n]["iters"])
    slowest = max(results, key=lambda n: results[n]["iters"])

    # Success banner
    st.markdown(
        f'<div class="{ok_cls}">✔ Analysis complete — {len(results)} methods converged · '
        f'Fastest: <strong>{fastest}</strong> ({results[fastest]["iters"]} iters)</div>',
        unsafe_allow_html=True)

    # ── Table + Console  |  Insights ──
    L, R = st.columns([3, 2], gap="large")

    with L:
        # A. Comparison Table
        st.markdown(f'<span class="tag {lbl_cls}">📊 Comparison Table</span>',
                    unsafe_allow_html=True)
        rows = "".join(
            f"<tr>"
            f"<td><span class='pill {PILL[n]}'>{n}</span></td>"
            f"<td><code style='font-family:IBM Plex Mono,monospace;font-size:0.82rem;"
            f"color:#e2e8f0'>{d['final_root']:.8f}</code></td>"
            f"<td style='color:#e2e8f0'>{d['iters']}</td>"
            f"</tr>"
            for n, d in results.items()
        )
        st.markdown(
            f'<table class="ctable"><thead><tr>'
            f'<th>Method</th><th>Final Root</th><th>Iterations</th>'
            f'</tr></thead><tbody>{rows}</tbody></table>',
            unsafe_allow_html=True)

        # B. Console Summary
        st.markdown(f'<span class="tag {lbl_cls}">🖥 Console Summary</span>',
                    unsafe_allow_html=True)
        lines = (
            ["═" * 54,
             f"  {'Method':<22} {'Root':>14} {'Iters':>8}",
             "═" * 54]
            + [f"  {n:<22} {d['final_root']:>14.8f} {d['iters']:>8}"
               for n, d in results.items()]
            + ["═" * 54]
        )
        st.code("\n".join(lines), language=None)

    with R:
        # C. Insights
        st.markdown(f'<span class="tag {lbl_cls}">🏆 Insights</span>',
                    unsafe_allow_html=True)
        stable    = "Bisection"    if "Bisection"    in results else list(results)[0]
        best_prac = "Regula-Falsi" if "Regula-Falsi" in results else list(results)[0]
        cards = [
            ("⚡", "Fastest convergence", fastest,   f"{results[fastest]['iters']} iters"),
            ("🐢", "Slowest convergence", slowest,   f"{results[slowest]['iters']} iters"),
            ("🛡", "Most stable",         stable,    "Bracket · guaranteed"),
            ("⚖", "Best practical",      best_prac, "Bracket + interpolation"),
        ]
        if "Newton-Raphson" in results:
            cards.append(("🚀", "Raw speed winner", "Newton-Raphson", "Quadratic · needs f′"))
        html = '<div class="ig">' + "".join(
            f'<div class="ic"><div class="lb">{ic} {lb}</div>'
            f'<div class="vl">{vl}</div><div class="nt">{nt}</div></div>'
            for ic, lb, vl, nt in cards
        ) + "</div>"
        st.markdown(html, unsafe_allow_html=True)

    # D & E. Graphs
    st.markdown(f'<span class="tag {lbl_cls}">📈 Convergence Graphs</span>',
                unsafe_allow_html=True)
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        st.pyplot(fig_root(results, tag))
    with g2:
        st.pyplot(fig_error(results, tol, tag))


# ══════════════════════════════════════════════════════════════
#  HERO
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <h1>⚛ Algorithm Convergence Visualizer</h1>
  <p>Dual-section analysis · Polynomial &amp; Transcendental equations · Four root-finding methods</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  SECTION 1 — POLYNOMIAL
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="sec-poly">
  <h2>🔷 Section 1 · Polynomial Equation Analysis</h2>
  <p>Algebraic equations of the form  aₙxⁿ + ... + a₁x + a₀ = 0</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="input-card">', unsafe_allow_html=True)
c_fx, _ = st.columns([3, 1])
with c_fx:
    poly_func = st.text_input(
        "Polynomial f(x)",
        value="x**3 - x - 2",
        key="poly_fx",
        help="Python syntax · e.g.  x**3 - x - 2  |  x**2 - 4  |  x**4 - 3*x + 1"
    )
pc1, pc2, pc3, pc4 = st.columns(4)
with pc1: poly_x0  = st.number_input("x₀  (left / first guess)",   value=1.0,  format="%.4f", key="px0")
with pc2: poly_x1  = st.number_input("x₁  (right / second guess)", value=2.0,  format="%.4f", key="px1")
with pc3: poly_tol = st.number_input("Tolerance", value=1e-6, format="%.2e", step=1e-7, key="ptol")
with pc4: poly_mi  = st.number_input("Max iterations", value=50, min_value=5, max_value=500, step=5, key="pmi")
st.markdown("</div>", unsafe_allow_html=True)

poly_run = st.button("▶  Run Polynomial Analysis", key="poly_btn",
                     help="Compute roots using all four methods")

if poly_run:
    try:
        f_p, df_p = make_f(poly_func)
    except Exception as ex:
        st.markdown(f'<div class="err-box">⚠ Invalid function: {ex}</div>',
                    unsafe_allow_html=True)
    else:
        res_p, elog_p = run_all(f_p, df_p, poly_x0, poly_x1,
                                poly_tol, int(poly_mi))
        st.markdown('<hr class="div-line">', unsafe_allow_html=True)
        render(res_p, elog_p, poly_tol,
               tag="Polynomial",
               ok_cls="ok-poly",
               lbl_cls="tag-poly")


# ══════════════════════════════════════════════════════════════
#  SECTION SEPARATOR
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="section-sep">
  <div class="line"></div>
  <div class="badge">⬇  Section 2 — Transcendental  ⬇</div>
  <div class="line right"></div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  SECTION 2 — TRANSCENDENTAL
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="sec-trans">
  <h2>🔶 Section 2 · Transcendental Equation Analysis</h2>
  <p>Equations involving sin · cos · exp · log · and other non-algebraic functions</p>
</div>
""", unsafe_allow_html=True)

# Quick-fill example buttons
st.markdown('<span class="tag tag-trans">Quick Examples ↓</span>', unsafe_allow_html=True)
ex1, ex2, ex3, ex4, _sp = st.columns([1.5, 1.4, 1.7, 1.9, 3])

PRESETS = {
    "ex1": ("sin(x) - x/2",    1.0, 2.0),
    "ex2": ("cos(x) - x",      0.0, 1.0),
    "ex3": ("x*exp(x) - 1",    0.0, 1.0),
    "ex4": ("log(x) - cos(x)", 1.0, 2.0),
}
for key, col, label in [("ex1", ex1, "sin(x)−x/2"),
                        ("ex2", ex2, "cos(x)−x"),
                        ("ex3", ex3, "x·eˣ−1"),
                        ("ex4", ex4, "log(x)−cos(x)")]:
    if col.button(label, key=key):
        st.session_state["t_fx_val"] = PRESETS[key][0]
        st.session_state["t_x0_val"] = PRESETS[key][1]
        st.session_state["t_x1_val"] = PRESETS[key][2]

st.markdown('<div class="input-card">', unsafe_allow_html=True)
t_fc, _ = st.columns([3, 1])
with t_fc:
    trans_func = st.text_input(
        "Transcendental f(x)",
        value=st.session_state.get("t_fx_val", "sin(x) - x/2"),
        key="trans_fx",
        help="Use: sin cos tan exp log sqrt abs pi e"
    )
tc1, tc2, tc3, tc4 = st.columns(4)
with tc1: trans_x0  = st.number_input("x₀", value=float(st.session_state.get("t_x0_val", 1.0)), format="%.4f", key="tx0")
with tc2: trans_x1  = st.number_input("x₁", value=float(st.session_state.get("t_x1_val", 2.0)), format="%.4f", key="tx1")
with tc3: trans_tol = st.number_input("Tolerance", value=1e-6, format="%.2e", step=1e-7, key="ttol")
with tc4: trans_mi  = st.number_input("Max iterations", value=50, min_value=5, max_value=500, step=5, key="tmi")
st.markdown("</div>", unsafe_allow_html=True)

trans_run = st.button("▶  Run Transcendental Analysis", key="trans_btn",
                      help="Compute roots using all four methods")

if trans_run:
    try:
        f_t, df_t = make_f(trans_func)
    except Exception as ex:
        st.markdown(f'<div class="err-box">⚠ Invalid function: {ex}</div>',
                    unsafe_allow_html=True)
    else:
        res_t, elog_t = run_all(f_t, df_t, trans_x0, trans_x1,
                                trans_tol, int(trans_mi))
        st.markdown('<hr class="div-line">', unsafe_allow_html=True)
        render(res_t, elog_t, trans_tol,
               tag="Transcendental",
               ok_cls="ok-trans",
               lbl_cls="tag-trans")


# ══════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center;font-family:'IBM Plex Mono',monospace;font-size:0.62rem;
color:#151c2c;border-top:1px solid #151c2c;margin-top:3rem;padding-top:0.8rem">
  Algorithm Convergence Visualizer Pro · CS3 Mini Project ·
  Bisection | Newton-Raphson | Secant | Regula-Falsi
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  DOCUMENTATION
# ═══════════════════════════════════════════════════════════════
# HOW TO RUN:
#   pip install streamlit numpy matplotlib
#   streamlit run app.py
#
# POLYNOMIAL vs TRANSCENDENTAL:
#   Polynomial     — Finite-degree algebraic expressions (x², x³, 5x−3...)
#                    Example: x³ − x − 2 = 0  →  root ≈ 1.5214
#   Transcendental — Involve sin/cos/exp/log; cannot be expressed as finite
#                    polynomials. Appear in physics, engineering & finance.
#                    Example: sin(x) − x/2 = 0  →  root ≈ 1.8955
#
# METHODS:
#   Bisection     — Bracket halving. Order 1. Always converges. ~20 iters.
#   Newton-Raphson— Tangent line. Order 2 (quadratic). ~5 iters. Needs f′.
#   Secant        — Two-point approx of f′. Order φ≈1.618. ~7 iters.
#   Regula-Falsi  — False position within bracket. Order ~1. Safe & faster
#                   than plain Bisection on smooth functions.
#
# ARCHITECTURE:
#   Single app.py · make_f() creates safe callable from string · run_all()
#   executes all four methods and collects results · render() draws table,
#   console, insights, and both graphs from a shared results dict.
#   Both sections call the same functions — zero code duplication.