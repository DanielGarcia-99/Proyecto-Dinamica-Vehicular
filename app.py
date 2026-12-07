import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import streamlit as st
from google import genai
from google.genai import types

# ==============================================================================
# PAGE CONFIGURATION AND CSS STYLES (INTERACTIVE SANDBOX THEME)
# ==============================================================================
st.set_page_config(
    page_title="Vehicle Dynamics Sandbox | AI Tutor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #f4f6f9;
        color: #0f172a;
    }
    .stApp p, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #eef2f6 !important;
        border-right: 1px solid #cbd5e1 !important;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] * {
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] [data-testid="stChatMessage"] {
        background-color: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stChatMessage"] * {
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border-color: #cbd5e1 !important;
    }
    .stButton > button {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        font-weight: 600 !important;
    }
    .stButton > button:hover {
        border-color: #2563eb !important;
        color: #2563eb !important;
    }
    .sandbox-header {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 0.2rem;
    }
    .sandbox-title {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0f172a !important;
        margin: 0;
    }
    .sandbox-pill {
        background-color: #e2e8f0;
        color: #334155 !important;
        font-size: 0.82rem;
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 999px;
    }
    .badge-green {
        background-color: #dcfce7;
        color: #166534 !important;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        border: 1px solid #86efac;
    }
    .badge-blue {
        background-color: #dbeafe;
        color: #1e40af !important;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        border: 1px solid #93c5fd;
    }
    .badge-red {
        background-color: #fee2e2;
        color: #991b1b !important;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        border: 1px solid #fca5a5;
    }
    .badge-amber {
        background-color: #fef3c7;
        color: #92400e !important;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        border: 1px solid #fcd34d;
    }
    .telemetry-card {
        background-color: #ffffff;
        border-left: 4px solid #2563eb;
        padding: 8px 12px;
        border-radius: 6px;
        margin-bottom: 8px;
        border-top: 1px solid #cbd5e1;
        border-right: 1px solid #cbd5e1;
        border-bottom: 1px solid #cbd5e1;
    }
    .telemetry-label {
        font-size: 0.74rem;
        color: #475569 !important;
        font-weight: 700;
        text-transform: uppercase;
    }
    .telemetry-val {
        font-size: 1.15rem;
        color: #0f172a !important;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)

plt.rcParams['axes.edgecolor'] = '#cbd5e1'
plt.rcParams['axes.linewidth'] = 0.9

def get_api_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")

API_KEY = get_api_key()

# ==============================================================================
# TIRE MATHEMATICAL ENGINES (PACEJKA, JULIEN, AND DUGOFF)
# ==============================================================================
def compute_pacejka_long(kappa, B, C, D, E):
    Bx = B * kappa
    return D * np.sin(C * np.arctan(Bx - E * (Bx - np.arctan(Bx))))

def compute_pacejka_lat(alpha_deg, B, C, D, E):
    alpha_rad = np.deg2rad(alpha_deg)
    Bx = B * alpha_rad
    return D * np.sin(C * np.arctan(Bx - E * (Bx - np.arctan(Bx))))

def compute_julien_long(kappa, Fz, mu, C_kappa):
    kappa_safe = np.maximum(np.abs(kappa), 1e-6)
    sign = np.sign(kappa)
    lambda_j = (mu * Fz) / (2.0 * C_kappa * kappa_safe)
    Fx = np.where(
        lambda_j >= 1.0,
        C_kappa * kappa_safe,
        mu * Fz * (1.0 - (mu * Fz) / (4.0 * C_kappa * kappa_safe))
    )
    return sign * Fx

def compute_julien_lat(alpha_deg, Fz, mu, C_alpha):
    alpha_rad = np.deg2rad(alpha_deg)
    tan_a = np.maximum(np.abs(np.tan(alpha_rad)), 1e-6)
    sign = np.sign(alpha_rad)
    lambda_j = (mu * Fz) / (2.0 * C_alpha * tan_a)
    Fy = np.where(
        lambda_j >= 1.0,
        C_alpha * tan_a,
        mu * Fz * (1.0 - (mu * Fz) / (4.0 * C_alpha * tan_a))
    )
    return sign * Fy

def compute_dugoff_long(kappa, Fz, mu, C_kappa):
    kappa_safe = np.minimum(np.abs(kappa), 0.999)
    sign = np.sign(kappa)
    denom = np.maximum(2.0 * C_kappa * kappa_safe, 1e-6)
    lam = (mu * Fz * (1.0 - kappa_safe)) / denom
    f_lam = np.where(lam < 1.0, (2.0 - lam) * lam, 1.0)
    Fx = (C_kappa * kappa_safe / (1.0 - kappa_safe)) * f_lam
    return sign * Fx

def compute_dugoff_lat(alpha_deg, Fz, mu, C_alpha):
    alpha_rad = np.deg2rad(alpha_deg)
    tan_a = np.maximum(np.abs(np.tan(alpha_rad)), 1e-6)
    sign = np.sign(alpha_rad)
    lam = (mu * Fz) / (2.0 * C_alpha * tan_a)
    f_lam = np.where(lam < 1.0, (2.0 - lam) * lam, 1.0)
    Fy = C_alpha * tan_a * f_lam
    return sign * Fy

# ==============================================================================
# TECHNICAL DIAGRAM: SINGLE-TRACK BICYCLE MODEL
# ==============================================================================
def draw_bicycle_model(ax, a, b, delta_in_deg=0.0, delta_out_deg=0.0, W=1.60, mode="bicycle", front_weight_pct=50.0):
    L = a + b
    ax.clear()

    def draw_wheel(cx, cy, ang_deg, color_fill="#1e293b", rw=0.58, rh=0.20, alpha=1.0):
        rect = patches.FancyBboxPatch(
            (-rw / 2, -rh / 2), rw, rh,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor=color_fill, edgecolor="#0f172a", lw=1.3, alpha=alpha, zorder=5
        )
        t = plt.matplotlib.transforms.Affine2D().rotate_deg(ang_deg).translate(cx, cy) + ax.transData
        rect.set_transform(t)
        ax.add_patch(rect)

    # Longitudinal centerline (single-track structure)
    ax.plot([-0.35, L + 0.35], [0, 0], color="#cbd5e1", lw=1.0, ls=":", zorder=1)
    ax.plot([0, L], [0, 0], color="#334155", lw=4.0, solid_capstyle="round", zorder=3)

    if mode == "bicycle":
        draw_wheel(0, 0, 12.0, color_fill="#2563eb")
        draw_wheel(L, 0, 0.0, color_fill="#334155")

        ax.plot([-0.45, 0.45], [0, 0], color="#64748b", lw=1.0, ls="--", zorder=4)

        # Center of Gravity (CG)
        ax.plot(a, 0, 'o', markersize=16, markerfacecolor="#ffffff", markeredgecolor="#0f172a", markeredgewidth=2.2, zorder=7)
        ax.plot(a, 0, 'o', markersize=7, color="#ef4444", zorder=8)
        ax.text(a, -0.22, "CG", ha="center", va="top", fontsize=10, fontweight="bold", color="#0f172a", zorder=9)

        # Dimensions a and b
        y_dim = -0.58
        ax.plot([0, 0], [-0.15, y_dim - 0.05], color="#94a3b8", lw=0.9, ls=":")
        ax.plot([a, a], [-0.15, y_dim - 0.05], color="#94a3b8", lw=0.9, ls=":")
        ax.plot([L, L], [-0.15, y_dim - 0.05], color="#94a3b8", lw=0.9, ls=":")

        ax.annotate("", xy=(0, y_dim), xytext=(a, y_dim), arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.3))
        ax.annotate("", xy=(a, y_dim), xytext=(L, y_dim), arrowprops=dict(arrowstyle="<->", color="#475569", lw=1.3))
        ax.text(a / 2, y_dim - 0.08, f"a = {a:.2f} m", ha="center", va="top", fontsize=8.8, color="#334155", fontweight="bold")
        ax.text(a + b / 2, y_dim - 0.08, f"b = {b:.2f} m", ha="center", va="top", fontsize=8.8, color="#334155", fontweight="bold")

        # Lateral force vectors Fyf and Fyr
        ax.annotate("", xy=(0, 0.72), xytext=(0, 0.14), arrowprops=dict(arrowstyle="->", color="#2563eb", lw=2.4))
        ax.text(0.08, 0.48, f"Fyf ({front_weight_pct:.0f}%)", fontsize=9, color="#1d4ed8", fontweight="bold")

        ax.annotate("", xy=(L, 0.72), xytext=(L, 0.14), arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.4))
        ax.text(L - 0.68, 0.48, f"Fyr ({100 - front_weight_pct:.0f}%)", fontsize=9, color="#b91c1c", fontweight="bold")

        ax.text(-0.38, 0.16, "Front", ha="center", va="bottom", fontsize=8.2, color="#475569", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cbd5e1"))
        ax.text(L + 0.38, 0.16, "Rear", ha="center", va="bottom", fontsize=8.2, color="#475569", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cbd5e1"))

        ax.set_xlim(-0.75, L + 0.75)
        ax.set_ylim(-0.92, 0.95)

    else:
        semi_w = W / 2.0
        delta_eq = (delta_in_deg + delta_out_deg) / 2.0

        ax.plot([0, 0], [-semi_w, semi_w], color="#64748b", lw=2.2, ls="--", zorder=3)
        draw_wheel(L, 0, 0.0, color_fill="#334155")

        draw_wheel(0, 0, delta_eq, color_fill="#64748b", rw=0.50, rh=0.16, alpha=0.55)
        draw_wheel(0, semi_w, delta_in_deg, color_fill="#1e3a8a")
        draw_wheel(0, -semi_w, delta_out_deg, color_fill="#065f46")

        ax.text(0.0, semi_w + 0.24, f"δ_in = {delta_in_deg:.1f}°", ha="center", fontsize=8.8, color="#1e3a8a", fontweight="bold")
        ax.text(0.42, 0.0, f"δ_eq = {delta_eq:.1f}°", ha="left", va="center", fontsize=8.2, color="#475569", fontweight="bold")
        ax.text(0.0, -semi_w - 0.30, f"δ_out = {delta_out_deg:.1f}°", ha="center", fontsize=8.8, color="#065f46", fontweight="bold")
        ax.text(L / 2.0, -0.16, f"L = {L:.2f} m", ha="center", va="top", fontsize=8.5, color="#334155", fontweight="bold")

        ax.set_xlim(-0.75, L + 0.65)
        ax.set_ylim(-semi_w - 0.55, semi_w + 0.55)

    ax.set_aspect("equal")
    ax.axis("off")

# ==============================================================================
# ADAPTIVE AI TUTOR LOGIC (KOLB + UNDERSTAND-CRAWL-WALK-RUN)
# ==============================================================================
PEDAGOGICAL_MISSIONS = {
    "Free (Open Exploration)": (
        "Welcome to the **Vehicle Dynamics Sandbox**! Explore the interactive panels freely, adjust controls "
        "in real time, and ask me what any curve or telemetry readout means."
    ),
    "Mission 1 (Tires): Why do tires skid?": (
        "**[Step 1 - Your Hypothesis]** Before moving any slider: if you brake or accelerate hard, "
        "do you think tire grip keeps increasing as slip grows, or does it peak and drop? "
        "Share your intuition first, then test it in the **1. Tire Grip** tab."
    ),
    "Mission 2 (Handling): Safe vs. Nervous Car (Understeer/Oversteer)": (
        "**[Step 1 - Experiment]** Go to **2. Handling & Stability**. "
        "Click **🚗 Family Car (Safe)** first and observe the `CG` marker and blue curve. "
        "Then click **⚠️ Nervous (Rear Bias)**. What changes in the plot and status badge?"
    ),
    "Mission 3 (Steering): Turning without dragging tires": (
        "**[Step 1 - Observation]** Go to **3. Ackermann Steering** and increase the steering angle to `35°`. "
        "Look at the front wheels relative to the centerline: do they turn at the same angle, or does the inner wheel turn sharper than the outer wheel?"
    ),
    "Mission 4 (Safety): Wet braking challenge (ABS)": (
        "**[Step 1 - Practical Challenge]** Go to **4. ABS Braking**, select **🌧️ Wet (100 km/h)**, "
        "test first with **ABS OFF** and then turn **ABS ON**. How many meters did you save?"
    )
}

def build_pedagogical_prompt(user_level, current_mission, sim_context):
    level_rules = {
        "🟢 Explorer (No engineering)": (
            "EXPLORER LEVEL (ZERO ENGINEERING JARGON): Use everyday, empathetic, visual language. "
            "DO NOT use mathematical formulas or technical jargon without immediately translating them into a daily analogy. "
            "Keep responses to 2-3 short paragraphs and end with one simple question."
        ),
        "🟡 Student (Fundamentals)": (
            "STUDENT LEVEL: Combine physical intuition with accurate vehicle dynamics terminology "
            "(longitudinal slip ratio, slip angle, understeer, oversteer, load transfer)."
        ),
        "🔴 Engineer (Technical analysis)": (
            "ENGINEER LEVEL: Use full technical rigor. Analyze mathematical differences among Pacejka, Julien, and Dugoff, "
            "cornering stiffness (C_alpha), understeer gradient (K_us), and dynamic stability."
        )
    }
    return f"""You are an Intelligent Vehicle Dynamics Tutor grounded in Kolb's Experiential Learning Cycle, the 'Understand-Crawl-Walk-Run' progression, and inquiry-based learning.
{level_rules[user_level]}
ACTIVE MISSION: {current_mission}
CURRENT SANDBOX TELEMETRY: {sim_context}
Guide step by step without giving away the final answer immediately, and refer directly to the values shown on screen."""

def local_fallback_tutor(user_level, sim_context):
    level_label = user_level.split()[1] if len(user_level.split()) > 1 else user_level
    return (
        f"📊 **Live Sandbox Readout ({level_label}):**\n\n"
        f"> `{sim_context}`\n\n"
        f"Observe how the curves and telemetry cards respond as you adjust the controls. What pattern do you notice?"
    )

def query_gemini(user_message, history, user_level, current_mission, sim_context):
    if not API_KEY:
        return local_fallback_tutor(user_level, sim_context)
    try:
        client = genai.Client(api_key=API_KEY)
        instruction = build_pedagogical_prompt(user_level, current_mission, sim_context)
        contents = []
        for msg in history[-8:]:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=instruction)
        )
        return response.text
    except Exception:
        return local_fallback_tutor(user_level, sim_context)

# ==============================================================================
# SESSION STATE AND SIDEBAR (AI TUTOR)
# ==============================================================================
if "telemetry" not in st.session_state:
    st.session_state.telemetry = "Sandbox initialized."
if "prev_mission" not in st.session_state:
    st.session_state.prev_mission = "Mission 1 (Tires): Why do tires skid?"
if "prev_level" not in st.session_state:
    st.session_state.prev_level = "🟢 Explorer (No engineering)"
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [{"role": "assistant", "content": PEDAGOGICAL_MISSIONS[st.session_state.prev_mission]}]

with st.sidebar:
    st.header("🎓 Intelligent Tutor (AI)")
    user_level = st.radio(
        "1. Learner Level:",
        ["🟢 Explorer (No engineering)", "🟡 Student (Fundamentals)", "🔴 Engineer (Technical analysis)"],
        index=0
    )
    current_mission = st.selectbox(
        "2. Guided Mission:",
        list(PEDAGOGICAL_MISSIONS.keys()),
        index=1
    )

    if current_mission != st.session_state.prev_mission or user_level != st.session_state.prev_level:
        st.session_state.prev_mission = current_mission
        st.session_state.prev_level = user_level
        st.session_state.chat_messages = [{"role": "assistant", "content": PEDAGOGICAL_MISSIONS[current_mission]}]

    st.divider()
    chat_container = st.container(height=370)
    with chat_container:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    prompt = st.chat_input("Type your hypothesis or question...")
    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Analyzing telemetry..."):
                    reply = query_gemini(prompt, st.session_state.chat_messages[:-1], user_level, current_mission, st.session_state.telemetry)
                    st.markdown(reply)
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})

# ==============================================================================
# MAIN SANDBOX HEADER
# ==============================================================================
st.markdown("""
<div class="sandbox-header">
    <h1 class="sandbox-title">🏎️ Vehicle Dynamics Simulator</h1>
    <span class="sandbox-pill">Interactive Sandbox</span>
</div>
""", unsafe_allow_html=True)
st.caption("Interactive vehicle dynamics laboratory with real-time telemetry and an adaptive AI Tutor.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Tire Grip",
    "2. Handling & Stability",
    "3. Ackermann Steering",
    "4. ABS Braking",
    "5. Mathematical Formulas"
])

# ------------------------------------------------------------------------------
# TAB 1: TIRES (SANDBOX CARD)
# ------------------------------------------------------------------------------
with tab1:
    with st.container(border=True):
        h1, h2 = st.columns([3, 1])
        h1.markdown("### Tire Mechanics & Grip Saturation")
        h2.markdown('<div style="text-align:right;"><span class="badge-blue">Pacejka · Julien · Dugoff</span></div>', unsafe_allow_html=True)

        if "t1_fz" not in st.session_state:
            st.session_state.t1_fz = 4000
            st.session_state.t1_mu = 0.90

        col_ctrl, col_plots, col_stat = st.columns([1.15, 3.2, 0.95])

        with col_ctrl:
            st.markdown("**Quick Scenarios**")
            if st.button("☀️ Dry Asphalt", use_container_width=True):
                st.session_state.t1_mu = 0.95
            if st.button("🌧️ Wet Pavement", use_container_width=True):
                st.session_state.t1_mu = 0.50
            if st.button("❄️ Ice / Snow", use_container_width=True):
                st.session_state.t1_mu = 0.20

            st.divider()
            Fz = st.slider("Vertical Load Fz [N]", 1500, 8000, key="t1_fz", step=250)
            mu = st.slider("Friction CoF (μ)", 0.15, 1.20, key="t1_mu", step=0.05)
            active_models = st.multiselect(
                "Active models:",
                ["Pacejka", "Julien", "Dugoff"],
                default=["Pacejka", "Julien", "Dugoff"]
            )

            with st.expander("⚙️ Stiffness & Pacejka"):
                C_long_kN = st.slider("C_κ [kN]", 30, 150, 80, 5)
                C_lat_kN = st.slider("C_α [kN/rad]", 20, 120, 60, 5)
                B_pac = st.slider("B (Stiffness)", 4.0, 20.0, 10.0, 0.5)
                C_pac = st.slider("C (Shape)", 1.1, 2.2, 1.65, 0.05)
                E_pac = st.slider("E (Curvature)", -1.0, 1.0, 0.2, 0.1)

        C_kappa = C_long_kN * 1000.0
        C_alpha = C_lat_kN * 1000.0
        D_max = mu * Fz
        kappa = np.linspace(0, 1.0, 300)
        alpha = np.linspace(0, 20.0, 300)

        with col_plots:
            fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.1))
            if "Pacejka" in active_models:
                ax1.plot(kappa * 100, compute_pacejka_long(kappa, B_pac, C_pac, D_max, E_pac), label='Pacejka', color='#1d4ed8', lw=2.3)
                ax2.plot(alpha, compute_pacejka_lat(alpha, B_pac, C_pac, D_max, E_pac), label='Pacejka', color='#1d4ed8', lw=2.3)
            if "Julien" in active_models:
                ax1.plot(kappa * 100, compute_julien_long(kappa, Fz, mu, C_kappa), label='Julien', color='#d97706', lw=2.0, ls='--')
                ax2.plot(alpha, compute_julien_lat(alpha, Fz, mu, C_alpha), label='Julien', color='#d97706', lw=2.0, ls='--')
            if "Dugoff" in active_models:
                ax1.plot(kappa * 100, compute_dugoff_long(kappa, Fz, mu, C_kappa), label='Dugoff', color='#059669', lw=2.0, ls='-.')
                ax2.plot(alpha, compute_dugoff_lat(alpha, Fz, mu, C_alpha), label='Dugoff', color='#059669', lw=2.0, ls='-.')

            ax1.axhline(D_max, color='#64748b', ls=':', lw=1.1, label=f'Limit ({D_max:.0f} N)')
            ax1.set_title('Longitudinal Force Fx vs. Slip κ', fontsize=10, fontweight='bold', color='#1e293b')
            ax1.set_xlabel('Slip Ratio κ [%]', fontsize=9)
            ax1.set_ylabel('Fx [N]', fontsize=9)
            ax1.grid(True, ls='--', alpha=0.45)
            ax1.legend(fontsize=8)

            ax2.axhline(D_max, color='#64748b', ls=':', lw=1.1)
            ax2.set_title('Lateral Force Fy vs. Slip Angle α', fontsize=10, fontweight='bold', color='#1e293b')
            ax2.set_xlabel('Slip Angle α [deg]', fontsize=9)
            ax2.set_ylabel('Fy [N]', fontsize=9)
            ax2.grid(True, ls='--', alpha=0.45)
            if active_models:
                ax2.legend(fontsize=8)

            plt.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with col_stat:
            st.markdown("**State / Telemetry**")
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Max Grip (μFz)</div><div class="telemetry-val">{D_max:.0f} N</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Friction CoF (μ)</div><div class="telemetry-val">{mu:.2f}</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Vertical Load</div><div class="telemetry-val">{Fz} N</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Cornering Stiff.</div><div class="telemetry-val">{C_lat_kN} kN/rad</div></div>', unsafe_allow_html=True)

    st.session_state.telemetry = f"[Tires] Models={active_models}, Fz={Fz} N, mu={mu}, Fmax={D_max:.0f} N."

# ------------------------------------------------------------------------------
# TAB 2: BICYCLE MODEL (SINGLE-TRACK MODEL + STEERING GRADIENT CURVE)
# ------------------------------------------------------------------------------
with tab2:
    if "t2_a" not in st.session_state:
        st.session_state.t2_a = 1.10
        st.session_state.t2_b = 1.60
        st.session_state.t2_v = 80

    with st.container(border=True):
        col_ctrl2, col_mid2, col_right2, col_stat2 = st.columns([1.15, 1.65, 1.65, 0.95])

        with col_ctrl2:
            st.markdown("**Vehicle Presets**")
            if st.button("🚗 Family Car (Safe)", use_container_width=True):
                st.session_state.t2_a, st.session_state.t2_b, st.session_state.t2_v = 1.05, 1.65, 80
            if st.button("🏎️ Sports Car (50/50)", use_container_width=True):
                st.session_state.t2_a, st.session_state.t2_b, st.session_state.t2_v = 1.35, 1.35, 90
            if st.button("⚠️ Nervous (Rear Bias)", use_container_width=True):
                st.session_state.t2_a, st.session_state.t2_b, st.session_state.t2_v = 1.70, 1.00, 95

            st.divider()
            a = st.slider("CG to Front (a) [m]", 0.70, 2.00, key="t2_a", step=0.05)
            b = st.slider("CG to Rear (b) [m]", 0.70, 2.00, key="t2_b", step=0.05)
            vel_kmh = st.slider("Speed [km/h]", 20, 160, key="t2_v", step=5)

            with st.expander("⚙️ Mass & Stiffness"):
                mass = st.slider("Mass [kg]", 800, 2500, 1500, 50)
                Caf_kN = st.slider("C_αf [kN/rad]", 30, 120, 65, 5)
                Car_kN = st.slider("C_αr [kN/rad]", 30, 120, 65, 5)

        L = a + b
        Wf = (mass * 9.81 * b) / L
        Wr = (mass * 9.81 * a) / L
        Kus = (Wf / (Caf_kN * 1000.0)) - (Wr / (Car_kN * 1000.0))
        Kus_deg_g = np.rad2deg(Kus * 9.81)
        pct_front = (b / L) * 100.0

        if Kus_deg_g > 0.3:
            badge_html = '<span class="badge-blue">Status: Understeer</span>'
            state_name = "Understeer"
        elif Kus_deg_g < -0.3:
            badge_html = '<span class="badge-red">Status: Oversteer</span>'
            state_name = "Oversteer"
        else:
            badge_html = '<span class="badge-green">Status: Neutral Steer</span>'
            state_name = "Neutral"

        st.markdown(f"### Handling Dynamics & Mass Distribution &nbsp; {badge_html}", unsafe_allow_html=True)

        with col_mid2:
            st.markdown("**2-DoF Single-Track Bicycle Model**")
            fig_car, ax_car = plt.subplots(figsize=(5.2, 3.8))
            draw_bicycle_model(ax_car, a, b, mode="bicycle", front_weight_pct=pct_front)
            plt.tight_layout()
            st.pyplot(fig_car)
            plt.close(fig_car)

        with col_right2:
            st.markdown("**Steering Angle vs. Lateral Acceleration**")
            ay_g = np.linspace(0, 0.85, 100)
            R_curve = 50.0
            delta_ack_deg = np.rad2deg(L / R_curve)
            delta_total_deg = delta_ack_deg + Kus_deg_g * ay_g

            fig_skid, ax_skid = plt.subplots(figsize=(5.2, 3.8))
            color_c = '#1d4ed8' if Kus > 0.0005 else ('#dc2626' if Kus < -0.0005 else '#059669')
            ax_skid.plot(ay_g, delta_total_deg, color=color_c, lw=2.5, label=f'Actual ({state_name})')
            ax_skid.axhline(delta_ack_deg, color='#64748b', ls='--', lw=1.3, label='Neutral (Ackermann)')
            ax_skid.set_xlabel('Lateral Acceleration [g]', fontsize=9)
            ax_skid.set_ylabel('Steering Angle [deg]', fontsize=9)
            ax_skid.grid(True, ls='--', alpha=0.45)
            ax_skid.legend(fontsize=8)
            plt.tight_layout()
            st.pyplot(fig_skid)
            plt.close(fig_skid)

        with col_stat2:
            st.markdown("**State**")
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Speed</div><div class="telemetry-val">{vel_kmh} km/h</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Kus Gradient</div><div class="telemetry-val">{Kus_deg_g:+.2f} °/g</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Weight Dist.</div><div class="telemetry-val">{pct_front:.0f}/{100 - pct_front:.0f}</div></div>', unsafe_allow_html=True)
            if Kus < -0.0005:
                v_crit = np.sqrt((-L) / Kus) * 3.6
                st.markdown(f'<div class="telemetry-card" style="border-left-color:#dc2626;"><div class="telemetry-label">Critical Speed</div><div class="telemetry-val">{v_crit:.0f} km/h</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Wheelbase L</div><div class="telemetry-val">{L:.2f} m</div></div>', unsafe_allow_html=True)

    st.session_state.telemetry = f"[Bicycle Model] Dist={pct_front:.0f}%/{100 - pct_front:.0f}%, Kus={Kus_deg_g:.2f} deg/g, State={state_name}, V={vel_kmh} km/h."

# ------------------------------------------------------------------------------
# TAB 3: ACKERMANN STEERING (SINGLE-TRACK + FRONT STEER KINEMATICS)
# ------------------------------------------------------------------------------
with tab3:
    with st.container(border=True):
        st.markdown('### Ackermann Steering Geometry &nbsp; <span class="badge-green">Kinematic Turning</span>', unsafe_allow_html=True)
        c3_ctrl, c3_car, c3_plot, c3_stat = st.columns([1.15, 1.65, 1.65, 0.95])

        with c3_ctrl:
            delta_in_deg = st.slider("Inner Wheel Angle [°]", 0, 45, 25, 1)
            ackermann_pct = st.slider("Ackermann %", 0, 120, 100, 10)
            L_ack = st.slider("Wheelbase L [m]", 1.8, 3.5, 2.7, 0.1)
            W_ack = st.slider("Track Width W [m]", 1.2, 2.0, 1.6, 0.05)

        delta_in = np.deg2rad(delta_in_deg)
        if delta_in_deg < 0.5:
            delta_out_ideal_deg = float(delta_in_deg)
            R_turn = 999.0
        else:
            R_turn = L_ack / np.tan(delta_in) + W_ack / 2.0
            delta_out_ideal_deg = np.rad2deg(np.arctan(L_ack / (R_turn + W_ack / 2.0)))

        factor = ackermann_pct / 100.0
        delta_out_real_deg = delta_in_deg - factor * (delta_in_deg - delta_out_ideal_deg)
        diff_deg = delta_in_deg - delta_out_real_deg

        with c3_car:
            st.markdown("**Single-Track & Front Steer Angles**")
            fig_ack_car, ax_ack_car = plt.subplots(figsize=(5.2, 3.8))
            draw_bicycle_model(ax_ack_car, L_ack * 0.45, L_ack * 0.55, delta_in_deg, delta_out_real_deg, W=W_ack, mode="ackermann")
            plt.tight_layout()
            st.pyplot(fig_ack_car)
            plt.close(fig_ack_car)

        with c3_plot:
            st.markdown("**Inner vs. Outer Wheel Curve**")
            range_in = np.linspace(0, 45, 100)
            range_rad = np.deg2rad(range_in)
            R_arr = np.where(range_in > 0.1, L_ack / np.tan(np.maximum(range_rad, 1e-4)) + W_ack / 2.0, 1e6)
            ideal_out = np.rad2deg(np.arctan(L_ack / (R_arr + W_ack / 2.0)))
            real_out = range_in - factor * (range_in - ideal_out)

            fig_ack_p, ax_ack_p = plt.subplots(figsize=(5.2, 3.8))
            ax_ack_p.plot(range_in, range_in, 'k--', lw=1.2, label='0% Parallel')
            ax_ack_p.plot(range_in, ideal_out, color='#1d4ed8', ls=':', lw=1.8, label='100% Ackermann')
            ax_ack_p.plot(range_in, real_out, color='#059669', lw=2.3, label=f'Actual ({ackermann_pct}%)')
            ax_ack_p.plot(delta_in_deg, delta_out_real_deg, 'ro', markersize=7)
            ax_ack_p.set_xlabel('Inner Wheel δ_in [deg]', fontsize=9)
            ax_ack_p.set_ylabel('Outer Wheel δ_out [deg]', fontsize=9)
            ax_ack_p.grid(True, ls='--', alpha=0.45)
            ax_ack_p.legend(fontsize=8)
            plt.tight_layout()
            st.pyplot(fig_ack_p)
            plt.close(fig_ack_p)

        with c3_stat:
            st.markdown("**State**")
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Inner Angle</div><div class="telemetry-val">{delta_in_deg:.1f}°</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Outer Angle</div><div class="telemetry-val">{delta_out_real_deg:.1f}°</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Toe-Out Diff</div><div class="telemetry-val">{diff_deg:.1f}°</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Turn Radius</div><div class="telemetry-val">{min(R_turn, 99.9):.1f} m</div></div>', unsafe_allow_html=True)

    st.session_state.telemetry = f"[Ackermann] %Ack={ackermann_pct}%, Inner={delta_in_deg:.1f}°, Outer={delta_out_real_deg:.1f}°."

# ------------------------------------------------------------------------------
# TAB 4: ABS BRAKING SIMULATOR (SANDBOX CARD WITH OPTIMAL SLIP BAND)
# ------------------------------------------------------------------------------
def _run_abs_integration(model_name, abs_active, v_init_kmh, mu_abs, brake_torque_max):
    m_quarter = 375.0
    Fz = m_quarter * 9.81
    Rw = 0.32
    Iw = 1.2
    C_kappa = 80000.0
    dt = 0.002
    steps = int(7.0 / dt)

    V = v_init_kmh / 3.6
    omega = V / Rw
    hist_t, hist_V_kmh, hist_Vw_kmh, hist_kappa = [], [], [], []
    distance = 0.0
    relief_valve = False
    lock_time = 0.0

    for step in range(steps):
        t = step * dt
        if V <= 0.15:
            hist_t.append(t)
            hist_V_kmh.append(0.0)
            hist_Vw_kmh.append(0.0)
            hist_kappa.append(0.0)
            break

        v_wheel = omega * Rw
        kappa = np.clip((V - v_wheel) / max(V, 0.5), 0.0, 1.0)

        if model_name == "Pacejka":
            Fx = float(compute_pacejka_long(np.array([kappa]), 10.0, 1.65, mu_abs * Fz, 0.2)[0])
        elif model_name == "Julien":
            Fx = float(compute_julien_long(np.array([kappa]), Fz, mu_abs, C_kappa)[0])
        else:
            Fx = float(compute_dugoff_long(np.array([kappa]), Fz, mu_abs, C_kappa)[0])

        if abs_active and V > 1.67:
            if kappa > 0.18:
                relief_valve = True
            elif kappa < 0.12:
                relief_valve = False
            applied_torque = (0.10 * brake_torque_max) if relief_valve else brake_torque_max
        else:
            applied_torque = brake_torque_max

        if kappa >= 0.95 and V > 1.67:
            lock_time += dt

        V = max(0.0, V + (-Fx / m_quarter) * dt)
        omega = max(0.0, omega + ((Fx * Rw - applied_torque) / Iw) * dt)
        distance += V * dt

        hist_t.append(t)
        hist_V_kmh.append(V * 3.6)
        hist_Vw_kmh.append(omega * Rw * 3.6)
        hist_kappa.append(kappa * 100.0)

    return hist_t, hist_V_kmh, hist_Vw_kmh, hist_kappa, distance, hist_t[-1], lock_time, Fz

with tab4:
    if "t4_v" not in st.session_state:
        st.session_state.t4_v = 100
        st.session_state.t4_mu = 0.85
        st.session_state.t4_tq = 2400

    with st.container(border=True):
        c4_ctrl, c4_p1, c4_p2, c4_stat = st.columns([1.15, 1.65, 1.65, 0.95])

        with c4_ctrl:
            abs_active = st.toggle("🛡️ ABS System Active", value=True)
            model_abs = st.selectbox("Tire Model:", ["Compare All 3", "Pacejka", "Julien", "Dugoff"], index=0)
            st.divider()
            if st.button("☀️ Dry (100 km/h)", use_container_width=True):
                st.session_state.t4_v, st.session_state.t4_mu, st.session_state.t4_tq = 100, 0.85, 2400
            if st.button("🌧️ Wet (100 km/h)", use_container_width=True):
                st.session_state.t4_v, st.session_state.t4_mu, st.session_state.t4_tq = 100, 0.45, 2400
            if st.button("❄️ Ice (80 km/h)", use_container_width=True):
                st.session_state.t4_v, st.session_state.t4_mu, st.session_state.t4_tq = 80, 0.20, 2400

            v_init_kmh = st.slider("Initial Speed [km/h]", 30, 160, key="t4_v", step=5)
            mu_abs = st.slider("Surface CoF (μ)", 0.15, 1.10, key="t4_mu", step=0.05)
            torque_max = st.slider("Brake Torque [N·m]", 500, 3500, key="t4_tq", step=100)

        badge_abs = '<span class="badge-amber">Optimal Braking Band (12% - 18%)</span>' if abs_active else '<span class="badge-red">ABS OFF · Wheel Lock Risk</span>'
        st.markdown(f"### Emergency ABS Braking Simulation &nbsp; {badge_abs}", unsafe_allow_html=True)

        fig_v, ax_v = plt.subplots(figsize=(5.2, 3.8))
        fig_k, ax_k = plt.subplots(figsize=(5.2, 3.8))

        if model_abs == "Compare All 3":
            styles = [("Pacejka", "#1d4ed8", "-"), ("Julien", "#d97706", "--"), ("Dugoff", "#059669", "-.")]
            res_dict = {}
            for name, color, ls in styles:
                ht, hV, hVw, hk, dist, t_stop, t_lock, Fz = _run_abs_integration(name, abs_active, v_init_kmh, mu_abs, torque_max)
                ax_v.plot(ht, hV, label=f'{name} ({dist:.1f} m)', color=color, lw=2.2, ls=ls)
                ax_k.plot(ht, hk, label=name, color=color, lw=1.9, ls=ls)
                res_dict[name] = (dist, t_stop, t_lock)

            with c4_stat:
                st.markdown("**Braking Distance**")
                for name in ["Pacejka", "Julien", "Dugoff"]:
                    d, t_s, t_l = res_dict[name]
                    st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">{name}</div><div class="telemetry-val">{d:.2f} m</div><div style="font-size:0.72rem;color:#64748b;">{t_s:.2f} s · Lock: {t_l:.2f} s</div></div>', unsafe_allow_html=True)

            st.session_state.telemetry = f"[ABS Comparison] ABS={abs_active}, V={v_init_kmh} km/h, mu={mu_abs}, Pacejka={res_dict['Pacejka'][0]:.2f}m."
        else:
            ht, hV, hVw, hk, dist, t_stop, t_lock, Fz = _run_abs_integration(model_abs, abs_active, v_init_kmh, mu_abs, torque_max)
            ax_v.plot(ht, hV, label='Vehicle Speed', color='#1d4ed8', lw=2.4)
            ax_v.plot(ht, hVw, label='Wheel Speed', color='#dc2626', lw=1.8, ls='--')
            ax_k.plot(ht, hk, label='Tire Slip κ', color='#059669', lw=2.1)

            with c4_stat:
                st.markdown("**State**")
                st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Stop Distance</div><div class="telemetry-val">{dist:.2f} m</div></div>', unsafe_allow_html=True)
                st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Stop Time</div><div class="telemetry-val">{t_stop:.2f} s</div></div>', unsafe_allow_html=True)
                st.markdown(f'<div class="telemetry-card"><div class="telemetry-label">Wheel Lock</div><div class="telemetry-val">{t_lock:.2f} s</div></div>', unsafe_allow_html=True)

            st.session_state.telemetry = f"[ABS {model_abs}] ABS={abs_active}, V={v_init_kmh} km/h, Dist={dist:.2f}m, Lock={t_lock:.2f}s."

        ax_v.set_title('Braking Deceleration (Speed vs. Time)', fontsize=10, fontweight='bold')
        ax_v.set_xlabel('Time [s]', fontsize=9)
        ax_v.set_ylabel('Speed [km/h]', fontsize=9)
        ax_v.grid(True, ls='--', alpha=0.45)
        ax_v.legend(fontsize=8)

        ax_k.axhspan(12, 18, color='#facc15', alpha=0.28, label='Optimal Band (12%-18%)')
        ax_k.axhline(100, color='#dc2626', ls=':', lw=1.2, label='100% Lock')
        ax_k.set_title('Tire Slip Ratio (%)', fontsize=10, fontweight='bold')
        ax_k.set_xlabel('Time [s]', fontsize=9)
        ax_k.set_ylabel('Slip κ [%]', fontsize=9)
        ax_k.set_ylim(-5, 110)
        ax_k.grid(True, ls='--', alpha=0.45)
        ax_k.legend(fontsize=8)

        with c4_p1:
            plt.tight_layout()
            st.pyplot(fig_v)
            plt.close(fig_v)
        with c4_p2:
            plt.tight_layout()
            st.pyplot(fig_k)
            plt.close(fig_k)

# ------------------------------------------------------------------------------
# TAB 5: MATHEMATICAL FORMULA SHEET (ALIGNED WITH MANUSCRIPT)
# ------------------------------------------------------------------------------
with tab5:
    with st.container(border=True):
        st.subheader("📐 Mathematical Formula Sheet")
        st.caption(
            "Reference equations aligned with the physical simulation model and the vehicle dynamics manuscript."
        )

        st.markdown("### 1. Tire Mathematical Models")
        st.markdown(
            "**Longitudinal slip ratio ($\\kappa$) and slip angles ($\\alpha_f, \\alpha_r$):**"
        )
        st.latex(
            r"\kappa = \frac{V - \omega R_w}{\max(V, \omega R_w)}, \quad "
            r"\alpha_f = \delta - \arctan\!\left(\frac{v_y + a r}{u}\right), \quad "
            r"\alpha_r = -\arctan\!\left(\frac{v_y - b r}{u}\right)"
        )

        st.markdown("**Pacejka Magic Formula:**")
        st.latex(
            r"F(x) = D \sin\!\Big[C \arctan\!\big(B x - E[B x - \arctan(B x)]\big)\Big], \quad "
            r"D = \mu F_z"
        )

        st.markdown("**Julien Theoretical Model:**")
        st.latex(
            r"\lambda_J = \frac{\mu F_z}{2 C_\kappa |\kappa|}, \qquad "
            r"F_x = \left\{ \begin{array}{ll} "
            r"C_\kappa \kappa, & \text{if } \lambda_J \ge 1 \\[6pt] "
            r"\mu F_z\left(1 - \dfrac{\mu F_z}{4 C_\kappa |\kappa|}\right)\operatorname{sgn}(\kappa), & \text{if } \lambda_J < 1 "
            r"\end{array} \right."
        )

        st.markdown("**Dugoff Analytical Model:**")
        st.latex(
            r"\lambda = \frac{\mu F_z (1 - |\kappa|)}{2 C_\kappa |\kappa|}, \qquad "
            r"f(\lambda) = \left\{ \begin{array}{ll} "
            r"(2 - \lambda)\lambda, & \text{if } \lambda < 1 \\ "
            r"1, & \text{if } \lambda \ge 1 "
            r"\end{array} \right., \qquad "
            r"F_x = \frac{C_\kappa \kappa}{1 - |\kappa|}\,f(\lambda)"
        )

        st.divider()

        st.markdown("### 2. Two-Degree-of-Freedom (2-DoF) Bicycle Model")
        st.latex(
            r"W_f = \frac{m g b}{L}, \quad W_r = \frac{m g a}{L}, \quad "
            r"K_{us} = \frac{W_f}{C_{\alpha f}} - \frac{W_r}{C_{\alpha r}}, \quad "
            r"\delta = \frac{L}{R} + K_{us} a_y"
        )
        st.latex(
            r"V_{\text{critical}} = \sqrt{\frac{-L}{K_{us}}} \quad (K_{us} < 0)"
        )

        st.divider()

        st.markdown("### 3. Ackermann Steering Geometry")
        st.latex(
            r"\cot(\delta_{\text{out, ideal}}) - \cot(\delta_{\text{in}}) = \frac{W}{L}, \qquad "
            r"\delta_{\text{out, real}} = \delta_{\text{in}} - p(\delta_{\text{in}} - \delta_{\text{out, ideal}})"
        )

        st.divider()

        st.markdown("### 4. Longitudinal Braking Dynamics and ABS Control")
        st.latex(
            r"m_{\text{quarter}}\frac{dV}{dt} = -F_x(\kappa), \qquad "
            r"I_w\frac{d\omega}{dt} = F_x(\kappa) R_w - T_{\text{brake}}(t)"
        )
        st.latex(
            r"T_{\text{brake}}(t) = \left\{ \begin{array}{ll} "
            r"0.10\,T_{\max}, & \text{if } \kappa > 0.18 \text{ (relief valve)} \\ "
            r"T_{\max}, & \text{if } \kappa < 0.12 \text{ (reapplication)} "
            r"\end{array} \right."
        )
