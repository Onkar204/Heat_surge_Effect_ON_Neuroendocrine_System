import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import time

st.set_page_config(
    page_title="HeatEffect AI",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top:0!important; padding-left:0!important; padding-right:0!important; max-width:100%!important; }
#MainMenu, header, footer { visibility: hidden; }

/* Prevent the Streamlit iframe (map) from resizing/jumping */
iframe { pointer-events: auto !important; }

.top-bar {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    padding: 14px 28px;
    display: flex; align-items: center; justify-content: space-between;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3);
}
.top-bar h1 { font-size:1.5rem; font-weight:700; margin:0; color:#fff; }
.top-bar p  { font-size:0.85rem; margin:2px 0 0; color:#94a3b8; }
.live-badge { background:#22c55e; color:#fff; padding:4px 14px; border-radius:20px; font-size:0.8rem; font-weight:600; animation:blink 2s infinite; }
.paused-badge { background:#64748b; color:#fff; padding:4px 14px; border-radius:20px; font-size:0.8rem; font-weight:600; }
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:.55} }

.stat-card {
    background:#fff; border-radius:14px; padding:18px 20px;
    box-shadow:0 2px 12px rgba(0,0,0,0.07); border:1px solid #e8eef4;
    border-left:4px solid; transition:all .25s ease;
}
.stat-card:hover { transform:translateY(-3px); box-shadow:0 8px 24px rgba(0,0,0,0.12); }
.stat-icon  { font-size:1.3rem; margin-bottom:4px; }
.stat-label { font-size:0.72rem; color:#64748b; text-transform:uppercase; letter-spacing:.8px; font-weight:600; }
.stat-value { font-size:1.85rem; font-weight:800; line-height:1.1; }
.stat-sub   { font-size:0.76rem; color:#94a3b8; margin-top:4px; }

[data-testid="stSidebar"] { background-color:#0f172a; }
[data-testid="stSidebar"] * { color:#e2e8f0; }
.loc-item {
    padding:10px 12px; border-radius:8px; margin-bottom:6px;
    background:rgba(255,255,255,.04); border-left:3px solid;
    display:flex; justify-content:space-between; align-items:center;
}
.loc-name { font-weight:600; font-size:.88rem; }
.loc-meta  { font-size:.75rem; color:#64748b; margin-top:2px; }
.badge { padding:2px 8px; border-radius:20px; font-size:.7rem; font-weight:700; color:#fff; white-space:nowrap; }
.badge-red    { background:#ef4444; }
.badge-orange { background:#f97316; }
.badge-green  { background:#22c55e; }
.border-red   { border-left-color:#ef4444; }
.border-orange{ border-left-color:#f97316; }
.border-green { border-left-color:#22c55e; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PUNE LOCATIONS (fixed GPS coordinates)
# ─────────────────────────────────────────────
PUNE_LOCATIONS = [
    {"name": "Shivajinagar",     "lat": 18.5308, "lon": 73.8474},
    {"name": "Koregaon Park",    "lat": 18.5363, "lon": 73.8956},
    {"name": "Hadapsar",         "lat": 18.5089, "lon": 73.9260},
    {"name": "Kothrud",          "lat": 18.5074, "lon": 73.8077},
    {"name": "Aundh",            "lat": 18.5590, "lon": 73.8070},
    {"name": "Wakad",            "lat": 18.5983, "lon": 73.7617},
    {"name": "Viman Nagar",      "lat": 18.5679, "lon": 73.9143},
    {"name": "Baner",            "lat": 18.5590, "lon": 73.7868},
    {"name": "Pimpri-Chinchwad", "lat": 18.6298, "lon": 73.7997},
    {"name": "Pune Camp",        "lat": 18.5167, "lon": 73.8767},
    {"name": "Swargate",         "lat": 18.4967, "lon": 73.8570},
    {"name": "Hinjewadi",        "lat": 18.5912, "lon": 73.7389},
]

@st.cache_data
def load_base_data():
    try:
        return pd.read_excel('Dataset_Heat_Effect.xlsx')
    except Exception:
        st.error("Cannot load Dataset_Heat_Effect.xlsx")
        st.stop()

def get_window(df, step):
    """Return a 12-row slice from dataset mapped to Pune locations."""
    idx  = step % max(1, len(df) - 12)
    rows = df.iloc[idx: idx + 12].copy().reset_index(drop=True)
    rows['Location'] = [p['name'] for p in PUNE_LOCATIONS]
    rows['lat']      = [p['lat']  for p in PUNE_LOCATIONS]
    rows['lon']      = [p['lon']  for p in PUNE_LOCATIONS]
    rows['Risk_Level'] = rows['Heat_Health_Risk_Score'].apply(
        lambda s: 'High' if s >= 50 else ('Moderate' if s >= 25 else 'Good'))
    rows['Color']  = rows['Risk_Level'].map({'Good':'#22c55e','Moderate':'#f97316','High':'#ef4444'})
    rows['Radius'] = rows['Risk_Level'].map({'Good':10,'Moderate':14,'High':18})
    return rows

df_full = load_base_data()

# ─────────────────────────────────────────────
# SESSION STATE — single step counter
# ─────────────────────────────────────────────
if 'step' not in st.session_state:
    st.session_state.step = 0

# ─────────────────────────────────────────────
# SIDEBAR — rendered once at top-level, static
# ─────────────────────────────────────────────
TILE_MAP = {
    "OpenStreetMap":    ("OpenStreetMap",       None),
    "CartoDB Positron": ("CartoDB positron",    None),
    "CartoDB Dark":     ("CartoDB dark_matter", None),
    "Esri Satellite":   ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", "Esri"),
}

with st.sidebar:
    st.markdown("<h2 style='padding-top:16px;'>🎛️ Controls</h2>", unsafe_allow_html=True)
    live_on   = st.toggle("🟢 Live Streaming", value=True)
    map_style = st.selectbox("🗺️ Map Style", list(TILE_MAP.keys()))
    st.markdown("---")

    # Sidebar location list — static snapshot (no fragment, no jumping)
    df_now = get_window(df_full, st.session_state.step)
    st.markdown("<div style='font-size:.75rem;font-weight:600;color:#64748b;text-transform:uppercase;letter-spacing:.8px;margin-bottom:6px;'>📍 Live Locations</div>", unsafe_allow_html=True)
    loc_html = ""
    for _, r in df_now.iterrows():
        s  = r['Risk_Level']
        bc = "border-red" if s=="High" else "border-orange" if s=="Moderate" else "border-green"
        bg = "badge-red"  if s=="High" else "badge-orange"  if s=="Moderate" else "badge-green"
        loc_html += f"""
        <div class="loc-item {bc}">
          <div>
            <div class="loc-name">{r['Location']}</div>
            <div class="loc-meta">{r['Temp']:.1f}°C &nbsp;|&nbsp; Heat Idx {r['Heat_Index']:.1f}</div>
          </div>
          <span class="badge {bg}">{s}</span>
        </div>"""
    st.markdown(loc_html, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TOP BAR
# ─────────────────────────────────────────────
badge_html = '<span class="live-badge">● LIVE</span>' if live_on else '<span class="paused-badge">⏸ PAUSED</span>'
st.markdown(f"""
<div class="top-bar">
  <div>
    <h1>🌡️ HeatEffect AI</h1>
    <p>Heat Surge Effect on Human Neuroendocrine System — Pune, India</p>
  </div>
  {badge_html}
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# STAT CARDS — only these update (lightweight fragment)
# ─────────────────────────────────────────────
@st.fragment(run_every=3 if live_on else None)
def render_cards():
    if live_on:
        st.session_state.step += 1
    df = get_window(df_full, st.session_state.step)

    avg_heat  = df['Temp'].mean()
    avg_risk  = df['Heat_Health_Risk_Score'].mean()
    high_n    = int((df['Risk_Level'] == 'High').sum())
    mod_n     = int((df['Risk_Level'] == 'Moderate').sum())
    cortisol  = df['Cortisol_Index'].mean()
    serotonin = df['Serotonin_Index'].mean()
    alerts    = high_n * 3

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="stat-card" style="border-left-color:#ef4444">
            <div class="stat-icon">🌡️</div>
            <div class="stat-label">Avg Temperature</div>
            <div class="stat-value" style="color:#ef4444">{avg_heat:.1f}°C</div>
            <div class="stat-sub">+{avg_heat-30:.1f}°C above baseline · Active ⚠️</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="stat-card" style="border-left-color:#f97316">
            <div class="stat-icon">⚠️</div>
            <div class="stat-label">Heat Risk Score</div>
            <div class="stat-value" style="color:#f97316">{avg_risk:.0f}</div>
            <div class="stat-sub">{high_n} High · {mod_n} Moderate zones</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        c_d = cortisol - 40; s_d = serotonin - 50
        st.markdown(f"""<div class="stat-card" style="border-left-color:#8b5cf6">
            <div class="stat-icon">🧠</div>
            <div class="stat-label">Neuroendocrine Index</div>
            <div class="stat-value" style="color:#8b5cf6">{cortisol:.0f}</div>
            <div class="stat-sub">Cortisol {'+' if c_d>=0 else ''}{c_d:.0f} &nbsp;|&nbsp; Serotonin {'+' if s_d>=0 else ''}{s_d:.0f}</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="stat-card" style="border-left-color:#3b82f6">
            <div class="stat-icon">🛡️</div>
            <div class="stat-label">Active Alerts</div>
            <div class="stat-value" style="color:#3b82f6">{alerts}</div>
            <div class="stat-sub">{high_n} High · {mod_n} Moderate locations</div>
        </div>""", unsafe_allow_html=True)

render_cards()

# ─────────────────────────────────────────────
# MAP — rendered ONCE, completely static
# Never inside a fragment → never re-renders → no glitch/jump
# ─────────────────────────────────────────────
st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

tile_url, tile_attr = TILE_MAP[map_style]
# prefer_canvas=True enables WebGL-style canvas rendering → silky smooth panning like Google Maps
if tile_attr:
    m = folium.Map(
        location=[18.5204, 73.8567], zoom_start=11,
        tiles=tile_url, attr=tile_attr,
        prefer_canvas=True,
        zoom_animation=True,
    )
else:
    m = folium.Map(
        location=[18.5204, 73.8567], zoom_start=11,
        tiles=tile_url,
        prefer_canvas=True,
        zoom_animation=True,
    )

# Inject smooth scroll-wheel zoom (Google Maps feel)
m.get_root().script.add_child(folium.Element("""
<script>
  document.addEventListener('DOMContentLoaded', function() {
    var checkMap = setInterval(function() {
      if (typeof L !== 'undefined') {
        clearInterval(checkMap);
        // Enable smooth inertia panning
        Object.values(L.Map._instances || {}).forEach(function(map) {
          map.options.inertia = true;
          map.options.inertiaDeceleration = 2000;
          map.options.inertiaMaxSpeed = 1500;
          map.options.easeLinearity = 0.25;
          map.options.zoomAnimation = true;
          map.options.zoomAnimationThreshold = 8;
          map.options.markerZoomAnimation = true;
        });
      }
    }, 200);
  });
</script>
"""))

# Use the initial data snapshot for map (step=0 pinned for map stability)
df_map = get_window(df_full, 0)

for _, row in df_map.iterrows():
    # Outer pulse ring
    folium.CircleMarker(
        location=[row['lat'], row['lon']],
        radius=row['Radius'] * 2.2,
        color=row['Color'], fill=False, weight=1.5, opacity=0.28
    ).add_to(m)

    popup_html = f"""
    <div style="font-family:Inter,sans-serif;min-width:210px;padding:4px 2px;">
      <b style="font-size:1rem;color:#0f172a">{row['Location']}</b>
      <hr style="margin:6px 0;border-color:#e2e8f0;">
      <table style="width:100%;font-size:0.82rem;border-collapse:collapse;">
        <tr><td style="color:#64748b;padding:2px 0;">🌡️ Temperature</td><td><b>{row['Temp']:.1f}°C</b></td></tr>
        <tr><td style="color:#64748b;padding:2px 0;">🔥 Heat Index</td><td><b>{row['Heat_Index']:.1f}</b></td></tr>
        <tr><td style="color:#64748b;padding:2px 0;">💧 Humidity</td><td><b>{row['Humidity']:.0f}%</b></td></tr>
        <tr><td style="color:#64748b;padding:2px 0;">📊 Risk Score</td><td><b>{row['Heat_Health_Risk_Score']:.1f}</b></td></tr>
        <tr><td style="color:#64748b;padding:2px 0;">🧠 Cortisol</td><td><b>{row['Cortisol_Index']:.1f}</b></td></tr>
        <tr><td style="color:#64748b;padding:2px 0;">😊 Serotonin</td><td><b>{row['Serotonin_Index']:.1f}</b></td></tr>
        <tr><td style="color:#64748b;padding:2px 0;">⚡ Estrogen</td><td><b>{row['Estrogen_Index']:.1f}</b></td></tr>
        <tr><td style="color:#64748b;padding:2px 0;">💪 Testosterone</td><td><b>{row['Testosterone_Index']:.1f}</b></td></tr>
      </table>
      <div style="margin-top:8px;padding:5px 10px;border-radius:8px;font-weight:700;text-align:center;font-size:.85rem;
           background:{'#fef2f2' if row['Risk_Level']=='High' else '#fff7ed' if row['Risk_Level']=='Moderate' else '#f0fdf4'};
           color:{row['Color']};">
        {row['Risk_Level'].upper()} RISK
      </div>
    </div>"""

    folium.CircleMarker(
        location=[row['lat'], row['lon']],
        radius=row['Radius'],
        color=row['Color'], fill=True, fill_color=row['Color'],
        fill_opacity=0.88, weight=2,
        popup=folium.Popup(popup_html, max_width=240),
        tooltip=folium.Tooltip(
            f"<b>{row['Location']}</b><br>{row['Temp']:.1f}°C · {row['Risk_Level']} Risk",
            style="font-family:Inter,sans-serif;font-size:.82rem;"
        )
    ).add_to(m)

    # Location label above each marker
    folium.Marker(
        location=[row['lat'] + 0.004, row['lon']],
        icon=folium.DivIcon(
            html=f"<div style='font-family:Inter,sans-serif;font-size:11px;font-weight:700;"
                 f"color:#1e293b;white-space:nowrap;"
                 f"text-shadow:1px 1px 0 #fff,-1px -1px 0 #fff,1px -1px 0 #fff,-1px 1px 0 #fff;'>"
                 f"{row['Location']}</div>",
            icon_size=(160, 20), icon_anchor=(80, 10)
        )
    ).add_to(m)

# Floating legend
m.get_root().html.add_child(folium.Element("""
<div style="position:fixed;bottom:20px;left:50%;transform:translateX(-50%);
     background:white;border-radius:12px;padding:10px 20px;
     box-shadow:0 4px 16px rgba(0,0,0,.15);display:flex;gap:20px;z-index:9999;
     font-family:Inter,sans-serif;font-size:.8rem;font-weight:600;align-items:center;">
  <span style="color:#64748b;">Heat Risk Scale:</span>
  <span style="display:flex;align-items:center;gap:5px;">
    <span style="width:11px;height:11px;border-radius:50%;background:#22c55e;display:inline-block;"></span>Good (0–24)
  </span>
  <span style="display:flex;align-items:center;gap:5px;">
    <span style="width:11px;height:11px;border-radius:50%;background:#f97316;display:inline-block;"></span>Moderate (25–49)
  </span>
  <span style="display:flex;align-items:center;gap:5px;">
    <span style="width:11px;height:11px;border-radius:50%;background:#ef4444;display:inline-block;"></span>High (50+)
  </span>
</div>"""))

# Render map — static, never inside a fragment
st_folium(m, width='stretch', height=540, returned_objects=[])
