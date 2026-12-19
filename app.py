# -*- coding: utf-8 -*-
"""
App Streamlit — Enfriamiento de una botella de cerveza (frigorífico y congelador)
Streamlit app — Cooling of a beer bottle (fridge and freezer)

Bilingüe / Bilingual: español · English
Ejecutar / Run:  streamlit run app.py
Requiere / Requires enfriamiento_cerveza_v2.py en la misma carpeta / in the same folder.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import enfriamiento_cerveza_v2 as mod

# ==========================================================================
# Textos / Texts
# ==========================================================================
TXT = {
"es": {
    "page_title": "Enfriamiento de una cerveza",
    "lang_label": "Idioma / Language",
    "params": "Parámetros",
    "where": "¿Dónde se mete?",
    "aparatos": {"frigo": "Frigorífico", "cong": "Congelador"},
    "bottle": "Botella",
    "presets": {"t33": "Tercio 33 cl (long neck)", "q20": "Quinto 20 cl",
                "b25": "Botellín 25 cl", "m50": "Medio litro 50 cl"},
    "conditions": "Condiciones",
    "T0": "T inicial [°C]",
    "Tf": "T del aparato [°C]",
    "Tobj": "T objetivo [°C]",
    "Tobj_help": "Temperatura media de la cerveza que se quiere alcanzar.",
    "Tcong": "T congelación [°C]",
    "Tcong_help": ("Punto de congelación de la cerveza: ≈ −2 °C para 4–6 % vol. Más alcohol o "
                   "más extracto lo bajan. Solo se usa si el aparato está por debajo de este "
                   "valor (congelador)."),
    "support": "Apoyo de la botella",
    "supports": {"rejilla": "rejilla", "estante": "balda"},
    "support_help": ("Rejilla: el fondo se enfría por convección y radiación. "
                     "Balda: contacto con la balda con un coeficiente equivalente."),
    "h_cont": "h de contacto con la balda [W/m²K]",
    "h_cont_help": "Solo se usa con apoyo en balda.",
    "int_conv": "Convección interna",
    "fk": "factor_k (cerveza)",
    "fk_help": ("Multiplica la conductividad de la cerveza para representar la convección "
                "natural interna. 1 = conducción pura."),
    "fa": "factor_aire (cámara)",
    "fa_help": "Multiplica la conductividad del aire de la cámara de cabeza.",
    "geometry": "Geometría de la botella",
    "H_tot": "Altura total [cm]", "V": "Volumen [ml]",
    "R_cuerpo": "Radio cuerpo [cm]", "R_cuello": "Radio cuello [cm]",
    "H_cuerpo": "Altura cuerpo [cm]", "H_hombro": "Altura hombro [cm]",
    "e_v": "Espesor vidrio [mm]", "e_f": "Espesor fondo [mm]",
    "properties": "Propiedades",
    "k_l": "k cerveza [W/mK]", "c_l": "c cerveza [J/kgK]",
    "k_v": "k vidrio [W/mK]", "emis": "Emisividad vidrio",
    "numerics": "Numéricos",
    "tmax": "Tiempo máximo [h]",
    "calc": "Calcular",
    "title": "🍺 ¿Cuánto tarda en enfriarse una cerveza?",
    "caption": ("Modelo axisimétrico (r, z) por volúmenes finitos: conducción en cerveza, vidrio y "
                "cámara de aire; convección natural y radiación en la superficie exterior. "
                "En el congelador calcula también cuándo empieza a congelarse."),
    "err_tobj_tf": "La temperatura objetivo debe ser mayor que la del aparato.",
    "err_tobj_t0": "La temperatura objetivo debe ser menor que la inicial.",
    "err_tobj_cong": ("En el congelador la temperatura objetivo debe estar por encima del punto "
                      "de congelación."),
    "err_neck": "El radio del cuello debe ser menor que el del cuerpo.",
    "err_glass": "El vidrio es demasiado grueso para ese cuello.",
    "err_heights": "Cuerpo + hombro deben dejar al menos 1 cm de cuello.",
    "err_level": "El nivel queda a menos de 5 mm de la boca: aumenta el tamaño de la botella.",
    "err_cap": "La botella no tiene capacidad para ese volumen.",
    "spinner": "Resolviendo el transitorio…",
    "not_reached": "no se alcanza",
    "freezes_first": "se congela antes",
    "m_mean": "Media de la cerveza → {T:g} °C",
    "m_max": "Punto más caliente",
    "m_lum": "Modelo concentrado (mezcla perfecta)",
    "m_lum_help": ("Temperatura uniforme en la cerveza: límite rápido si la convección interna "
                   "mezclase perfectamente el líquido."),
    "m_Q": "Potencia inicial extraída",
    "freeze_head": "❄️ Inicio de la congelación ({T:g} °C)",
    "first_point": "Primer punto a T congelación (conducción pura)",
    "first_point_help": ("Límite inferior: sin convección interna el líquido junto al vidrio no "
                         "se mezcla y llega antes al punto de congelación."),
    "where_starts": "Dónde empieza",
    "mean_then": "Media de la cerveza en ese momento: {T:.1f} °C",
    "all_beer": "Toda la cerveza a T congelación (mezcla perfecta)",
    "all_beer_help": "Límite superior: modelo concentrado (temperatura uniforme).",
    "freeze_info": (
        "**Cómo leer estos dos tiempos.** La convección natural interna mezcla la cerveza "
        "mientras está por encima de 4 °C (el agua fría es más densa y baja). Por debajo de 4 °C "
        "el agua se dilata al enfriarse, de modo que la más fría sube y se acumula en el cuello, "
        "que es donde suele aparecer el primer hielo. El inicio real queda entre los dos valores; "
        "sube `factor_k` para acercarte al caso con mezcla. Además, la cerveza puede subenfriarse "
        "varios grados sin nuclear hielo, así que el tiempo calculado es el momento en que *puede* "
        "empezar a congelarse."),
    "warn_tmax": ("No se alcanza la temperatura objetivo en el tiempo simulado. "
                  "Aumenta el tiempo máximo en «Numéricos»."),
    "zonas": {"cuello": "cuello", "hombro": "hombro", "esquina del fondo": "esquina del fondo",
              "fondo": "fondo", "pared lateral del cuerpo": "pared lateral del cuerpo"},
    # gráficas
    "l_mean": "Media de la cerveza", "l_max": "Punto más caliente",
    "l_min": "Punto más frío de la cerveza", "l_axis": "Eje, media altura del cuerpo",
    "l_air": "Aire de la cámara", "l_surf": "Superficie exterior",
    "l_lum": "Modelo concentrado", "l_freeze": " congelación {T:g} °C",
    "l_conv": "convección", "l_rad": "radiación", "l_tot": "total",
    "time_h": "Tiempo [h]",
    "prof_r": "Perfil radial a media altura del cuerpo",
    "prof_z": "Perfil en el eje (r = 0)",
    # pestañas
    "tabs": ["Evolución", "Campo de temperaturas", "Geometría y balance", "Datos", "Modelo"],
    "toggle_freeze": "Ver el instante en que empieza la congelación",
    "freeze_title": "t = {t:.0f} min — inicio de congelación",
    "freeze_caption": ("La línea azul es la isoterma de {T:g} °C y la estrella marca el primer "
                       "punto de la cerveza que la alcanza ({zona})."),
    "instant": "Instante [min]",
    "geo_head": "**Geometría**", "value": "Valor",
    "geo_rows": ["Capacidad interior", "Nivel de llenado", "Hueco bajo la boca",
                 "Cerveza (malla)", "Cámara de aire (malla)", "Masa de vidrio",
                 "Área exterior lateral + boca", "Área del fondo", "Celdas activas"],
    "heat_head": "**Calor extraído por zonas**",
    "zone": "Zona", "fraction": "Fracción [%]", "energy": "Energía [kJ]",
    "heat_zones": ["Fondo", "Cuerpo", "Hombro + cuello + chapa"],
    "cols": ["t [min]", "T media [°C]", "T máx [°C]", "T mín [°C]", "T eje [°C]",
             "T aire cámara [°C]", "T superficie [°C]", "h conv [W/m²K]", "h rad [W/m²K]",
             "Q [W]", "T concentrado [°C]"],
    "download": "Descargar CSV",
    "csv_name": "enfriamiento_cerveza.csv",
    "csv_sep": ";", "csv_dec": ",",
    "eq_gov": "**Ecuación de gobierno** (cerveza, vidrio y aire de la cámara):",
    "eq_bc": "**Contorno exterior** (lateral, hombro, cuello y chapa):",
    "model_md": """
- **Fondo:** sobre rejilla, superficie fría mirando hacia abajo, $Nu = 0.54\\,Ra_L^{1/4}$ con $L=D/4$,
  más radiación. Sobre una balda, coeficiente de contacto equivalente.
- **Discretización:** volúmenes finitos en una malla r-z sobre la que se dibuja la botella.
  La resistencia radial es la logarítmica exacta y el área escalonada del hombro se corrige al
  área real. La integración es Euler implícito; $h$ se actualiza cada minuto.
- **Simplificaciones:** la cerveza se trata como agua y el aire del aparato está a
  temperatura constante. En el líquido y en la cámara solo hay conducción; `factor_k` y
  `factor_aire` permiten usar conductividades efectivas para la convección interna.
- **Congelador:** si el aparato está por debajo de la temperatura de congelación, la
  simulación se detiene cuando el primer punto de la cerveza la alcanza (inicio de la
  congelación). No se modela el cambio de fase ni el subenfriamiento.
- **Interpretación:** con `factor_k = 1` sale el límite lento (conducción pura). El modelo
  concentrado da el límite rápido (mezcla perfecta). El tiempo real queda entre los dos.
""",
},
"en": {
    "page_title": "Beer cooling",
    "lang_label": "Idioma / Language",
    "params": "Parameters",
    "where": "Where does it go?",
    "aparatos": {"frigo": "Fridge", "cong": "Freezer"},
    "bottle": "Bottle",
    "presets": {"t33": "33 cl long neck (tercio)", "q20": "20 cl (quinto)",
                "b25": "25 cl (botellín)", "m50": "50 cl (half litre)"},
    "conditions": "Conditions",
    "T0": "Initial T [°C]",
    "Tf": "Appliance T [°C]",
    "Tobj": "Target T [°C]",
    "Tobj_help": "Mean beer temperature to be reached.",
    "Tcong": "Freezing T [°C]",
    "Tcong_help": ("Freezing point of the beer: ≈ −2 °C for 4–6 % ABV. More alcohol or more "
                   "extract lowers it. Only used when the appliance is below this value "
                   "(freezer)."),
    "support": "Bottle support",
    "supports": {"rejilla": "wire rack", "estante": "shelf"},
    "support_help": ("Wire rack: the bottom is cooled by convection and radiation. "
                     "Shelf: contact with the shelf through an equivalent coefficient."),
    "h_cont": "Shelf contact h [W/m²K]",
    "h_cont_help": "Only used when the bottle stands on a shelf.",
    "int_conv": "Internal convection",
    "fk": "factor_k (beer)",
    "fk_help": ("Multiplies the beer conductivity to represent internal natural convection. "
                "1 = pure conduction."),
    "fa": "factor_aire (headspace)",
    "fa_help": "Multiplies the conductivity of the headspace air.",
    "geometry": "Bottle geometry",
    "H_tot": "Total height [cm]", "V": "Volume [ml]",
    "R_cuerpo": "Body radius [cm]", "R_cuello": "Neck radius [cm]",
    "H_cuerpo": "Body height [cm]", "H_hombro": "Shoulder height [cm]",
    "e_v": "Glass thickness [mm]", "e_f": "Bottom thickness [mm]",
    "properties": "Properties",
    "k_l": "Beer k [W/mK]", "c_l": "Beer c [J/kgK]",
    "k_v": "Glass k [W/mK]", "emis": "Glass emissivity",
    "numerics": "Numerical",
    "tmax": "Maximum time [h]",
    "calc": "Calculate",
    "title": "🍺 How long does a beer take to cool down?",
    "caption": ("Axisymmetric (r, z) finite-volume model: conduction in the beer, glass and "
                "headspace air; natural convection and radiation at the outer surface. "
                "In the freezer it also computes when the beer starts to freeze."),
    "err_tobj_tf": "The target temperature must be higher than the appliance temperature.",
    "err_tobj_t0": "The target temperature must be lower than the initial temperature.",
    "err_tobj_cong": "In the freezer the target temperature must be above the freezing point.",
    "err_neck": "The neck radius must be smaller than the body radius.",
    "err_glass": "The glass is too thick for that neck.",
    "err_heights": "Body + shoulder must leave at least 1 cm of neck.",
    "err_level": "The fill level is less than 5 mm below the mouth: make the bottle larger.",
    "err_cap": "The bottle cannot hold that volume.",
    "spinner": "Solving the transient…",
    "not_reached": "not reached",
    "freezes_first": "freezes first",
    "m_mean": "Mean beer T → {T:g} °C",
    "m_max": "Warmest point",
    "m_lum": "Lumped model (perfect mixing)",
    "m_lum_help": ("Uniform beer temperature: fast limit if internal convection mixed the "
                   "liquid perfectly."),
    "m_Q": "Initial heat extraction",
    "freeze_head": "❄️ Onset of freezing ({T:g} °C)",
    "first_point": "First point at freezing T (pure conduction)",
    "first_point_help": ("Lower bound: without internal convection the liquid next to the glass "
                         "does not mix and reaches the freezing point earlier."),
    "where_starts": "Where it starts",
    "mean_then": "Mean beer temperature at that moment: {T:.1f} °C",
    "all_beer": "All the beer at freezing T (perfect mixing)",
    "all_beer_help": "Upper bound: lumped model (uniform temperature).",
    "freeze_info": (
        "**How to read these two times.** Internal natural convection mixes the beer while it "
        "is above 4 °C (cold water is denser and sinks). Below 4 °C water expands as it cools, "
        "so the coldest water rises and collects in the neck, which is where the first ice "
        "usually appears. The real onset lies between the two values; increase `factor_k` to "
        "approach the mixed case. The beer can also supercool several degrees without "
        "nucleating ice, so the computed time is the moment at which it *can* start to freeze."),
    "warn_tmax": ("The target temperature is not reached within the simulated time. "
                  "Increase the maximum time under «Numerical»."),
    "zonas": {"cuello": "neck", "hombro": "shoulder", "esquina del fondo": "bottom corner",
              "fondo": "bottom", "pared lateral del cuerpo": "body side wall"},
    "l_mean": "Mean beer temperature", "l_max": "Warmest point",
    "l_min": "Coldest point of the beer", "l_axis": "Axis, body mid-height",
    "l_air": "Headspace air", "l_surf": "Outer surface",
    "l_lum": "Lumped model", "l_freeze": " freezing {T:g} °C",
    "l_conv": "convection", "l_rad": "radiation", "l_tot": "total",
    "time_h": "Time [h]",
    "prof_r": "Radial profile at body mid-height",
    "prof_z": "Profile along the axis (r = 0)",
    "tabs": ["Evolution", "Temperature field", "Geometry and heat balance", "Data", "Model"],
    "toggle_freeze": "Show the moment freezing starts",
    "freeze_title": "t = {t:.0f} min — onset of freezing",
    "freeze_caption": ("The blue line is the {T:g} °C isotherm and the star marks the first "
                       "point of the beer to reach it ({zona})."),
    "instant": "Time [min]",
    "geo_head": "**Geometry**", "value": "Value",
    "geo_rows": ["Inner capacity", "Fill level", "Gap below the mouth",
                 "Beer (mesh)", "Headspace air (mesh)", "Glass mass",
                 "Outer side area + mouth", "Bottom area", "Active cells"],
    "heat_head": "**Heat extracted by zone**",
    "zone": "Zone", "fraction": "Fraction [%]", "energy": "Energy [kJ]",
    "heat_zones": ["Bottom", "Body", "Shoulder + neck + cap"],
    "cols": ["t [min]", "Mean T [°C]", "Max T [°C]", "Min T [°C]", "Axis T [°C]",
             "Headspace air T [°C]", "Surface T [°C]", "h conv [W/m²K]", "h rad [W/m²K]",
             "Q [W]", "Lumped T [°C]"],
    "download": "Download CSV",
    "csv_name": "beer_cooling.csv",
    "csv_sep": ",", "csv_dec": ".",
    "eq_gov": "**Governing equation** (beer, glass and headspace air):",
    "eq_bc": "**Outer boundary** (side, shoulder, neck and cap):",
    "model_md": """
- **Bottom:** on a wire rack, cold surface facing down, $Nu = 0.54\\,Ra_L^{1/4}$ with $L=D/4$,
  plus radiation. On a shelf, an equivalent contact coefficient.
- **Discretisation:** finite volumes on an r-z mesh onto which the bottle is mapped. The radial
  resistance is the exact logarithmic one and the stair-stepped shoulder area is corrected to
  the true area. Time integration is implicit Euler; $h$ is updated every minute.
- **Simplifications:** the beer is treated as water and the appliance air is at constant
  temperature. Only conduction is solved in the liquid and the headspace; `factor_k` and
  `factor_aire` allow effective conductivities to represent internal convection.
- **Freezer:** if the appliance is below the freezing temperature, the simulation stops when
  the first point of the beer reaches it (onset of freezing). Phase change and supercooling
  are not modelled.
- **Interpretation:** `factor_k = 1` gives the slow limit (pure conduction). The lumped model
  gives the fast limit (perfect mixing). The real time lies between the two.
""",
},
}

LANGS = {"es": "Español", "en": "English"}
lang = st.session_state.get("lang", "es")
if lang not in TXT:
    lang = "es"
L = TXT[lang]

st.set_page_config(page_title=L["page_title"], page_icon="🍺", layout="wide")

# ==========================================================================
# Botellas predefinidas y aparatos / Presets and appliances
# ==========================================================================
PRESETS = {
    "t33": dict(H_tot=23.0, R_cuerpo=3.10, H_cuerpo=10.0, H_hombro=6.5, R_cuello=1.30, V=330),
    "q20": dict(H_tot=18.0, R_cuerpo=2.75, H_cuerpo=8.0,  H_hombro=5.0, R_cuello=1.25, V=200),
    "b25": dict(H_tot=19.5, R_cuerpo=2.90, H_cuerpo=9.0,  H_hombro=5.5, R_cuello=1.25, V=250),
    "m50": dict(H_tot=25.0, R_cuerpo=3.50, H_cuerpo=12.3, H_hombro=6.5, R_cuello=1.35, V=500),
}
APARATOS = {"frigo": 4.0, "cong": -18.0}


def aplicar_preset():
    for k, v in PRESETS.get(st.session_state.get("preset"), PRESETS["t33"]).items():
        st.session_state[k] = v


def aplicar_aparato():
    st.session_state.Tf = APARATOS.get(st.session_state.get("aparato"), APARATOS["frigo"])


# Saneado del estado de sesión: una sesión abierta con una versión anterior de la app
# puede conservar valores que ya no son opciones válidas (p. ej. nombres de botella antiguos).
# Session-state sanitising: a session opened with an older version may hold stale values.
ss0 = st.session_state
if ss0.get("lang") not in LANGS:
    ss0["lang"] = "es"
if ss0.get("preset") not in PRESETS or "H_tot" not in ss0:
    ss0["preset"] = "t33"
    aplicar_preset()
if ss0.get("aparato") not in APARATOS or "Tf" not in ss0:
    ss0["aparato"] = "frigo"
    aplicar_aparato()
if ss0.get("apoyo") not in (None, "rejilla", "estante"):
    ss0["apoyo"] = "rejilla"

# ==========================================================================
# Barra lateral / Sidebar
# ==========================================================================
sb = st.sidebar
sb.radio(L["lang_label"], list(LANGS), format_func=LANGS.get, key="lang", horizontal=True)
sb.header(L["params"])
sb.radio(L["where"], list(APARATOS), format_func=L["aparatos"].get, key="aparato",
         on_change=aplicar_aparato, horizontal=True)
sb.selectbox(L["bottle"], list(PRESETS), format_func=L["presets"].get, key="preset",
             on_change=aplicar_preset)

with sb.form("parametros"):
    st.subheader(L["conditions"])
    c1, c2 = st.columns(2)
    T0 = c1.number_input(L["T0"], -5.0, 60.0, 25.0, 0.5, key="T0")
    Tf = c2.number_input(L["Tf"], -30.0, 20.0, key="Tf", step=0.5)
    Tobj = c1.number_input(L["Tobj"], -20.0, 30.0, 6.0, 0.5, key="Tobj", help=L["Tobj_help"])
    Tcong = c2.number_input(L["Tcong"], -6.0, 0.0, -2.0, 0.1, key="Tcong", help=L["Tcong_help"])
    apoyo = st.radio(L["support"], ["rejilla", "estante"], format_func=L["supports"].get,
                     horizontal=True, key="apoyo", help=L["support_help"])
    h_cont = st.number_input(L["h_cont"], 1.0, 500.0, 15.0, 1.0, key="h_cont",
                             help=L["h_cont_help"])

    st.subheader(L["int_conv"])
    factor_k = st.slider(L["fk"], 1.0, 50.0, 1.0, 0.5, key="factor_k", help=L["fk_help"])
    factor_aire = st.slider(L["fa"], 1.0, 10.0, 1.0, 0.5, key="factor_aire", help=L["fa_help"])

    with st.expander(L["geometry"]):
        c1, c2 = st.columns(2)
        c1.number_input(L["H_tot"], 8.0, 40.0, key="H_tot", step=0.5)
        c2.number_input(L["V"], 50, 1500, key="V", step=10)
        c1.number_input(L["R_cuerpo"], 1.5, 6.0, key="R_cuerpo", step=0.05)
        c2.number_input(L["R_cuello"], 0.6, 3.0, key="R_cuello", step=0.05)
        c1.number_input(L["H_cuerpo"], 2.0, 35.0, key="H_cuerpo", step=0.5)
        c2.number_input(L["H_hombro"], 0.5, 15.0, key="H_hombro", step=0.5)
        e_v = c1.number_input(L["e_v"], 1.0, 8.0, 3.0, 0.5, key="e_v")
        e_f = c2.number_input(L["e_f"], 1.0, 10.0, 4.0, 0.5, key="e_f")

    with st.expander(L["properties"]):
        c1, c2 = st.columns(2)
        k_l = c1.number_input(L["k_l"], 0.3, 1.0, 0.56, 0.01, key="k_l")
        c_l = c2.number_input(L["c_l"], 3000.0, 4500.0, 4100.0, 10.0, key="c_l")
        k_v = c1.number_input(L["k_v"], 0.5, 2.0, 1.0, 0.05, key="k_v")
        emis = c2.number_input(L["emis"], 0.0, 1.0, 0.92, 0.01, key="emis")

    with st.expander(L["numerics"]):
        dr = st.select_slider("Δr [mm]", [0.5, 1.0, 1.5, 2.0], value=1.0, key="dr")
        dz = st.select_slider("Δz [mm]", [1.0, 2.0, 3.0, 4.0], value=2.0, key="dz")
        dt = st.select_slider("Δt [s]", [5, 10, 20, 30, 60], value=10, key="dt")
        t_max_h = st.slider(L["tmax"], 1, 24, 10, key="t_max_h")

    st.form_submit_button(L["calc"], type="primary", width="stretch")

# ==========================================================================
# Parámetros y validación / Parameters and validation
# ==========================================================================
ss = st.session_state
p = mod.parametros_por_defecto()
p.update(
    H_tot=ss.H_tot / 100, R_cuerpo=ss.R_cuerpo / 100, H_cuerpo=ss.H_cuerpo / 100,
    H_hombro=ss.H_hombro / 100, R_cuello=ss.R_cuello / 100, V_liq=ss.V * 1e-6,
    e_vidrio=e_v / 1000, e_fondo=e_f / 1000,
    k_l=k_l, c_l=c_l, k_v=k_v, emis=emis,
    T0=T0, T_frigo=Tf, T_obj=Tobj, T_cong=Tcong, apoyo=apoyo, h_contacto=h_cont,
    factor_k=factor_k, factor_aire=factor_aire,
    dr=dr / 1000, dz=dz / 1000, dt=float(dt), t_max=t_max_h * 3600.0,
)

st.title(L["title"])
st.caption(L["caption"])
congelador = Tf < Tcong

errores = []
if Tobj <= Tf:
    errores.append(L["err_tobj_tf"])
if Tobj >= T0:
    errores.append(L["err_tobj_t0"])
if congelador and Tobj <= Tcong:
    errores.append(L["err_tobj_cong"])
if p["R_cuello"] >= p["R_cuerpo"]:
    errores.append(L["err_neck"])
if p["e_vidrio"] >= p["R_cuello"] - 0.002:
    errores.append(L["err_glass"])
if p["H_cuerpo"] + p["H_hombro"] >= p["H_tot"] - 0.01:
    errores.append(L["err_heights"])
if not errores:
    try:
        z_fill, V_cap = mod.nivel_llenado(p)
        if p["H_tot"] - z_fill < 0.005:
            errores.append(L["err_level"])
    except ValueError:
        errores.append(L["err_cap"])
if errores:
    for e in errores:
        st.error(e)
    st.stop()


# ==========================================================================
# Cálculo (con caché) / Computation (cached)
# ==========================================================================
@st.cache_data(show_spinner=False, max_entries=20)
def calcular(params):
    p = dict(params)
    fotos_min = tuple(range(0, int(p["t_max"] / 60) + 1, 5))
    b, hist, fotos, E, cong = mod.simular(p, fotos_min=fotos_min)
    if p["T_frigo"] < p["T_cong"]:
        tl, Tl = mod.modelo_concentrado(p, b, p["t_max"], T_parada=p["T_cong"])
    else:
        tl, Tl = mod.modelo_concentrado(p, b, hist["t"][-1])
    geo = dict(rf=b.rf, zf=b.zf, zc=b.zc, rc=b.rc, z_fill=b.z_fill, V_cap=b.V_cap,
               N=b.N, A_lat=b.A_lat_real, A_fondo=b.A_fondo, f_area=b.f_area,
               V_liq=b.V[b.mat == mod.LIQ].sum(), V_aire=b.V[b.mat == mod.AIRE].sum(),
               m_vidrio=b.V[b.mat == mod.VIDRIO].sum() * p["rho_v"])
    return geo, hist, fotos, E, cong, tl, Tl


with st.spinner(L["spinner"]):
    geo, hist, fotos, E, cong, tl, Tl = calcular(tuple(sorted(p.items())))

t_med = mod.tiempo_hasta(hist["t"], hist["T_media"], Tobj)
t_max = mod.tiempo_hasta(hist["t"], hist["T_max"], Tobj)
t_lum = mod.tiempo_hasta(tl, Tl, Tobj)
t_cong_lum = mod.tiempo_hasta(tl, Tl, Tcong) if congelador else np.nan


def hms(s, si_nan=None):
    if s is None or np.isnan(s):
        return si_nan or L["not_reached"]
    if s < 3600:
        return f"{int(s // 60)} min"
    return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min"


zona_txt = L["zonas"].get(cong["zona"], cong["zona"]) if cong else ""
corte = L["freezes_first"] if congelador and cong else L["not_reached"]

# ==========================================================================
# Resultados principales / Main results
# ==========================================================================
m1, m2, m3, m4 = st.columns(4)
m1.metric(L["m_mean"].format(T=Tobj), hms(t_med, corte))
m2.metric(L["m_max"], hms(t_max, corte))
m3.metric(L["m_lum"], hms(t_lum), help=L["m_lum_help"])
m4.metric(L["m_Q"], f"{hist['Q'][1]:.1f} W")
if congelador:
    st.subheader(L["freeze_head"].format(T=Tcong))
    c1, c2, c3 = st.columns(3)
    if cong:
        c1.metric(L["first_point"], hms(cong["t"]), help=L["first_point_help"])
        c2.metric(L["where_starts"], zona_txt.capitalize())
        c2.caption(L["mean_then"].format(T=cong["T_media"]))
    else:
        c1.metric(L["first_point"], L["not_reached"])
    c3.metric(L["all_beer"], hms(t_cong_lum), help=L["all_beer_help"])
    st.info(L["freeze_info"])
elif np.isnan(t_med):
    st.warning(L["warn_tmax"])


def fig_curvas():
    th = hist["t"] / 3600
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3, 1.2]))
    a1.plot(th, hist["T_media"], lw=2.2, label=L["l_mean"])
    a1.plot(th, hist["T_max"], lw=1.3, label=L["l_max"])
    if congelador:
        a1.plot(th, hist["T_min"], lw=1.3, color="tab:cyan", label=L["l_min"])
    a1.plot(th, hist["T_centro"], lw=1.3, ls="--", label=L["l_axis"])
    a1.plot(th, hist["T_aire"], lw=1.1, label=L["l_air"])
    a1.plot(th, hist["T_sup"], lw=1.1, ls=":", label=L["l_surf"])
    a1.plot(tl / 3600, Tl, lw=1.5, color="0.35", ls="-.", label=L["l_lum"])
    a1.axhline(Tobj, color="0.5", lw=0.8)
    if not np.isnan(t_med):
        a1.axvline(t_med / 3600, color="0.5", lw=0.8, ls="--")
    if congelador:
        a1.axhline(Tcong, color="tab:blue", lw=1.0, ls="--")
        a1.text(0.01, Tcong, L["l_freeze"].format(T=Tcong), color="tab:blue", fontsize=8.5,
                va="bottom", ha="left", transform=a1.get_yaxis_transform())
        if cong:
            a1.plot(cong["t"] / 3600, Tcong, "*", ms=13, color="tab:blue")
        if not np.isnan(t_cong_lum):
            a1.plot(t_cong_lum / 3600, Tcong, "*", ms=13, color="0.35")
    a1.set_ylabel("T [°C]"); a1.grid(alpha=0.25); a1.legend(frameon=False, fontsize=8.5)
    a2.plot(th, hist["h_conv"], label=L["l_conv"])
    a2.plot(th, hist["h_rad"], label=L["l_rad"])
    a2.plot(th, hist["h_conv"] + hist["h_rad"], "k", lw=1.4, label=L["l_tot"])
    a2.set_ylabel("h [W/m²K]"); a2.set_xlabel(L["time_h"])
    a2.grid(alpha=0.25); a2.legend(frameon=False, fontsize=8.5, ncol=3)
    fig.tight_layout()
    return fig


def contorno_botella(ax):
    zz = np.linspace(0, p["H_tot"], 400)
    zi = np.linspace(p["e_fondo"], p["H_tot"], 400)
    for s in (-1, 1):
        ax.plot(s * mod.R_ext(zz, p) * 100, zz * 100, "k", lw=0.9)
        ax.plot(s * mod.R_int(zi, p) * 100, zi * 100, "k", lw=0.5)
    rfl = mod.R_int(geo["z_fill"], p) * 100
    ax.plot([-rfl, rfl], [geo["z_fill"] * 100] * 2, "k--", lw=0.8)


def fig_campo(Tg, titulo, marca=None):
    rf, zf, zc, rc = geo["rf"], geo["zf"], geo["zc"], geo["rc"]
    x = np.concatenate([-rf[::-1], rf[1:]]) * 100
    xc = 0.5 * (x[1:] + x[:-1])
    campo = np.ma.masked_invalid(np.hstack([Tg[:, ::-1], Tg]))

    fig = plt.figure(figsize=(9, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], hspace=0.45, wspace=0.3)
    ax = fig.add_subplot(gs[:, 0])
    pc = ax.pcolormesh(x, zf * 100, campo, cmap="coolwarm", vmin=Tf, vmax=T0, shading="flat")
    ax.contour(xc, zc * 100, campo, levels=np.arange(np.floor(Tf), T0 + 1, 1.5),
               colors="k", linewidths=0.35, alpha=0.55)
    contorno_botella(ax)
    j_c = np.argmin(abs(zc - 0.5 * (p["e_fondo"] + p["H_cuerpo"])))
    ax.axhline(zc[j_c] * 100, color="w", lw=0.8, ls=":")
    ax.set_aspect("equal"); ax.set_xlabel("r [cm]"); ax.set_ylabel("z [cm]")
    ax.set_title(titulo)
    if congelador:
        ax.contour(xc, zc * 100, campo, levels=[Tcong], colors="tab:blue", linewidths=1.4)
    if marca is not None:
        ax.plot([-marca[0] * 100, marca[0] * 100], [marca[1] * 100] * 2, "*",
                ms=12, color="yellow", mec="k")
    fig.colorbar(pc, ax=ax, label="T [°C]", shrink=0.8, pad=0.02)

    a1 = fig.add_subplot(gs[0, 1])
    a1.plot(rc * 100, Tg[j_c, :], "o-", ms=2.5)
    a1.axvline(p["R_cuerpo"] * 100 - p["e_vidrio"] * 100, color="0.6", lw=0.8, ls="--")
    a1.set_xlabel("r [cm]"); a1.set_ylabel("T [°C]")
    a1.set_title(L["prof_r"], fontsize=10); a1.grid(alpha=0.25)

    a2 = fig.add_subplot(gs[1, 1])
    a2.plot(zc * 100, Tg[:, 0], "-")
    a2.axvline(geo["z_fill"] * 100, color="0.6", lw=0.8, ls="--")
    a2.set_xlabel("z [cm]"); a2.set_ylabel("T [°C]")
    a2.set_title(L["prof_z"], fontsize=10); a2.grid(alpha=0.25)
    return fig


tab1, tab2, tab3, tab4, tab5 = st.tabs(L["tabs"])

with tab1:
    f = fig_curvas(); st.pyplot(f); plt.close(f)

with tab2:
    ver_cong = congelador and cong is not None and st.toggle(
        L["toggle_freeze"], value=True, key="ver_cong")
    if ver_cong:
        f = fig_campo(cong["campo"], L["freeze_title"].format(t=cong["t"] / 60),
                      marca=(cong["r"], cong["z"]))
        st.caption(L["freeze_caption"].format(T=Tcong, zona=zona_txt))
    else:
        tiempos = sorted(fotos)
        tsel = st.select_slider(L["instant"], options=tiempos,
                                value=min(tiempos, key=lambda x: abs(x - 60)))
        f = fig_campo(fotos[tsel], f"t = {tsel} min")
    st.pyplot(f); plt.close(f)

with tab3:
    c1, c2 = st.columns([1, 1.4])
    with c1:
        fig, ax = plt.subplots(figsize=(3.2, 6))
        zz = np.linspace(0, p["H_tot"], 400)
        zi = np.linspace(geo["z_fill"], p["H_tot"], 200)
        zl = np.linspace(p["e_fondo"], geo["z_fill"], 300)
        ax.fill_betweenx(zz * 100, -mod.R_ext(zz, p) * 100, mod.R_ext(zz, p) * 100,
                         color="#8fb996", alpha=0.6, lw=0)
        ax.fill_betweenx(zl * 100, -mod.R_int(zl, p) * 100, mod.R_int(zl, p) * 100,
                         color="#e8b64c", lw=0)
        ax.fill_betweenx(zi * 100, -mod.R_int(zi, p) * 100, mod.R_int(zi, p) * 100,
                         color="#f4f1e8", lw=0)
        contorno_botella(ax)
        ax.set_aspect("equal"); ax.set_xlabel("r [cm]"); ax.set_ylabel("z [cm]")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with c2:
        st.markdown(L["geo_head"])
        st.table(pd.DataFrame({
            L["value"]: [f"{geo['V_cap']*1e6:.0f} ml", f"{geo['z_fill']*100:.1f} cm",
                         f"{(p['H_tot']-geo['z_fill'])*100:.1f} cm",
                         f"{geo['V_liq']*1e6:.1f} ml", f"{geo['V_aire']*1e6:.1f} ml",
                         f"{geo['m_vidrio']*1000:.0f} g",
                         f"{geo['A_lat']*1e4:.0f} cm²", f"{geo['A_fondo']*1e4:.0f} cm²",
                         f"{geo['N']}"]},
            index=L["geo_rows"]))
        st.markdown(L["heat_head"])
        Et = E.sum()
        st.table(pd.DataFrame({L["zone"]: L["heat_zones"],
                               L["fraction"]: np.round(100 * E / Et, 1),
                               L["energy"]: np.round(E / 1000, 1)}).set_index(L["zone"]))

with tab4:
    paso = max(1, int(60 / p["dt"]))
    datos = [hist["t"][::paso] / 60, hist["T_media"][::paso], hist["T_max"][::paso],
             hist["T_min"][::paso], hist["T_centro"][::paso], hist["T_aire"][::paso],
             hist["T_sup"][::paso], hist["h_conv"][::paso], hist["h_rad"][::paso],
             hist["Q"][::paso], np.interp(hist["t"][::paso], tl, Tl)]
    df = pd.DataFrame(dict(zip(L["cols"], datos))).round(3)
    st.dataframe(df, hide_index=True, width="stretch", height=420)
    st.download_button(L["download"],
                       df.to_csv(index=False, sep=L["csv_sep"], decimal=L["csv_dec"]).encode("utf-8"),
                       L["csv_name"], "text/csv")

with tab5:
    st.markdown(L["eq_gov"])
    st.latex(r"\rho c\,\frac{\partial T}{\partial t}=\frac{1}{r}\frac{\partial}{\partial r}"
             r"\left(k\,r\,\frac{\partial T}{\partial r}\right)+\frac{\partial}{\partial z}"
             r"\left(k\,\frac{\partial T}{\partial z}\right)")
    st.markdown(L["eq_bc"])
    st.latex(r"-k\frac{\partial T}{\partial n}=\left(h_{conv}+h_{rad}\right)\left(T_s-T_\infty\right),"
             r"\qquad h_{rad}=\varepsilon\sigma\left(T_s^2+T_\infty^2\right)\left(T_s+T_\infty\right)")
    st.latex(r"\overline{Nu}_H=\left\{0.825+\frac{0.387\,Ra_H^{1/6}}"
             r"{\left[1+(0.492/Pr)^{9/16}\right]^{8/27}}\right\}^2\quad\text{(Churchill–Chu)}")
    st.markdown(L["model_md"])
