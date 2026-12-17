# -*- coding: utf-8 -*-
"""
App Streamlit — Enfriamiento de una botella de cerveza en el frigorífico
Ejecutar:  streamlit run app.py
Requiere enfriamiento_cerveza_v2.py en la misma carpeta.
"""

import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import enfriamiento_cerveza_v2 as mod

st.set_page_config(page_title="Enfriamiento de una cerveza", page_icon="🍺", layout="wide")

# --------------------------------------------------------------------------
# Botellas predefinidas (medidas exteriores; el hueco queda ~2.5 cm)
# --------------------------------------------------------------------------
PRESETS = {
    "Tercio 33 cl (long neck)": dict(H_tot=23.0, R_cuerpo=3.10, H_cuerpo=10.0, H_hombro=6.5, R_cuello=1.30, V=330),
    "Quinto 20 cl":             dict(H_tot=18.0, R_cuerpo=2.75, H_cuerpo=8.0,  H_hombro=5.0, R_cuello=1.25, V=200),
    "Botellín 25 cl":           dict(H_tot=19.5, R_cuerpo=2.90, H_cuerpo=9.0,  H_hombro=5.5, R_cuello=1.25, V=250),
    "Medio litro 50 cl":        dict(H_tot=25.0, R_cuerpo=3.50, H_cuerpo=12.3, H_hombro=6.5, R_cuello=1.35, V=500),
}
GEOM_KEYS = ["H_tot", "R_cuerpo", "H_cuerpo", "H_hombro", "R_cuello", "V"]


def aplicar_preset():
    for k, v in PRESETS[st.session_state.preset].items():
        st.session_state[k] = v


APARATOS = {"Frigorífico": 4.0, "Congelador": -18.0}


def aplicar_aparato():
    st.session_state.Tf = APARATOS[st.session_state.aparato]


if "H_tot" not in st.session_state:
    st.session_state.preset = list(PRESETS)[0]
    aplicar_preset()
    st.session_state.aparato = "Frigorífico"
    aplicar_aparato()

# --------------------------------------------------------------------------
# Barra lateral
# --------------------------------------------------------------------------
sb = st.sidebar
sb.header("Parámetros")
sb.radio("¿Dónde se mete?", list(APARATOS), key="aparato", on_change=aplicar_aparato,
         horizontal=True)
sb.selectbox("Botella", list(PRESETS), key="preset", on_change=aplicar_preset)

with sb.form("parametros"):
    st.subheader("Condiciones")
    c1, c2 = st.columns(2)
    T0 = c1.number_input("T inicial [°C]", -5.0, 60.0, 25.0, 0.5)
    Tf = c2.number_input("T del aparato [°C]", -30.0, 20.0, key="Tf", step=0.5)
    Tobj = c1.number_input("T objetivo [°C]", -20.0, 30.0, 6.0, 0.5,
                           help="Temperatura media de la cerveza que se quiere alcanzar.")
    Tcong = c2.number_input("T congelación [°C]", -6.0, 0.0, -2.0, 0.1,
                            help="Punto de congelación de la cerveza: ≈ −2 °C para 4–6 % vol. "
                                 "Más alcohol o más extracto lo bajan. Solo se usa si el aparato "
                                 "está por debajo de este valor (congelador).")
    apoyo = st.radio("Apoyo de la botella", ["rejilla", "estante"], horizontal=True,
                     help="Rejilla: el fondo se enfría por convección y radiación. "
                          "Estante: contacto con la balda con un coeficiente equivalente.")
    h_cont = st.number_input("h de contacto con la balda [W/m²K]", 1.0, 500.0, 15.0, 1.0,
                             help="Solo se usa con apoyo en estante.")

    st.subheader("Convección interna")
    factor_k = st.slider("factor_k (cerveza)", 1.0, 50.0, 1.0, 0.5,
                         help="Multiplica la conductividad de la cerveza para representar "
                              "la convección natural interna. 1 = conducción pura.")
    factor_aire = st.slider("factor_aire (cámara)", 1.0, 10.0, 1.0, 0.5,
                            help="Multiplica la conductividad del aire de la cámara de cabeza.")

    with st.expander("Geometría de la botella"):
        c1, c2 = st.columns(2)
        c1.number_input("Altura total [cm]", 8.0, 40.0, key="H_tot", step=0.5)
        c2.number_input("Volumen [ml]", 50, 1500, key="V", step=10)
        c1.number_input("Radio cuerpo [cm]", 1.5, 6.0, key="R_cuerpo", step=0.05)
        c2.number_input("Radio cuello [cm]", 0.6, 3.0, key="R_cuello", step=0.05)
        c1.number_input("Altura cuerpo [cm]", 2.0, 35.0, key="H_cuerpo", step=0.5)
        c2.number_input("Altura hombro [cm]", 0.5, 15.0, key="H_hombro", step=0.5)
        e_v = c1.number_input("Espesor vidrio [mm]", 1.0, 8.0, 3.0, 0.5)
        e_f = c2.number_input("Espesor fondo [mm]", 1.0, 10.0, 4.0, 0.5)

    with st.expander("Propiedades"):
        c1, c2 = st.columns(2)
        k_l = c1.number_input("k cerveza [W/mK]", 0.3, 1.0, 0.56, 0.01)
        c_l = c2.number_input("c cerveza [J/kgK]", 3000.0, 4500.0, 4100.0, 10.0)
        k_v = c1.number_input("k vidrio [W/mK]", 0.5, 2.0, 1.0, 0.05)
        emis = c2.number_input("Emisividad vidrio", 0.0, 1.0, 0.92, 0.01)

    with st.expander("Numéricos"):
        dr = st.select_slider("Δr [mm]", [0.5, 1.0, 1.5, 2.0], value=1.0)
        dz = st.select_slider("Δz [mm]", [1.0, 2.0, 3.0, 4.0], value=2.0)
        dt = st.select_slider("Δt [s]", [5, 10, 20, 30, 60], value=10)
        t_max_h = st.slider("Tiempo máximo [h]", 1, 24, 10)

    st.form_submit_button("Calcular", type="primary", width="stretch")

# --------------------------------------------------------------------------
# Construcción de parámetros y validación
# --------------------------------------------------------------------------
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

st.title("🍺 ¿Cuánto tarda en enfriarse una cerveza?")
st.caption("Modelo axisimétrico (r, z) por volúmenes finitos: conducción en cerveza, vidrio y "
           "cámara de aire; convección natural y radiación en la superficie exterior. "
           "En el congelador calcula también cuándo empieza a congelarse.")
congelador = Tf < Tcong

errores = []
if Tobj <= Tf:
    errores.append("La temperatura objetivo debe ser mayor que la del frigorífico.")
if Tobj >= T0:
    errores.append("La temperatura objetivo debe ser menor que la inicial.")
if congelador and Tobj <= Tcong:
    errores.append("En el congelador la temperatura objetivo debe estar por encima del punto "
                   "de congelación.")
if p["R_cuello"] >= p["R_cuerpo"]:
    errores.append("El radio del cuello debe ser menor que el del cuerpo.")
if p["e_vidrio"] >= p["R_cuello"] - 0.002:
    errores.append("El vidrio es demasiado grueso para ese cuello.")
if p["H_cuerpo"] + p["H_hombro"] >= p["H_tot"] - 0.01:
    errores.append("Cuerpo + hombro deben dejar al menos 1 cm de cuello.")
if not errores:
    try:
        z_fill, V_cap = mod.nivel_llenado(p)
        if p["H_tot"] - z_fill < 0.005:
            errores.append("El nivel queda a menos de 5 mm de la boca: aumenta el tamaño de la botella.")
    except ValueError:
        errores.append("La botella no tiene capacidad para ese volumen.")
if errores:
    for e in errores:
        st.error(e)
    st.stop()


# --------------------------------------------------------------------------
# Cálculo (con caché)
# --------------------------------------------------------------------------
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


with st.spinner("Resolviendo el transitorio…"):
    geo, hist, fotos, E, cong, tl, Tl = calcular(tuple(sorted(p.items())))

t_med = mod.tiempo_hasta(hist["t"], hist["T_media"], Tobj)
t_max = mod.tiempo_hasta(hist["t"], hist["T_max"], Tobj)
t_lum = mod.tiempo_hasta(tl, Tl, Tobj)

# --------------------------------------------------------------------------
# Resultados principales
# --------------------------------------------------------------------------
t_cong_lum = mod.tiempo_hasta(tl, Tl, Tcong) if congelador else np.nan
corte = "se congela antes" if congelador and cong else "no se alcanza"
fmt = lambda s: corte if np.isnan(s) else mod.hms(s)

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"Media de la cerveza → {Tobj:g} °C", fmt(t_med))
m2.metric("Punto más caliente", fmt(t_max))
m3.metric("Modelo concentrado (mezcla perfecta)", mod.hms(t_lum),
          help="Temperatura uniforme en la cerveza: límite rápido si la convección "
               "interna mezclase perfectamente el líquido.")
m4.metric("Potencia inicial extraída", f"{hist['Q'][1]:.1f} W")
if congelador:
    st.subheader(f"❄️ Inicio de la congelación ({Tcong:g} °C)")
    c1, c2, c3 = st.columns(3)
    if cong:
        c1.metric("Primer punto a T congelación (conducción pura)", mod.hms(cong["t"]),
                  help="Límite inferior: sin convección interna el líquido junto al vidrio "
                       "no se mezcla y llega antes al punto de congelación.")
        c2.metric("Dónde empieza", cong["zona"].capitalize())
        c2.caption(f"Media de la cerveza en ese momento: {cong['T_media']:.1f} °C")
    else:
        c1.metric("Primer punto a T congelación (conducción pura)", "no se alcanza")
    c3.metric("Toda la cerveza a T congelación (mezcla perfecta)", mod.hms(t_cong_lum),
              help="Límite superior: modelo concentrado (temperatura uniforme).")
    st.info(
        "**Cómo leer estos dos tiempos.** La convección natural interna mezcla la cerveza "
        "mientras está por encima de 4 °C (el agua fría es más densa y baja). Por debajo de 4 °C "
        "el agua se dilata al enfriarse, de modo que la más fría sube y se acumula en el cuello, "
        "que es donde suele aparecer el primer hielo. El inicio real queda entre los dos valores; "
        "sube `factor_k` para acercarte al caso con mezcla. Además, la cerveza puede subenfriarse "
        "varios grados sin nuclear hielo, así que el tiempo calculado es el momento en que *puede* "
        "empezar a congelarse."
    )
elif np.isnan(t_med):
    st.warning("No se alcanza la temperatura objetivo en el tiempo simulado. "
               "Aumenta el tiempo máximo en «Numéricos».")


def fig_curvas():
    th = hist["t"] / 3600
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3, 1.2]))
    a1.plot(th, hist["T_media"], lw=2.2, label="Media de la cerveza")
    a1.plot(th, hist["T_max"], lw=1.3, label="Punto más caliente")
    if congelador:
        a1.plot(th, hist["T_min"], lw=1.3, color="tab:cyan", label="Punto más frío de la cerveza")
    a1.plot(th, hist["T_centro"], lw=1.3, ls="--", label="Eje, media altura del cuerpo")
    a1.plot(th, hist["T_aire"], lw=1.1, label="Aire de la cámara")
    a1.plot(th, hist["T_sup"], lw=1.1, ls=":", label="Superficie exterior")
    a1.plot(tl / 3600, Tl, lw=1.5, color="0.35", ls="-.", label="Modelo concentrado")
    a1.axhline(Tobj, color="0.5", lw=0.8)
    if not np.isnan(t_med):
        a1.axvline(t_med / 3600, color="0.5", lw=0.8, ls="--")
    if congelador:
        a1.axhline(Tcong, color="tab:blue", lw=1.0, ls="--")
        a1.text(0.99, Tcong, f" congelación {Tcong:g} °C", color="tab:blue", fontsize=8.5,
                va="bottom", ha="right", transform=a1.get_yaxis_transform())
        if cong:
            a1.plot(cong["t"] / 3600, Tcong, "*", ms=13, color="tab:blue")
        if not np.isnan(t_cong_lum):
            a1.plot(t_cong_lum / 3600, Tcong, "*", ms=13, color="0.35")
    a1.set_ylabel("T [°C]"); a1.grid(alpha=0.25); a1.legend(frameon=False, fontsize=8.5)
    a2.plot(th, hist["h_conv"], label="convección")
    a2.plot(th, hist["h_rad"], label="radiación")
    a2.plot(th, hist["h_conv"] + hist["h_rad"], "k", lw=1.4, label="total")
    a2.set_ylabel("h [W/m²K]"); a2.set_xlabel("Tiempo [h]")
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
    a1.set_title("Perfil radial a media altura del cuerpo", fontsize=10); a1.grid(alpha=0.25)

    a2 = fig.add_subplot(gs[1, 1])
    a2.plot(zc * 100, Tg[:, 0], "-")
    a2.axvline(geo["z_fill"] * 100, color="0.6", lw=0.8, ls="--")
    a2.set_xlabel("z [cm]"); a2.set_ylabel("T [°C]")
    a2.set_title("Perfil en el eje (r = 0)", fontsize=10); a2.grid(alpha=0.25)
    return fig


tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Evolución", "Campo de temperaturas", "Geometría y balance", "Datos", "Modelo"])

with tab1:
    f = fig_curvas(); st.pyplot(f); plt.close(f)

with tab2:
    ver_cong = congelador and cong is not None and st.toggle(
        "Ver el instante en que empieza la congelación", value=True)
    if ver_cong:
        f = fig_campo(cong["campo"], f"t = {cong['t']/60:.0f} min — inicio de congelación",
                      marca=(cong["r"], cong["z"]))
        st.caption(f"La línea azul es la isoterma de {Tcong:g} °C y la estrella marca el "
                   f"primer punto de la cerveza que la alcanza ({cong['zona']}).")
    else:
        tiempos = sorted(fotos)
        tsel = st.select_slider("Instante [min]", options=tiempos,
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
        st.markdown("**Geometría**")
        st.table(pd.DataFrame({
            "Valor": [f"{geo['V_cap']*1e6:.0f} ml", f"{geo['z_fill']*100:.1f} cm",
                      f"{(p['H_tot']-geo['z_fill'])*100:.1f} cm",
                      f"{geo['V_liq']*1e6:.1f} ml", f"{geo['V_aire']*1e6:.1f} ml",
                      f"{geo['m_vidrio']*1000:.0f} g",
                      f"{geo['A_lat']*1e4:.0f} cm²", f"{geo['A_fondo']*1e4:.0f} cm²",
                      f"{geo['N']}"]},
            index=["Capacidad interior", "Nivel de llenado", "Hueco bajo la boca",
                   "Cerveza (malla)", "Cámara de aire (malla)", "Masa de vidrio",
                   "Área exterior lateral + boca", "Área del fondo", "Celdas activas"]))
        st.markdown("**Calor extraído por zonas**")
        Et = E.sum()
        df_E = pd.DataFrame({"Zona": ["Fondo", "Cuerpo", "Hombro + cuello + chapa"],
                             "Fracción [%]": np.round(100 * E / Et, 1),
                             "Energía [kJ]": np.round(E / 1000, 1)}).set_index("Zona")
        st.table(df_E)

with tab4:
    paso = max(1, int(60 / p["dt"]))
    df = pd.DataFrame({
        "t [min]": hist["t"][::paso] / 60,
        "T media [°C]": hist["T_media"][::paso],
        "T máx [°C]": hist["T_max"][::paso],
        "T mín [°C]": hist["T_min"][::paso],
        "T eje [°C]": hist["T_centro"][::paso],
        "T aire cámara [°C]": hist["T_aire"][::paso],
        "T superficie [°C]": hist["T_sup"][::paso],
        "h conv [W/m²K]": hist["h_conv"][::paso],
        "h rad [W/m²K]": hist["h_rad"][::paso],
        "Q [W]": hist["Q"][::paso],
        "T concentrado [°C]": np.interp(hist["t"][::paso], tl, Tl),
    }).round(3)
    st.dataframe(df, hide_index=True, width="stretch", height=420)
    st.download_button("Descargar CSV", df.to_csv(index=False, sep=";", decimal=",").encode("utf-8"),
                       "enfriamiento_cerveza.csv", "text/csv")

with tab5:
    st.markdown("**Ecuación de gobierno** (cerveza, vidrio y aire de la cámara):")
    st.latex(r"\rho c\,\frac{\partial T}{\partial t}=\frac{1}{r}\frac{\partial}{\partial r}"
             r"\left(k\,r\,\frac{\partial T}{\partial r}\right)+\frac{\partial}{\partial z}"
             r"\left(k\,\frac{\partial T}{\partial z}\right)")
    st.markdown("**Contorno exterior** (lateral, hombro, cuello y chapa):")
    st.latex(r"-k\frac{\partial T}{\partial n}=\left(h_{conv}+h_{rad}\right)\left(T_s-T_\infty\right),"
             r"\qquad h_{rad}=\varepsilon\sigma\left(T_s^2+T_\infty^2\right)\left(T_s+T_\infty\right)")
    st.latex(r"\overline{Nu}_H=\left\{0.825+\frac{0.387\,Ra_H^{1/6}}"
             r"{\left[1+(0.492/Pr)^{9/16}\right]^{8/27}}\right\}^2\quad\text{(Churchill–Chu)}")
    st.markdown("""
- **Fondo:** sobre rejilla, superficie fría mirando hacia abajo, $Nu = 0.54\\,Ra_L^{1/4}$ con $L=D/4$,
  más radiación. Sobre una balda, coeficiente de contacto equivalente.
- **Discretización:** volúmenes finitos en una malla r-z sobre la que se dibuja la botella.
  La resistencia radial es la logarítmica exacta y el área escalonada del hombro se corrige al
  área real. La integración es Euler implícito; $h$ se actualiza cada minuto.
- **Simplificaciones:** la cerveza se trata como agua y el aire del frigorífico está a
  temperatura constante. En el líquido y en la cámara solo hay conducción; `factor_k` y
  `factor_aire` permiten usar conductividades efectivas para la convección interna.
- **Congelador:** si el aparato está por debajo de la temperatura de congelación, la
  simulación se detiene cuando el primer punto de la cerveza la alcanza (inicio de la
  congelación). No se modela el cambio de fase ni el subenfriamiento.
- **Interpretación:** con `factor_k = 1` sale el límite lento (conducción pura). El modelo
  concentrado da el límite rápido (mezcla perfecta). El tiempo real queda entre los dos.
""")
