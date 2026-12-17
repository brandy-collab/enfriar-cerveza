#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enfriamiento de una botella de cerveza en un frigorífico — v2
=============================================================

Modelo axisimétrico (r, z) por volúmenes finitos, transitorio, implícito,
con la geometría real de la botella: cuerpo, hombro, cuello y cámara de
aire (espacio de cabeza) bajo la chapa.

Planteamiento
-------------
* Malla cartesiana en (r, z) que cubre la caja de la botella. Cada celda se
  clasifica según el perfil R_ext(z) en:
      exterior (inactiva) | vidrio | cerveza | aire (cámara de cabeza)
  Las fronteras inclinadas (hombro) quedan escalonadas.
* Conducción 2D axisimétrica en todos los materiales activos:
      rho*c * dT/dt = (1/r) d/dr( k r dT/dr ) + d/dz( k dT/dz )
  con resistencia radial logarítmica exacta entre centros de celda.
* Caras que dan al exterior:
    - lateral, hombro, cuello, boca y chapa: convección natural
      (Churchill-Chu sobre la altura total de la botella) + radiación.
      El área escalonada se corrige para que coincida con el área real
      de la superficie de revolución.
    - fondo: rejilla (superficie fría mirando hacia abajo + radiación)
      o balda (coeficiente de contacto equivalente).
* Cámara de aire: conducción en aire (k = 0.025 W/mK); factor_aire > 1
  permite representar la convección dentro de la cámara.
* La chapa (≈0.25 mm de acero) tiene resistencia y capacidad despreciables:
  la cara superior de la cámara de aire da directamente al exterior.

Simplificaciones que se mantienen
---------------------------------
* Cerveza ≈ agua con propiedades constantes; solo conducción en el líquido
  (factor_k > 1 como conductividad efectiva para la convección interna).
* Aire y paredes del frigorífico a temperatura constante.
* Fondo plano (sin picadura) y espesor de vidrio medido en horizontal.

Uso
---
    python enfriamiento_cerveza_v2.py
    python enfriamiento_cerveza_v2.py --T0 25 --Tfrigo 4 --Tobj 6 --apoyo estante
"""

import argparse
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

SIGMA = 5.670374e-8
G = 9.81

EXT, VIDRIO, LIQ, AIRE = 0, 1, 2, 3


# --------------------------------------------------------------------------
# Parámetros
# --------------------------------------------------------------------------
def parametros_por_defecto():
    return dict(
        # Geometría exterior (tercio de 33 cl tipo "long neck")
        H_tot=0.230,       # altura total [m]
        R_cuerpo=0.031,    # radio exterior del cuerpo [m]
        H_cuerpo=0.100,    # altura de la parte cilíndrica [m]
        H_hombro=0.065,    # altura del hombro (transición cosenoidal) [m]
        R_cuello=0.013,    # radio exterior del cuello [m]
        e_vidrio=0.003,    # espesor del vidrio (horizontal) [m]
        e_fondo=0.004,     # espesor del fondo [m]
        V_liq=330e-6,      # volumen de cerveza [m3] -> fija el nivel

        # Cerveza (≈ agua)
        rho_l=1010.0, c_l=4100.0, k_l=0.56,
        factor_k=1.0,      # multiplicador de k del líquido

        # Vidrio
        rho_v=2500.0, c_v=840.0, k_v=1.0, emis=0.92,

        # Aire de la cámara (CO2 + aire, propiedades similares)
        rho_a=1.9, c_a=850.0, k_a=0.025,
        factor_aire=1.0,   # multiplicador de k (convección en la cámara)

        # Condiciones
        T0=25.0, T_frigo=4.0, T_obj=6.0,
        T_cong=-2.0,       # punto de congelación de la cerveza [°C]
                           #  (≈ -2 °C para 4-6 % vol; más alcohol -> más bajo)
        apoyo="rejilla",   # 'rejilla' | 'estante'
        h_contacto=15.0,   # [W/m2K] si apoyo = 'estante'

        # Malla y tiempo
        dr=0.001, dz=0.002,
        dt=10.0,
        n_act_h=6,         # pasos entre actualizaciones de h (y refactorización)
        t_max=8 * 3600.0,
    )


# --------------------------------------------------------------------------
# Perfil de la botella
# --------------------------------------------------------------------------
def R_ext(z, p):
    z = np.asarray(z, dtype=float)
    s = np.clip((z - p["H_cuerpo"]) / p["H_hombro"], 0.0, 1.0)
    return p["R_cuello"] + (p["R_cuerpo"] - p["R_cuello"]) * 0.5 * (1 + np.cos(np.pi * s))


def R_int(z, p):
    return R_ext(z, p) - p["e_vidrio"]


def nivel_llenado(p):
    """Altura z del menisco para que el volumen de líquido sea V_liq."""
    z = np.linspace(p["e_fondo"], p["H_tot"], 20001)
    A = np.pi * R_int(z, p)**2
    V = np.concatenate([[0], np.cumsum(0.5 * (A[1:] + A[:-1]) * np.diff(z))])
    if V[-1] < p["V_liq"]:
        raise ValueError("La botella no tiene capacidad para ese volumen")
    return float(np.interp(p["V_liq"], V, z)), V[-1]


def area_exterior_real(p):
    """Área real lateral (superficie de revolución) + boca/chapa."""
    z = np.linspace(0, p["H_tot"], 20001)
    R = R_ext(z, p)
    dR = np.gradient(R, z)
    f = 2 * np.pi * R * np.sqrt(1 + dR**2)
    A_lat = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(z))
    return A_lat + np.pi * p["R_cuello"]**2


# --------------------------------------------------------------------------
# Aire exterior: propiedades y correlaciones
# --------------------------------------------------------------------------
def aire(Tf):
    k = 0.0243 + 7.2e-5 * Tf
    nu = 1.33e-5 + 9.2e-8 * Tf
    return k, nu, 0.71, 1.0 / (Tf + 273.15)


def rayleigh(Ts, Ti, L):
    k, nu, Pr, beta = aire(0.5 * (Ts + Ti))
    return G * beta * abs(Ts - Ti) * L**3 / (nu * nu / Pr), k, Pr


def h_vertical(Ts, Ti, L):
    if abs(Ts - Ti) < 1e-6:
        return 0.0
    Ra, k, Pr = rayleigh(Ts, Ti, L)
    Nu = (0.825 + 0.387 * Ra**(1 / 6) / (1 + (0.492 / Pr)**(9 / 16))**(8 / 27))**2
    return Nu * k / L


def h_fondo(Ts, Ti, D):
    if abs(Ts - Ti) < 1e-6:
        return 0.0
    L = D / 4
    Ra, k, Pr = rayleigh(Ts, Ti, L)
    Nu = 0.54 * Ra**0.25 if Ra < 1e7 else 0.15 * Ra**(1 / 3)
    return Nu * k / L


def h_rad(Ts, Ti, emis):
    a, b = Ts + 273.15, Ti + 273.15
    return emis * SIGMA * (a * a + b * b) * (a + b)


# --------------------------------------------------------------------------
# Malla, materiales y matrices
# --------------------------------------------------------------------------
class Botella:
    def __init__(self, p):
        self.p = p
        self.z_fill, self.V_cap = nivel_llenado(p)
        # caras uniformes que terminan exactamente en R_cuerpo y H_tot
        self.rf = np.linspace(0, p["R_cuerpo"], max(4, round(p["R_cuerpo"] / p["dr"])) + 1)
        self.zf = np.linspace(0, p["H_tot"], max(4, round(p["H_tot"] / p["dz"])) + 1)
        self.rc = 0.5 * (self.rf[1:] + self.rf[:-1])
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        self.dz = np.diff(self.zf)
        self.Nr, self.Nz = len(self.rc), len(self.zc)

        RR, ZZ = np.meshgrid(self.rc, self.zc)              # (Nz, Nr)
        mat = np.full(RR.shape, EXT)
        dentro = RR < R_ext(ZZ, p)
        mat[dentro] = VIDRIO
        hueco = dentro & (RR < R_int(ZZ, p)) & (ZZ > p["e_fondo"])
        mat[hueco & (ZZ < self.z_fill)] = LIQ
        mat[hueco & (ZZ >= self.z_fill)] = AIRE
        self.mat = mat

        k = np.zeros(RR.shape); rhoc = np.zeros(RR.shape)
        k[mat == VIDRIO] = p["k_v"];                 rhoc[mat == VIDRIO] = p["rho_v"] * p["c_v"]
        k[mat == LIQ] = p["k_l"] * p["factor_k"];   rhoc[mat == LIQ] = p["rho_l"] * p["c_l"]
        k[mat == AIRE] = p["k_a"] * p["factor_aire"]; rhoc[mat == AIRE] = p["rho_a"] * p["c_a"]
        self.k = k

        self.Az = np.pi * (self.rf[1:]**2 - self.rf[:-1]**2)
        self.V = np.outer(self.dz, self.Az)

        # numeración de celdas activas
        self.activa = mat != EXT
        self.id = -np.ones(mat.shape, dtype=int)
        self.id[self.activa] = np.arange(self.activa.sum())
        self.N = int(self.activa.sum())
        self.C = (rhoc * self.V)[self.activa]

        self._matriz()
        self._contornos()

    # --- conducción interna -------------------------------------------------
    def _matriz(self):
        k, rc, rf, dz, act, idg = self.k, self.rc, self.rf, self.dz, self.activa, self.id
        rows, cols, vals = [], [], []

        # radial: (j,i)-(j,i+1)
        J, I = np.nonzero(act[:, :-1] & act[:, 1:])
        R = (np.log(rf[I + 1] / rc[I]) / (2 * np.pi * k[J, I] * dz[J]) +
             np.log(rc[I + 1] / rf[I + 1]) / (2 * np.pi * k[J, I + 1] * dz[J]))
        a, b, Gab = idg[J, I], idg[J, I + 1], 1 / R
        rows += [a, b, a, b]; cols += [a, b, b, a]; vals += [Gab, Gab, -Gab, -Gab]

        # axial: (j,i)-(j+1,i)
        J, I = np.nonzero(act[:-1, :] & act[1:, :])
        R = (0.5 * dz[J] / (k[J, I] * self.Az[I]) +
             0.5 * dz[J + 1] / (k[J + 1, I] * self.Az[I]))
        a, b, Gab = idg[J, I], idg[J + 1, I], 1 / R
        rows += [a, b, a, b]; cols += [a, b, b, a]; vals += [Gab, Gab, -Gab, -Gab]

        self.K = sp.csr_matrix((np.concatenate(vals),
                                (np.concatenate(rows), np.concatenate(cols))),
                               shape=(self.N, self.N))

    # --- caras exteriores ---------------------------------------------------
    def _contornos(self):
        act, k, rc, rf, dz, idg = self.activa, self.k, self.rc, self.rf, self.dz, self.id
        Nz, Nr = act.shape
        celda, area, Rc, grupo, zcara = [], [], [], [], []

        # hacia fuera en r
        ext_der = np.zeros_like(act); ext_der[:, :-1] = ~act[:, 1:]; ext_der[:, -1] = True
        J, I = np.nonzero(act & ext_der)
        celda.append(idg[J, I]); area.append(2 * np.pi * rf[I + 1] * dz[J])
        Rc.append(np.log(rf[I + 1] / rc[I]) / (2 * np.pi * k[J, I] * dz[J]))
        grupo.append(np.zeros(len(J), int)); zcara.append(self.zc[J])

        # hacia arriba en z (escalones del hombro, boca, chapa)
        ext_arr = np.zeros_like(act); ext_arr[:-1, :] = ~act[1:, :]; ext_arr[-1, :] = True
        J, I = np.nonzero(act & ext_arr)
        celda.append(idg[J, I]); area.append(self.Az[I])
        Rc.append(0.5 * dz[J] / (k[J, I] * self.Az[I]))
        grupo.append(np.zeros(len(J), int)); zcara.append(self.zf[J + 1])

        # hacia abajo en z (fondo)
        ext_ab = np.zeros_like(act); ext_ab[1:, :] = ~act[:-1, :]; ext_ab[0, :] = True
        J, I = np.nonzero(act & ext_ab)
        celda.append(idg[J, I]); area.append(self.Az[I])
        Rc.append(0.5 * dz[J] / (k[J, I] * self.Az[I]))
        grupo.append(np.where(J == 0, 1, 0)); zcara.append(self.zf[J])

        self.b_celda = np.concatenate(celda)
        self.b_area = np.concatenate(area)
        self.b_R = np.concatenate(Rc)
        self.b_grupo = np.concatenate(grupo)      # 0 = exterior lateral, 1 = fondo
        self.b_z = np.concatenate(zcara)

        # corrección del área escalonada (grupo lateral)
        lat = self.b_grupo == 0
        self.A_lat_real = area_exterior_real(self.p)
        self.f_area = self.A_lat_real / self.b_area[lat].sum()
        self.b_area[lat] *= self.f_area
        self.A_fondo = self.b_area[~lat].sum()


# --------------------------------------------------------------------------
# Simulación
# --------------------------------------------------------------------------
def simular(p, fotos_min=(10, 30, 60, 120)):
    b = Botella(p)
    Ti, dt = p["T_frigo"], p["dt"]
    T = np.full(b.N, p["T0"])
    lat = b.b_grupo == 0

    liq = (b.mat == LIQ)[b.activa]
    air = (b.mat == AIRE)[b.activa]
    Vact = b.V[b.activa]
    j_c = np.argmin(abs(b.zc - 0.5 * (p["e_fondo"] + p["H_cuerpo"])))
    id_centro = b.id[j_c, 0]

    # zonas para el balance de calor
    zona = np.where(~lat, 0, np.where(b.b_z <= p["H_cuerpo"], 1, 2))  # fondo|cuerpo|hombro+cuello+boca
    E_zona = np.zeros(3)

    RR, ZZ = np.meshgrid(b.rc, b.zc)
    r_act, z_act = RR[b.activa], ZZ[b.activa]
    id_liq = np.nonzero(liq)[0]
    congelador = p["T_frigo"] < p["T_cong"]
    cong = None          # datos del inicio de la congelación

    hist = {k: [] for k in ["t", "T_media", "T_max", "T_min", "T_centro", "T_aire",
                            "T_sup", "h_conv", "h_rad", "Q"]}
    fotos, pend = {}, sorted(fotos_min)
    Ts_lat, Ts_fon = p["T0"], p["T0"]
    lu, paso, t = None, 0, 0.0

    while t <= p["t_max"]:
        if paso % p["n_act_h"] == 0:
            hc = h_vertical(Ts_lat, Ti, p["H_tot"])
            hr = h_rad(Ts_lat, Ti, p["emis"])
            if p["apoyo"] == "rejilla":
                hf = h_fondo(Ts_fon, Ti, 2 * p["R_cuerpo"]) + h_rad(Ts_fon, Ti, p["emis"])
            else:
                hf = p["h_contacto"]
            h = np.where(lat, hc + hr, hf)
            Gf = 1.0 / (b.b_R + 1.0 / (h * b.b_area))         # por cara
            Gb = np.bincount(b.b_celda, weights=Gf, minlength=b.N)
            lu = spla.splu((b.K + sp.diags(b.C / dt + Gb)).tocsc())

        # registro
        q = Gf * (T[b.b_celda] - Ti)
        Ts = T[b.b_celda] - q * b.b_R
        Ts_lat = np.average(Ts[lat], weights=b.b_area[lat])
        Ts_fon = np.average(Ts[~lat], weights=b.b_area[~lat])
        E_zona += np.bincount(zona, weights=q, minlength=3) * dt

        hist["t"].append(t)
        hist["T_media"].append(np.average(T[liq], weights=Vact[liq]))
        hist["T_max"].append(T[liq].max())
        k_min = id_liq[np.argmin(T[id_liq])]
        hist["T_min"].append(T[k_min])
        hist["T_centro"].append(T[id_centro])
        hist["T_aire"].append(np.average(T[air], weights=Vact[air]))
        hist["T_sup"].append(Ts_lat)
        hist["h_conv"].append(hc); hist["h_rad"].append(hr); hist["Q"].append(q.sum())

        if pend and t >= pend[0] * 60 - 1e-9:
            Tg = np.full(b.mat.shape, np.nan); Tg[b.activa] = T
            fotos[pend.pop(0)] = Tg

        # congelador: se para en cuanto el primer punto de la cerveza llega a
        # T_cong (a partir de ahí haría falta un modelo con cambio de fase)
        if congelador and hist["T_min"][-1] <= p["T_cong"]:
            Tm = hist["T_min"]
            t_c = (t if len(Tm) < 2 else
                   t - dt + dt * (p["T_cong"] - Tm[-2]) / (Tm[-1] - Tm[-2]))
            Tg = np.full(b.mat.shape, np.nan); Tg[b.activa] = T
            cong = dict(t=t_c, r=r_act[k_min], z=z_act[k_min],
                        zona=zona_de(z_act[k_min], r_act[k_min], p),
                        T_media=hist["T_media"][-1], campo=Tg)
            break

        T = lu.solve(b.C / dt * T + Gb * Ti)
        t += dt; paso += 1
        if not congelador and hist["T_media"][-1] < p["T_obj"] - p.get("margen_parada", 0.5):
            break

    return b, {k: np.array(v) for k, v in hist.items()}, fotos, E_zona, cong


def zona_de(z, r, p):
    """Descripción de la zona de la botella en la que está el punto (r, z)."""
    if z > p["H_cuerpo"] + p["H_hombro"]:
        return "cuello"
    if z > p["H_cuerpo"]:
        return "hombro"
    if z < p["e_fondo"] + 0.01:
        return "esquina del fondo" if r > 0.5 * R_int(z, p) else "fondo"
    return "pared lateral del cuerpo"


def modelo_concentrado(p, b, t_fin, T_parada=None):
    """Temperatura uniforme (mezcla perfecta). Integra hasta t_fin o, si se da
    T_parada, hasta bajar de esa temperatura (lo que ocurra antes)."""
    C, Ti, dt = b.C.sum(), p["T_frigo"], p["dt"]
    T, t, ts, Ts = p["T0"], 0.0, [], []
    while t <= t_fin and (T_parada is None or T > T_parada - 0.2):
        hl = h_vertical(T, Ti, p["H_tot"]) + h_rad(T, Ti, p["emis"])
        hf = (h_fondo(T, Ti, 2 * p["R_cuerpo"]) + h_rad(T, Ti, p["emis"])
              if p["apoyo"] == "rejilla" else p["h_contacto"])
        UA = (b.A_lat_real / (1 / hl + p["e_vidrio"] / p["k_v"]) +
              b.A_fondo / (1 / hf + p["e_fondo"] / p["k_v"]))
        ts.append(t); Ts.append(T)
        T -= dt * UA * (T - Ti) / C
        t += dt
    return np.array(ts), np.array(Ts)


def tiempo_hasta(t, T, Tobj):
    k = np.argmax(T <= Tobj)
    if T[k] > Tobj:
        return np.nan
    return t[k - 1] + (Tobj - T[k - 1]) * (t[k] - t[k - 1]) / (T[k] - T[k - 1])


def hms(s):
    return "no se alcanza" if np.isnan(s) else f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min"


# --------------------------------------------------------------------------
# Gráficas
# --------------------------------------------------------------------------
def graficar(p, b, hist, fotos, tl, Tl, t_obj, prefijo="enfriamiento_v2"):
    """Devuelve (fig_curvas, fig_campos). Si prefijo es None no guarda PNG."""
    th = hist["t"] / 3600
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3, 1.3]))
    a1.plot(th, hist["T_media"], lw=2.2, label="Media de la cerveza (FV)")
    a1.plot(th, hist["T_max"], lw=1.4, label="Punto más caliente de la cerveza")
    a1.plot(th, hist["T_centro"], lw=1.4, ls="--", label="Eje, media altura del cuerpo")
    a1.plot(th, hist["T_aire"], lw=1.2, label="Aire de la cámara (media)")
    a1.plot(th, hist["T_sup"], lw=1.2, ls=":", label="Superficie exterior (media)")
    a1.plot(tl / 3600, Tl, lw=1.6, color="0.35", ls="-.", label="Modelo concentrado")
    a1.axhline(p["T_obj"], color="0.5", lw=0.8)
    a1.text(th[-1], p["T_obj"] + 0.3, f"objetivo {p['T_obj']:.0f} °C",
            ha="right", va="bottom", fontsize=9, color="0.4")
    if not np.isnan(t_obj):
        a1.axvline(t_obj / 3600, color="0.5", lw=0.8, ls="--")
    a1.set_ylabel("Temperatura [°C]")
    a1.set_title(f"Botella de {p['V_liq']*1e5:.0f} cl con cuello: {p['T0']:.0f} °C → "
                 f"frigorífico a {p['T_frigo']:.0f} °C (apoyo: {p['apoyo']})")
    a1.legend(frameon=False, fontsize=9); a1.grid(alpha=0.25)
    a2.plot(th, hist["h_conv"], label="h convección natural")
    a2.plot(th, hist["h_rad"], label="h radiación")
    a2.plot(th, hist["h_conv"] + hist["h_rad"], "k", lw=1.5, label="h total")
    a2.set_ylabel("h [W/m²K]"); a2.set_xlabel("Tiempo [h]")
    a2.legend(frameon=False, fontsize=9, ncol=3); a2.grid(alpha=0.25)
    fig.tight_layout()
    if prefijo:
        fig.savefig(f"{prefijo}_curvas.png", dpi=150)

    # Campos de temperatura en la sección completa
    n = len(fotos)
    fig2, axs = plt.subplots(1, n, figsize=(2.6 * n + 1.2, 7.2), constrained_layout=True)
    axs = np.atleast_1d(axs)
    x = np.concatenate([-b.rf[::-1], b.rf[1:]]) * 100
    xc = 0.5 * (x[1:] + x[:-1])
    zz = np.linspace(0, p["H_tot"], 400)
    zi = np.linspace(p["e_fondo"], p["H_tot"], 400)
    for ax, (tmin, Tg) in zip(axs, sorted(fotos.items())):
        campo = np.ma.masked_invalid(np.hstack([Tg[:, ::-1], Tg]))
        pc = ax.pcolormesh(x, b.zf * 100, campo, cmap="coolwarm",
                           vmin=p["T_frigo"], vmax=p["T0"], shading="flat")
        ax.contour(xc, b.zc * 100, campo, levels=np.arange(4, 26, 1.5),
                   colors="k", linewidths=0.35, alpha=0.55)
        for s in (-1, 1):
            ax.plot(s * R_ext(zz, p) * 100, zz * 100, "k", lw=0.9)
            ax.plot(s * R_int(zi, p) * 100, zi * 100, "k", lw=0.5)
        rfl = R_int(b.z_fill, p) * 100
        ax.plot([-rfl, rfl], [b.z_fill * 100] * 2, color="k", lw=0.8, ls="--")
        ax.set_aspect("equal"); ax.set_title(f"t = {tmin} min")
        ax.set_xlabel("r [cm]"); ax.set_xlim(x[0], x[-1])
    axs[0].set_ylabel("z [cm]")
    fig2.colorbar(pc, ax=axs, label="T [°C]", shrink=0.7)
    if prefijo:
        fig2.savefig(f"{prefijo}_campos.png", dpi=150)
    return fig, fig2


# --------------------------------------------------------------------------
def main():
    p = parametros_por_defecto()
    ap = argparse.ArgumentParser(description="Enfriamiento de una botella con cuello")
    ap.add_argument("--T0", type=float, default=p["T0"])
    ap.add_argument("--Tfrigo", type=float, default=p["T_frigo"])
    ap.add_argument("--Tobj", type=float, default=p["T_obj"])
    ap.add_argument("--Tcong", type=float, default=p["T_cong"])
    ap.add_argument("--apoyo", choices=["rejilla", "estante"], default=p["apoyo"])
    ap.add_argument("--factor_k", type=float, default=p["factor_k"])
    ap.add_argument("--factor_aire", type=float, default=p["factor_aire"])
    ap.add_argument("--no_mostrar", action="store_true")
    a = ap.parse_args()
    p.update(T0=a.T0, T_frigo=a.Tfrigo, T_obj=a.Tobj, T_cong=a.Tcong, apoyo=a.apoyo,
             factor_k=a.factor_k, factor_aire=a.factor_aire)

    b, hist, fotos, E, cong = simular(p)
    if p["T_frigo"] < p["T_cong"]:
        tl, Tl = modelo_concentrado(p, b, p["t_max"], T_parada=p["T_cong"])
    else:
        tl, Tl = modelo_concentrado(p, b, hist["t"][-1])

    Vliq_d = b.V[b.mat == LIQ].sum()
    Vair_d = b.V[b.mat == AIRE].sum()
    print(f"Geometría: altura {p['H_tot']*100:.1f} cm, Ø cuerpo {2*p['R_cuerpo']*100:.1f} cm, "
          f"Ø cuello {2*p['R_cuello']*100:.1f} cm")
    print(f"Capacidad interior {b.V_cap*1e6:.0f} ml; nivel a {b.z_fill*100:.1f} cm "
          f"({(p['H_tot']-b.z_fill)*100:.1f} cm bajo la boca)")
    print(f"Malla: {b.N} celdas activas; líquido {Vliq_d*1e6:.1f} ml, cámara {Vair_d*1e6:.1f} ml")
    print(f"Área exterior: {b.A_lat_real*1e4:.0f} cm² + fondo {b.A_fondo*1e4:.0f} cm² "
          f"(corrección escalonado ×{b.f_area:.3f})")
    print(f"h inicial: {hist['h_conv'][1]:.1f} conv + {hist['h_rad'][1]:.1f} rad W/m²K; "
          f"potencia inicial {hist['Q'][1]:.1f} W")
    Et = E.sum()
    print(f"Calor extraído por zonas: fondo {E[0]/Et:.0%}, cuerpo {E[1]/Et:.0%}, "
          f"hombro+cuello+chapa {E[2]/Et:.0%}\n")

    t_med = tiempo_hasta(hist["t"], hist["T_media"], p["T_obj"])
    print(f"Tiempo hasta {p['T_obj']:.1f} °C")
    print(f"  media de la cerveza (FV) ....... {hms(t_med)}")
    print(f"  punto más caliente (FV) ........ {hms(tiempo_hasta(hist['t'], hist['T_max'], p['T_obj']))}")
    print(f"  modelo concentrado ............. {hms(tiempo_hasta(tl, Tl, p['T_obj']))}")
    if p["T_frigo"] < p["T_cong"]:
        print(f"\nCongelador: la cerveza empieza a congelarse ({p['T_cong']:.1f} °C)")
        if cong:
            print(f"  primer punto (FV) .............. {hms(cong['t'])}  en {cong['zona']} "
                  f"(r = {cong['r']*100:.1f} cm, z = {cong['z']*100:.1f} cm); "
                  f"media en ese instante {cong['T_media']:.1f} °C")
        else:
            print("  no se alcanza en el tiempo simulado")
        print(f"  media a {p['T_cong']:.1f} °C (concentrado) .. "
              f"{hms(tiempo_hasta(tl, Tl, p['T_cong']))}")

    graficar(p, b, hist, fotos, tl, Tl, t_med)
    if not a.no_mostrar:
        plt.show()


if __name__ == "__main__":
    main()
