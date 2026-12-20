#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторная работа №1. Порядок аппроксимации и устойчивость.

Запуск одной командой (из корня репозитория или из любого места):
    python code/run_all.py --variant 1

Скрипт заново создаёт все файлы figs/*.png, results/summary.txt,
results/tables.md и README.md. Библиотечные ОДУ-решатели, численное
дифференцирование и квадратуры НЕ используются: все методы написаны здесь.
Разрешённые библиотечные средства: линейная алгебра (numpy.linalg,
scipy.linalg.solve_banded), построение графиков, ellipk, а также sympy для
аналитического вывода производных/первообразной (результат проверяется
глазами в README, п. 2).
"""
import argparse
from pathlib import Path

import numpy as np
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import ellipk
from scipy.linalg import solve_banded

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGS = ROOT / "figs"
RES = ROOT / "results"
EPS = np.finfo(float).eps
DPI = 160

X = sp.Symbol("x", real=True)

# --------------------------------------------------------------------------
# Приложение A: таблица вариантов
# № : (f(x), a, b, x0, u_ms(x))
# --------------------------------------------------------------------------
VARIANTS = {
    1: ("exp(-x)*sin(3*x)", 0, 2, 0.7, "exp(-x)*sin(3*x) + 2*x/5"),
    2: ("x**2*exp(-x)", 0, 3, 0.4, "exp(x/2)*cos(2*x)"),
    3: ("log(1+2*x)", 0, 2, 0.4, "cos(pi*x/2) + x**2/3"),
    4: ("1/(1+4*x**2)", 0, 2, 0.6, "(1+x**2)*sin(3*x)"),
    5: ("tanh(2*x-1)", 0, 2, 0.4, "exp(sin(2*x))"),
    6: ("sqrt(1+3*x)", 0, 2, 0.3, "cosh(x)*cos(2*x)"),
    7: ("x*sin(2*x)", 0, 3, 1.8, "log(2+x)*cos(2*x)"),
    8: ("atan(3*x)", 0, 2, 0.5, "x*exp(-2*x) + cos(3*x)"),
    9: ("cos(2*x)*cosh(x)", 0, 2, 0.8, "sin(2*x) + x*cos(x)"),
    10: ("sin(x)**3", 0, 3, 2.1, "exp(x/2)*sin(pi*x)"),
    11: ("x/(1+x**2)", 0, 3, 0.7, "tanh(2*x-1) + sin(x)"),
    12: ("exp(2*x)*cos(x)", 0, 2, 0.8, "(1+x)*exp(-x)*cos(2*x)"),
    13: ("log(1+x**2)", 0, 2, 0.5, "atan(2*x) + sin(3*x)"),
    14: ("x*exp(-x**2)", 0, 2, 0.8, "cos(x)*cosh(2*x)"),
    15: ("exp(cos(x))*sin(x)", 0, 3, 1.0, "sin(x**2) + x"),
    16: ("x**2*log(1+x)", 0, 2, 0.6, "exp(-x**2) + sin(2*x)"),
}
# № : (lambda1, omega, omega0, theta0)
PARAMS = {
    1: (-0.5, 5, 1.00, 0.5), 2: (-1.0, 5, 1.25, 2.2), 3: (-2.0, 5, 1.50, 1.2),
    4: (-4.0, 5, 2.00, 2.8), 5: (-0.5, 8, 1.25, 0.8), 6: (-1.0, 8, 1.50, 2.5),
    7: (-2.0, 8, 2.00, 1.5), 8: (-4.0, 8, 1.00, 1.8), 9: (-0.5, 10, 1.50, 2.0),
    10: (-1.0, 10, 2.00, 1.0), 11: (-2.0, 10, 1.00, 2.8), 12: (-4.0, 10, 1.25, 1.5),
    13: (-0.5, 12, 2.00, 2.2), 14: (-1.0, 12, 1.00, 1.2), 15: (-2.0, 12, 1.25, 2.5),
    16: (-4.0, 12, 1.50, 0.8),
}


# --------------------------------------------------------------------------
# Общие вспомогательные функции
# --------------------------------------------------------------------------
def lam(expr):
    g = sp.lambdify(X, expr, "numpy")
    return lambda x: g(x) + np.zeros_like(x, dtype=float)


def sp_float(expr, x=None, n=30):
    e = expr if x is None else expr.subs(X, x)
    return float(sp.N(e, n))


def local_orders(h, E):
    """p(h1,h2) = ln(E1/E2)/ln(h1/h2) по формуле (2); p[i] -- для пары (i-1, i)."""
    p = np.full(len(h), np.nan)
    with np.errstate(all="ignore"):
        p[1:] = np.log(E[:-1] / E[1:]) / np.log(h[:-1] / h[1:])
    return p


def slope(h, E, mask=None):
    """Наклон прямой в двойных логарифмических координатах (МНК)."""
    h = np.asarray(h, float)
    E = np.asarray(E, float)
    m = np.isfinite(E) & (E > 0)
    if mask is not None:
        m &= mask
    return np.polyfit(np.log(h[m]), np.log(E[m]), 1)[0]


def fe(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{nd}e}"


def fp_(x, nd=3):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:.{nd}f}"


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n"
    s += "|" + "|".join(["---"] * len(header)) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(c) for c in r) + " |\n"
    return s


def savefig(fig, name):
    fig.savefig(FIGS / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Настройка варианта (аналитические выражения)
# --------------------------------------------------------------------------
def setup(v):
    fs, a, b, x0, us_s = VARIANTS[v]
    lam1, om, om0, th0 = PARAMS[v]
    loc = {"x": X}
    f = sp.sympify(fs, locals=loc)
    us = sp.sympify(us_s, locals=loc)
    c = dict(variant=v, fs=fs, us_s=us_s, a=a, b=b, x0=x0,
             lam1=lam1, om=om, om0=om0, th0=th0)
    c["f_sym"], c["us_sym"] = f, us
    c["f"] = lam(f)
    fp = sp.diff(f, X)
    c["fp_sym"] = fp
    c["fp_x0"] = sp_float(fp, x0)
    c["f0_x0"] = sp_float(f, x0)
    c["f2_x0"] = sp_float(sp.diff(f, X, 2), x0)
    c["f3_x0"] = sp_float(sp.diff(f, X, 3), x0)
    c["f5_x0"] = sp_float(sp.diff(f, X, 5), x0)
    # первообразная и интеграл (аналитически)
    Fp = sp.integrate(f, X)
    c["F_sym"] = Fp
    if Fp.has(sp.Integral):
        c["I"] = float(sp.Integral(f, (X, a, b)).evalf(30))
        c["I_note"] = "первообразная sympy не найдена, интеграл получен высокоточным вычислением (30 знаков)"
    else:
        c["I"] = float(sp.N(Fp.subs(X, b) - Fp.subs(X, a), 30))
        c["I_note"] = "по первообразной"
    c["f_a"] = sp_float(f, a)
    c["f_b"] = sp_float(f, b)
    c["fp_a"] = sp_float(fp, a)
    c["fp_b"] = sp_float(fp, b)
    # метод искусственных решений
    us1 = sp.diff(us, X)
    fb = sp.diff(us, X, 2) + us
    c["us_p_sym"], c["fb_sym"] = us1, fb
    c["us"] = lam(us)
    c["fb"] = lam(fb)
    c["alpha"] = sp_float(us, 0)
    c["gamma"] = sp_float(us1, 1)
    return c


# --------------------------------------------------------------------------
# Часть 1. Аппроксимация первой производной
# --------------------------------------------------------------------------
def part1(c, S):
    f, x0, d1 = c["f"], c["x0"], c["fp_x0"]
    ks = np.arange(41)
    h = 10.0 ** (-ks / 4.0)
    with np.errstate(all="ignore"):
        D = {
            "D1": (f(x0 + h) - f(x0)) / h,
            "D2": (f(x0 + h) - f(x0 - h)) / (2 * h),
            "D4": (f(x0 - 2 * h) - 8 * f(x0 - h) + 8 * f(x0 + h) - f(x0 + 2 * h)) / (12 * h),
        }
    err = {k: np.abs(v - d1) for k, v in D.items()}
    nominal = {"D1": 1, "D2": 2, "D4": 4}
    delta = EPS * abs(c["f0_x0"])
    f2, f3, f5 = abs(c["f2_x0"]), abs(c["f3_x0"]), abs(c["f5_x0"])
    th = {
        "D1": (2 * np.sqrt(delta / f2), 2 * np.sqrt(delta * f2)),
        "D2": ((3 * delta / f3) ** (1 / 3), None),
        "D4": ((45 * delta / (4 * f5)) ** 0.2, None),
    }
    th["D2"] = (th["D2"][0], th["D2"][0] ** 2 * f3 / 6 + delta / th["D2"][0])
    th["D4"] = (th["D4"][0], th["D4"][0] ** 4 * f5 / 30 + 1.5 * delta / th["D4"][0])
    fits = {}
    for key in D:
        e = err[key]
        valid = np.isfinite(e) & (e > 0)
        # округлительная ветвь: наклон -1, константа по самым малым шагам
        sel = valid & (h <= 1e-9)
        cr = np.median(np.log(e[sel] * h[sel]))
        er = np.exp(cr) / h
        # аппроксимационная ветвь: точки, где округление не мешает; свободный наклон
        dom = valid & (e > 20 * er) & (h <= 0.1)
        p, ca = np.polyfit(np.log(h[dom]), np.log(e[dom]), 1)
        lh = (cr - ca) / (p + 1)
        fits[key] = dict(p=p, ca=ca, cr=cr, h_opt=np.exp(lh),
                         eps_at_opt=np.exp(p * lh + ca), eps_min=np.nanmin(e[valid]),
                         h_min=h[dom].min(), h_max=h[dom].max(), n=int(dom.sum()),
                         h_opt_th=th[key][0], eps_min_th=th[key][1])
    # рисунок
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    cols = {"D1": "tab:red", "D2": "tab:blue", "D4": "tab:green"}
    names = {"D1": "$D_1$ (3)", "D2": "$D_2$ (4)", "D4": "$D_4$ (5)"}
    for key in D:
        ax.loglog(h, err[key], "o-", ms=3.5, color=cols[key], label=names[key])
        ft = fits[key]
        hs = np.logspace(0, np.log10(ft["h_opt"]) - 1.0, 50)
        ax.loglog(hs[hs >= ft["h_opt"] / 30], np.exp(ft["ca"]) * hs[hs >= ft["h_opt"] / 30] ** ft["p"],
                  "--", color=cols[key], lw=1)
        hr = np.logspace(np.log10(ft["h_opt"]) + 1.0, -10, 50)
        hr = hr[hr <= ft["h_opt"] * 30]
        ax.loglog(hr, np.exp(ft["cr"]) / hr, ":", color=cols[key], lw=1.3)
        ax.loglog([ft["h_opt"]], [ft["eps_at_opt"]], "*", ms=12, color=cols[key], mec="k")
    ax.plot([], [], "k--", lw=1, label="аппроксимационная ветвь (наклон $p$)")
    ax.plot([], [], "k:", lw=1.3, label="округлительная ветвь (наклон $-1$)")
    ax.plot([], [], "k*", ms=10, label="пересечение ветвей: $h_{opt}$")
    ax.set_ylim(1e-17, 1e2)
    ax.set_xlabel("шаг $h$ (log)")
    ax.set_ylabel(r"погрешность $\varepsilon(h)=|Df(x_0)-f'(x_0)|$ (log)")
    ax.set_title(f"Погрешность аппроксимаций $f'(x_0)$, вариант {c['variant']}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    savefig(fig, "fig01_deriv_error.png")
    # таблица
    P = {k: local_orders(h, err[k]) for k in D}
    rows = []
    for i in range(len(h)):
        r = [ks[i], f"{h[i]:.3e}"]
        for k in ("D1", "D2", "D4"):
            r += [fe(err[k][i]) if np.isfinite(err[k][i]) else "—",
                  fp_(P[k][i], 2) if np.isfinite(P[k][i]) else "—"]
        rows.append(r)
    c["tab1_full"] = md_table(["k", "h", "ε(D1)", "p", "ε(D2)", "p", "ε(D4)", "p"], rows)
    c["fits1"] = fits
    S["p_forward"] = fits["D1"]["p"]
    S["p_central"] = fits["D2"]["p"]
    S["p_five"] = fits["D4"]["p"]
    S["h_opt_central_meas"] = fits["D2"]["h_opt"]
    S["h_opt_central_theory"] = fits["D2"]["h_opt_th"]
    S["eps_min_central"] = fits["D2"]["eps_min"]
    c["delta"] = delta


# --------------------------------------------------------------------------
# Часть 2. Квадратурные формулы
# --------------------------------------------------------------------------
def part2(c, S):
    f, a, b, I = c["f"], c["a"], c["b"], c["I"]
    ks = np.arange(14)
    Ns = 10 * 2 ** ks
    names = ["QL", "QM", "QT", "QS"]
    Q = {n: [] for n in names}
    hs = (b - a) / Ns
    for N, h in zip(Ns, hs):
        x = a + h * np.arange(N + 1)
        xm = x[:-1] + h / 2
        fx, fm = f(x), f(xm)
        Q["QL"].append(h * np.sum(fx[:-1]))
        Q["QM"].append(h * np.sum(fm))
        Q["QT"].append(h * (0.5 * fx[0] + np.sum(fx[1:-1]) + 0.5 * fx[-1]))
        Q["QS"].append(h / 6 * np.sum(fx[:-1] + 4 * fm + fx[1:]))
    Q = {k: np.array(v) for k, v in Q.items()}
    err = {k: np.abs(v - I) for k, v in Q.items()}
    P = {k: local_orders(hs, err[k]) for k in names}
    thr = 1e-12 * max(1.0, abs(I))
    fitp = {}
    for k in names:
        mask = err[k] > thr
        ids = np.where(mask)[0][-5:]          # 5 самых мелких сеток над уровнем округления
        mask = np.zeros_like(mask)
        mask[ids] = True
        fitp[k] = slope(hs, err[k], mask)
        c.setdefault("quad_win", {})[k] = (hs[mask].min(), hs[mask].max(), int(mask.sum()))
    ratio = (Q["QT"] - I) / (Q["QM"] - I)
    lead = -hs / 2 * (c["f_b"] - c["f_a"])
    lratio = (Q["QL"] - I) / lead
    # плато Симпсона: первое N, где локальный порядок < 2 (номинальный 4)
    lvl = 10 * EPS * max(1.0, abs(I))        # погрешность достигла уровня округления
    idx = np.where(err["QS"] <= lvl)[0]
    kpl = int(idx[0]) if len(idx) else len(Ns) - 1
    c["simpson_level"] = lvl
    S["p_rect_left"] = fitp["QL"]
    S["p_midpoint"] = fitp["QM"]
    S["p_trapezoid"] = fitp["QT"]
    S["p_simpson"] = fitp["QS"]
    S["ratio_trap_mid"] = ratio[-1]
    S["N_simpson_plateau"] = int(Ns[kpl])
    c["simpson_plateau_err"] = err["QS"][kpl]
    c["simpson_min_err"] = np.nanmin(err["QS"])
    c["quad_ratio_pred"] = -2.0
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    lab = {"QL": "левые прямоугольники $Q_л$", "QM": "средние прямоугольники $Q_с$",
           "QT": "трапеции $Q_т$", "QS": "Симпсон $Q_С$"}
    for k, col in zip(names, ["tab:red", "tab:orange", "tab:blue", "tab:green"]):
        e = np.where(err[k] > 0, err[k], 1e-17)   # нулевая погрешность показана на уровне 1e-17
        ax.loglog(hs, e, "o-", ms=4, color=col, label=lab[k])
    ax.set_xlabel("шаг $h$ (log)")
    ax.set_ylabel(r"погрешность $|Q-I|$ (log)")
    ax.set_title(f"Погрешность квадратурных формул, вариант {c['variant']}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    savefig(fig, "fig02_quad_error.png")
    rows = []
    for i in range(len(Ns)):
        rows.append([Ns[i], f"{hs[i]:.3e}"] + sum([[fe(err[k][i]), fp_(P[k][i], 2)] for k in names], [])
                    + [fp_(ratio[i], 5), fp_(lratio[i], 5)])
    c["tab2"] = md_table(["N", "h", "ε(Qл)", "p", "ε(Qс)", "p", "ε(Qт)", "p", "ε(QС)", "p",
                          "(Qт−I)/(Qс−I)", "(Qл−I)/(−h/2·(f(b)−f(a)))"], rows)
    c["Ns2"], c["err2"], c["hs2"] = Ns, err, hs
    c["lratio_last"] = lratio[-1]


# --------------------------------------------------------------------------
# Часть 3. Краевая задача, метод искусственных решений
# --------------------------------------------------------------------------
def solve_bvp(N, fb_vals, alpha, gamma):
    h = 1.0 / N
    n = N
    main = np.full(n, -2 / h ** 2 + 1.0)
    upper = np.full(n - 1, 1 / h ** 2)
    lower = np.full(n - 1, 1 / h ** 2)
    lower[-1] = 2 / h ** 2          # строка условия Неймана (фиктивный узел)
    rhs = fb_vals[1:].copy()
    rhs[0] -= alpha / h ** 2
    rhs[-1] -= 2 * gamma / h
    ab = np.zeros((3, n))
    ab[0, 1:] = upper
    ab[1, :] = main
    ab[2, :-1] = lower
    u = solve_banded((1, 1), ab, rhs)
    return np.concatenate([[alpha], u])


def part3(c, S):
    us, fb, alpha, gamma = c["us"], c["fb"], c["alpha"], c["gamma"]
    ks = np.arange(7)
    Ns = 20 * 2 ** ks
    hs = 1.0 / Ns
    einf, e2, rint, rbnd = [], [], [], []
    for N, h in zip(Ns, hs):
        x = np.arange(N + 1) * h
        ue, ff = us(x), fb(x)
        u = solve_bvp(N, ff, alpha, gamma)
        e = u - ue
        einf.append(np.max(np.abs(e)))
        e2.append(np.sqrt(h * np.sum(e ** 2)))
        r = (ue[:-2] - 2 * ue[1:-1] + ue[2:]) / h ** 2 + ue[1:-1] - ff[1:-1]
        rN = (2 * ue[-2] - 2 * ue[-1]) / h ** 2 + ue[-1] - ff[-1] + 2 * gamma / h
        rint.append(np.max(np.abs(r)))
        rbnd.append(abs(rN))
    einf, e2, rint, rbnd = map(np.array, (einf, e2, rint, rbnd))
    last = ks >= 2
    S["p_bvp_inf"] = slope(hs, einf, last)
    S["p_bvp_l2"] = slope(hs, e2, last)
    S["p_resid_interior"] = slope(hs, rint, last)
    S["p_resid_boundary"] = slope(hs, rbnd, last)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    axs[0].loglog(hs, einf, "o-", label=r"$\|e\|_\infty$")
    axs[0].loglog(hs, e2, "s-", label=r"$\|e\|_2=(h\sum e_i^2)^{1/2}$")
    axs[0].set_xlabel("шаг $h$ (log)")
    axs[0].set_ylabel("погрешность решения (log)")
    axs[0].set_title("Погрешность решения")
    axs[1].loglog(hs, rint, "o-", label=r"$\max_{1\leq i\leq N-1}|r_i|$")
    axs[1].loglog(hs, rbnd, "s-", label=r"$|r_N|$ (строка Неймана)")
    axs[1].set_xlabel("шаг $h$ (log)")
    axs[1].set_ylabel("невязка (log)")
    axs[1].set_title("Невязка (подстановка $u_{ms}$ в схему)")
    for ax in axs:
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle(f"Краевая задача $u''+u=f$, вариант {c['variant']}")
    savefig(fig, "fig03_mms_bvp.png")
    Pi, P2, Pr, Pb = (local_orders(hs, q) for q in (einf, e2, rint, rbnd))
    rows = [[Ns[i], f"{hs[i]:.3e}", fe(einf[i]), fp_(Pi[i], 2), fe(e2[i]), fp_(P2[i], 2),
             fe(rint[i]), fp_(Pr[i], 2), fe(rbnd[i]), fp_(Pb[i], 2)] for i in range(len(Ns))]
    c["tab3"] = md_table(["N", "h", "‖e‖∞", "p", "‖e‖₂", "p", "max|r_i|", "p", "|r_N|", "p"], rows)


# --------------------------------------------------------------------------
# Задачи Коши и методы
# --------------------------------------------------------------------------
class LinProb:
    """y' = A y (вещественная матрица). Неявные шаги разрешаются явно (линейная система)."""
    def __init__(self, A):
        self.A = np.atleast_2d(np.array(A, float))
        self.m = self.A.shape[0]

    def F(self, t, y):
        return self.A @ y

    def resolve(self, cc, t, rhs):       # решает y - cc*F(t, y) = rhs
        return np.linalg.solve(np.eye(self.m) - cc * self.A, rhs)


class Osc(LinProb):
    """q' = p, p' = -w0^2 q  (задача (14))."""
    def __init__(self, w0):
        super().__init__([[0, 1], [-w0 ** 2, 0]])
        self.w0 = w0

    def g(self, q):
        return -self.w0 ** 2 * q


class Pend:
    """theta' = v, v' = -w0^2 sin(theta)  (задача (15)); неявные шаги -- методом Ньютона."""
    def __init__(self, w0):
        self.w0, self.m, self.maxit = w0, 2, 0

    def F(self, t, y):
        return np.array([y[1], -self.w0 ** 2 * np.sin(y[0])])

    def J(self, y):
        return np.array([[0.0, 1.0], [-self.w0 ** 2 * np.cos(y[0]), 0.0]])

    def g(self, q):
        return -self.w0 ** 2 * np.sin(q)

    def resolve(self, cc, t, rhs):
        y = rhs.copy()
        for it in range(1, 51):
            Phi = y - cc * self.F(t, y) - rhs
            dy = np.linalg.solve(np.eye(2) - cc * self.J(y), -Phi)
            y = y + dy
            if np.max(np.abs(dy)) < 1e-12:
                break
        self.maxit = max(self.maxit, it)
        return y


class ScalarZ:
    """Тестовое уравнение Далквиста y' = z*y (z -- массив/число); для сеток в плоскости z."""
    def __init__(self, z):
        self.z = np.asarray(z, complex)

    def F(self, t, y):
        return self.z * y

    def resolve(self, cc, t, rhs):
        return rhs / (1 - cc * self.z)


def st_euler(P, t, y, tau):
    return y + tau * P.F(t, y)


def st_heun(P, t, y, tau):
    k1 = P.F(t, y)
    yh = y + tau * k1
    return y + tau / 2 * (k1 + P.F(t + tau, yh))


def st_rk4(P, t, y, tau):
    k1 = P.F(t, y)
    k2 = P.F(t + tau / 2, y + tau / 2 * k1)
    k3 = P.F(t + tau / 2, y + tau / 2 * k2)
    k4 = P.F(t + tau, y + tau * k3)
    return y + tau / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def st_ieuler(P, t, y, tau):
    return P.resolve(tau, t + tau, y)


def st_trapz(P, t, y, tau):
    return P.resolve(tau / 2, t + tau, y + tau / 2 * P.F(t, y))


def st_sympl(P, t, y, tau):
    q, p = y[0], y[1]
    p = p + tau * P.g(q)       # сначала p^{n+1}
    q = q + tau * p            # затем q^{n+1}
    return np.array([q, p])


STEPS = {"euler": st_euler, "heun": st_heun, "rk4": st_rk4,
         "ieuler": st_ieuler, "trapz": st_trapz, "sympl": st_sympl}
MNAMES = {"euler": "явный Эйлер", "heun": "модиф. Эйлер", "rk4": "РК4",
          "ieuler": "неявный Эйлер", "trapz": "правило трапеций", "sympl": "симплектический Эйлер"}


def integrate(method, P, y0, tau, N, t0=0.0):
    step = STEPS[method]
    y = np.array(y0, float)
    Y = np.empty((N + 1, len(y)))
    Y[0] = y
    for n in range(N):
        y = step(P, t0 + n * tau, y, tau)
        Y[n + 1] = y
    return Y


# --------------------------------------------------------------------------
# Часть 4. Задача Коши: порядок
# --------------------------------------------------------------------------
def part4(c, S):
    lam1, om, om0 = c["lam1"], c["om"], c["om0"]
    PA = LinProb([[lam1]])
    PC = Osc(om0)
    T0 = 2 * np.pi / om0
    ks = np.arange(6)
    Ns = 10 * 2 ** ks
    five = ["euler", "heun", "rk4", "ieuler", "trapz"]
    E = {m: [] for m in five + ["sympl"]}
    for N in Ns:
        tau = 1.0 / N
        for m in five:
            Y = integrate(m, PA, [1.0], tau, N)
            E[m].append(abs(Y[-1, 0] - np.exp(lam1)))
        tauC = T0 / N
        Y = integrate("sympl", PC, [1.0, 0.0], tauC, N)
        t = tauC * np.arange(N + 1)
        E["sympl"].append(np.max(np.abs(Y[:, 0] - np.cos(om0 * t))))
    E = {k: np.array(v) for k, v in E.items()}
    tauA = 1.0 / Ns
    tauC = T0 / Ns
    last = ks >= 2
    keymap = {"euler": "p_euler_expl", "heun": "p_heun", "rk4": "p_rk4",
              "ieuler": "p_euler_impl", "trapz": "p_trapz", "sympl": "p_sympl"}
    for m in E:
        S[keymap[m]] = slope(tauC if m == "sympl" else tauA, E[m], last)
    # продолжение РК4: потеря наклона
    kx = np.arange(0, 14)
    Nx = 10 * 2 ** kx
    Erk = []
    for N in Nx:
        Y = integrate("rk4", PA, [1.0], 1.0 / N, N)
        Erk.append(abs(Y[-1, 0] - np.exp(lam1)))
    Erk = np.array(Erk)
    taux = 1.0 / Nx
    prk = local_orders(taux, Erk)
    idx = np.where(prk[1:] < 2)[0]
    kp = int(idx[0] + 1) if len(idx) else len(Nx) - 1
    S["tau_rk4_plateau"] = taux[kp]
    c.update(rk4_ext=(Nx, taux, Erk, prk), rk4_plateau_k=kp)
    # рисунок
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    sty = {"euler": "o-", "heun": "s-", "rk4": "^-", "ieuler": "v-", "trapz": "D-", "sympl": "x--"}
    for m in E:
        ax.loglog(tauC if m == "sympl" else tauA, E[m], sty[m], ms=5,
                  label=MNAMES[m] + (" (задача (14), $E$ — max по периоду)" if m == "sympl" else ""))
    ax.loglog(taux, Erk, ".:", color="tab:green", alpha=0.7, label="РК4, продолжение (задача (12))")
    ax.set_xlabel(r"шаг $\tau$ (log)")
    ax.set_ylabel(r"глобальная погрешность $E(\tau)$ (log)")
    ax.set_title(f"Порядок методов, вариант {c['variant']} ($\\lambda_1={lam1}$, $\\omega_0={om0}$)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5)
    savefig(fig, "fig04_ode_order.png")
    rows = []
    P = {m: local_orders(tauC if m == "sympl" else tauA, E[m]) for m in E}
    for i, N in enumerate(Ns):
        r = [N, f"{tauA[i]:.4e}", f"{tauC[i]:.4e}"]
        for m in ["euler", "heun", "rk4", "ieuler", "trapz", "sympl"]:
            r += [fe(E[m][i]), fp_(P[m][i], 2)]
        rows.append(r)
    hdr = ["N", "τ (A)", "τ (C)"]
    for m in ["euler", "heun", "rk4", "ieuler", "trapz", "sympl"]:
        hdr += [f"E: {MNAMES[m]}", "p"]
    c["tab4"] = md_table(hdr, rows)
    rows = [[Nx[i], f"{taux[i]:.4e}", fe(Erk[i]), fp_(prk[i], 2)] for i in range(len(Nx))]
    c["tab4_rk4"] = md_table(["N", "τ", "E (РК4)", "p"], rows)
    c["rk4_plateau_err"] = Erk[kp]
    c["rk4_min_err"] = Erk.min()

    # Задача (13): рост модуля явными методами
    PB = LinProb([[0, -om], [om, 0]])
    Tb = 4 * np.pi / om
    ksb = np.arange(7)
    Nb = 10 * 2 ** ksb
    rows = []
    mod = {"euler": [], "heun": []}
    for N in Nb:
        tau = Tb / N
        r = [N, f"{tau:.4e}"]
        for m in ("euler", "heun"):
            Y = integrate(m, PB, [1.0, 0.0], tau, N)
            v = np.hypot(Y[-1, 0], Y[-1, 1])
            mod[m].append(v)
            r.append(f"{v:.6g}")
        rows.append(r)
    taub = Tb / Nb
    c["tab4b"] = md_table(["N", "τ", "|y_N| явный Эйлер", "|y_N| модиф. Эйлер"], rows)
    c["mod_slopes"] = {m: slope(taub, np.array(mod[m]) - 1.0, ksb >= 3) for m in mod}
    ys = np.logspace(-3, 1.2, 60)
    c["min_growth"] = {}
    for m in ("euler", "heun"):
        G = np.abs(STEPS[m](ScalarZ(1j * ys), 0.0, np.ones_like(ys, dtype=complex), 1.0))
        c["min_growth"][m] = float(np.min(G - 1) / 1.0) if False else float(np.min(G))


# --------------------------------------------------------------------------
# Часть 5. Области устойчивости
# --------------------------------------------------------------------------
STAB = ["euler", "heun", "rk4", "ieuler", "trapz"]


def G_of(method, z):
    z = np.asarray(z, complex)
    return STEPS[method](ScalarZ(z), 0.0, np.ones_like(z, dtype=complex), 1.0)


def boundary_point(method, direction, smax=8.0, ds=0.01):
    tol = 1e-13
    g = lambda s: float(np.abs(G_of(method, direction * s)))
    s = ds
    while s <= smax and g(s) <= 1 + tol:
        s += ds
    if s > smax:
        return np.nan
    lo, hi = s - ds, s
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if g(mid) <= 1 + tol:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def spectral_radius_step(method, P, tau):
    M = np.column_stack([STEPS[method](P, 0.0, np.array(e, float), tau) for e in ([1.0, 0.0], [0.0, 1.0])])
    return float(np.max(np.abs(np.linalg.eigvals(M)))), M


def part5(c, S):
    x = np.arange(-5.0, 3.0 + 1e-9, 0.01)
    y = np.arange(-5.0, 5.0 + 1e-9, 0.01)
    XX, YY = np.meshgrid(x, y)
    Z = XX + 1j * YY
    absG = {m: np.abs(G_of(m, Z)) for m in STAB}
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.5))
    axs = axs.ravel()
    for ax, m in zip(axs, STAB):
        ax.contourf(XX, YY, absG[m], levels=[0, 1], colors=["#a9c8ef"])
        ax.contour(XX, YY, absG[m], levels=[1], colors="k", linewidths=1.4)
        ax.axhline(0, color="gray", lw=0.6)
        ax.axvline(0, color="gray", lw=0.6)
        ax.set_aspect("equal")
        ax.set_title(f"{MNAMES[m]}: $|G(z)|\\leq 1$ (синее), $|G|=1$ (линия)", fontsize=9)
        ax.set_xlabel("Re $z$")
        ax.set_ylabel("Im $z$")
    axs[5].axis("off")
    axs[5].text(0.02, 0.5, "$z=\\lambda\\tau$; область строится численно:\n"
                "$G(z)$ = результат одного шага реализованного\nметода для $y'=zy$, $y_0=1$ (сетка 0.01).",
                fontsize=11, va="center")
    fig.subplots_adjust(hspace=0.35, wspace=0.25)
    savefig(fig, "fig05_stability_regions.png")
    zr = {m: -boundary_point(m, -1.0) for m in ("euler", "heun", "rk4")}
    zi = boundary_point("rk4", 1j)
    S["z_real_euler"], S["z_real_heun"], S["z_real_rk4"] = zr["euler"], zr["heun"], zr["rk4"]
    S["z_imag_rk4"] = zi
    # А-устойчивость: сетка левой полуплоскости + полярная выборка до |z|=1e8
    left = XX <= 0
    r = np.logspace(-3, 8, 400)
    ph = np.linspace(np.pi / 2, 3 * np.pi / 2, 181)
    Zp = (r[:, None] * np.exp(1j * ph[None, :]))
    astab = {}
    for m in ("ieuler", "trapz"):
        astab[m] = (float(absG[m][left].max()), float(np.abs(G_of(m, Zp)).max()))
    c["astab"] = astab
    S["limG_euler_impl"] = float(np.abs(G_of("ieuler", -1e12 + 0j)))
    S["limG_trapz"] = float(np.abs(G_of("trapz", -1e12 + 0j)))
    c["G_neg"] = {m: [(zz, float(np.abs(G_of(m, zz + 0j)))) for zz in (-1e1, -1e3, -1e6, -1e9, -1e12)]
                  for m in ("ieuler", "trapz")}
    # предельный шаг РК4 на задаче (14)
    om0 = c["om0"]
    P = Osc(om0)
    tau = 0.01 / om0
    while spectral_radius_step("rk4", P, tau)[0] <= 1 + 1e-12 and tau < 10 / om0:
        tau += 0.01 / om0
    lo, hi = tau - 0.01 / om0, tau
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if spectral_radius_step("rk4", P, mid)[0] <= 1 + 1e-12:
            lo = mid
        else:
            hi = mid
    tmax = 0.5 * (lo + hi)
    S["tau_max_rk4_osc"] = tmax
    c["tau_max_th"] = 2 * np.sqrt(2) / om0
    c["tau_max_relerr"] = abs(tmax - c["tau_max_th"]) / c["tau_max_th"]
    # второй способ: амплитуда за 20 периодов
    T0 = 2 * np.pi / om0
    amp = {}
    for fac in (0.99, 0.999, 1.001, 1.01):
        tt = fac * tmax
        N = int(round(20 * T0 / tt))
        Y = integrate("rk4", P, [1.0, 0.0], tt, N)
        amp[fac] = (N, float(np.max(np.hypot(Y[-1, 0], Y[-1, 1] / om0))))
    c["tmax_amp"] = amp


# --------------------------------------------------------------------------
# Часть 6. Осциллятор и маятник
# --------------------------------------------------------------------------
def pend_period(theta0, w0, N0=200, rtol=1e-7, nmax=12):
    """Период по двум последовательным нулям v (RK4), линейная интерполяция моментов."""
    w2 = w0 * w0
    prevT, T, N = None, None, N0
    for _ in range(nmax):
        tau = 2 * np.pi / (w0 * N)
        th, v, t = theta0, 0.0, 0.0
        zeros = []
        while len(zeros) < 2:
            k1t, k1v = v, -w2 * np.sin(th)
            k2t, k2v = v + tau / 2 * k1v, -w2 * np.sin(th + tau / 2 * k1t)
            k3t, k3v = v + tau / 2 * k2v, -w2 * np.sin(th + tau / 2 * k2t)
            k4t, k4v = v + tau * k3v, -w2 * np.sin(th + tau * k3t)
            th_n = th + tau / 6 * (k1t + 2 * k2t + 2 * k3t + k4t)
            v_n = v + tau / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            if v * v_n < 0:
                zeros.append(t - v * tau / (v_n - v))
            th, v, t = th_n, v_n, t + tau
        T = 2 * (zeros[1] - zeros[0])
        if prevT is not None and abs(T - prevT) / T < rtol:
            return T, tau, N
        prevT, N = T, 2 * N
    return T, tau, N


def part6(c, S):
    om0, th0 = c["om0"], c["th0"]
    P = Osc(om0)
    T0 = 2 * np.pi / om0
    tau = T0 / 20
    order = ["euler", "heun", "rk4", "ieuler", "trapz", "sympl"]
    # портреты: 5 периодов
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.5))
    axs = axs.ravel()
    ph = np.linspace(0, 2 * np.pi, 400)
    for ax, m in zip(axs, order):
        Y = integrate(m, P, [1.0, 0.0], tau, 100)
        ax.plot(np.cos(ph), -om0 * np.sin(ph), "k--", lw=0.8, label="точная орбита")
        ax.plot(Y[:, 0], Y[:, 1], ".-", ms=3, lw=0.8, label="расчёт")
        ax.plot(Y[0, 0], Y[0, 1], "go", ms=7, label="старт")
        ax.set_title(MNAMES[m], fontsize=10)
        ax.set_xlabel("$q$")
        ax.set_ylabel("$p$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Фазовые портреты, $\\tau=T_0/20$, 5 периодов, вариант {c['variant']}")
    savefig(fig, "fig06_phase_portraits.png")
    # энергия: 20 периодов
    Nsteps = 400
    t = tau * np.arange(Nsteps + 1)
    Efun = lambda Y: 0.5 * Y[:, 1] ** 2 + 0.5 * om0 ** 2 * Y[:, 0] ** 2
    runs = {m: integrate(m, P, [1.0, 0.0], tau, Nsteps) for m in order}
    E = {m: Efun(runs[m]) for m in order}
    Ys = runs["sympl"]
    Ee = Efun(Ys) - tau / 2 * om0 ** 2 * Ys[:, 0] * Ys[:, 1]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for m in order:
        axs[0].semilogy(t / T0, E[m] / E[m][0], label=MNAMES[m])
    axs[0].set_xlabel("$t/T_0$")
    axs[0].set_ylabel("$E(t)/E(0)$ (log)")
    axs[0].set_title("Полная энергия, $\\tau=T_0/20$")
    axs[0].grid(True, which="both", alpha=0.3)
    axs[0].legend(fontsize=8)
    dE = np.abs(Ee - Ee[0]) / Ee[0]
    axs[1].semilogy(t / T0, np.maximum(dE, 1e-19), label=r"$|\tilde E-\tilde E(0)|/\tilde E(0)$")
    axs[1].semilogy(t / T0, np.maximum(np.abs(E["sympl"] - E["sympl"][0]) / E["sympl"][0], 1e-19), label="$|E-E(0)|/E(0)$")
    axs[1].set_xlabel("$t/T_0$")
    axs[1].set_ylabel("относительное отклонение (log)")
    axs[1].set_title("Симплектический Эйлер: $E$ и модифицированная $\\tilde E$")
    axs[1].grid(True, which="both", alpha=0.3)
    axs[1].legend(fontsize=8)
    savefig(fig, "fig07_energy.png")
    S["E_drift_euler_expl"] = abs(E["euler"][-1] - E["euler"][0]) / E["euler"][0]
    S["E_drift_trapz"] = abs(E["trapz"][-1] - E["trapz"][0]) / E["trapz"][0]
    S["E_drift_sympl"] = abs(E["sympl"][-1] - E["sympl"][0]) / E["sympl"][0]
    S["Emod_drift_sympl"] = float(np.max(np.abs(Ee - Ee[0]) / Ee[0]))
    c["E_end"] = {m: E[m][-1] / E[m][0] for m in order}
    c["E_maxdev_sympl"] = float(np.max(np.abs(E["sympl"] - E["sympl"][0]) / E["sympl"][0]))
    # устойчивость симплектического Эйлера
    rows = []
    for wt in (0.1, 0.5, 1.0, 1.5, 1.9, 1.99, 2.0, 2.01, 2.1, 2.5):
        tt = wt / om0
        rho, M = spectral_radius_step("sympl", P, tt)
        with np.errstate(all="ignore"):
            Yb = integrate("sympl", P, [1.0, 0.0], tt, 2000)
        rows.append([wt, f"{np.linalg.det(M):.12f}", f"{np.trace(M):.6f}", f"{rho:.9f}",
                     f"{np.max(np.abs(Yb[:, 0])):.4g}"])
    c["tab_sympl_stab"] = md_table(["ω0·τ", "det M", "tr M", "ρ(M)", "max|q_n|, 2000 шагов"], rows)
    # маятник
    Tn, taup, Np = pend_period(th0, om0)
    Te = 4 / om0 * ellipk(np.sin(th0 / 2) ** 2)
    S["T_pend_num"], S["T_pend_ell"] = Tn, Te
    c["pend"] = dict(tau=taup, N=Np, rel=abs(Tn - Te) / Te)
    # проверка: правило трапеций + Ньютон на задаче (15)
    PP = Pend(om0)
    tauT = Te / 4000
    Y = integrate("trapz", PP, [th0, 0.0], tauT, int(2.3 * Te / tauT))
    v = Y[:, 1]
    tt = tauT * np.arange(len(v))
    zs = [tt[i] - v[i] * tauT / (v[i + 1] - v[i]) for i in range(1, len(v) - 1) if v[i] * v[i + 1] < 0]
    c["pend_newton"] = dict(T=2 * (zs[1] - zs[0]), maxit=PP.maxit)
    # зависимость T(theta0)
    ths = np.concatenate([[0.01, 0.05], np.linspace(0.1, 3.0, 30)])
    Tnum = np.array([pend_period(a_, om0)[0] for a_ in ths])
    Tell = 4 / om0 * ellipk(np.sin(ths / 2) ** 2)
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axs[0].plot(ths, Tell, "-", label="формула (23): $4K(m)/\\omega_0$")
    axs[0].plot(ths, Tnum, "o", ms=4, label="численно (РК4, нули $v$)")
    axs[0].axhline(2 * np.pi / om0, color="gray", ls="--", label="$2\\pi/\\omega_0$")
    axs[0].set_xlabel("амплитуда $\\theta_0$, рад")
    axs[0].set_ylabel("период $T$")
    axs[0].set_title("Период маятника")
    axs[0].grid(alpha=0.3)
    axs[0].legend()
    axs[1].semilogy(ths, np.abs(Tnum - Tell) / Tell, "o-", ms=4)
    axs[1].set_xlabel("амплитуда $\\theta_0$, рад")
    axs[1].set_ylabel("$|T_{num}-T_{ell}|/T_{ell}$ (log)")
    axs[1].set_title("Расхождение с формулой (23)")
    axs[1].grid(True, which="both", alpha=0.3)
    savefig(fig, "fig08_pendulum_period.png")
    c["pend_tab"] = md_table(["θ0", "T числ.", "T (23)", "отн. разность"],
                             [[f"{a_:.3f}", f"{x_:.8f}", f"{y_:.8f}", f"{abs(x_ - y_) / y_:.2e}"]
                              for a_, x_, y_ in zip(ths[::4], Tnum[::4], Tell[::4])])
    c["pend_small"] = (ths[0], Tnum[0], Tell[0], 2 * np.pi / om0)
    c["pend_maxrel"] = float(np.max(np.abs(Tnum - Tell) / Tell))


# --------------------------------------------------------------------------
SUMMARY_KEYS = [
    "variant", "p_forward", "p_central", "p_five", "h_opt_central_meas", "h_opt_central_theory",
    "eps_min_central", "p_rect_left", "p_midpoint", "p_trapezoid", "p_simpson", "ratio_trap_mid",
    "N_simpson_plateau", "p_bvp_inf", "p_bvp_l2", "p_resid_interior", "p_resid_boundary",
    "p_euler_expl", "p_heun", "p_rk4", "p_euler_impl", "p_trapz", "p_sympl", "tau_rk4_plateau",
    "z_real_euler", "z_real_heun", "z_real_rk4", "z_imag_rk4", "limG_euler_impl", "limG_trapz",
    "tau_max_rk4_osc", "E_drift_euler_expl", "E_drift_trapz", "E_drift_sympl", "Emod_drift_sympl",
    "T_pend_num", "T_pend_ell",
]


def write_summary(S):
    lines = []
    for k in SUMMARY_KEYS:
        v = S[k]
        lines.append(f"{k} = {int(v)}" if k in ("variant",) else f"{k} = {float(v):.6g}")
    (RES / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, default=1, help="номер варианта 1..16")
    args = ap.parse_args()
    if args.variant not in VARIANTS:
        raise SystemExit("variant must be 1..16")
    FIGS.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    c = setup(args.variant)
    S = {"variant": args.variant}
    for name, fn in [("часть 1", part1), ("часть 2", part2), ("краевая задача", part3),
                     ("часть 5 (ОДУ)", part4), ("часть 6 (устойчивость)", part5), ("часть 7", part6)]:
        print("...", name, flush=True)
        fn(c, S)
    write_summary(S)
    tables = []
    for key, title in [("tab1_full", "Часть 1: производные"), ("tab2", "Часть 2: квадратуры"),
                       ("tab3", "Краевая задача"), ("tab4", "ОДУ, порядки"),
                       ("tab4_rk4", "РК4, продолжение"), ("tab4b", "Задача (13)"),
                       ("tab_sympl_stab", "Симплектический Эйлер: устойчивость"), ("pend_tab", "Маятник")]:
        tables.append(f"## {title}\n\n{c[key]}\n")
    (RES / "tables.md").write_text("\n".join(tables), encoding="utf-8")
    import report
    report.build(c, S, ROOT / "README.md")
    print("Готово: figs/, results/summary.txt, results/tables.md, README.md")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE))
    main()
