import io
import json
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from ahp_model import (eigen_weights, consistency, ahp, load_matrix,
                       load_alternatives, aggregate_geometric)

BASE = os.path.dirname(os.path.abspath(__file__))
PROFILES_DIR = os.path.join(BASE, "evaluadores")
st.set_page_config(page_title="AHP - Decisión Multicriterio", layout="wide")

SAATY = [9, 8, 7, 6, 5, 4, 3, 2, 1,
         1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 6, 1 / 7, 1 / 8, 1 / 9]
MEANING = {1: "Igual importancia", 3: "Moderada", 5: "Fuerte",
           7: "Muy fuerte", 9: "Extrema"}
PLACEHOLDER = {
    "Criterios": [
        "C_1 Impacto en el Cronograma y Viabilidad Técnica (Empresa / Contratistas)",
        "C_2 Sostenibilidad Financiera - CAPEX/OPEX (Empresa / Accionistas)",
        "C_3 Licencia Social y Paz Laboral (Comunidades / Sindicatos)",
        "C_4 Cumplimiento Regulatorio y Ambiental (Estado / Fiscalizadores)",
    ],
    "Alternativas": [
        "A_1 Acuerdo de Valor Compartido e Integración Técnica (Enfoque MGA)",
        "A_2 Acuerdo Transaccional Asistencialista (Enfoque Tradicional)",
        "A_3 Rediseño Mayor de Infraestructura (Mitigación Total)",
        "A_4 Imposición Legal y Contractual (Postura Defensiva)",
    ],
}

st.title("Análisis Jerárquico (AHP) - Modelo de decisión")
st.caption("Juicios por pares en escala de Saaty, pesos por vector propio, "
           "validación de consistencia (CR ≤ 0.10) y análisis de sensibilidad.")


def saaty_label(v, a, b):
    v = parse_saaty(v)
    if v == 1:
        return "1 - Igual importancia"
    if v > 1:
        return f"{v:g} - {a} más importante que {b}"
    return f"1/{1 / v:g} - {b} más importante que {a}"


def parse_saaty(v):
    if isinstance(v, str):
        m = re.match(r"^\s*([0-9]+)\s*/\s*([0-9]+)", v)
        if m:
            v = float(m.group(1)) / float(m.group(2))
        else:
            m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)", v)
            v = float(m.group(1)) if m else 1.0
    else:
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 1.0
    if v not in SAATY:
        v = SAATY[int(np.argmin([abs(x - v) for x in SAATY]))]
    return v


def saaty_index(v):
    return SAATY.index(parse_saaty(v))


def init_state():
    st.session_state.setdefault("criteria_names", PLACEHOLDER["Criterios"].copy())
    st.session_state.setdefault("alt_names", PLACEHOLDER["Alternativas"].copy())
    if not any(k.startswith("j_c_") for k in st.session_state):
        load_demo()


def set_keys_from_matrix(A, key_fn):
    n = A.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            v = float(A[i, j])
            if v not in SAATY:
                v = SAATY[int(np.argmin([abs(x - v) for x in SAATY]))]
            st.session_state[key_fn(i, j)] = v


def consistent_matrix(weights):
    n = len(weights)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j] = weights[i] / weights[j]
    return A


def demo_matrices(nc, na):
    w_c = [0.45, 0.30, 0.15, 0.10][:nc]
    w_a = [[0.40, 0.10, 0.35, 0.15],
           [0.30, 0.25, 0.15, 0.30],
           [0.45, 0.25, 0.20, 0.10],
           [0.20, 0.15, 0.40, 0.25]]
    return consistent_matrix(w_c), [consistent_matrix(x[:na]) for x in w_a[:nc]]


def load_demo():
    st.session_state.criteria_names = PLACEHOLDER["Criterios"].copy()
    st.session_state.alt_names = PLACEHOLDER["Alternativas"].copy()
    try:
        C, cn = load_matrix(os.path.join(BASE, "ejemplo.xlsx"), "Criterios")
        am, labels = load_alternatives(os.path.join(BASE, "ejemplo.xlsx"),
                                       exclude="Criterios")
    except Exception:
        C, am = demo_matrices(len(PLACEHOLDER["Criterios"]),
                              len(PLACEHOLDER["Alternativas"]))
        cn = PLACEHOLDER["Criterios"]
        labels = [PLACEHOLDER["Alternativas"]] * len(cn)
    st.session_state.criteria_names = cn
    st.session_state.alt_names = labels[0]
    set_keys_from_matrix(C, lambda i, j: f"j_c_{i}_{j}")
    for k, A in enumerate(am):
        set_keys_from_matrix(A, lambda i, j, k=k: f"j_a_{k}_{i}_{j}")


def profile_path(nombre):
    safe = re.sub(r"[^\w\- ]", "_", nombre.strip())
    return os.path.join(PROFILES_DIR, f"{safe}.json")


def list_profiles():
    if not os.path.isdir(PROFILES_DIR):
        return []
    return sorted(os.path.splitext(f)[0] for f in os.listdir(PROFILES_DIR)
                  if f.endswith(".json"))


def read_profile(nombre):
    with open(profile_path(nombre), encoding="utf-8") as f:
        return json.load(f)


def save_profile(nombre):
    nombre = nombre.strip()
    if not nombre:
        st.error("Ingrese un nombre para el evaluador.")
        return
    cn = st.session_state.criteria_names
    an = st.session_state.alt_names
    data = {"nombre": nombre, "criterios": cn, "alternativas": an,
            "jc": {}, "ja": {}}
    for i in range(len(cn)):
        for j in range(i + 1, len(cn)):
            data["jc"][f"{i}_{j}"] = parse_saaty(
                st.session_state.get(f"j_c_{i}_{j}", 1.0))
    for k in range(len(cn)):
        for i in range(len(an)):
            for j in range(i + 1, len(an)):
                data["ja"][f"{k}_{i}_{j}"] = parse_saaty(
                    st.session_state.get(f"j_a_{k}_{i}_{j}", 1.0))
    os.makedirs(PROFILES_DIR, exist_ok=True)
    with open(profile_path(nombre), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    st.session_state["ev_saved"] = nombre
    st.rerun()


def load_profile(nombre):
    data = read_profile(nombre)
    st.session_state.criteria_names = data["criterios"]
    st.session_state.alt_names = data["alternativas"]
    for key, v in data["jc"].items():
        st.session_state[f"j_c_{key}"] = v
    for key, v in data["ja"].items():
        st.session_state[f"j_a_{key}"] = v
    st.rerun()


def delete_profile(nombre):
    path = profile_path(nombre)
    if os.path.exists(path):
        os.remove(path)
    st.rerun()


def matrix_from_pairs(names, pairs):
    n = len(names)
    A = np.ones((n, n))
    for key, v in pairs.items():
        parts = [int(x) for x in key.split("_")]
        i, j = parts[-2], parts[-1]
        if i < n and j < n:
            A[i, j] = float(v)
            A[j, i] = 1.0 / float(v)
    return A


def names_editor(title, state_key):
    singular = title[:-1] if title.endswith("s") else title
    edited = st.data_editor(
        pd.DataFrame({title: st.session_state[state_key]}),
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        key=f"names_{state_key}",
        column_config={title: st.column_config.TextColumn(
            title, default=f"{singular} {len(st.session_state[state_key]) + 1}")},
    )
    raw = edited.iloc[:, 0].tolist()
    names = []
    for i, v in enumerate(raw):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            names.append(f"{singular} {i + 1}")
        else:
            s = str(v).strip()
            names.append(s if s else f"{singular} {i + 1}")
    if len(names) < 2:
        st.error(f"Se necesitan al menos 2 {title.lower()}.")
        names = st.session_state[state_key]
    elif len(set(names)) != len(names):
        st.warning(f"Hay nombres duplicados en {title.lower()}; corríjalos para "
                   f"evitar resultados ambiguos.")
    st.session_state[state_key] = names
    return names


def pairwise_editor(names, key_fn, columns=2):
    n = len(names)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    A = np.ones((n, n))
    if not pairs:
        return A
    ncol = 1 if n <= 2 else columns
    for idx in range(0, len(pairs), ncol):
        cols = st.columns(ncol)
        for ci in range(ncol):
            k = idx + ci
            if k >= len(pairs):
                break
            i, j = pairs[k]
            a, b = names[i], names[j]
            with cols[ci]:
                v = st.selectbox(
                    f"{a} vs {b}",
                    SAATY,
                    index=saaty_index(st.session_state.get(key_fn(i, j), 1.0)),
                    key=key_fn(i, j),
                    format_func=lambda x, a=a, b=b: saaty_label(x, a, b),
                )
            v = parse_saaty(v)
            A[i, j] = v
            A[j, i] = 1.0 / v
    return A


def show_consistency(A, label):
    c = consistency(A)
    ok = c["cr"] <= 0.10
    st.metric(label, f"CR = {c['cr']:.3f}",
              delta="Consistente" if ok else "Revisar juicios",
              delta_color="normal" if ok else "inverse")
    if not ok:
        st.error(f"CR = {c['cr']:.3f} > 0.10: los juicios son inconsistentes. "
                 f"Modifique algunos pares (λmax = {c['lambda_max']:.3f}).")


def matrix_view(A, names):
    with st.expander("Ver la matriz generada por los juicios"):
        st.dataframe(pd.DataFrame(A, index=names, columns=names)
                     .style.format("{:.3f}"), width="stretch")


def ingest_matrices(uploaded):
    ext = uploaded.name.split(".")[-1]
    if ext == "csv":
        c_df = pd.read_csv(uploaded, index_col=0)
        alt_dfs = {}
    else:
        xl = pd.ExcelFile(uploaded)
        all_dfs = {s: pd.read_excel(uploaded, sheet_name=s, index_col=0)
                   for s in xl.sheet_names}
        if "Criterios" not in all_dfs:
            raise ValueError("Falta la hoja 'Criterios'.")
        c_df = all_dfs.pop("Criterios")
        alt_dfs = all_dfs
    C = c_df.to_numpy(dtype=float)
    cn = list(c_df.index.astype(str))
    am = [m.to_numpy(dtype=float) for m in alt_dfs.values()]
    labels = [list(m.index.astype(str)) for m in alt_dfs.values()]
    return C, cn, am, labels


def upload_section():
    st.subheader("Cargar matrices")
    st.info("Excel o CSV con matrices cuadradas (nombres en primera fila y "
            "columna). La hoja 'Criterios' es la matriz de criterios; cada hoja "
            "adicional, la matriz de una alternativa por criterio.")
    up = st.file_uploader("Archivo de matrices", type=["xlsx", "xls", "csv"],
                          key="up_main")
    if up is None:
        return
    try:
        C, cn, am, labels = ingest_matrices(up)
        if any(l != labels[0] for l in labels):
            st.warning("Las alternativas difieren entre hojas; se usan las de "
                       "la primera.")
        st.session_state.criteria_names = cn
        st.session_state.alt_names = labels[0]
        set_keys_from_matrix(C, lambda i, j: f"j_c_{i}_{j}")
        for k, A in enumerate(am):
            set_keys_from_matrix(A, lambda i, j, k=k: f"j_a_{k}_{i}_{j}")
        st.success(f"Cargadas {len(am)} matrices de alternativas. Ajuste los "
                   f"juicios por pares si lo desea.")
    except Exception as e:
        st.error(f"Error al leer el archivo: {e}")


def criteria_section():
    st.subheader("1. Criterios de decisión")
    criteria_names = names_editor("Criterios", "criteria_names")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("**Comparaciones por pares (importancia relativa)**")
        cmat = pairwise_editor(criteria_names, lambda i, j: f"j_c_{i}_{j}")
        matrix_view(cmat, criteria_names)
    with c2:
        show_consistency(cmat, "Consistencia criterios")
        wc, lam = eigen_weights(cmat)
        st.dataframe(pd.DataFrame({"Criterio": criteria_names, "Peso": wc})
                     .style.format({"Peso": "{:.3f}"}), width="stretch",
                     hide_index=True)
    st.bar_chart(pd.Series(wc, index=criteria_names))
    return cmat, wc


def alternatives_section(criteria_names):
    st.subheader("2. Preferencias entre alternativas (por criterio)")
    alt_names = names_editor("Alternativas", "alt_names")
    alt_mats = {}
    expanded = len(criteria_names) <= 4
    for k, name in enumerate(criteria_names):
        with st.expander(f"{k + 1}. {name} - ¿qué alternativa prefiere?",
                         expanded=expanded):
            c1, c2 = st.columns([2, 1])
            with c1:
                st.markdown("**Comparaciones por pares (alternativas)**")
                A = pairwise_editor(alt_names,
                                    lambda i, j, k=k: f"j_a_{k}_{i}_{j}")
                alt_mats[k] = A
                matrix_view(A, alt_names)
            with c2:
                show_consistency(A, f"Consistencia '{name}'")
                w = eigen_weights(A)[0]
                st.dataframe(pd.DataFrame({"Alternativa": alt_names, "Peso": w})
                             .style.format({"Peso": "{:.3f}"}), width="stretch",
                             hide_index=True)
    return alt_mats, alt_names


def global_section(cmat, alt_mats, alt_names, criteria_names):
    st.subheader("3. Prioridad global")
    result = ahp(cmat, [alt_mats[k] for k in range(len(criteria_names))])
    prio = pd.Series(result["priorities"], index=alt_names)
    order = prio.sort_values(ascending=False)
    cols = st.columns(len(order))
    for col, (name, p) in zip(cols, order.items()):
        col.metric(name, f"{p:.3f}",
                   delta="1.º" if p == order.iloc[0] else None)
    st.bar_chart(prio)
    return result


def sensitivity_tab(result, criteria_names, alt_names):
    st.divider()
    st.subheader("Análisis de sensibilidad")
    if len(criteria_names) < 2:
        st.info("Se necesitan al menos 2 criterios.")
        return
    i = criteria_names.index(st.selectbox("Criterio que varía", criteria_names,
                                          key="sens_crit"))
    base_w = result["w_criteria"][i]
    weights = np.linspace(0.0, 1.0, 101)
    grid = np.zeros((len(weights), len(result["priorities"])))
    for r, x in enumerate(weights):
        w = result["w_criteria"].copy()
        w[i] = x
        if w.sum() == 0:
            grid[r, :] = np.nan
        else:
            grid[r, :] = result["w_alternatives"] @ (w / w.sum())

    fig, ax = plt.subplots(figsize=(9, 4))
    for a in range(grid.shape[1]):
        ax.plot(weights, grid[:, a], label=alt_names[a], lw=2)
    ax.axvline(base_w, color="gray", ls="--", lw=1)
    ax.text(base_w, 0.95, f"peso base {base_w:.2f}", ha="center", fontsize=9,
            color="gray", transform=ax.get_xaxis_transform())
    ax.set_xlabel(f"Peso de '{criteria_names[i]}' (el resto se renormaliza)")
    ax.set_ylabel("Prioridad global")
    ax.set_ylim(0, 1)
    ax.legend(loc="center right")
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    st.caption("La línea discontinua marca el peso actual. Donde las curvas se "
               "cruzan, cambiaría la alternativa ganadora.")


def export_section(result, criteria_names, alt_names):
    st.divider()
    st.subheader("Exportar resultados")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame({"Criterio": criteria_names,
                      "Peso": result["w_criteria"]}).to_excel(
            w, sheet_name="Criterios", index=False)
        alt = pd.DataFrame(result["w_alternatives"], index=alt_names,
                           columns=criteria_names)
        alt["Prioridad global"] = result["priorities"]
        alt.to_excel(w, sheet_name="Alternativas")
        pd.DataFrame({"Criterio": criteria_names,
                      "CR": result["cr_alternatives"]}).to_excel(
            w, sheet_name="Consistencia", index=False)
    st.download_button("Descargar resultados (Excel)", buf.getvalue(),
                       file_name="resultados_ahp.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def evaluators_sidebar():
    st.sidebar.header("Evaluadores")
    ev_nombre = st.sidebar.text_input("Nombre del evaluador", key="ev_nombre")
    if st.sidebar.button("Guardar evaluador actual", use_container_width=True):
        save_profile(ev_nombre)
    if st.session_state.get("ev_saved"):
        st.sidebar.caption(f"Guardado: {st.session_state['ev_saved']}")

    st.sidebar.divider()
    profiles = list_profiles()
    if profiles:
        ev_cargar = st.sidebar.selectbox("Evaluador guardado",
                                         ["— Seleccionar —"] + profiles,
                                         key="ev_cargar")
        if st.sidebar.button("Cargar", use_container_width=True):
            if ev_cargar.startswith("—"):
                st.sidebar.warning("Seleccione un evaluador.")
            else:
                load_profile(ev_cargar)

        ev_borrar = st.sidebar.selectbox("Eliminar evaluador",
                                         ["— Seleccionar —"] + profiles,
                                         key="ev_borrar")
        if st.sidebar.button("Eliminar", use_container_width=True):
            if ev_borrar.startswith("—"):
                st.sidebar.warning("Seleccione un evaluador.")
            else:
                delete_profile(ev_borrar)
    else:
        st.sidebar.caption("Aún no hay evaluadores guardados.")


def group_section():
    st.divider()
    st.subheader("Análisis de grupo (múltiples evaluadores)")
    profiles = list_profiles()
    if not profiles:
        st.info("Guarde al menos dos evaluadores en el panel lateral para "
                "agregar sus juicios.")
        return
    sel = st.multiselect("Evaluadores incluidos en el análisis", profiles,
                         key="group_sel")
    if len(sel) < 2:
        st.info("Seleccione al menos 2 evaluadores.")
        return

    data_list = [read_profile(n) for n in sel]
    cn = data_list[0]["criterios"]
    an = data_list[0]["alternativas"]
    compat = [d["nombre"] for d in data_list
              if d["criterios"] != cn or d["alternativas"] != an]
    if compat:
        st.warning(f"Los siguientes evaluadores no comparten la misma "
                   f"estructura de criterios/alternativas y se excluyen: "
                   f"{', '.join(compat)}")
        data_list = [d for d in data_list if d["criterios"] == cn
                     and d["alternativas"] == an]
        if len(data_list) < 2:
            st.info("Se necesitan al menos 2 evaluadores compatibles.")
            return

    method = st.radio("Método de agregación",
                      ["AIJ - media geométrica de los juicios",
                       "AIP - promedio de los pesos"],
                      horizontal=True, key="group_method")

    C_list = [matrix_from_pairs(cn, d["jc"]) for d in data_list]
    alt_ev = [[matrix_from_pairs(an, {k: v for k, v in d["ja"].items()
                                      if k.startswith(f"{i}_")})
               for i in range(len(cn))] for d in data_list]

    w_c_ev = np.array([eigen_weights(C)[0] for C in C_list])
    cr_ev = np.array([consistency(C)["cr"] for C in C_list])
    S_ev = np.array([[eigen_weights(A)[0]
                      for A in alt_ev[e]] for e in range(len(data_list))])
    prio_ev = np.array([S_ev[e] @ w_c_ev[e] for e in range(len(data_list))])

    if method.startswith("AIJ"):
        C_agg = aggregate_geometric(C_list)
        w_c = eigen_weights(C_agg)[0]
        cr_c = consistency(C_agg)["cr"]
        S = np.column_stack([eigen_weights(aggregate_geometric(
            [alt_ev[e][k] for e in range(len(data_list))]))[0]
            for k in range(len(cn))])
        prio = S @ w_c
        cr_alt = np.mean([consistency(aggregate_geometric(
            [alt_ev[e][k] for e in range(len(data_list))]))["cr"]
            for k in range(len(cn))])
    else:
        w_c = w_c_ev.mean(axis=0)
        S = S_ev.mean(axis=0)
        prio = prio_ev.mean(axis=0)
        cr_c = cr_ev.mean()
        cr_alt = np.mean([consistency(A)["cr"]
                          for ev in alt_ev for A in ev])

    st.markdown(f"**Agregado ({len(data_list)} evaluadores)**")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("CR criterios agregados", f"{cr_c:.3f}",
                  delta="Consistente" if cr_c <= 0.10 else "Inconsistente",
                  delta_color="normal" if cr_c <= 0.10 else "inverse")
    with c2:
        order = np.argsort(prio)[::-1]
        st.metric("Alternativa ganadora del grupo",
                  f"{an[order[0]]}", f"{prio[order[0]]:.3f}")

    st.markdown("**Pesos de criterios por evaluador**")
    df_c = pd.DataFrame(w_c_ev.T, index=cn,
                        columns=[d["nombre"] for d in data_list])
    df_c["Agregado"] = w_c
    st.dataframe(df_c.style.format("{:.3f}"), width="stretch")

    st.markdown("**Prioridad global por evaluador**")
    df_p = pd.DataFrame(prio_ev.T, index=an,
                        columns=[d["nombre"] for d in data_list])
    df_p["Agregado"] = prio
    st.dataframe(df_p.style.format("{:.3f}"), width="stretch")

    st.markdown("**Consistencia por evaluador**")
    df_cr = pd.DataFrame({"Criterios": cr_ev,
                          "Alternativas (prom.)":
                          [np.mean([consistency(A)["cr"] for A in ev])
                           for ev in alt_ev]},
                         index=[d["nombre"] for d in data_list])
    st.dataframe(df_cr.style.format("{:.3f}"), width="stretch")

    st.bar_chart(df_p["Agregado"].sort_values(ascending=False))


def saaty_help():
    with st.expander("Escala de Saaty (importancia relativa)"):
        for k, v in MEANING.items():
            st.markdown(f"**{k}** - {v}")
        st.markdown("Los valores intermedios (2, 4, 6, 8) son matices entre "
                    "dos niveles. El recíproco se genera automáticamente.")


def main():
    init_state()
    with st.sidebar:
        st.header("Datos")
        mode = st.radio("Modo de entrada",
                        ["Comparaciones por pares", "Subir archivo"],
                        key="mode_radio")
        if st.button("Restablecer ejemplo", use_container_width=True):
            load_demo()
            st.rerun()
        saaty_help()

    evaluators_sidebar()

    if mode == "Subir archivo":
        upload_section()
        st.divider()

    cmat, wc = criteria_section()
    alt_mats, alt_names = alternatives_section(st.session_state.criteria_names)
    result = global_section(cmat, alt_mats, alt_names,
                            st.session_state.criteria_names)
    sensitivity_tab(result, st.session_state.criteria_names, alt_names)
    export_section(result, st.session_state.criteria_names, alt_names)
    group_section()


if __name__ == "__main__":
    main()
