"""
Simulador do Teorema Central do Limite
3ª Prova de Probabilidade — DEST UFMG  |  Prof.ª Denise Duarte
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import norm
import streamlit as st

# ── Página ────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="TCL — DEST UFMG", page_icon="📊", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background-color: #3c3c3c; }
[data-testid="stHeader"]           { background: transparent; }
[data-testid="stSidebar"]          { background-color: #2a2a2a; }
html, body, [class*="st-"], h1, h2, h3, p, label { color: #e0e0e0 !important; }
[data-testid="metric-container"] {
    background-color: #505050 !important;
    border: 1px solid #666 !important;
    border-radius: 8px;
    padding: 1rem !important;
}
div.stButton > button {
    background-color: #4a90e2 !important;
    color: white !important;
    font-weight: 600;
    border-radius: 6px;
    border: none;
    width: 100%;
}
div.stButton > button:hover { background-color: #357abd !important; }
.comment-box {
    background-color: #2a2a2a;
    border-left: 4px solid #4a90e2;
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.25rem;
    margin-top: .5rem;
    color: #d0d0d0 !important;
    font-size: .9rem;
    line-height: 1.7;
}
</style>
""", unsafe_allow_html=True)


# ── Funções estatísticas ──────────────────────────────────────────────────────

def parametros_teoricos(dist, pa, pb):
    if dist == "Bernoulli":
        return pa, np.sqrt(pa * (1 - pa))
    elif dist == "Exponencial":
        return 1 / pa, 1 / pa
    else:
        return (pa + pb) / 2, (pb - pa) / np.sqrt(12)


def gerar_amostras(dist, pa, pb, m, n):
    if dist == "Bernoulli":
        return np.random.binomial(n=1, p=pa, size=(m, n)).astype(float)
    elif dist == "Exponencial":
        return np.random.exponential(scale=1 / pa, size=(m, n))
    else:
        return np.random.uniform(low=pa, high=pb, size=(m, n))


def estilizar_ax(ax):
    ax.set_facecolor("#3c3c3c")
    for spine in ax.spines.values():
        spine.set_color("#e0e0e0")
    ax.tick_params(colors="#e0e0e0", labelsize=8.5)
    ax.xaxis.label.set_color("#e0e0e0")
    ax.yaxis.label.set_color("#e0e0e0")
    ax.title.set_color("#e0e0e0")
    ax.grid(axis="y", color="#505050", linewidth=0.5)


def construir_figura(titulo, amostras, medias, mu, sigma, sigma_xbar, n):
    fig = plt.figure(figsize=(15, 4.5), facecolor="#3c3c3c")
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.28)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    for ax in axes:
        estilizar_ax(ax)

    # Painel 1 — letra (b) do enunciado: histograma da amostra da distribuição original
    axes[0].hist(amostras.flatten(), bins=30, color="#60a5fa",
                 alpha=0.85, density=True, edgecolor="none")
    axes[0].set_title(f"(b) Distribuição Original\n{titulo}",
                      fontweight="bold", fontsize=9)
    axes[0].set_xlabel("Valor da variável")
    axes[0].set_ylabel("Densidade")

    # Painel 2 — letra (d) do enunciado: histograma das m médias amostrais + curva Normal teórica
    axes[1].hist(medias, bins=40, color="#f87171",
                 alpha=0.85, density=True, edgecolor="none", label="Médias amostrais")
    x = np.linspace(medias.min(), medias.max(), 200)
    axes[1].plot(x, norm.pdf(x, mu, sigma_xbar), color="white", lw=2.2,
                 label=f"Normal teórica  N(μ={mu:.3f}, σ/√n={sigma_xbar:.4f})")
    axes[1].set_title(f"(d) Médias Amostrais vs. Normal Teórica  (n = {n})",
                      fontweight="bold", fontsize=9)
    axes[1].set_xlabel("Média amostral  (x̄)")
    leg1 = axes[1].legend(fontsize=7.5, facecolor="#3c3c3c", edgecolor="#888", loc="upper right")
    for t in leg1.get_texts(): t.set_color("#e0e0e0")

    # Painel 3 — letra (d) do enunciado: padronização Z = (x̄ − μ) / (σ/√n) vs N(0,1)
    z = (medias - mu) / sigma_xbar
    axes[2].hist(z, bins=40, color="#34d399",
                 alpha=0.85, density=True, edgecolor="none", label="Z = (x̄ − μ) / (σ/√n)")
    z_lin = np.linspace(-4, 4, 200)
    axes[2].plot(z_lin, norm.pdf(z_lin, 0, 1), color="white", lw=2.2, label="Normal(0, 1)")
    axes[2].set_title("(d) Padronização Z  vs  Normal(0, 1)",
                      fontweight="bold", fontsize=9)
    axes[2].set_xlabel("Z  (desvios padrão)")
    leg2 = axes[2].legend(fontsize=7.5, facecolor="#3c3c3c", edgecolor="#888", loc="upper right")
    for t in leg2.get_texts(): t.set_color("#e0e0e0")

    fig.tight_layout(pad=1.4)
    return fig


def exibir_metricas(mu, sigma, se, m_emp, s_emp):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Média teórica (μ)",        f"{mu:.4f}")
    c2.metric("Desvio padrão (σ)",        f"{sigma:.4f}")
    c3.metric("Erro padrão (σ/√n)",       f"{se:.4f}")
    c4.metric("Média empírica (x̄)",       f"{m_emp:.4f}", delta=f"{m_emp - mu:+.4f} vs μ")
    c5.metric("D.P. empírico das médias", f"{s_emp:.4f}", delta=f"{s_emp - se:+.4f} vs σ/√n")


def comentario(texto):
    st.markdown(f'<div class="comment-box">💬 {texto}</div>', unsafe_allow_html=True)


def rodar_simulacao(dist, param_a, param_b, n, m):
    """Executa todos os cálculos e devolve os resultados prontos para exibição."""
    if dist == "Bernoulli":
        # Exatamente os dois cenários pedidos no enunciado: p < 0,1  e  p = 0,5
        cenarios = [
            (f"Bernoulli (p = {param_a:.2f})  — evento raro  (p < 0,1)", param_a),
            ("Bernoulli (p = 0,50)  — moeda justa", 0.50),
        ]
        resultados = []
        for titulo, p in cenarios:
            mu, sigma = p, np.sqrt(p * (1 - p))
            amostras  = gerar_amostras("Bernoulli", p, None, m, n)
            medias    = amostras.mean(axis=1)
            se        = sigma / np.sqrt(n)
            resultados.append(dict(
                titulo=titulo,
                fig=construir_figura(titulo, amostras, medias, mu, sigma, se, n),
                mu=mu, sigma=sigma, se=se,
                m_emp=float(medias.mean()), s_emp=float(medias.std()),
            ))
        return {"tipo": "bernoulli", "resultados": resultados, "param_a": param_a}
    else:
        mu, sigma = parametros_teoricos(dist, param_a, param_b)
        amostras  = gerar_amostras(dist, param_a, param_b, m, n)
        medias    = amostras.mean(axis=1)
        se        = sigma / np.sqrt(n)
        titulo = (f"Exponencial (λ = {param_a:.2f})" if dist == "Exponencial"
                  else f"Uniforme (a = {param_a:.1f}, b = {param_b:.1f})")
        return {
            "tipo": dist.lower(),
            "fig": construir_figura(titulo, amostras, medias, mu, sigma, se, n),
            "titulo": titulo,
            "mu": mu, "sigma": sigma, "se": se,
            "m_emp": float(medias.mean()), "s_emp": float(medias.std()),
            "param_a": param_a, "param_b": param_b,
        }


# ── Cabeçalho ─────────────────────────────────────────────────────────────────
st.markdown("# Teorema Central do Limite — Simulador Interativo")
st.markdown("**3ª Prova de Probabilidade · DEST UFMG · Prof.ª Denise Duarte · Aluno: Raphael Henrique Carvalho de Oliveira**")
st.divider()

# ── Controles ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 2, 1.5])

with c1:
    dist = st.selectbox("Distribuição", ["Bernoulli", "Exponencial", "Uniforme"])

with c2:
    if dist == "Bernoulli":
        # Enunciado exige p < 0,1 e p = 0,5. O slider controla o valor exato de p < 0,1.
        param_a = st.slider("p do cenário raro (p < 0,1)", 0.01, 0.09, 0.05, 0.01, format="%.2f")
        param_b = None
    elif dist == "Exponencial":
        param_a = st.slider("Taxa (λ)", 0.10, 5.00, 0.50, 0.10, format="%.2f")
        param_b = None
    else:
        param_a = st.slider("Limite inferior (a)", 0.0, 20.0, 0.0, 0.5, format="%.1f")
        param_b = None  # definido na coluna seguinte

with c3:
    if dist == "Uniforme":
        param_b = st.slider("Limite superior (b)", param_a + 0.5, 50.0,
                            max(param_a + 10.0, 10.0), 0.5, format="%.1f")
        n = st.slider("Tamanho da amostra (n)", 1, 200, 50)
    else:
        n = st.slider("Tamanho da amostra (n)", 1, 200, 50)

with c4:
    m = st.slider("Quantidade (m)", 1_000, 25_000, 10_000, 500)

with c5:
    st.write("###")
    rodar = st.button("▶ Executar")

st.divider()

# ── Lógica de cache: só recalcula quando os parâmetros mudam OU botão clicado ──
cache_key = (dist, param_a, param_b, n, m)

# Inicializa session_state na primeira carga
if "resultado" not in st.session_state:
    st.session_state.resultado  = None
    st.session_state.cache_key  = None

# Recalcula apenas se: primeira vez | parâmetros mudaram | botão clicado
if st.session_state.cache_key != cache_key or rodar:
    # Só atualiza a cache_key se os parâmetros mudaram (não apenas ao clicar Executar
    # com os mesmos valores — isso evitaria re-render desnecessário, mas aqui o
    # botão serve para forçar nova amostra com os mesmos parâmetros se o usuário quiser)
    st.session_state.cache_key = cache_key
    with st.spinner("Calculando…"):
        st.session_state.resultado = rodar_simulacao(dist, param_a, param_b, n, m)

# ── Exibição — lê apenas do session_state, nunca recalcula aqui ───────────────
res = st.session_state.resultado

if res is None:
    st.info("Ajuste os parâmetros e clique em **▶ Executar**.")
    st.stop()

if res["tipo"] == "bernoulli":
    labels = [
        f"(i) Bernoulli — Cenário 1: p = {res['param_a']:.2f}  (evento raro, p < 0,1)",
        "(i) Bernoulli — Cenário 2: p = 0,50  (moeda justa)",
    ]
    for bloco, label in zip(res["resultados"], labels):
        st.markdown(f"### {label}")
        exibir_metricas(bloco["mu"], bloco["sigma"], bloco["se"],
                        bloco["m_emp"], bloco["s_emp"])
        st.pyplot(bloco["fig"], use_container_width=True)
        plt.close(bloco["fig"])

    st.divider()
    comentario("""
    <strong>(e) Comentários — Bernoulli</strong><br><br>
    A distribuição Bernoulli é discreta e assimétrica, especialmente para valores extremos de <em>p</em>.
    Com <strong>p = 0,05</strong> a maioria dos valores é 0 e o histograma original é fortemente
    assimétrico à direita. Mesmo assim, o histograma das <em>m</em> médias amostrais converge
    visivelmente para a curva Normal teórica à medida que <em>n</em> cresce — confirmando o TCL.
    Com <strong>p = 0,5</strong> a convergência é mais rápida pois a distribuição original já é
    simétrica. O painel Z mostra que, após a padronização, ambos os casos colapsam sobre a
    mesma N(0,1), independentemente da assimetria de origem.
    """)

else:
    prefixo = "(ii)" if res["tipo"] == "exponencial" else "(iii)"
    st.markdown(f"### {prefixo} {res['titulo']}")
    exibir_metricas(res["mu"], res["sigma"], res["se"], res["m_emp"], res["s_emp"])
    st.pyplot(res["fig"], use_container_width=True)
    plt.close(res["fig"])
    st.divider()

    if res["tipo"] == "exponencial":
        pa = res["param_a"]
        comentario(f"""
        <strong>(e) Comentários — Exponencial (λ = {pa:.2f})</strong><br><br>
        A Exponencial é contínua e fortemente assimétrica à direita (cauda longa).
        Com <em>n</em> pequeno, o histograma das médias ainda guarda traços dessa assimetria.
        Conforme <em>n</em> aumenta, a distribuição das médias torna-se cada vez mais
        simétrica e acampanada, convergindo para a Normal com média
        μ = 1/λ = {1/pa:.3f} e erro padrão σ/√n = {1/pa:.3f}/√n.
        O painel Z confirma a convergência à N(0,1) pela superposição quase perfeita
        das barras com a curva teórica.
        """)
    else:
        pa, pb = res["param_a"], res["param_b"]
        mu_uni    = (pa + pb) / 2
        sigma_uni = (pb - pa) / np.sqrt(12)
        comentario(f"""
        <strong>(e) Comentários — Uniforme (a = {pa:.1f}, b = {pb:.1f})</strong><br><br>
        A distribuição Uniforme é completamente simétrica e retangular — nada se parece com
        uma Normal visualmente. No entanto, o histograma das médias amostrais adota rapidamente
        a forma de sino já para <em>n</em> moderado (≈ 10–20).
        A média teórica é μ = (a+b)/2 = {mu_uni:.3f} e o desvio padrão
        σ = (b−a)/√12 = {sigma_uni:.4f}, valores confirmados pelas métricas empíricas acima.
        Este é talvez o exemplo mais didático do TCL: a convergência é visível e rápida
        mesmo partindo de uma forma completamente diferente da Normal.
        """)