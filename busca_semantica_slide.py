import numpy as np
from sentence_transformers import SentenceTransformer

# ==============================================================================
# 1. BASE DE POSTS SIMULADOS (mesmos temas dos slides + extras para o PCA)
# ==============================================================================
posts_dados = [
    # Os 4 posts principais da tabela do Slide 10
    ("Dicas de eficiência energética e instalação de painel solar", "Energia"),
    ("Como economizar eletricidade usando ar-condicionado inverter", "Energia"),
    ("Planilha gratuita para organizar finanças pessoais", "Finanças"),
    ("Melhores momentos da rodada do campeonato brasileiro", "Esportes"),
    # Posts extras para deixar os grupos (clusters) bem visíveis no gráfico PCA
    ("Trocar lâmpadas antigas por LED reduz bastante o gasto mensal de luz", "Energia"),
    ("Tarifa branca: vale a pena mudar o horário de usar eletrodomésticos?", "Energia"),
    ("Como montar uma reserva de emergência e controlar gastos no mês", "Finanças"),
    ("Investimentos seguros para quem está começando a poupar dinheiro", "Finanças"),
    ("Escalação provável e análise tática para a final do torneio de futebol", "Esportes"),
    ("Treino de corrida de rua: como melhorar seu tempo nos 5 km", "Esportes"),
]

posts_texto = [texto for texto, _ in posts_dados]
posts_tema = [tema for _, tema in posts_dados]

# ==============================================================================
# 2. VETORIZAÇÃO (EMBEDDINGS EM R^384)
# ==============================================================================
print("Carregando modelo Sentence-BERT multilíngue...")
modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# Matriz bruta de posts: m linhas (posts) x 384 colunas (dimensões)
P_bruta = modelo.encode(posts_texto, convert_to_numpy=True)

# Normalização de cada linha pela norma euclidiana: p_hat = p / ||p||
normas_P = np.linalg.norm(P_bruta, axis=1, keepdims=True)
P_norm = P_bruta / normas_P

print(f"\nDimensão da matriz de posts P: {P_norm.shape} (m={P_norm.shape[0]} posts em R^{P_norm.shape[1]})")


def buscar_posts(consulta: str, top_k: int = 5):
    """Converte a consulta em vetor unitário e calcula S = P_norm @ q_norm."""
    q_bruto = modelo.encode(consulta, convert_to_numpy=True)
    q_norm = q_bruto / np.linalg.norm(q_bruto)

    # ÚNICA MULTIPLICAÇÃO MATRIZ-VETOR (Slide 7): S = P · q̂
    scores = P_norm @ q_norm
    indices_ordenados = np.argsort(scores)[::-1]

    print("\n" + "=" * 78)
    print(f'CONSULTA: "{consulta}"')
    print("=" * 78)
    print(f"{'Pos.':<5} {'cos(θ)':<9} {'Tema':<11} Post")
    print("-" * 78)
    for pos, idx in enumerate(indices_ordenados[:top_k], start=1):
        print(f"{pos:<5} {scores[idx]:<9.4f} {posts_tema[idx]:<11} {posts_texto[idx]}")

    return q_bruto, scores


# ==============================================================================
# 3. EXECUÇÃO DA BUSCA PADRÃO (PARA COPIAR OS SCORES REAIS NO SLIDE 10)
# ==============================================================================
consulta_padrao = "como pagar menos na conta de energia"
q_padrao, scores_padrao = buscar_posts(consulta_padrao, top_k=len(posts_texto))

# Exibe separadamente os 4 posts exatos da tabela do Slide 10
print("\n--- RESUMO EXATO PARA A TABELA DO SLIDE 10 ---")
for i in range(4):
    print(f"cos(θ) = {scores_padrao[i]:.2f}  |  {posts_texto[i]}")


# ==============================================================================
# 4. REDUÇÃO DE DIMENSIONALIDADE REAL VIA PCA (AUTOVALORES E AUTOVETORES)
# ==============================================================================
def plotar_pca_real(P_mat, q_vec, consulta_label):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Aviso] matplotlib não está instalado. Rode 'pip install matplotlib' para ver o gráfico PCA.")
        return

    # Empilha todos os posts + o vetor da consulta
    todos_vetores = np.vstack([P_mat, q_vec])

    # 1) Centraliza os dados (subtrai a média de cada coordenada)
    X = todos_vetores - np.mean(todos_vetores, axis=0)

    # 2) Matriz de covariância simétrica: Σ = (1/m) * X^T X (384 x 384)
    cov = (X.T @ X) / X.shape[0]

    # 3) Autovalores e autovetores de matriz simétrica (np.linalg.eigh)
    autovalores, autovetores = np.linalg.eigh(cov)

    # Ordena do maior autovalor para o menor
    ordem = np.argsort(autovalores)[::-1]
    autovalores = np.maximum(autovalores[ordem], 0)
    autovetores = autovetores[:, ordem]

    # Variância explicada pelos 2 primeiros componentes principais
    var_exp = (autovalores[:2] / np.sum(autovalores)) * 100

    # 4) Projeção no subespaço gerado por v1 e v2: Z = X · [v1, v2]
    V2 = autovetores[:, :2]
    proj_2d = X @ V2

    posts_2d = proj_2d[:-1]
    q_2d = proj_2d[-1]

    print(f"\nPCA concluído! Maiores autovalores: λ1 = {autovalores[0]:.4f} ({var_exp[0]:.1f}%), "
          f"λ2 = {autovalores[1]:.4f} ({var_exp[1]:.1f}%)")

    # Gráfico
    cores = {"Energia": "#6D28D9", "Finanças": "#D97706", "Esportes": "#0284C7"}
    fig, ax = plt.subplots(figsize=(9, 6), dpi=130)
    ax.set_facecolor("#FAFBFD")
    ax.grid(True, linestyle="--", alpha=0.45)

    for tema, cor in cores.items():
        idxs = [i for i, t in enumerate(posts_tema) if t == tema]
        ax.scatter(posts_2d[idxs, 0], posts_2d[idxs, 1], c=cor, s=80, label=f"Posts: {tema}", zorder=4)
        for i in idxs:
            rotulo = posts_texto[i][:34] + "..." if len(posts_texto[i]) > 34 else posts_texto[i]
            ax.annotate(rotulo, (posts_2d[i, 0], posts_2d[i, 1]),
                        xytext=(6, 4), textcoords="offset points", fontsize=8, color="#1E293B")

    ax.scatter(q_2d[0], q_2d[1], c="#DC2626", marker="*", s=260,
               label=f'Consulta: "{consulta_label}"', zorder=6)
    ax.annotate("CONSULTA (q)", (q_2d[0], q_2d[1]), xytext=(8, -12),
                textcoords="offset points", fontsize=9, fontweight="bold", color="#B91C1C")

    ax.set_title("Projeção PCA Real dos Embeddings (ℝ³⁸⁴ → ℝ²)", fontsize=12, fontweight="bold", color="#1B365D")
    ax.set_xlabel(f"Componente Principal 1 — Autovetor v₁ ({var_exp[0]:.1f}% da variância)")
    ax.set_ylabel(f"Componente Principal 2 — Autovetor v₂ ({var_exp[1]:.1f}% da variância)")
    ax.legend(loc="best", framealpha=0.95)
    plt.tight_layout()
    plt.savefig("pca_real_posts.png", dpi=180)
    print("Gráfico salvo como 'pca_real_posts.png'.")
    plt.show()


plotar_pca_real(P_norm, q_padrao / np.linalg.norm(q_padrao), consulta_padrao)

# ==============================================================================
# 5. MODO INTERATIVO PARA DEMONSTRAÇÃO AO VIVO NA SALA
# ==============================================================================
print("\nModo interativo iniciado (pressione Enter vazio para sair).")
while True:
    nova_busca = input("\nDigite uma nova consulta para testar: ").strip()
    if not nova_busca:
        break
    buscar_posts(nova_busca, top_k=4)