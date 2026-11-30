import hashlib
import os
import time
import numpy as np
from sentence_transformers import SentenceTransformer

# ==============================================================================
# 1. BANCO AMPLIADO (102 POSTS EM 15 TEMAS DO COTIDIANO)
# ==============================================================================
posts_dados = [
    # --- 1. Energia & Sustentabilidade (7) ---
    ("Dicas de eficiência energética e instalação de painel solar residencial", "Energia"),
    ("Como economizar eletricidade e pagar menos na conta de luz todo mês", "Energia"),
    ("Ar-condicionado inverter: quanto realmente economiza de energia elétrica?", "Energia"),
    ("Trocar lâmpadas antigas por LED reduz bastante o consumo doméstico", "Energia"),
    ("Tarifa branca: vale a pena mudar o horário de usar eletrodomésticos?", "Energia"),
    ("Reciclagem de lixo eletrônico e redução de plástico no dia a dia", "Energia"),
    ("Energia eólica e solar no Nordeste batem recorde de geração limpa", "Energia"),

    # --- 2. Finanças & Economia (7) ---
    ("Planilha gratuita para organizar finanças pessoais e controle mensal", "Finanças"),
    ("Como montar uma reserva de emergência ganhando pouco dinheiro", "Finanças"),
    ("Diferença entre renda fixa, Tesouro Direto, CDB e poupança", "Finanças"),
    ("Dicas para sair das dívidas do cartão de crédito e limpar o nome", "Finanças"),
    ("Como economizar no supermercado fazendo lista de compras semanal", "Finanças"),
    ("Por que a inflação aumenta o preço dos alimentos e combustíveis?", "Finanças"),
    ("Vale a pena financiar um imóvel ou juntar dinheiro pagando aluguel?", "Finanças"),

    # --- 3. Esportes & Futebol (7) ---
    ("Melhores momentos e gols da rodada do campeonato brasileiro de futebol", "Esportes"),
    ("Escalação provável e análise tática para a grande final do torneio", "Esportes"),
    ("Como melhorar o fôlego e o tempo na corrida de rua de 5 km", "Esportes"),
    ("Regras básicas do basquete, NBA e principais jogadas de ataque", "Esportes"),
    ("Treino de natação para iniciantes: respiração e condicionamento físico", "Esportes"),
    ("História das Copas do Mundo e os maiores artilheiros da seleção", "Esportes"),
    ("Vôlei de praia e quadra: fundamentos de saque, recepção e bloqueio", "Esportes"),

    # --- 4. Academia, Musculação & Dieta (7) ---
    ("Divisão de treino de musculação para hipertrofia muscular na academia", "Academia"),
    ("Quanto de proteína por dia é necessário para ganhar massa muscular?", "Academia"),
    ("Creatina funciona mesmo? Benefícios, dose diária e mitos sobre o suplemento", "Academia"),
    ("Como fazer déficit calórico para emagrecer perdendo gordura sem passar fome", "Academia"),
    ("Execução correta de agachamento, supino e levantamento terra sem lesionar", "Academia"),
    ("Treino em casa usando apenas o peso do corpo para iniciantes", "Academia"),
    ("Importância do descanso muscular e da progressão de carga nos treinos", "Academia"),

    # --- 5. Tecnologia, Programação & IA (8) ---
    ("Como começar a programar em Python, C e C++ do zero na faculdade", "Tecnologia"),
    ("O que é inteligência artificial generativa e como funcionam redes neurais?", "Tecnologia"),
    ("Dicas para escolher um notebook bom e rápido para estudar e trabalhar", "Tecnologia"),
    ("Como configurar ambiente virtual e extensões no VS Code no Windows", "Tecnologia"),
    ("Projetos simples com Arduino, sensores e eletrônica para iniciantes", "Tecnologia"),
    ("Segurança digital: como criar senhas fortes e evitar golpes na internet", "Tecnologia"),
    ("Diferença entre memória RAM, SSD e processador no desempenho do PC", "Tecnologia"),
    ("Como a busca semântica usa vetores para entender perguntas humanas", "Tecnologia"),

    # --- 6. Faculdade, Estudos & Matemática (8) ---
    ("Resumo de Álgebra Linear: vetores, matrizes, autovalores e autovetores", "Estudos"),
    ("Como estudar Cálculo e resolver integrais e derivadas sem travar na prova", "Estudos"),
    ("Técnicas de estudo ativo, revisão espaçada e método Pomodoro para provas", "Estudos"),
    ("Como formatar trabalho acadêmico e relatório técnico nas normas da ABNT", "Estudos"),
    ("Dicas para vencer o nervosismo e apresentar seminários na universidade", "Estudos"),
    ("Como organizar a rotina de aulas, listas de exercícios e tempo livre", "Estudos"),
    ("Probabilidade e estatística aplicadas à análise de dados experimentais", "Estudos"),
    ("O que faz um engenheiro eletricista e quais áreas existem no mercado?", "Estudos"),

    # --- 7. Culinária, Comida & Churrasco (7) ---
    ("Como calcular a quantidade de carne e bebidas para fazer um churrasco", "Culinária"),
    ("Ponto perfeito do bife na frigideira: selagem rápida e carne macia", "Culinária"),
    ("Receita simples de macarrão ao molho branco cremoso em 20 minutos", "Culinária"),
    ("Marmitas práticas da semana para economizar tempo e comer saudável", "Culinária"),
    ("Como fazer café coado saboroso escolhendo a moagem e temperatura certas", "Culinária"),
    ("Receita de bolo de cenoura fofinho com cobertura de chocolate", "Culinária"),
    ("Dicas para fazer pizza caseira crocante no forno convencional", "Culinária"),

    # --- 8. Carros, Motos & Trânsito (7) ---
    
    ("Manutenção preventiva do carro: troca de óleo, filtros e alinhamento", "Carros"),
    ("Como dirigir de forma econômica para gastar menos gasolina e etanol", "Carros"),
    ("Carros usados confiáveis, econômicos e baratos de manter no Brasil", "Carros"),
    ("Cuidados essenciais antes de pegar a estrada em viagens longas de carro", "Carros"),
    ("Diferença entre tração dianteira, traseira e 4x4 no comportamento do veículo", "Carros"),
    ("Como calibrar pneus corretamente e saber a hora certa de trocar", "Carros"),
    ("Dicas de direção defensiva na chuva e em rodovias movimentadas", "Carros"),

    # --- 9. Saúde, Sono & Bem-estar (7) ---
    ("Como regular o relógio biológico para acordar cedo com mais disposição", "Saúde"),
    ("Higiene do sono: evitar telas antes de dormir melhora a qualidade do descanso", "Saúde"),
    ("Estratégias práticas para controlar a ansiedade e o estresse na rotina", "Saúde"),
    ("Quantos litros de água beber por dia e sinais de desidratação no corpo", "Saúde"),
    ("Benefícios da caminhada diária e da exposição ao sol pela manhã", "Saúde"),
    ("Alongamentos rápidos para aliviar dor nas costas de quem fica muito sentado", "Saúde"),
    ("Como vencer a procrastinação e criar hábitos saudáveis consistentes", "Saúde"),

    # --- 10. Música & Instrumentos (6) ---
    ("Como aprender a tocar violão do zero: acordes básicos e ritmos", "Música"),
    ("Exercícios práticos para conseguir fazer pestana no violão sem trastejar", "Música"),
    ("Como ler tablaturas, cifras e melhorar a coordenação das mãos", "Música"),
    ("Recomendações de playlists instrumentais para estudar com mais foco", "Música"),
    ("História do rock, MPB e sertanejo na cultura musical brasileira", "Música"),
    ("Qual a diferença entre violão de nylon e violão de aço para iniciantes?", "Música"),

    # --- 11. Filmes, Séries & Jogos (7) ---
    ("Melhores séries policiais e de suspense investigativo para maratonar", "Entretenimento"),
    ("Indicações de filmes de ficção científica que fazem pensar sobre o futuro", "Entretenimento"),
    ("Séries de comédia leves para assistir no almoço ou antes de dormir", "Entretenimento"),
    ("Jogos clássicos de RPG e aventura que marcaram gerações nos videogames", "Entretenimento"),
    ("Como funcionam os bastidores de efeitos especiais no cinema moderno", "Entretenimento"),
    ("Animes populares com ótimas histórias de ação e estratégia", "Entretenimento"),
    ("Dicas de livros curtos e envolventes para criar o hábito da leitura", "Entretenimento"),

    # --- 12. Viagens & Lazer (6) ---
    ("Roteiro de fim de semana nas praias do litoral do Ceará", "Viagens"),
    ("Como planejar uma viagem barata economizando em passagens e hospedagem", "Viagens"),
    ("Checklist completo do que levar na mala para viagem de praia ou serra", "Viagens"),
    ("Destinos tranquilos de serra com clima frio e trilhas ecológicas", "Viagens"),
    ("Dicas para viajar com amigos dividindo custos sem dor de cabeça", "Viagens"),
    ("Turismo gastronômico: comidas típicas imperdíveis do Nordeste", "Viagens"),

    # --- 13. Animais & Pets (6) ---
    ("Cuidados básicos ao adotar um filhote de cachorro: vacinas e ração", "Pets"),
    ("Como adestrar cachorro em casa para fazer necessidades no lugar certo", "Pets"),
    ("Comportamento felino: o que significam os sinais e miados do seu gato", "Pets"),
    ("Alimentos humanos que são tóxicos e proibidos para cães e gatos", "Pets"),
    ("Dicas para manter seu pet hidratado e fresco nos dias muito quentes", "Pets"),
    ("Curiosidades incríveis sobre a inteligência e a memória dos animais", "Pets"),

    # --- 14. Trabalho, Carreira & Produtividade (6) ---
    ("Como montar um currículo profissional atraente para vagas de estágio", "Carreira"),
    ("Perguntas mais comuns em entrevistas de emprego e como responder bem", "Carreira"),
    ("Habilidades mais valorizadas no mercado: comunicação e trabalho em equipe", "Carreira"),
    ("Como organizar tarefas da semana usando agenda e blocos de tempo", "Carreira"),
    ("Dicas de networking no LinkedIn para universitários e recém-formados", "Carreira"),
    ("Trabalho remoto vs. presencial: vantagens e desafios de cada modelo", "Carreira"),

    # --- 15. Relacionamentos, Cotidiano & Clima (6) ---
    ("Como manter amizades verdadeiras mesmo com a rotina corrida da faculdade", "Cotidiano"),
    ("Comunicação saudável em relacionamentos: ouvir com empatia e clareza", "Cotidiano"),
    ("Como lidar com o fim de um ciclo e recomeçar com maturidade emocional", "Cotidiano"),
    ("Previsão do tempo: como funcionam frentes frias, umidade e chuvas", "Cotidiano"),
    ("Dicas de estilo: como escolher corte de cabelo e óculos para seu rosto", "Cotidiano"),
    ("Como negociar contratos e empréstimos combinando regras claras antes", "Cotidiano"),
]

posts_texto = [t for t, _ in posts_dados]
posts_tema = [c for _, c in posts_dados]

# ==============================================================================
# 2. CARREGAMENTO DO MODELO + CACHE INTELIGENTE DA MATRIZ P (R^{m x 384})
# ==============================================================================
MODELO_NOME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
CACHE_ARQUIVO = "cache_matriz_P.npz"

print(f"Carregando modelo '{MODELO_NOME}'...")
t0 = time.perf_counter()
modelo = SentenceTransformer(MODELO_NOME)
print(f"Modelo carregado em {time.perf_counter() - t0:.2f} s.")

hash_atual = hashlib.md5((MODELO_NOME + "||" + "||".join(posts_texto)).encode("utf-8")).hexdigest()
P_norm = None

if os.path.exists(CACHE_ARQUIVO):
    dados_cache = np.load(CACHE_ARQUIVO, allow_pickle=True)
    if str(dados_cache["hash"]) == hash_atual:
        P_norm = dados_cache["P_norm"]
        print(f"Matriz P carregada instantaneamente do cache ({P_norm.shape[0]} posts em R^{P_norm.shape[1]}).")

if P_norm is None:
    print(f"Vetorizando {len(posts_texto)} posts pela primeira vez...")
    t1 = time.perf_counter()
    P_bruta = modelo.encode(posts_texto, convert_to_numpy=True, show_progress_bar=False)
    P_norm = P_bruta / np.linalg.norm(P_bruta, axis=1, keepdims=True)
    np.savez(CACHE_ARQUIVO, P_norm=P_norm, hash=hash_atual)
    print(f"Matriz P gerada e salva em cache em {time.perf_counter() - t1:.2f} s ({P_norm.shape}).")


# ==============================================================================
# 3. FUNÇÃO DE BUSCA MATRICIAL: S = P · q̂
# ==============================================================================
def buscar(consulta: str, top_k: int = 5):
    q_bruto = modelo.encode(consulta, convert_to_numpy=True)
    q_norm = q_bruto / np.linalg.norm(q_bruto)

    # Mede apenas o tempo da multiplicação matriz-vetor (Álgebra Linear pura)
    t_ini = time.perf_counter()
    scores = P_norm @ q_norm
    t_ms = (time.perf_counter() - t_ini) * 1000

    ordem = np.argsort(scores)[::-1]
    melhor = scores[ordem[0]]

    print("\n" + "=" * 90)
    print(f'CONSULTA: "{consulta}"')
    print(f"Operação S = P · q̂ ({P_norm.shape[0]} vetores em R^{P_norm.shape[1]}) concluída em {t_ms:.3f} ms")
    print("=" * 90)
    print(f"{'Pos':<4} {'cos(θ)':<8} {'Ângulo':<9} {'Tema':<15} Post")
    print("-" * 90)

    for pos, idx in enumerate(ordem[:top_k], start=1):
        sc = float(scores[idx])
        ang = np.degrees(np.arccos(np.clip(sc, -1.0, 1.0)))
        print(f"{pos:<4} {sc:<8.4f} {ang:>5.1f}°    {posts_tema[idx]:<15} {posts_texto[idx]}")

    if melhor < 0.35:
        print("\n[Nota] Score máximo baixo (< 0.35): nenhum post muito próximo desse assunto na base.")
        print("       Dica: digite '/add' para cadastrar um post novo na matriz P ao vivo!")


def adicionar_post_ao_vivo():
    global P_norm
    novo_texto = input("Digite o texto do novo post: ").strip()
    if not novo_texto:
        return
    novo_tema = input("Categoria (ex: Ciência, Humor, Notícias): ").strip() or "Novo"
    vec = modelo.encode(novo_texto, convert_to_numpy=True)
    vec_norm = vec / np.linalg.norm(vec)

    posts_texto.append(novo_texto)
    posts_tema.append(novo_tema)
    P_norm = np.vstack([P_norm, vec_norm])
    print(f"Post adicionado! Nova dimensão da matriz P: {P_norm.shape}")


# ==============================================================================
# 4. LOOP INTERATIVO PARA A APRESENTAÇÃO
# ==============================================================================
print("\nPronto para buscar! Comandos especiais:")
print("  • Digite qualquer frase ou pergunta para buscar")
print("  • Digite '/add' para inserir um novo post na matriz P ao vivo")
print("  • Digite '/temas' para listar as categorias disponíveis")
print("  • Pressione Enter vazio ou digite 'sair' para encerrar")

while True:
    entrada = input("\n🔎 Busca > ").strip()
    if not entrada or entrada.lower() == "sair":
        break
    if entrada.lower() == "/add":
        adicionar_post_ao_vivo()
        continue
    if entrada.lower() == "/temas":
        print("Temas na base:", ", ".join(sorted(set(posts_tema))))
        continue
    buscar(entrada, top_k=5)