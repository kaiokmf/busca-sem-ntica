import hashlib
import os
import threading
import time
import tkinter as tk
from tkinter import messagebox, scrolledtext, simpledialog, ttk

import numpy as np
from sentence_transformers import SentenceTransformer

# ==============================================================================
# CONFIGURAÇÕES E CARREGAMENTO DA BASE DE POSTS
# ==============================================================================
MODELO_NOME = "paraphrase-multilingual-MiniLM-L12-v2"
ARQUIVO_POSTS = "meus_posts.txt"
CACHE_ARQUIVO = "cache_matriz_P_completo.npz"

POSTS_PADRAO = [
    ("Energia", "Dicas de eficiência energética e instalação de painel solar residencial"),
    ("Energia", "Como economizar eletricidade e pagar menos na conta de luz todo mês"),
    ("Energia", "Ar-condicionado inverter: quanto realmente economiza de energia elétrica?"),
    ("Energia", "Trocar lâmpadas antigas por LED reduz bastante o consumo doméstico"),
    ("Finanças", "Planilha gratuita para organizar finanças pessoais e controle mensal"),
    ("Finanças", "Como montar uma reserva de emergência ganhando pouco dinheiro"),
    ("Finanças", "Dicas para sair das dívidas do cartão de crédito e limpar o nome"),
    ("Esportes", "Melhores momentos e gols da rodada do campeonato brasileiro de futebol"),
    ("Esportes", "Escalação provável e análise tática para a grande final do torneio"),
    ("Academia", "Divisão de treino de musculação para hipertrofia muscular na academia"),
    ("Academia", "Quanto de proteína por dia é necessário para ganhar massa muscular?"),
    ("Tecnologia", "Como começar a programar em Python, C e C++ do zero na faculdade"),
    ("Tecnologia", "O que é inteligência artificial generativa e como funcionam redes neurais?"),
    ("Estudos", "Resumo de Álgebra Linear: vetores, matrizes, autovalores e autovetores"),
    ("Estudos", "Como estudar Cálculo e resolver integrais e derivadas sem travar na prova"),
    ("Culinária", "Como calcular a quantidade de carne e bebidas para fazer um churrasco"),
    ("Carros", "Como dirigir de forma econômica para gastar menos gasolina e etanol"),
    ("Saúde", "Higiene do sono: evitar telas antes de dormir melhora o descanso"),
    ("Música", "Exercícios práticos para conseguir fazer pestana no violão sem trastejar"),
    ("Pets", "Cuidados básicos ao adotar um filhote de cachorro: vacinas e ração"),
]


def carregar_posts():
    """Carrega meus_posts.txt (se existir) ou usa a base padrão."""
    if os.path.exists(ARQUIVO_POSTS):
        linhas = []
        for enc in ("utf-8", "latin-1"):
            try:
                with open(ARQUIVO_POSTS, encoding=enc) as f:
                    linhas = [l.strip() for l in f if l.strip()]
                break
            except UnicodeDecodeError:
                continue

        if linhas:
            temas, textos = [], []
            for linha in linhas:
                if "|" in linha:
                    tema, texto = linha.split("|", 1)
                    temas.append(tema.strip() or "Geral")
                    textos.append(texto.strip())
                else:
                    temas.append("Geral")
                    textos.append(linha)
            return textos, temas, f"Arquivo '{ARQUIVO_POSTS}' ({len(textos)} posts)"

    textos = [texto for _, texto in POSTS_PADRAO]
    temas = [tema for tema, _ in POSTS_PADRAO]
    return textos, temas, f"Base interna ({len(textos)} posts)"


# ==============================================================================
# INTERFACE GRÁFICA (TKINTER)
# ==============================================================================
class AppBuscaSemantica:
    def __init__(self, root):
        self.root = root
        self.root.title("Busca Semântica em Posts — Álgebra Linear (UFC)")
        self.root.geometry("1120x720")
        self.root.configure(bg="#F1F5F9")

        self.modelo = None
        self.posts_texto, self.posts_tema, self.origem_base = carregar_posts()
        self.P_bruta = None
        self.P_norm = None

        # Estado da última busca
        self.ultima_consulta = ""
        self.q_bruto = None
        self.q_norm = None
        self.ultimos_scores = None
        self.ultima_ordem = None
        self.ultimo_tempo_ms = 0.0

        self._configurar_estilo()
        self._construir_interface()
        self._iniciar_carregamento_modelo()

    def _configurar_estilo(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TNotebook", background="#F1F5F9", borderwidth=0)
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=[14, 8])
        style.map("TNotebook.Tab", background=[("selected", "#16325B")], foreground=[("selected", "white")])

        style.configure("Treeview", font=("Segoe UI", 10), rowheight=28, fieldbackground="white")
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), background="#16325B", foreground="white")
        style.map("Treeview", background=[("selected", "#DBEAFE")], foreground=[("selected", "#0F172A")])

    def _construir_interface(self):
        # --- Cabeçalho ---
        topo = tk.Frame(self.root, bg="#16325B", padx=18, pady=12)
        topo.pack(fill="x")

        tk.Label(
            topo,
            text="BUSCA SEMÂNTICA EM POSTS — DEMONSTRAÇÃO DE ÁLGEBRA LINEAR",
            bg="#16325B",
            fg="white",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")

        self.lbl_status = tk.Label(
            topo,
            text=f"Carregando modelo Sentence-BERT... | Fonte: {self.origem_base}",
            bg="#16325B",
            fg="#C7D2FE",
            font=("Segoe UI", 10),
        )
        self.lbl_status.pack(anchor="w", pady=(2, 0))

        # --- Barra de Busca ---
        barra = tk.Frame(self.root, bg="#F1F5F9", padx=18, pady=12)
        barra.pack(fill="x")

        tk.Label(barra, text="Consulta:", bg="#F1F5F9", fg="#0F172A", font=("Segoe UI", 11, "bold")).pack(
            side="left", padx=(0, 8)
        )

        self.entry_busca = tk.Entry(barra, font=("Segoe UI", 11), relief="solid", bd=1)
        self.entry_busca.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 10))
        self.entry_busca.insert(0, "como pagar menos na conta de luz")
        self.entry_busca.bind("<Return>", lambda e: self.executar_busca())

        tk.Label(barra, text="Top K:", bg="#F1F5F9", fg="#0F172A", font=("Segoe UI", 10)).pack(side="left", padx=(0, 4))
        self.spin_topk = tk.Spinbox(barra, from_=3, to=20, width=4, font=("Segoe UI", 10))
        self.spin_topk.delete(0, "end")
        self.spin_topk.insert(0, "8")
        self.spin_topk.pack(side="left", padx=(0, 10))

        self.btn_buscar = tk.Button(
            barra,
            text="Buscar",
            command=self.executar_busca,
            bg="#3B2F8F",
            fg="white",
            activebackground="#2E2372",
            activeforeground="white",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=18,
            pady=6,
            cursor="hand2",
            state="disabled",
        )
        self.btn_buscar.pack(side="left", padx=(0, 8))

        self.btn_add = tk.Button(
            barra,
            text="+ Adicionar Post",
            command=self.adicionar_post_dialog,
            bg="#0F766E",
            fg="white",
            activebackground="#115E59",
            activeforeground="white",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
            state="disabled",
        )
        self.btn_add.pack(side="left")

        # --- Abas ---
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=18, pady=(0, 14))

        # ABA 1: Ranking
        aba_rank = tk.Frame(self.notebook, bg="white", padx=10, pady=10)
        self.notebook.add(aba_rank, text="  1. Ranking de Resultados  ")

        tk.Label(
            aba_rank,
            text="Dica: clique em qualquer post da tabela para ver o cálculo detalhado dele na Aba 2.",
            bg="white",
            fg="#475569",
            font=("Segoe UI", 9, "italic"),
        ).pack(anchor="w", pady=(0, 6))

        colunas = ("pos", "cos", "ang", "euc", "tema", "post")
        self.tree = ttk.Treeview(aba_rank, columns=colunas, show="headings")
        self.tree.heading("pos", text="Pos.")
        self.tree.heading("cos", text="cos(θ)")
        self.tree.heading("ang", text="Ângulo θ")
        self.tree.heading("euc", text="Dist. Eucl. ‖q−p‖")
        self.tree.heading("tema", text="Tema")
        self.tree.heading("post", text="Texto do Post")

        self.tree.column("pos", width=55, anchor="center", stretch=False)
        self.tree.column("cos", width=95, anchor="center", stretch=False)
        self.tree.column("ang", width=95, anchor="center", stretch=False)
        self.tree.column("euc", width=135, anchor="center", stretch=False)
        self.tree.column("tema", width=115, anchor="center", stretch=False)
        self.tree.column("post", width=540, anchor="w", stretch=True)

        scroll_y = ttk.Scrollbar(aba_rank, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll_y.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll_y.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.ao_selecionar_post)

        # ABA 2: Cálculo Detalhado do Cosseno
        aba_calc = tk.Frame(self.notebook, bg="white", padx=10, pady=10)
        self.notebook.add(aba_calc, text="  2. Cálculo Detalhado (Cosseno & Normas)  ")

        self.txt_calculo = scrolledtext.ScrolledText(
            aba_calc,
            font=("Consolas", 10),
            bg="#0F172A",
            fg="#E2E8F0",
            insertbackground="white",
            padx=14,
            pady=12,
            wrap="none",
        )
        self.txt_calculo.pack(fill="both", expand=True)

        # ABA 3: Matrizes (S = P · q̂)
        aba_mat = tk.Frame(self.notebook, bg="white", padx=10, pady=10)
        self.notebook.add(aba_mat, text="  3. Operação Matricial (S = P · q̂)  ")

        self.txt_matriz = scrolledtext.ScrolledText(
            aba_mat,
            font=("Consolas", 10),
            bg="#0F172A",
            fg="#E2E8F0",
            insertbackground="white",
            padx=14,
            pady=12,
            wrap="none",
        )
        self.txt_matriz.pack(fill="both", expand=True)

    # --------------------------------------------------------------------------
    # CARREGAMENTO EM SEGUNDO PLANO (NÃO TRAVA A JANELA)
    # --------------------------------------------------------------------------
    def _iniciar_carregamento_modelo(self):
        thread = threading.Thread(target=self._carregar_em_background, daemon=True)
        thread.start()

    def _carregar_em_background(self):
        try:
            t0 = time.perf_counter()
            self.modelo = SentenceTransformer(MODELO_NOME)

            hash_atual = hashlib.md5(
                (MODELO_NOME + "||" + "||".join(self.posts_texto)).encode("utf-8")
            ).hexdigest()

            carregado_cache = False
            if os.path.exists(CACHE_ARQUIVO):
                dados = np.load(CACHE_ARQUIVO, allow_pickle=True)
                if "hash" in dados and str(dados["hash"]) == hash_atual and "P_bruta" in dados:
                    self.P_bruta = dados["P_bruta"].astype(np.float64)
                    self.P_norm = dados["P_norm"].astype(np.float64)
                    carregado_cache = True

            if not carregado_cache:
                self.root.after(
                    0,
                    lambda: self.lbl_status.config(
                        text=f"Vetorizando {len(self.posts_texto)} posts em ℝ³⁸⁴ pela primeira vez..."
                    ),
                )
                P_bruta = self.modelo.encode(self.posts_texto, convert_to_numpy=True, show_progress_bar=False)
                self.P_bruta = P_bruta.astype(np.float64)
                normas = np.maximum(np.linalg.norm(self.P_bruta, axis=1, keepdims=True), 1e-12)
                self.P_norm = self.P_bruta / normas
                np.savez(CACHE_ARQUIVO, P_bruta=self.P_bruta, P_norm=self.P_norm, hash=hash_atual)

            dt = time.perf_counter() - t0
            self.root.after(0, lambda: self._ao_terminar_carregamento(dt, carregado_cache))
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("Erro ao carregar modelo", str(exc)))

    def _ao_terminar_carregamento(self, dt, via_cache):
        m, d = self.P_norm.shape
        modo = "cache" if via_cache else "cálculo novo"
        self.lbl_status.config(
            text=f"Pronto ({dt:.1f}s via {modo}) | Matriz P ∈ ℝ^({m}×{d}) | Fonte: {self.origem_base}"
        )
        self.btn_buscar.config(state="normal")
        self.btn_add.config(state="normal")
        self.executar_busca()

    # --------------------------------------------------------------------------
    # EXECUÇÃO DA BUSCA MATRICIAL
    # --------------------------------------------------------------------------
    def executar_busca(self):
        if self.modelo is None or self.P_norm is None:
            return
        consulta = self.entry_busca.get().strip()
        if not consulta:
            return

        try:
            top_k = max(1, min(int(self.spin_topk.get()), len(self.posts_texto)))
        except ValueError:
            top_k = 8

        q_bruto = self.modelo.encode(consulta, convert_to_numpy=True).astype(np.float64)
        q_norm = q_bruto / max(float(np.linalg.norm(q_bruto)), 1e-12)

        # Operação matricial pura: S = P · q̂
        t0 = time.perf_counter()
        scores = self.P_norm @ q_norm
        tempo_ms = (time.perf_counter() - t0) * 1000.0

        ordem = np.argsort(scores)[::-1]

        self.ultima_consulta = consulta
        self.q_bruto = q_bruto
        self.q_norm = q_norm
        self.ultimos_scores = scores
        self.ultima_ordem = ordem
        self.ultimo_tempo_ms = tempo_ms

        # Atualiza Aba 1 (Ranking)
        for item in self.tree.get_children():
            self.tree.delete(item)

        for pos, idx in enumerate(ordem[:top_k], start=1):
            sc = float(scores[idx])
            ang = float(np.degrees(np.arccos(np.clip(sc, -1.0, 1.0))))
            dist_euc = float(np.linalg.norm(q_bruto - self.P_bruta[idx]))
            self.tree.insert(
                "",
                "end",
                iid=str(int(idx)),
                values=(
                    f"{pos}º",
                    f"{sc:.4f}",
                    f"{ang:.1f}°",
                    f"{dist_euc:.4f}",
                    self.posts_tema[idx],
                    self.posts_texto[idx],
                ),
            )

        # Seleciona automaticamente o 1º colocado e atualiza Abas 2 e 3
        primeiro_idx = int(ordem[0])
        self.tree.selection_set(str(primeiro_idx))
        self._atualizar_aba_calculo(primeiro_idx, posicao=1)
        self._atualizar_aba_matrizes(top_k=min(6, top_k))

        m, d = self.P_norm.shape
        self.lbl_status.config(
            text=f'Última busca: "{consulta}" | S = P·q̂ em ℝ^({m}×{d}) concluída em {tempo_ms:.3f} ms'
        )

    def ao_selecionar_post(self, _event):
        selecao = self.tree.selection()
        if not selecao or self.q_bruto is None:
            return
        idx = int(selecao[0])
        pos = int(np.where(self.ultima_ordem == idx)[0][0]) + 1
        self._atualizar_aba_calculo(idx, posicao=pos)

    # --------------------------------------------------------------------------
    # ABA 2: CÁLCULO PASSO A PASSO DA SIMILARIDADE DO COSSENO
    # --------------------------------------------------------------------------
    def _atualizar_aba_calculo(self, idx: int, posicao: int):
        q = self.q_bruto
        p = self.P_bruta[idx]
        qh = self.q_norm
        ph = self.P_norm[idx]
        d = len(q)

        # Termos individuais do produto escalar
        prod_termos = q * p
        dot_bruto = float(np.sum(prod_termos))
        norm_q = float(np.linalg.norm(q))
        norm_p = float(np.linalg.norm(p))
        denom = norm_q * norm_p
        cos_val = dot_bruto / denom
        cos_norm = float(np.dot(qh, ph))
        ang_rad = float(np.arccos(np.clip(cos_val, -1.0, 1.0)))
        ang_deg = float(np.degrees(ang_rad))
        dist_cos = 1.0 - cos_val
        dist_euc_bruta = float(np.linalg.norm(q - p))
        dist_euc_norm = float(np.linalg.norm(qh - ph))

        def fmt_vec(v):
            return (
                f"[{v[0]:+.4f}, {v[1]:+.4f}, {v[2]:+.4f}, {v[3]:+.4f}, ..., {v[-1]:+.4f}]  (∈ ℝ^{d})"
            )

        termos_str = " + ".join(f"({q[i]:+.4f} × {p[i]:+.4f})" for i in range(3))
        termos_val = " + ".join(f"({prod_termos[i]:+.4f})" for i in range(3))

        relatorio = [
            "==========================================================================================",
            f" CÁLCULO DETALHADO DA SIMILARIDADE DO COSSENO — {posicao}º LUGAR NO RANKING",
            "==========================================================================================",
            f' Consulta (q) : "{self.ultima_consulta}"',
            f' Post (p_{idx+1})   : "{self.posts_texto[idx]}"',
            "",
            "1) VETORES DE EMBEDDING BRUTOS (amostra das coordenadas em ℝ³⁸⁴)",
            f"   q     = {fmt_vec(q)}",
            f"   p_{idx+1:<3} = {fmt_vec(p)}",
            "",
            "2) PRODUTO INTERNO / PRODUTO ESCALAR:  ⟨q, p⟩ = ∑ (qᵢ · pᵢ)   para i = 1 até 384",
            f"   q · p = {termos_str} + ... + ({q[-1]:+.4f} × {p[-1]:+.4f})",
            f"   q · p = {termos_val} + ... + ({prod_termos[-1]:+.4f})",
            f"   ▶ q · p = {dot_bruto:.6f}",
            "",
            "3) NORMAS EUCLIDIANAS (COMPRIMENTOS DOS VETORES):  ‖v‖ = √(∑ vᵢ²)",
            f"   ‖q‖     = √( ({q[0]:+.4f})² + ({q[1]:+.4f})² + ... + ({q[-1]:+.4f})² ) = {norm_q:.6f}",
            f"   ‖p_{idx+1}‖   = √( ({p[0]:+.4f})² + ({p[1]:+.4f})² + ... + ({p[-1]:+.4f})² ) = {norm_p:.6f}",
            f"   ‖q‖·‖p‖ = {norm_q:.6f} × {norm_p:.6f} = {denom:.6f}",
            "",
            "4) SIMILARIDADE DO COSSENO E ÂNGULO ENTRE OS VETORES",
            f"   cos(θ) = (q · p) / (‖q‖ · ‖p‖) = {dot_bruto:.6f} / {denom:.6f} = {cos_val:.6f}",
            f"   θ      = arccos({cos_val:.6f}) = {ang_rad:.4f} rad  ≈  {ang_deg:.2f}°",
            f"   Distância do cosseno:  d_cos(q, p) = 1 − cos(θ) = {dist_cos:.6f}",
            "",
            "5) VERIFICAÇÃO COM VETORES NORMALIZADOS (‖q̂‖ = 1 e ‖p̂‖ = 1)",
            f"   q̂       = q / ‖q‖ = {fmt_vec(qh)}",
            f"   p̂_{idx+1:<3}   = p / ‖p‖ = {fmt_vec(ph)}",
            f"   ▶ q̂ · p̂ = {cos_norm:.6f}   (idêntico ao cos(θ) acima!)",
            "",
            "6) COMPARAÇÃO COM A DISTÂNCIA EUCLIDIANA",
            f"   Distância Euclidiana bruta       : ‖q − p‖  = {dist_euc_bruta:.6f}",
            f"   Distância Euclidiana normalizada : ‖q̂ − p̂‖  = {dist_euc_norm:.6f}",
            f"   Identidade algébrica (vetores unitários):",
            f"     ‖q̂ − p̂‖² = {dist_euc_norm**2:.6f}   |   2·(1 − cos θ) = {2*(1 - cos_val):.6f}",
            "==========================================================================================",
        ]

        self.txt_calculo.configure(state="normal")
        self.txt_calculo.delete("1.0", "end")
        self.txt_calculo.insert("1.0", "\n".join(relatorio))
        self.txt_calculo.configure(state="disabled")

    # --------------------------------------------------------------------------
    # ABA 3: OPERAÇÃO MATRICIAL S = P · q̂
    # --------------------------------------------------------------------------
    def _atualizar_aba_matrizes(self, top_k: int = 6):
        m, d = self.P_norm.shape
        idxs = list(self.ultima_ordem[:top_k])
        pior_idx = int(self.ultima_ordem[-1])
        if pior_idx not in idxs:
            idxs.append(pior_idx)

        linhas = [
            "==========================================================================================",
            " FORMULAÇÃO MATRICIAL DA BUSCA SEMÂNTICA:   S = P · q̂",
            "==========================================================================================",
            f" • Matriz de Posts Normalizados  P ∈ ℝ^({m} × {d})   (cada linha é um post p̂ᵢ com ‖p̂ᵢ‖ = 1)",
            f" • Vetor Consulta Normalizado    q̂ ∈ ℝ^({d} × 1)     (com ‖q̂‖ = 1)",
            f" • Vetor de Scores Resultante    S ∈ ℝ^({m} × 1)     (cada entrada Sᵢ = p̂ᵢ · q̂ = cos θᵢ)",
            f" • Tempo da multiplicação P · q̂  : {self.ultimo_tempo_ms:.4f} ms para todos os {m} posts!",
            "",
            f"Recorte da multiplicação matricial (Top {top_k} posts + último colocado | dimensões d₁..d₄ e d_{d}):",
            "",
        ]

        header_P = f"  {'Linha (Post)':<15} | {'d₁':>8} {'d₂':>8} {'d₃':>8} {'d₄':>8}   ...  {'d₃₈₄':>8} |       {'q̂':>9}   =    {'S (cos θ)':>9}"
        linhas.append(header_P)
        linhas.append("  " + "-" * 86)

        q_vis = [self.q_norm[0], self.q_norm[1], self.q_norm[2], self.q_norm[3], self.q_norm[-1]]

        for row_i, idx in enumerate(idxs):
            v = self.P_norm[idx]
            sc = float(self.ultimos_scores[idx])
            pos_real = int(np.where(self.ultima_ordem == idx)[0][0]) + 1
            tag = f"{pos_real}º (p̂_{idx+1})"

            # Mostra o vetor coluna q̂ ao lado das primeiras linhas
            if row_i < 4:
                q_str = f"[{q_vis[row_i]:+7.4f}]"
            elif row_i == 4:
                q_str = "   ...   "
            elif row_i == 5:
                q_str = f"[{q_vis[4]:+7.4f}]"
            else:
                q_str = "         "

            sinal_mult = "×" if row_i == 2 else " "
            sinal_eq = "=" if row_i == 2 else " "

            if row_i == len(idxs) - 1 and pior_idx == idx and pos_real > top_k:
                linhas.append("  " + f"{'...':<15} | {'...':>8} {'...':>8} {'...':>8} {'...':>8}   ...  {'...':>8} |       {'':>9}        {'...':>9}")

            linhas.append(
                f"  {tag:<15} | {v[0]:+8.4f} {v[1]:+8.4f} {v[2]:+8.4f} {v[3]:+8.4f}   ...  {v[-1]:+8.4f} |   {sinal_mult}  {q_str:>9}   {sinal_eq}   [{sc:+8.4f}]"
            )

        linhas.extend([
            "  " + "-" * 86,
            "",
            "Legenda das linhas exibidas acima:",
        ])
        for idx in idxs:
            pos_real = int(np.where(self.ultima_ordem == idx)[0][0]) + 1
            sc = float(self.ultimos_scores[idx])
            texto_curto = self.posts_texto[idx][:72] + ("..." if len(self.posts_texto[idx]) > 72 else "")
            linhas.append(f"  • {pos_real:>3}º (p̂_{idx+1:<3}) [cos θ = {sc:+.4f}] → {texto_curto}")

        linhas.extend([
            "",
            "Observação de Álgebra Linear:",
            f"  Como cada linha de P foi dividida pela própria norma L2, o produto matriz-vetor S = P · q̂",
            f"  calcula os {m} cossenos simultaneamente com {m * d:,} multiplicações escalares — o mesmo".replace(",", "."),
            "  princípio que permite acelerar buscas semânticas em GPUs usando álgebra matricial (BLAS).",
            "==========================================================================================",
        ])

        self.txt_matriz.configure(state="normal")
        self.txt_matriz.delete("1.0", "end")
        self.txt_matriz.insert("1.0", "\n".join(linhas))
        self.txt_matriz.configure(state="disabled")

    # --------------------------------------------------------------------------
    # ADICIONAR POST AO VIVO (EMPILHA UMA NOVA LINHA NA MATRIZ P)
    # --------------------------------------------------------------------------
    def adicionar_post_dialog(self):
        if self.modelo is None:
            return
        novo_texto = simpledialog.askstring("Novo Post na Matriz P", "Digite o texto do novo post:", parent=self.root)
        if not novo_texto or not novo_texto.strip():
            return
        novo_tema = (
            simpledialog.askstring("Categoria", "Categoria do post (ex: Ciência, Esportes):", parent=self.root)
            or "Novo"
        )

        vec_bruto = self.modelo.encode(novo_texto.strip(), convert_to_numpy=True).astype(np.float64)
        vec_norm = vec_bruto / max(float(np.linalg.norm(vec_bruto)), 1e-12)

        self.posts_texto.append(novo_texto.strip())
        self.posts_tema.append(novo_tema.strip() or "Novo")
        self.P_bruta = np.vstack([self.P_bruta, vec_bruto])
        self.P_norm = np.vstack([self.P_norm, vec_norm])

        messagebox.showinfo(
            "Matriz P Atualizada",
            f"Post vetorizado e empilhado na matriz P!\nNova dimensão: P ∈ ℝ^({self.P_norm.shape[0]} × {self.P_norm.shape[1]})",
        )
        self.executar_busca()


if __name__ == "__main__":
    root = tk.Tk()
    app = AppBuscaSemantica(root)
    root.mainloop()