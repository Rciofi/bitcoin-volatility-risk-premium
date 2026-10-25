"""
montar_B2.py — reconstrói as cópias de outputs/B2/ e a procedencia_B2.csv a partir das pastas de
outputs/diagnostico_b2/ da Fase 3 (v4.4: 15 variáveis), sem estimar nada.

Origens (uma linha da procedência por cópia, na ordem da procedência anterior):
  passo 1   20261024_174134             corr_erro_inovacao
  passo 2   20261025_105332_passo2      ic_corr_e_u                      (refeito com o fallback corrigido)
  passo 3   20261024_224308_passo3      tamanho_poder
  passo 4   20261025_105434_passo4      holm, entre_horizontes, um_fator, testes_por_horizonte, regime,
                                        oos_metricas, oos_pontas_grade, conferencia_passo4  (refeito)
  passo 4B  20261024_174603_passo4B     floresta_retorno_metricas, placebo_floresta, floresta_limites_grade,
                                        sanidade_floresta_h1 (de sanidade_protocolo_h1.csv), conferencia_etapa_a
  passo 4b  20261024_204038_passo4b     tamanho_4b, conferencia_4b
  passo 5   20261025_105612_passo5      componentes_*, regime_*, conferencia_passo5      (refeito)
  passo 6   P6 (pasta nova do passo 6)  ponte_* e conferencia_passo6 (refeito com o 4B novo e a leitura B
                                        do T11 refeita com as 15 variáveis)
  passo 7   20261024_200706_passo7      regressor_gerado_*, ponte_ridge (com previo_a_dp)
  passo 8   20261024_134833_passo8      sens_profundidade_*

Regras (sai com erro na primeira falha; nada é gravado antes de todas as conferências de leitura):
  - commit_origem = último commit que tocou a origem; o blob da origem nesse commit = o conteúdo em disco
    (SHA-256 normalizado para LF); o script de cada passo no commit_origem = o do HEAD (não mudou depois);
  - árvore de trabalho limpa em code/, outputs/diagnostico_b2/ e outputs/B2/;
  - backup de outputs/B2/ inteiro na pasta indicada antes de sobrescrever;
  - ao fim: releitura, SHA de toda cópia = o registrado, nenhum arquivo de outputs/B2/ fora da procedência.

Uso:  python code/montar_B2.py <pasta de backup de outputs/B2>
"""
import hashlib
import os
import shutil
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
BACKUP = sys.argv[1]
B2 = "outputs/B2"
D = "outputs/diagnostico_b2"
AMB = "Python 3.14.4; numpy 2.4.4; pandas 3.0.2; scipy 1.17.1; joblib 1.5.3; statsmodels 0.14.6"
AMB_ML = AMB + "; scikit-learn 1.8.0"
COLS = ["arquivo", "origem", "commit_origem", "git_blob_origem", "sha256_regra", "sha256_conteudo_lf", "linhas",
        "script", "git_blob_script", "sha256_script_lf", "comandos", "execucao", "nucleos", "segundos", "semente",
        "conferencia", "ambiente", "observacao"]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def lf(path):
    return open(path, "rb").read().replace(b"\r\n", b"\n")


def sha(path):
    return hashlib.sha256(lf(path)).hexdigest()


def blob(commit, path):
    return git("rev-parse", f"{commit}:{path}")


def n_bate(path, col="bate"):
    c = pd.read_csv(path)
    assert c[col].all(), path
    return len(c)


def n_dif(path, tol=1e-9):
    c = pd.read_csv(path)
    assert (c.dif.abs() <= tol).all(), path
    return len(c)


def segundos_de(pasta, col="segundos"):
    """Soma do tempo.csv da pasta; vazio se o passo não grava tempo.csv (nunca um valor fixo)."""
    p = f"{pasta}/tempo.csv"
    return round(float(pd.read_csv(p)[col].sum()), 1) if os.path.exists(p) else ""


assert not git("status", "--porcelain", "--untracked-files=no", "--", "code", D, B2), \
    "árvore de trabalho com mudanças rastreadas em code/, diagnostico_b2/ ou B2/"
P1, P2, P3 = f"{D}/20261024_174134", f"{D}/20261025_105332_passo2", f"{D}/20261024_224308_passo3"
P4, PB, P4b = f"{D}/20261025_105434_passo4", f"{D}/20261024_174603_passo4B", f"{D}/20261024_204038_passo4b"
P4A_LIDA = f"{D}/20261024_174335_passo4"           # Etapa A que o 4B leu (idêntica à P4, tolerância 1e-9)
P5, P7, P8 = f"{D}/20261025_105612_passo5", f"{D}/20261024_200706_passo7", f"{D}/20261024_134833_passo8"
P6 = f"{D}/20261025_191331_passo6"                 # passo 6 refeito (4B novo e leitura B do T11 com 15 variáveis)
assert "AAAAMMDD" not in P6, "P6 ainda não foi preenchida"
T11_ARV = "outputs/T11"                            # leitura B do T11 refeita (etapa arvore_retorno, 15 variáveis)
S = {k: f"code/diagnostico_b2/{v}.py" for k, v in {
    "p1": "diagnostico_b2", "p2": "bootstrap_wald_b2", "p3": "mc_rotacao_poder_b2", "p4": "passo4_horizontes_b2",
    "pB": "passo4_floresta_b2", "p4b": "passo4b_tamanho_b2", "p5": "passo5_componentes_regime_b2",
    "p6": "passo6_ponte_retorno_b2", "p7": "passo7_regressor_gerado_b2", "p8": "passo8_profundidade_arvores_b2"}.items()}
soma = lambda p, col="segundos": round(float(pd.read_csv(p)[col].sum()), 1)  # noqa: E731
total = lambda p: round(float(pd.read_csv(p).set_index("etapa").segundos.get("total", pd.read_csv(p).segundos.sum())), 1)  # noqa: E731
meta = {
    "p1": dict(script=S["p1"], comandos=f"python {S['p1']}", execucao="2026-10-24 17:41 a 17:42 (cadeia 2, etapa 6b)",
               nucleos=16, segundos=40, semente="sem aleatoriedade",
               conferencia=f"sanidade.csv do passo 1: {n_bate(f'{P1}/sanidade.csv')} itens verdadeiros", ambiente=AMB_ML),
    "p2": dict(script=S["p2"], comandos=f"BVRP_PASSO1={P1} python {S['p2']}",
               execucao="2026-10-25 10:53 a 10:54 (etapa 10a; réplica de 20261024_174215_passo2, idêntica com tolerância 1e-9)",
               nucleos=16, segundos=total(f"{P2}/tempo.csv"), semente="default_rng([20261020, ...]), 32 pedaços",
               conferencia=f"conferencia_hac.csv do passo 2: {n_bate(f'{P2}/conferencia_hac.csv')} itens verdadeiros",
               ambiente=AMB),
    "p3": dict(script=S["p3"],
               comandos=f"python {S['p3']} --etapa observado | python {S['p3']} --etapa simulacao --out {P3}",
               execucao="2026-10-24 22:43 (observado, 13 s) | 2026-10-24 22:43 a 2026-10-25 01:05 (simulação, 40 células)",
               nucleos=16, segundos=round(soma(f"{P3}/tempo_celulas.csv")),
               semente="default_rng([20261020, 5, caso, ruído, ρ em 1/10.000, réplica])",
               conferencia=f"{P3}/conferencia_hac.csv: {n_bate(f'{P3}/conferencia_hac.csv')} itens, todos verdadeiros",
               ambiente=AMB),
    "p4": dict(script=S["p4"], comandos=f"BVRP_PASSO1={P1} python {S['p4']}",
               execucao="2026-10-25 10:54 a 10:56 (etapa 10b; réplica de 20261024_174335_passo4, idêntica com tolerância 1e-9)",
               nucleos=16, segundos=total(f"{P4}/tempo.csv"),
               semente="bootstrap default_rng([20261020, 4 ou 5, desenho ou corte, h, bloco, pedaço]); rotação e fora da amostra sem aleatoriedade",
               conferencia=f"conferencia.csv do passo 4: {n_bate(f'{P4}/conferencia.csv')} itens verdadeiros", ambiente=AMB_ML),
    "pB": dict(script=S["pB"], comandos=f"python {S['pB']} --etapa-a {P4A_LIDA}", execucao="2026-10-24 17:46 a 19:41 (cadeia 2, etapa 7)",
               nucleos=16, segundos=soma(f"{PB}/tempo.csv"),
               semente="floresta random_state = 42; placebo default_rng([42, permutação, origem, h])",
               conferencia=(f"sanidade_protocolo_h1.csv: {n_bate(f'{PB}/sanidade_protocolo_h1.csv')} itens verdadeiros; "
                            f"conferencia_etapa_a.csv: {n_bate(f'{PB}/conferencia_etapa_a.csv')} itens verdadeiros"),
               ambiente=AMB_ML),
    "p4b": dict(script=S["p4b"], comandos=f"python {S['p4b']}", execucao="2026-10-24 20:40 a 22:09 (cadeia 2, etapa 8b)",
                nucleos=16, segundos=soma(f"{P4b}/tempo_celulas.csv"), semente="default_rng([20261020, 7, caso, ruído, h, réplica])",
                conferencia=f"conferencia.csv do 4b: {n_bate(f'{P4b}/conferencia.csv')} itens verdadeiros (W numpy × hac_utils, h = 30)",
                ambiente=AMB),
    "p5": dict(script=S["p5"], comandos=f"BVRP_PASSO4={P4} python {S['p5']}",
               execucao="2026-10-25 10:56 (etapa 10c; réplica de 20261024_174547_passo5, idêntica com tolerância 1e-9)",
               nucleos=16, segundos=total(f"{P5}/tempo.csv"),
               semente="componentes default_rng([20261020, 6, h, bloco, pedaço]); regime default_rng([20261020, 5, corte, h, bloco, pedaço]) (as do passo 4)",
               conferencia=f"conferencia.csv do passo 5: {n_bate(f'{P5}/conferencia.csv')} itens verdadeiros", ambiente=AMB),
    "p6": dict(script=S["p6"], comandos=f"BVRP_T11_ARVORE={T11_ARV} BVRP_PASSO4B={PB} python {S['p6']}",
               execucao="2026-10-25 19:13:27",
               nucleos=1, segundos=segundos_de(P6), semente="sem aleatoriedade (lê previsões gravadas; não reestima florestas)",
               conferencia=f"conferencia.csv do passo 6: {n_bate(f'{P6}/conferencia.csv')} itens verdadeiros", ambiente=AMB),
    "p7": dict(script=S["p7"],
               comandos=(f"python {S['p7']} (na cadeia, sem argumentos: --B 1999 e --B-floresta 499 são os padrões do "
                         f"script) | python {S['p7']} --previo --out {P7} --celulas ridge_fixo_bic,ridge_fixo_p29,"
                         "ridge_fixo_p60,ridge_conjunto_987,ridge_conjunto_1776,floresta_conjunto_987"),
               execucao="2026-10-24 20:07 a 20:40 (cadeia 2, etapa 8a) | 2026-10-25 10:41 (--previo; pedaços gravados pulados)",
               nucleos=16, segundos=soma(f"{P7}/tempo.csv"),
               semente="default_rng([20261020, 8, célula, r]); prévia (a) [20261020, 8, 90, sorteio, r]; blocos do retorno simples [20261020, 8, 10, h, bloco]; ponte em log com as chaves do passo 4 [4, 2, h, bloco]",
               conferencia=f"sanidade.csv do passo 7: {n_bate(f'{P7}/sanidade.csv')} itens verdadeiros", ambiente=AMB_ML),
    "p8": dict(script=S["p8"], comandos=f"python {S['p8']}", execucao="2026-10-24 13:48 a 14:12 (cadeia principal, etapa 5)",
               nucleos=16, segundos=segundos_de(P8), semente="random_state 42 (floresta e XGBoost), como no T5; MCS default_rng([20261001, bloco, r])",
               conferencia=f"sanidade.csv do passo 8: {n_dif(f'{P8}/sanidade.csv')} itens com |dif| <= 1e-9",
               ambiente=AMB_ML + "; xgboost 3.2.0"),
}
assert all("PREENCHER" not in str(v) for v in meta["p6"].values()), "execução do passo 6 ainda não foi preenchida"
NOTA_4A = f"; Etapa A lida pelo 4B: {P4A_LIDA}, idêntica a {P4} (tolerância 1e-9)"
# (cópia em B2, origem, passo, observação)
copias = [
    ("holm_B2.csv", f"{P4}/holm.csv", "p4", "p e Holm por desenho, h e L (variante principal)"),
    ("entre_horizontes_B2.csv", f"{P4}/entre_horizontes.csv", "p4", "min-p (principal) e max W entre horizontes; linha sensibilidade_g*"),
    ("um_fator_B2.csv", f"{P4}/um_fator.csv", "p4", "um fator: Ridge e floresta f(X) − IV"),
    ("testes_por_horizonte_B2.csv", f"{P4}/testes_por_horizonte.csv", "p4", "todas as variantes de L, g e ℓ"),
    ("regime_B2.csv", f"{P4}/regime.csv", "p4", "regime com B̂ do Ridge, h = 30 e 60, cortes fixo e expansivo"),
    ("oos_metricas_B2.csv", f"{P4}/oos_metricas.csv", "p4", "MQO, Ridge e LASSO fora da amostra"),
    ("oos_pontas_grade_B2.csv", f"{P4}/oos_pontas_grade.csv", "p4", "α do Ridge e do LASSO nas pontas da grade"),
    ("conferencia_passo4_B2.csv", f"{P4}/conferencia.csv", "p4", "conferência do passo 4"),
    ("floresta_retorno_metricas_B2.csv", f"{PB}/floresta_retorno_metricas.csv", "pB", "floresta direto no retorno (R_log)"),
    ("placebo_floresta_B2.csv", f"{PB}/placebo.csv", "pB", "placebo da floresta, 10 permutações por h"),
    ("floresta_limites_grade_B2.csv", f"{PB}/floresta_limites_grade.csv", "pB", "hiperparâmetros da floresta nas pontas da grade"),
    ("sanidade_floresta_h1_B2.csv", f"{PB}/sanidade_protocolo_h1.csv", "pB",
     "sanidade do protocolo em h = 1 × leitura B do T11 (origens, n_treino, treino_fim e realizado = log1p do simples)"),
    ("conferencia_etapa_a_B2.csv", f"{PB}/conferencia_etapa_a.csv", "pB", "média histórica e realizado = Etapa A"),
    ("tamanho_4b_B2.csv", f"{P4b}/tamanho_4b.csv", "p4b", "tamanho (ρ = 0) em h = 1 e 60; 24 células, R = 1.000"),
    ("conferencia_4b_B2.csv", f"{P4b}/conferencia.csv", "p4b", "conferência do 4b: W numpy × hac_utils em h = 30"),
    ("corr_erro_inovacao_B2.csv", f"{P1}/p1_corr_erro_inovacao.csv", "p1", "corr(e, u), EP HAC e subamostras sem sobreposição"),
    ("ic_corr_e_u_B2.csv", f"{P2}/ic_corr_e_u.csv", "p2", "IC de corr(e, u) por bootstrap, B = 9.999"),
    ("tamanho_poder_B2.csv", f"{P3}/tamanho_poder.csv", "p3", "celulas: 40; replicas: R = 1.000 (ρ = 0) e 500 (ρ > 0)"),
    ("componentes_testes_B2.csv", f"{P5}/componentes_testes.csv", "p5", "componentes: W e p por h, L, hipótese e variante"),
    ("componentes_holm_B2.csv", f"{P5}/componentes_holm.csv", "p5", None),
    ("componentes_coeficientes_B2.csv", f"{P5}/componentes_coeficientes.csv", "p5", None),
    ("regime_testes_B2.csv", f"{P5}/regime_testes.csv", "p5", None),
    ("regime_coeficientes_B2.csv", f"{P5}/regime_coeficientes.csv", "p5", None),
    ("conferencia_passo5_B2.csv", f"{P5}/conferencia.csv", "p5", None),
    ("ponte_dois_retornos_B2.csv", f"{P6}/dois_retornos.csv", "p6", None),
    ("ponte_conversao_B2.csv", f"{P6}/conversao.csv", "p6", None),
    ("ponte_concentracao_h60_B2.csv", f"{P6}/concentracao_h60.csv", "p6", None),
    ("ponte_maiores_retornos_h60_B2.csv", f"{P6}/maiores_retornos_h60.csv", "p6", None),
    ("ponte_hiperparametros_B2.csv", f"{P6}/hiperparametros.csv", "p6", None),
    ("conferencia_passo6_B2.csv", f"{P6}/conferencia.csv", "p6", None),
    ("regressor_gerado_atenuacao_B2.csv", f"{P7}/atenuacao.csv", "p7", None),
    ("regressor_gerado_ar_B2.csv", f"{P7}/ar.csv", "p7", None),
    ("regressor_gerado_verdade_B2.csv", f"{P7}/verdade.csv", "p7", None),
    ("regressor_gerado_variancias_B2.csv", f"{P7}/variancias.csv", "p7", None),
    ("regressor_gerado_previo_B2.csv", f"{P7}/previo_a_dp.csv", "p7", None),
    ("ponte_ridge_B2.csv", f"{P7}/ponte_ridge.csv", "p7", None),
    ("regressor_gerado_sanidade_B2.csv", f"{P7}/sanidade.csv", "p7", None),
    ("sens_profundidade_resultados_B2.csv", f"{P8}/resultados.csv", "p8", None),
    ("sens_profundidade_profundidades_B2.csv", f"{P8}/profundidades.csv", "p8", None),
    ("sens_profundidade_sanidade_B2.csv", f"{P8}/sanidade.csv", "p8", None),
]
antiga = pd.read_csv(f"{B2}/procedencia_B2.csv", dtype=str, keep_default_na=False).set_index("arquivo")
assert [f"{B2}/{a}" for a, *_ in copias] == list(antiga.index), "lista de cópias ≠ procedência anterior"

# 1. Todas as conferências de leitura, antes de gravar qualquer coisa
linhas = []
for arq, origem, passo, obs in copias:
    dst = f"{B2}/{arq}"
    m = meta[passo]
    commit = git("log", "-1", "--format=%H", "--", origem)
    assert commit, f"origem não commitada: {origem}"
    s_origem = sha(origem)
    assert hashlib.sha256(subprocess.run(["git", "show", f"{commit}:{origem}"], capture_output=True,
                                         check=True).stdout).hexdigest() == s_origem, f"blob ≠ disco: {origem}"
    assert blob(commit, m["script"]) == blob("HEAD", m["script"]), f"script mudou depois do commit da origem: {m['script']}"
    if obs is None:
        obs = antiga.loc[dst, "observacao"]
    if passo == "p4":
        obs += NOTA_4A
    if m["segundos"] == "":
        obs += "; segundos vazio: o passo não grava tempo.csv (o script só imprime a duração no log da execução)"
    linhas.append({"arquivo": dst, "origem": origem, "commit_origem": commit, "git_blob_origem": blob(commit, origem),
                   "sha256_regra": "conteudo_lf", "sha256_conteudo_lf": s_origem, "linhas": lf(origem).count(b"\n"),
                   "script": m["script"], "git_blob_script": blob(commit, m["script"]), "sha256_script_lf": sha(m["script"]),
                   "comandos": m["comandos"], "execucao": m["execucao"], "nucleos": m["nucleos"], "segundos": m["segundos"],
                   "semente": m["semente"], "conferencia": m["conferencia"], "ambiente": m["ambiente"], "observacao": obs})
proc = pd.DataFrame(linhas)[COLS]

# 2. Backup de outputs/B2 e gravação
assert not os.path.exists(BACKUP), f"backup já existe: {BACKUP}"
shutil.copytree(B2, BACKUP)
for arq, origem, _, _ in copias:
    with open(f"{B2}/{arq}", "wb") as fh:
        fh.write(lf(origem))
proc.to_csv(f"{B2}/procedencia_B2.csv", index=False, lineterminator="\n")

# 3. Releitura
r = pd.read_csv(f"{B2}/procedencia_B2.csv", dtype=str, keep_default_na=False)
assert len(r) == len(copias) and list(r.columns) == COLS
for _, x in r.iterrows():
    assert sha(x.arquivo) == x.sha256_conteudo_lf, x.arquivo
presentes = {f"{B2}/{f}" for f in os.listdir(B2) if f != "procedencia_B2.csv"}
assert presentes == set(r.arquivo), presentes ^ set(r.arquivo)
print(f"procedencia_B2.csv: {len(r)} linhas; SHA-256 (LF) de todas as cópias confere; backup em {BACKUP}")
print(r[["arquivo", "origem", "commit_origem"]].assign(commit_origem=lambda d: d.commit_origem.str[:7]).to_string(index=False))
