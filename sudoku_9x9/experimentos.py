"""Experimentos do bônus 9x9.

Gera os tabuleiros de teste, roda LTN, LBM e o reparo MaxSAT e salva:
    data/benchmark_9x9.csv     tabuleiros usados (81 dígitos, 0 = vazio)
    data/resultados_9x9.csv    uma linha por execução

Tabuleiros (semente fixa 2026, cada um a partir de uma grade diferente):
    - 2 fáceis (60 pistas), 2 médios (45) e 2 difíceis (35), todos com
      solução única conferida pelo SAT solver;
    - 1 sem solução: um tabuleiro de 45 pistas com uma pista trocada para
      repetir um número na linha (o SAT solver confirma 0 soluções).

Execuções:
    - LTN e LBM diretos nos 7 tabuleiros, sementes 0, 1 e 2;
    - MaxSAT (degree, random e greedy) com LTN e com LBM no tabuleiro sem
      solução, semente 0;
    - MaxSAT (degree) com LBM nos difíceis, semente 0, para ver o que o
      reparo faz quando o solver falha num tabuleiro que TEM solução;
    - geração: LBM a partir do tabuleiro vazio, sementes 0 a 4.

Uso (na raiz do repositório): python -m sudoku_9x9.experimentos
Leva alguns minutos, a maior parte no LTN quando ele não converge.
"""
from __future__ import annotations
import csv
import random
import warnings
from pathlib import Path

from .kb import (N, SOLUCAO_BASE, build_kb, count_solutions, count_violations,
                 rule_labels, violations_by_rule)
from . import lbm_solver, ltn_solver
from .maxsat_repair import repair

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parent.parent
SEMENTE = 2026
NIVEIS = (("facil", 60), ("medio", 45), ("dificil", 35))


def grade_aleatoria(rng: random.Random):
    """Embaralha a grade base sem quebrar as regras: troca os números entre
    si, troca linhas dentro de cada faixa de blocos e colunas dentro de cada
    pilha de blocos."""
    numeros = list(range(1, N + 1))
    rng.shuffle(numeros)
    linhas = [faixa * 3 + i for faixa in rng.sample(range(3), 3)
              for i in rng.sample(range(3), 3)]
    colunas = [pilha * 3 + j for pilha in rng.sample(range(3), 3)
               for j in rng.sample(range(3), 3)]
    return [[numeros[SOLUCAO_BASE[r][c] - 1] for c in colunas] for r in linhas]


def tirar_pistas(grade, n_pistas: int, rng: random.Random):
    """Apaga casas em ordem aleatória, mantendo a solução única (SAT solver)."""
    b = [row[:] for row in grade]
    casas = [(r, c) for r in range(N) for c in range(N)]
    rng.shuffle(casas)
    for r, c in casas:
        if sum(v != 0 for row in b for v in row) <= n_pistas:
            break
        v, b[r][c] = b[r][c], 0
        if count_solutions(b) != 1:
            b[r][c] = v
    return b


def gerar_tabuleiros():
    rng = random.Random(SEMENTE)
    tabs = []
    for nivel, n_pistas in NIVEIS:
        for i in range(2):
            b = tirar_pistas(grade_aleatoria(rng), n_pistas, rng)
            tabs.append({"id": f"{nivel}_{i + 1}", "nivel": nivel, "board": b})
    # Sem solução: copia uma pista para outra casa da mesma linha.
    b = tirar_pistas(grade_aleatoria(rng), 45, rng)
    linha = next(r for r in range(N) if sum(v != 0 for v in b[r]) >= 2)
    cols = [c for c in range(N) if b[linha][c] != 0]
    b[linha][cols[1]] = b[linha][cols[0]]
    assert count_solutions(b) == 0
    tabs.append({"id": "sem_solucao", "nivel": "sem_solucao", "board": b})
    for t in tabs:
        t["pistas"] = sum(v != 0 for row in t["board"] for v in row)
        t["solucoes"] = count_solutions(t["board"])
    return tabs


def _str(board) -> str:
    return "".join(str(v) for row in board for v in row)


def _linha(tab, metodo, semente, res, extra=None):
    kb = build_kb(tab["board"])
    por_regra = violations_by_rule(res["board"], kb, rule_labels(tab["board"]))
    linha = {"id": tab["id"], "nivel": tab["nivel"], "pistas": tab["pistas"],
             "metodo": metodo, "semente": semente,
             "resolvido": int(res.get("converged", res.get("solved", False))),
             "violacoes": res["n_viol"], "tempo": round(res["time"], 3),
             "iteracoes": res.get("iters", res.get("steps", "")),
             "reparos": "", "resolvido_original": "",
             **{r: por_regra[r] for r in ("R1", "R2", "R3", "R4", "R5")},
             "tabuleiro": _str(res["board"])}
    if extra:
        linha.update(extra)
    return linha


def main():
    tabs = gerar_tabuleiros()
    (RAIZ / "data").mkdir(exist_ok=True)
    with open(RAIZ / "data" / "benchmark_9x9.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "nivel", "pistas", "solucoes", "board"])
        for t in tabs:
            w.writerow([t["id"], t["nivel"], t["pistas"], t["solucoes"], _str(t["board"])])
    print("Tabuleiros:", ", ".join(f"{t['id']} ({t['pistas']} pistas, "
                                   f"{t['solucoes']} solução)" for t in tabs))

    linhas = []
    for t in tabs:
        for s in (0, 1, 2):
            for nome, fn in (("ltn", ltn_solver.solve), ("lbm", lbm_solver.solve)):
                res = fn(t["board"], seed=s)
                linhas.append(_linha(t, nome, s, res))
                print(f"{t['id']:12s} {nome} s{s}: resolvido={int(res['converged'])} "
                      f"violações={res['n_viol']} tempo={res['time']:.2f}s")

    import time
    def com_maxsat(t, nome, fn, heur):
        t0 = time.perf_counter()
        res = repair(t["board"], lambda b: fn(b, seed=0), heuristic=heur)
        res["time"] = time.perf_counter() - t0
        linhas.append(_linha(t, f"{nome}+maxsat:{heur}", 0, res, {
            "reparos": res["n_repairs"],
            "resolvido_original": int(res["original_solved"])}))
        print(f"{t['id']:12s} {nome}+maxsat:{heur}: resolvido={int(res['solved'])} "
              f"original={int(res['original_solved'])} reparos={res['n_repairs']}")

    sem = tabs[-1]
    for heur in ("degree", "random", "greedy"):
        com_maxsat(sem, "lbm", lbm_solver.solve, heur)
        com_maxsat(sem, "ltn", ltn_solver.solve, heur)
    for t in tabs:
        if t["nivel"] == "dificil":
            com_maxsat(t, "lbm", lbm_solver.solve, "degree")

    vazio = {"id": "vazio", "nivel": "vazio", "pistas": 0,
             "board": [[0] * N for _ in range(N)]}
    for s in range(5):
        res = lbm_solver.generate(seed=s)
        linhas.append(_linha(vazio, "lbm:gerar", s, res))
        print(f"vazio        lbm gerar s{s}: válido={int(res['converged'])} "
              f"tempo={res['time']:.2f}s")

    with open(RAIZ / "data" / "resultados_9x9.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    print(f"\n{len(linhas)} execuções salvas em data/resultados_9x9.csv")


if __name__ == "__main__":
    main()
