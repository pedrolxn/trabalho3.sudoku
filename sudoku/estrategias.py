"""Bônus: estratégias de raciocínio sobre a mesma KB (4x4 e 9x9).

Três estratégias, todas trabalhando direto nas cláusulas de R1–R5:

1. Propagação unitária (dedução lógica, sem busca)
   Se todos os literais de uma cláusula, menos um, já são falsos, o último
   PRECISA ser verdadeiro. Repetindo isso até nada mudar, a KB deduz casas
   sozinha. Cada dedução guarda a cláusula que a justifica, então o
   raciocínio pode ser conferido passo a passo. No Sudoku, isso corresponde
   às estratégias que uma pessoa usa:
     - "naked single": a casa só tem um número possível
       (a cláusula "pelo menos um" de R1 ficou com um literal);
     - "hidden single": um número só cabe numa casa da linha, coluna ou
       bloco (a cláusula "pelo menos um" de R2, R3 ou R4 ficou com um literal);
     - "eliminação": uma cláusula "no máximo um" tira um número de uma casa.
   Resultado: "resolvido" (deduziu tudo), "contradição" (provou que o
   tabuleiro não tem solução, apontando a cláusula) ou "indeterminado"
   (parou sem decidir todas as casas; não é erro, só falta de dedução).

2. MaxSAT exato (RC2, do PySAT)
   R1–R4 viram cláusulas obrigatórias e cada pista (R5) uma cláusula
   relaxável de peso 1. O RC2 acha o MENOR número de pistas que precisa ser
   relaxado. Serve de gabarito para as heurísticas do laço de reparo
   (degree, random e greedy), que não garantem esse mínimo.

3. Híbrido: propagação + LTN ou LBM
   Primeiro a propagação deduz o que for possível; as casas deduzidas viram
   pistas novas e só o resto vai para o solver neural. Se a propagação
   provar contradição, o solver nem é chamado.

Uso (na raiz do repositório):
    python -m sudoku.estrategias           # roda tudo e salva os CSVs
    from sudoku.estrategias import propagar, maxsat_exato, hibrido
"""
from __future__ import annotations
import csv
import time
import warnings
from pathlib import Path
from types import ModuleType
from typing import Callable, Dict, List

from . import kb as kb4

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Propagação unitária
# ---------------------------------------------------------------------------
def _tipo(regra: str, tamanho: int, sinal: int) -> str:
    if regra == "R5":
        return "pista"
    if sinal == -1:
        return "eliminação"
    return "naked single" if regra == "R1" else "hidden single"


def propagar(board: List[List[int]], kb: ModuleType = kb4) -> Dict:
    """Propagação unitária sobre a KB do tabuleiro (4x4 com kb4, 9x9 com o
    kb de sudoku_9x9). Não faz busca nem relaxa pistas.

    Retorna:
      status      'resolvido' | 'contradição' | 'indeterminado'
      board       casas deduzidas (0 = não decidida)
      passos      lista de deduções {clausula, regra, literal, tipo}
      conflito    índice da cláusula falsa, quando há contradição
    """
    clauses = kb.build_kb(board)
    labels = kb.rule_labels(board)
    n = kb.N
    valor: Dict[tuple, int] = {}            # (r, c, k) -> +1 (verdadeiro) | -1 (falso)
    passos = []
    out = [[0] * n for _ in range(n)]
    mudou = True
    while mudou:
        mudou = False
        for i, cl in enumerate(clauses):
            livres = []
            satisfeita = False
            for (r, c, k, s) in cl:
                v = valor.get((r, c, k))
                if v is None:
                    livres.append((r, c, k, s))
                elif v == s:
                    satisfeita = True
                    break
            if satisfeita:
                continue
            if not livres:
                return {"status": "contradição", "board": out, "passos": passos,
                        "conflito": i, "regra_conflito": labels[i]}
            if len(livres) == 1:
                r, c, k, s = livres[0]
                valor[(r, c, k)] = s
                if s == 1:
                    out[r - 1][c - 1] = k
                passos.append({"clausula": i, "regra": labels[i],
                               "literal": (r, c, k, s),
                               "tipo": _tipo(labels[i], len(cl), s)})
                mudou = True
    completo = all(v != 0 for row in out for v in row)
    ok = completo and kb_count_violations(out, clauses) == 0
    return {"status": "resolvido" if ok else "indeterminado", "board": out,
            "passos": passos, "conflito": None, "regra_conflito": None}


def kb_count_violations(board, clauses) -> int:
    return sum(1 for cl in clauses
               if not any((board[r - 1][c - 1] == k) == (s == +1)
                          for (r, c, k, s) in cl))


def resumo_passos(res: Dict) -> Dict[str, int]:
    """Quantas deduções de cada tipo (sem contar as pistas)."""
    out = {"naked single": 0, "hidden single": 0, "eliminação": 0}
    for p in res["passos"]:
        if p["tipo"] in out:
            out[p["tipo"]] += 1
    return out


# ---------------------------------------------------------------------------
# 2. MaxSAT exato
# ---------------------------------------------------------------------------
def maxsat_exato(board: List[List[int]], kb: ModuleType = kb4) -> Dict:
    """Menor conjunto de pistas a relaxar (R1–R4 obrigatórias, R5 peso 1).

    Retorna {'relaxar': n, 'pistas_relaxadas': [(r, c, k)], 'board': solução}.
    """
    from pysat.examples.rc2 import RC2
    from pysat.formula import WCNF

    def lit(r, c, k, s):
        return kb.var_index(r, c, k) * s

    vazio = [[0] * kb.N for _ in range(kb.N)]
    wcnf = WCNF()
    for cl in kb.build_kb(vazio):
        wcnf.append([lit(*l) for l in cl])
    pistas = [(r, c, board[r - 1][c - 1]) for r in range(1, kb.N + 1)
              for c in range(1, kb.N + 1) if board[r - 1][c - 1]]
    for (r, c, k) in pistas:
        wcnf.append([lit(r, c, k, 1)], weight=1)
    with RC2(wcnf) as rc2:
        modelo = set(x for x in rc2.compute() if x > 0)
        custo = rc2.cost
    sol = [[next(k for k in range(1, kb.N + 1) if kb.var_index(r, c, k) in modelo)
            for c in range(1, kb.N + 1)] for r in range(1, kb.N + 1)]
    relaxadas = [(r, c, k) for (r, c, k) in pistas if sol[r - 1][c - 1] != k]
    return {"relaxar": custo, "pistas_relaxadas": relaxadas, "board": sol}


# ---------------------------------------------------------------------------
# 3. Híbrido: propagação + solver neural
# ---------------------------------------------------------------------------
def hibrido(board: List[List[int]], solver_fn: Callable, kb: ModuleType = kb4) -> Dict:
    """Propaga, completa o tabuleiro com as casas deduzidas e chama o solver
    (LTN ou LBM) só no que sobrou. O resultado é conferido contra a KB
    ORIGINAL do tabuleiro."""
    t0 = time.perf_counter()
    prop = propagar(board, kb)
    if prop["status"] == "contradição":
        return {"status": "contradição provada", "converged": False,
                "board": prop["board"], "n_viol": None,
                "deduzidas": sum(1 for r in range(kb.N) for c in range(kb.N)
                                 if not board[r][c] and prop["board"][r][c]),
                "chamou_solver": False, "time": time.perf_counter() - t0}
    ampliado = [[board[r][c] or prop["board"][r][c] for c in range(kb.N)]
                for r in range(kb.N)]
    deduzidas = sum(1 for r in range(kb.N) for c in range(kb.N)
                    if not board[r][c] and prop["board"][r][c])
    if prop["status"] == "resolvido":
        final, chamou = ampliado, False
    else:
        final, chamou = solver_fn(ampliado)["board"], True
    n_viol = kb_count_violations(final, kb.build_kb(board))
    return {"status": "resolvido" if n_viol == 0 else "falhou",
            "converged": n_viol == 0, "board": final, "n_viol": n_viol,
            "deduzidas": deduzidas, "chamou_solver": chamou,
            "time": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# Experimentos
# ---------------------------------------------------------------------------
def _ler_4x4(path: Path):
    out = []
    for i, row in enumerate(csv.reader(open(path))):
        v = [int(x) for x in row[:16]]
        out.append({"id": f"{path.stem}_{i}", "nivel": row[16],
                    "board": [v[r * 4:(r + 1) * 4] for r in range(4)]})
    return out


def _ler_9x9(path: Path):
    out = []
    for row in csv.DictReader(open(path)):
        s = row["board"]
        out.append({"id": row["id"], "nivel": row["nivel"],
                    "board": [[int(s[r * 9 + c]) for c in range(9)] for r in range(9)]})
    return out


def gerar_minimos(n: int = 3, semente: int = 7):
    """Tabuleiros 9x9 com o mínimo de pistas que mantém a solução única
    (23 a 26), escolhidos entre os que a propagação NÃO resolve sozinha.
    São os casos em que o híbrido precisa do solver neural."""
    import random
    from sudoku_9x9 import kb as kb9
    from sudoku_9x9.experimentos import grade_aleatoria, tirar_pistas
    rng = random.Random(semente)
    out = []
    while len(out) < n:
        b = tirar_pistas(grade_aleatoria(rng), 17, rng)
        if propagar(b, kb9)["status"] == "indeterminado":
            out.append({"id": f"minimo_{len(out) + 1}", "nivel": "minimo", "board": b})
    return out


def main():
    from sudoku_9x9 import kb as kb9
    from sudoku_9x9 import lbm_solver as lbm9, ltn_solver as ltn9
    from sudoku_9x9.maxsat_repair import repair as repair9
    from .lbm_solver import solve as lbm4
    from .maxsat_repair import repair as repair4

    linhas = []

    # 1) Propagação: 4x4 (benchmark + exemplos do professor) e 9x9
    casos = ([(t, kb4, "4x4") for t in _ler_4x4(RAIZ / "data" / "benchmark.csv")]
             + [(t, kb4, "4x4") for t in _ler_4x4(RAIZ / "data" / "sample_boards.csv")]
             + [(t, kb9, "9x9") for t in _ler_9x9(RAIZ / "data" / "benchmark_9x9.csv")]
             + [(t, kb9, "9x9") for t in gerar_minimos()])
    print("1) Propagação unitária")
    for t, kb, tam in casos:
        t0 = time.perf_counter()
        res = propagar(t["board"], kb)
        dt = time.perf_counter() - t0
        tipos = resumo_passos(res)
        n_sol = kb.count_solutions(t["board"]) if tam == "9x9" else \
            kb._count_solutions(kb.build_kb(t["board"]), limit=2)
        linhas.append({"experimento": "propagacao", "tamanho": tam, "id": t["id"],
                       "nivel": t["nivel"], "pistas": sum(v != 0 for row in t["board"] for v in row),
                       "nao_decididas": sum(v == 0 for row in res["board"] for v in row), "metodo": "propagacao", "semente": "",
                       "status": res["status"], "solucoes_sat": n_sol,
                       "naked_single": tipos["naked single"],
                       "hidden_single": tipos["hidden single"],
                       "eliminacao": tipos["eliminação"],
                       "regra_conflito": res["regra_conflito"] or "",
                       "relaxadas": "", "tempo": round(dt, 4),
                       "tabuleiro": "".join(str(v) for row in t["board"] for v in row)})
        print(f"   {tam} {t['id']:22s} {res['status']:13s} (soluções pelo SAT: {n_sol})")

    # 2) MaxSAT exato x heurísticas nos tabuleiros sem solução
    print("2) MaxSAT exato x heurísticas")
    sem_solucao = ([(t, kb4, "4x4", lbm4, repair4) for t, _, tam in casos[:36]
                    if kb4._count_solutions(kb4.build_kb(t["board"]), limit=1) == 0]
                   + [(t, kb9, "9x9", lbm9.solve, repair9) for t, kb, tam in casos[36:]
                      if t["nivel"] == "sem_solucao"])
    for t, kb, tam, lbm, rep in sem_solucao:
        ex = maxsat_exato(t["board"], kb)
        linhas.append({"experimento": "maxsat", "tamanho": tam, "id": t["id"],
                       "nivel": t["nivel"], "metodo": "rc2_exato", "semente": "",
                       "status": "otimo", "relaxadas": ex["relaxar"], "tempo": ""})
        print(f"   {tam} {t['id']:22s} exato: relaxar {ex['relaxar']} pista(s) {ex['pistas_relaxadas']}")
        for heur in ("degree", "random", "greedy"):
            r = rep(t["board"], lambda b: lbm(b, seed=0), heuristic=heur, verbose=False)
            linhas.append({"experimento": "maxsat", "tamanho": tam, "id": t["id"],
                           "nivel": t["nivel"], "metodo": f"lbm+{heur}", "semente": 0,
                           "status": "resolvido" if r["solved"] else "falhou",
                           "relaxadas": r["n_repairs"], "tempo": ""})
            print(f"      lbm+{heur:6s}: resolvido={r['solved']} relaxou {r['n_repairs']}")

    # 3) Híbrido x solver sozinho nos 9x9 mínimos (a propagação trava neles)
    print("3) Híbrido (propagação + solver) x solver sozinho, 9x9 mínimos")
    for t, kb, tam in casos[36:]:
        if t["nivel"] != "minimo":
            continue
        for nome, fn in (("ltn", ltn9.solve), ("lbm", lbm9.solve)):
            for s in (0, 1, 2):
                r = fn(t["board"], seed=s)
                linhas.append({"experimento": "hibrido", "tamanho": "9x9", "id": t["id"],
                               "nivel": t["nivel"], "metodo": nome, "semente": s,
                               "status": "resolvido" if r["converged"] else "falhou",
                               "tempo": round(r["time"], 3)})
                print(f"   {t['id']:12s} {nome} sozinho s{s}: "
                      f"{'resolvido' if r['converged'] else 'falhou'} ({r['time']:.2f}s)")
                r = hibrido(t["board"], lambda b: fn(b, seed=s), kb9)
                linhas.append({"experimento": "hibrido", "tamanho": "9x9", "id": t["id"],
                               "nivel": t["nivel"], "metodo": f"propagacao+{nome}",
                               "semente": s, "status": r["status"],
                               "deduzidas": r["deduzidas"],
                               "chamou_solver": int(r["chamou_solver"]),
                               "tempo": round(r["time"], 3)})
                print(f"   {t['id']:12s} propagacao+{nome} s{s}: {r['status']} "
                      f"(deduziu {r['deduzidas']} casas, solver={r['chamou_solver']}, "
                      f"{r['time']:.2f}s)")

    campos = ["experimento", "tamanho", "id", "nivel", "pistas", "nao_decididas",
              "metodo", "semente", "status",
              "solucoes_sat", "naked_single", "hidden_single", "eliminacao",
              "regra_conflito", "relaxadas", "deduzidas", "chamou_solver", "tempo",
              "tabuleiro"]
    with open(RAIZ / "data" / "resultados_estrategias.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)
    print(f"\n{len(linhas)} linhas salvas em data/resultados_estrategias.csv")


if __name__ == "__main__":
    main()
