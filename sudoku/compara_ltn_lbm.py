"""Comparação direta LTN x LBM (seção 3.1 do docs/ANALISE.md).

Roda o LTN e o LBM nos 30 tabuleiros do benchmark com as MESMAS sementes
(0, 1 e 2) e grava uma linha por (tabuleiro, semente, método) em
data/compara_ltn_lbm.csv. Depois imprime as tabelas usadas na seção 3.1:

    1. células diferentes entre LTN e LBM em cada tabuleiro (semente 0);
    2. tempo médio por dificuldade;
    3. estabilidade nas 3 sementes (variância de tempo e de violações);
    4. matriz de concordância (resolve / falha);
    5. violações por regra quando cada método falha.

Para a pergunta 5 os tabuleiros do benchmark não bastam (os dois métodos
resolvem todos), então o script também roda casos em que eles falham:
os dois tabuleiros impossíveis do data/sample_boards.csv (linhas 3 e 5) e
o tabuleiro vazio.

Uso (na raiz do repositório):
    python -m sudoku.compara_ltn_lbm
"""
from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np

from .benchmark import DEFAULT_CSV, ROOT, load_boards
from .kb import build_kb, rule_labels
from .lbm_solver import solve as solve_lbm
from .ltn_solver import solve as solve_ltn

warnings.filterwarnings("ignore")

SEEDS = (0, 1, 2)
RULES = ("R1", "R2", "R3", "R4", "R5")
OUT_CSV = ROOT / "data" / "compara_ltn_lbm.csv"
EMPTY = [[0] * 4 for _ in range(4)]


def violations_by_rule(board):
    """Cláusulas violadas pelo tabuleiro, separadas por regra (R1..R5)."""
    out = {r: 0 for r in RULES}
    for clause, rule in zip(build_kb(board["orig"]), rule_labels(board["orig"])):
        b = board["sol"]
        if not any((b[r - 1][c - 1] == k) == (sign == +1)
                   for (r, c, k, sign) in clause):
            out[rule] += 1
    return out


def run(method, board, seed):
    res = solve_ltn(board, seed=seed) if method == "ltn" else solve_lbm(board, seed=seed)
    por_regra = violations_by_rule({"orig": board, "sol": res["board"]})
    return {
        "method": method,
        "seed": seed,
        "solved": bool(res["converged"]),
        "time": float(res["time"]),
        "n_viol": int(res["n_viol"]),
        "board": "".join(str(v) for row in res["board"] for v in row),
        **por_regra,
    }


def diff_cells(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def main() -> None:
    itens = load_boards(DEFAULT_CSV)

    # Aquecimento (descartado): a 1a chamada do PyTorch no processo é lenta
    # (~8 s) e distorceria o tempo do 1o tabuleiro do LTN.
    solve_ltn(itens[0]["board"], seed=0)
    solve_lbm(itens[0]["board"], seed=0)

    rows = []
    for item in itens:
        for seed in SEEDS:
            for method in ("ltn", "lbm"):
                r = run(method, item["board"], seed)
                r.update(id=item["id"], difficulty=item["difficulty"])
                rows.append(r)
        print(f"tabuleiro {item['id']:>2} ok", flush=True)

    # casos de falha (pergunta 5)
    extras = []
    with open(ROOT / "data" / "sample_boards.csv") as f:
        linhas = list(csv.reader(f))
    for n in (3, 5):
        b = [[int(x) for x in linhas[n - 1][4 * r:4 * r + 4]] for r in range(4)]
        for seed in SEEDS:
            for method in ("ltn", "lbm"):
                r = run(method, b, seed)
                r.update(id=f"sample_linha{n}", difficulty="impossivel")
                extras.append(r)
    for seed in range(10):
        for method in ("ltn", "lbm"):
            r = run(method, EMPTY, seed)
            r.update(id="vazio", difficulty="vazio")
            extras.append(r)

    campos = ["id", "difficulty", "method", "seed", "solved", "time",
              "n_viol", *RULES, "board"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for r in rows + extras:
            w.writerow({k: r[k] for k in campos})
    print(f"\nGravado: {OUT_CSV.relative_to(ROOT)}")

    def sel(lista, **kw):
        return [r for r in lista if all(r[k] == v for k, v in kw.items())]

    # 1. células diferentes (semente 0)
    print("\n1. Células diferentes entre LTN e LBM (semente 0)")
    print("id dific   LTN_ok LBM_ok difs")
    for item in itens:
        a = sel(rows, id=item["id"], seed=0, method="ltn")[0]
        b = sel(rows, id=item["id"], seed=0, method="lbm")[0]
        print(f"{item['id']:>2} {item['difficulty']:<7} {a['solved']!s:<6} "
              f"{b['solved']!s:<6} {diff_cells(a['board'], b['board'])}")
    total_dif = sum(diff_cells(sel(rows, id=i["id"], seed=s, method="ltn")[0]["board"],
                               sel(rows, id=i["id"], seed=s, method="lbm")[0]["board"])
                    for i in itens for s in SEEDS)
    print(f"Total de células diferentes nas 3 sementes: {total_dif}")

    # 2. tempo médio por dificuldade
    print("\n2. Tempo médio (s) por dificuldade, 3 sementes")
    for d in ("easy", "medium", "hard", "todas"):
        sub = rows if d == "todas" else sel(rows, difficulty=d)
        lt = [r["time"] for r in sub if r["method"] == "ltn"]
        lb = [r["time"] for r in sub if r["method"] == "lbm"]
        mais_rapido = sum(1 for a, b in zip(
            [r for r in sub if r["method"] == "ltn"],
            [r for r in sub if r["method"] == "lbm"]) if b["time"] < a["time"])
        print(f"{d:<7} LTN {np.mean(lt):.3f} (mediana {np.median(lt):.3f}, max {np.max(lt):.2f})"
              f" | LBM {np.mean(lb):.3f} (mediana {np.median(lb):.3f}, max {np.max(lb):.2f})"
              f" | LBM mais rápido em {mais_rapido}/{len(lt)}")

    # 3. estabilidade
    print("\n3. Estabilidade nas 3 sementes")
    for m in ("ltn", "lbm"):
        var_t = [np.var([r["time"] for r in sel(rows, id=i["id"], method=m)]) for i in itens]
        var_v = [np.var([r["n_viol"] for r in sel(rows, id=i["id"], method=m)]) for i in itens]
        sols = [len({r["board"] for r in sel(rows, id=i["id"], method=m)}) for i in itens]
        print(f"{m}: variância média do tempo {np.mean(var_t):.4f} s² "
              f"(máx {np.max(var_t):.4f}) | variância média das violações "
              f"{np.mean(var_v):.3f} | tabuleiros com solução diferente entre "
              f"sementes: {sum(1 for s in sols if s > 1)}")

    # 4. concordância
    print("\n4. Matriz de concordância (90 pares tabuleiro x semente)")
    m = {(a, b): 0 for a in (True, False) for b in (True, False)}
    for i in itens:
        for s in SEEDS:
            a = sel(rows, id=i["id"], seed=s, method="ltn")[0]["solved"]
            b = sel(rows, id=i["id"], seed=s, method="lbm")[0]["solved"]
            m[(a, b)] += 1
    print(f"LTN resolve: LBM resolve {m[(True, True)]}, LBM falha {m[(True, False)]}")
    print(f"LTN falha:   LBM resolve {m[(False, True)]}, LBM falha {m[(False, False)]}")

    # 5. violações por regra nos casos de falha
    print("\n5. Violações por regra quando o método falha")
    for caso in ("sample_linha3", "sample_linha5", "vazio"):
        for met in ("ltn", "lbm"):
            sub = [r for r in sel(extras, id=caso, method=met)]
            falhas = [r for r in sub if not r["solved"]]
            soma = {k: sum(r[k] for r in falhas) for k in RULES}
            tempo = np.mean([r["time"] for r in sub])
            print(f"{caso:<14} {met}: falhou {len(falhas)}/{len(sub)} | "
                  f"tempo médio {tempo:.2f}s | violações {soma}")


if __name__ == "__main__":
    main()
