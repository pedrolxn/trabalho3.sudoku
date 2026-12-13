"""Geração programática da KB do Sudoku 4x4.

Cada literal é uma tupla (r, c, k, sinal), com r, c, k em 1..4:
    (r, c, k, +1)  ->  x_{r,c,k}      ("a célula (r,c) contém k")
    (r, c, k, -1)  ->  NOT x_{r,c,k}
Cada cláusula é uma lista de literais ligados por OU.

Regras (448 cláusulas em R1–R4, mais uma unitária por pista em R5):
    R1  cada célula tem exatamente um número      16 x (1 + 6) = 112
    R2  cada número aparece 1x em cada linha      16 x (1 + 6) = 112
    R3  cada número aparece 1x em cada coluna     16 x (1 + 6) = 112
    R4  cada número aparece 1x em cada bloco 2x2  16 x (1 + 6) = 112
    R5  células pré-preenchidas                   1 por pista

"Exatamente um" = "pelo menos um" (uma cláusula de 4 literais)
                + "no máximo um" (6 cláusulas NOT a OR NOT b, uma por par).

Para validar: python -m sudoku.kb
"""
from __future__ import annotations
from itertools import combinations
from typing import List, Tuple

N = 4
BLOCK = 2
N_BLOCKS = 4
Literal = Tuple[int, int, int, int]
Clause  = List[Literal]

RULES = ("R1", "R2", "R3", "R4", "R5")


def block_cells(b: int) -> List[Tuple[int, int]]:
    """Retorna as 4 células do bloco b (1..4)."""
    r0 = ((b - 1) // BLOCK) * BLOCK
    c0 = ((b - 1) % BLOCK) * BLOCK
    return [(r0 + dr, c0 + dc) for dr in range(1, BLOCK + 1)
                                 for dc in range(1, BLOCK + 1)]


def block_of(r: int, c: int) -> int:
    """Bloco b (1..4) que contém a célula (r, c)."""
    return ((r - 1) // BLOCK) * BLOCK + ((c - 1) // BLOCK) + 1


# ---------------------------------------------------------------------------
# Auxiliares: "pelo menos um" e "no máximo um" sobre 4 variáveis
# ---------------------------------------------------------------------------
def _at_least_one(variables: List[Tuple[int, int, int]]) -> Clause:
    """x1 OR x2 OR x3 OR x4."""
    return [(r, c, k, +1) for (r, c, k) in variables]


def _at_most_one(variables: List[Tuple[int, int, int]]) -> List[Clause]:
    """NOT(a AND b) = (NOT a OR NOT b), para cada par (a, b): C(4,2) = 6 cláusulas."""
    return [[(*a, -1), (*b, -1)] for a, b in combinations(variables, 2)]


# ---------------------------------------------------------------------------
# R1: cada célula tem exatamente um número
# ---------------------------------------------------------------------------
def clause_cell_has_value(r: int, c: int) -> Clause:
    """R1a: x_{r,c,1} OR x_{r,c,2} OR x_{r,c,3} OR x_{r,c,4}."""
    return _at_least_one([(r, c, k) for k in range(1, N + 1)])


def clause_cell_unique(r: int, c: int) -> List[Clause]:
    """R1b: C(4,2) = 6 cláusulas binárias NOT(x_{r,c,k1} AND x_{r,c,k2})."""
    return _at_most_one([(r, c, k) for k in range(1, N + 1)])


# ---------------------------------------------------------------------------
# R2: cada número aparece uma vez em cada linha
# ---------------------------------------------------------------------------
def clause_row_has_value(r: int, k: int) -> Clause:
    """R2a: x_{r,1,k} OR x_{r,2,k} OR x_{r,3,k} OR x_{r,4,k}."""
    return _at_least_one([(r, c, k) for c in range(1, N + 1)])


def clause_row_unique(r: int, k: int) -> List[Clause]:
    """R2b: 6 cláusulas binárias sobre pares de colunas."""
    return _at_most_one([(r, c, k) for c in range(1, N + 1)])


# ---------------------------------------------------------------------------
# R3: cada número aparece uma vez em cada coluna
# ---------------------------------------------------------------------------
def clause_col_has_value(c: int, k: int) -> Clause:
    """R3a: x_{1,c,k} OR x_{2,c,k} OR x_{3,c,k} OR x_{4,c,k}."""
    return _at_least_one([(r, c, k) for r in range(1, N + 1)])


def clause_col_unique(c: int, k: int) -> List[Clause]:
    """R3b: 6 cláusulas binárias sobre pares de linhas."""
    return _at_most_one([(r, c, k) for r in range(1, N + 1)])


# ---------------------------------------------------------------------------
# R4: cada número aparece uma vez em cada bloco 2x2
# ---------------------------------------------------------------------------
def clause_block_has_value(b: int, k: int) -> Clause:
    """R4a: OR_{(r,c) em block(b)} x_{r,c,k}."""
    return _at_least_one([(r, c, k) for (r, c) in block_cells(b)])


def clause_block_unique(b: int, k: int) -> List[Clause]:
    """R4b: 6 cláusulas binárias para pares distintos do bloco."""
    return _at_most_one([(r, c, k) for (r, c) in block_cells(b)])


# ---------------------------------------------------------------------------
# R5: células pré-preenchidas
# ---------------------------------------------------------------------------
def _check_board(board: List[List[int]]) -> None:
    """Confere se o tabuleiro é 4x4 com valores inteiros de 0 a 4."""
    if len(board) != N or any(len(row) != N for row in board):
        raise ValueError(f"o tabuleiro deve ser {N}x{N}; recebido: {board!r}")
    for r, row in enumerate(board, start=1):
        for c, v in enumerate(row, start=1):
            if isinstance(v, bool) or int(v) != v or not 0 <= v <= N:
                raise ValueError(
                    f"valor inválido na célula ({r},{c}): {v!r} "
                    f"(use 0 para vazio ou 1..{N})")


def clause_prefilled(board: List[List[int]]) -> List[Clause]:
    """R5: para cada (r,c) com board[r-1][c-1] = k != 0, emite [(r,c,k,+1)]."""
    _check_board(board)
    return [[(r, c, int(board[r - 1][c - 1]), +1)]
            for r in range(1, N + 1)
            for c in range(1, N + 1)
            if board[r - 1][c - 1] != 0]


# ---------------------------------------------------------------------------
# KB completa
# ---------------------------------------------------------------------------
def _kb_with_labels(board: List[List[int]]) -> List[Tuple[str, Clause]]:
    """Lista de (regra, cláusula), na mesma ordem de build_kb."""
    pares: List[Tuple[str, Clause]] = []
    idx = range(1, N + 1)

    # R1: para cada célula (r, c)
    for r in idx:
        for c in idx:
            pares.append(("R1", clause_cell_has_value(r, c)))
            pares += [("R1", cl) for cl in clause_cell_unique(r, c)]
    # R2: para cada linha r e número k
    for r in idx:
        for k in idx:
            pares.append(("R2", clause_row_has_value(r, k)))
            pares += [("R2", cl) for cl in clause_row_unique(r, k)]
    # R3: para cada coluna c e número k
    for c in idx:
        for k in idx:
            pares.append(("R3", clause_col_has_value(c, k)))
            pares += [("R3", cl) for cl in clause_col_unique(c, k)]
    # R4: para cada bloco b e número k
    for b in range(1, N_BLOCKS + 1):
        for k in idx:
            pares.append(("R4", clause_block_has_value(b, k)))
            pares += [("R4", cl) for cl in clause_block_unique(b, k)]
    # R5: pistas
    pares += [("R5", cl) for cl in clause_prefilled(board)]
    return pares


def build_kb(board: List[List[int]]) -> List[Clause]:
    """KB = R1 U R2 U R3 U R4 U R5. Contagem esperada: 448 + p."""
    return [cl for _, cl in _kb_with_labels(board)]


def rule_labels(board: List[List[int]]) -> List[str]:
    """Regra de origem de cada cláusula ("R1".."R5"), alinhada com build_kb.

    Uso: kb = build_kb(board); rotulos = rule_labels(board)
         -> rotulos[i] é a regra da cláusula kb[i].
    Serve para contar violações por regra (padrão de erro LTN x LBM).
    """
    return [regra for regra, _ in _kb_with_labels(board)]


# DIMACS
def var_index(r: int, c: int, k: int) -> int:
    """(r,c,k) 1-indexado -> inteiro 1..64 para DIMACS."""
    return (r - 1) * (N * N) + (c - 1) * N + k

def write_cnf(clauses: List[Clause], path: str) -> None:
    """Exporta a KB para o formato DIMACS CNF.

    Formato de cada linha do arquivo:
        <lit1> <lit2> ... <litn> 0
    onde lit > 0 codifica x_{r,c,k} e lit < 0 codifica NOT x_{r,c,k}.

    Uso típico (validação cruzada com SAT solver externo):
        from sudoku.kb import build_kb, write_cnf
        kb = build_kb(board)
        write_cnf(kb, "sudoku.cnf")
        # depois: minisat sudoku.cnf resultado.txt

    Compatível com Minisat, Glucose, CryptoMiniSat e pySAT.
    """
    n_vars = N * N * N
    with open(path, "w") as f:
        f.write(f"p cnf {n_vars} {len(clauses)}\n")
        for cl in clauses:
            lits = []
            for (r, c, k, sign) in cl:
                idx = var_index(r, c, k)
                lits.append(idx if sign == +1 else -idx)
            f.write(" ".join(map(str, lits)) + " 0\n")


# ---------------------------------------------------------------------------
# Autoteste: python -m sudoku.kb
# ---------------------------------------------------------------------------
def _to_dimacs(clauses: List[Clause]) -> List[List[int]]:
    return [[var_index(r, c, k) * s for (r, c, k, s) in cl] for cl in clauses]


def _satisfied(solution: List[List[int]], clause: Clause) -> bool:
    """Avalia a cláusula num tabuleiro completo (x_{r,c,k} = solução[r][c] == k)."""
    return any((solution[r - 1][c - 1] == k) == (s == +1) for (r, c, k, s) in clause)


def _count_solutions(clauses: List[Clause], limit: int = 1000) -> int:
    """Número de modelos da KB via pySAT (cada modelo = um Sudoku completo)."""
    from pysat.solvers import Minisat22
    with Minisat22(bootstrap_with=_to_dimacs(clauses)) as s:
        n = 0
        for _ in s.enum_models():
            n += 1
            if n >= limit:
                break
    return n


def _self_test() -> bool:
    from collections import Counter
    from pathlib import Path

    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        print(("  [OK]   " if cond else "  [FALHA] ") + msg)
        ok = ok and cond

    vazio = [[0] * N for _ in range(N)]
    exemplo = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]

    print("1) Contagem de cláusulas")
    cont = Counter(rule_labels(exemplo))
    for regra in ("R1", "R2", "R3", "R4"):
        check(cont[regra] == 112, f"{regra}: {cont[regra]} cláusulas (esperado 112)")
    check(cont["R5"] == 4, f"R5: {cont['R5']} cláusulas (esperado 4, uma por pista)")
    check(len(build_kb(vazio)) == 448, f"tabuleiro vazio: {len(build_kb(vazio))} (esperado 448)")
    check(len(build_kb(exemplo)) == 452, f"tabuleiro com 4 pistas: {len(build_kb(exemplo))} (esperado 452)")
    check(len(rule_labels(exemplo)) == len(build_kb(exemplo)), "rule_labels alinhado com build_kb")

    print("2) Formato das cláusulas")
    kb = build_kb(exemplo)
    validos = all(1 <= r <= N and 1 <= c <= N and 1 <= k <= N and s in (+1, -1)
                  for cl in kb for (r, c, k, s) in cl)
    check(validos, "todos os literais têm r, c, k em 1..4 e sinal +1/-1")
    rotulos = rule_labels(exemplo)
    por_regra = Counter((rotulos[i], tuple(sorted(cl))) for i, cl in enumerate(kb))
    check(max(por_regra.values()) == 1, "nenhuma cláusula repetida dentro da mesma regra")
    # Duas células na mesma linha (ou coluna) E no mesmo bloco geram a mesma
    # cláusula binária em R2 (ou R3) e em R4: 32 + 32 = 64 repetições.
    # Isso faz parte da definição do enunciado (os 448 já as incluem).
    repetidas = len(kb) - len({tuple(sorted(cl)) for cl in kb})
    check(repetidas == 64, f"{repetidas} cláusulas aparecem em R2/R3 e também em R4 (esperado 64)")

    print("3) Sudoku completo correto x errado")
    certo = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
    viol = [i for i, cl in enumerate(build_kb(certo)) if not _satisfied(certo, cl)]
    check(not viol, f"solução correta viola {len(viol)} cláusulas (esperado 0)")
    errado = [row[:] for row in certo]
    errado[0][0], errado[0][1] = errado[0][1], errado[0][0]   # troca 2 células
    rot = rule_labels(vazio)
    regras_viol = sorted({rot[i] for i, cl in enumerate(build_kb(vazio))
                          if not _satisfied(errado, cl)})
    check(regras_viol == ["R3"], f"tabuleiro com 2 células trocadas viola {regras_viol} (esperado ['R3'])")

    print("4) Entrada inválida")
    for ruim, desc in [([[0] * 4] * 3, "3 linhas"), ([[5, 0, 0, 0]] + [[0] * 4] * 3, "valor 5")]:
        try:
            build_kb(ruim)
            check(False, f"tabuleiro com {desc} deveria ser recusado")
        except ValueError:
            check(True, f"tabuleiro com {desc} é recusado")

    print("5) SAT solver (pySAT)")
    try:
        import pysat  # noqa: F401
    except ImportError:
        print("  [PULADO] python-sat não instalado (pip install python-sat)")
        return ok
    n = _count_solutions(build_kb(vazio))
    check(n == 288, f"tabuleiro vazio tem {n} soluções (esperado 288, total de Sudokus 4x4)")
    n = _count_solutions(build_kb(certo))
    check(n == 1, f"tabuleiro completo correto tem {n} solução (esperado 1)")

    csv = Path(__file__).resolve().parent.parent / "data" / "sample_boards.csv"
    esperado = [1, 1, 0, 1, 0, 2]        # contado por força bruta
    if csv.exists():
        linhas = [l.strip() for l in csv.read_text().splitlines() if l.strip()]
        for i, linha in enumerate(linhas):
            partes = linha.split(",")
            valores = list(map(int, partes[:16]))
            board = [valores[4 * r:4 * r + 4] for r in range(N)]
            n = _count_solutions(build_kb(board))
            status = "SATISFIABLE" if n else "UNSATISFIABLE"
            msg = f"sample_boards linha {i} ({partes[16]}): {status}, {n} solução(ões)"
            if i < len(esperado):
                check(n == esperado[i], msg + f" (esperado {esperado[i]})")
            else:
                print("  [INFO] " + msg)
    else:
        print(f"  [PULADO] {csv} não encontrado")
    return ok


if __name__ == "__main__":
    import sys
    print("Autoteste da KB do Sudoku 4x4\n")
    resultado = _self_test()
    print("\nRESULTADO:", "tudo certo" if resultado else "há falhas")
    sys.exit(0 if resultado else 1)
