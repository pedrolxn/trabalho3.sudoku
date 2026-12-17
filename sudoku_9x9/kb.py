"""Base de conhecimento do Sudoku 9x9 (bônus).

É a mesma codificação do 4x4 (sudoku/kb.py), com o tamanho trocado:
    - 729 variáveis x_{r,c,k}, com r, c, k em 1..9;
    - cada literal é (r, c, k, sinal) e cada cláusula é uma lista de literais;
    - R1–R4 são "exatamente um" em 81 grupos de 9 variáveis cada.

"Exatamente um" em 9 variáveis = 1 cláusula "pelo menos um"
                               + C(9,2) = 36 cláusulas "no máximo um".
Logo, cada regra tem 81 x 37 = 2.997 cláusulas, e R1–R4 somam 11.988.
R5 acrescenta uma cláusula unitária por pista, como no 4x4.

Para validar: python -m sudoku_9x9.kb
"""
from __future__ import annotations
from itertools import combinations
from typing import List, Tuple

N = 9
BLOCK = 3
N_BLOCKS = 9
N_VARS = N * N * N                   # 729
CLAUSES_R1_R4 = 4 * (N * N) * (1 + N * (N - 1) // 2)   # 11.988

Literal = Tuple[int, int, int, int]
Clause = List[Literal]
RULES = ("R1", "R2", "R3", "R4", "R5")


def block_cells(b: int) -> List[Tuple[int, int]]:
    """As 9 células do bloco b (1..9), numerado da esquerda para a direita."""
    r0 = ((b - 1) // BLOCK) * BLOCK
    c0 = ((b - 1) % BLOCK) * BLOCK
    return [(r0 + dr, c0 + dc) for dr in range(1, BLOCK + 1)
            for dc in range(1, BLOCK + 1)]


def block_of(r: int, c: int) -> int:
    """Bloco b (1..9) que contém a célula (r, c)."""
    return ((r - 1) // BLOCK) * BLOCK + ((c - 1) // BLOCK) + 1


def _exactly_one(variables: List[Tuple[int, int, int]]) -> List[Clause]:
    """Pelo menos um (1 cláusula) + no máximo um (36 cláusulas, uma por par)."""
    at_least = [(r, c, k, +1) for (r, c, k) in variables]
    at_most = [[(*a, -1), (*b, -1)] for a, b in combinations(variables, 2)]
    return [at_least] + at_most


def groups() -> List[Tuple[str, List[Tuple[int, int, int]]]]:
    """Os 324 grupos "exatamente um" de R1–R4, na ordem da KB.

    Cada grupo é (regra, [9 variáveis (r, c, k)]). A LBM usa esta lista para
    calcular a energia por contagem.
    """
    idx = range(1, N + 1)
    out = []
    for r in idx:                                   # R1: cada célula
        for c in idx:
            out.append(("R1", [(r, c, k) for k in idx]))
    for r in idx:                                   # R2: cada linha e número
        for k in idx:
            out.append(("R2", [(r, c, k) for c in idx]))
    for c in idx:                                   # R3: cada coluna e número
        for k in idx:
            out.append(("R3", [(r, c, k) for r in idx]))
    for b in range(1, N_BLOCKS + 1):                # R4: cada bloco e número
        for k in idx:
            out.append(("R4", [(r, c, k) for (r, c) in block_cells(b)]))
    return out


def _check_board(board: List[List[int]]) -> None:
    """Confere se o tabuleiro é 9x9 com valores inteiros de 0 a 9."""
    if len(board) != N or any(len(row) != N for row in board):
        raise ValueError(f"o tabuleiro deve ser {N}x{N}")
    for r, row in enumerate(board, start=1):
        for c, v in enumerate(row, start=1):
            if isinstance(v, bool) or int(v) != v or not 0 <= v <= N:
                raise ValueError(f"valor inválido na célula ({r},{c}): {v!r}")


def clause_prefilled(board: List[List[int]]) -> List[Clause]:
    """R5: uma cláusula unitária [(r, c, k, +1)] por pista."""
    _check_board(board)
    return [[(r, c, int(board[r - 1][c - 1]), +1)]
            for r in range(1, N + 1) for c in range(1, N + 1)
            if board[r - 1][c - 1] != 0]


def _kb_with_labels(board: List[List[int]]) -> List[Tuple[str, Clause]]:
    pares = [(regra, cl) for regra, variaveis in groups()
             for cl in _exactly_one(variaveis)]
    pares += [("R5", cl) for cl in clause_prefilled(board)]
    return pares


def build_kb(board: List[List[int]]) -> List[Clause]:
    """KB = R1 U R2 U R3 U R4 U R5. Contagem: 11.988 + número de pistas."""
    return [cl for _, cl in _kb_with_labels(board)]


def rule_labels(board: List[List[int]]) -> List[str]:
    """Regra de origem de cada cláusula, alinhada com build_kb."""
    return [regra for regra, _ in _kb_with_labels(board)]


def var_index(r: int, c: int, k: int) -> int:
    """(r, c, k) 1-indexado -> inteiro 1..729 (formato DIMACS)."""
    return (r - 1) * (N * N) + (c - 1) * N + k


def count_violations(board: List[List[int]], clauses: List[Clause]) -> int:
    """Cláusulas violadas por um tabuleiro completo (sem casas vazias)."""
    return sum(1 for cl in clauses
               if not any((board[r - 1][c - 1] == k) == (s == +1)
                          for (r, c, k, s) in cl))


def violations_by_rule(board: List[List[int]], clauses: List[Clause],
                       labels: List[str]) -> dict:
    """Violações separadas por regra (R1..R5)."""
    out = {regra: 0 for regra in RULES}
    for cl, regra in zip(clauses, labels):
        if not any((board[r - 1][c - 1] == k) == (s == +1) for (r, c, k, s) in cl):
            out[regra] += 1
    return out


def count_solutions(board: List[List[int]], limit: int = 2) -> int:
    """Número de soluções do tabuleiro via SAT solver (para em ``limit``)."""
    from pysat.solvers import Minisat22
    dimacs = [[var_index(r, c, k) * s for (r, c, k, s) in cl]
              for cl in build_kb(board)]
    with Minisat22(bootstrap_with=dimacs) as solver:
        n = 0
        for _ in solver.enum_models():
            n += 1
            if n >= limit:
                break
    return n


# Grade válida usada nos testes e nos experimentos (padrão clássico).
SOLUCAO_BASE = [[(BLOCK * (r % BLOCK) + r // BLOCK + c) % N + 1 for c in range(N)]
                for r in range(N)]


def _self_test() -> bool:
    from collections import Counter
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        print(f"  [{'OK' if cond else 'ERRO'}]  {msg}")
        ok = ok and cond

    vazio = [[0] * N for _ in range(N)]
    kb = build_kb(vazio)
    cont = Counter(rule_labels(vazio))
    print("Sudoku 9x9: autoteste da KB")
    check(len(kb) == CLAUSES_R1_R4 == 11988, f"R1–R4 somam {len(kb)} cláusulas (esperado 11.988)")
    check(all(cont[r] == 2997 for r in ("R1", "R2", "R3", "R4")),
          "cada regra tem 81 x 37 = 2.997 cláusulas")
    usadas = {var_index(r, c, k) for cl in kb for (r, c, k, _) in cl}
    check(len(usadas) == N_VARS, f"{len(usadas)} variáveis usadas (esperado 729)")
    check(count_violations(SOLUCAO_BASE, kb) == 0, "uma grade correta viola 0 cláusulas")
    errada = [row[:] for row in SOLUCAO_BASE]
    errada[0][0], errada[0][1] = errada[0][1], errada[0][0]
    check(count_violations(errada, kb) > 0, "trocar duas casas é detectado")
    pistas = [[v if (r + c) % 2 == 0 else 0 for c, v in enumerate(row)]
              for r, row in enumerate(SOLUCAO_BASE)]
    check(len(build_kb(pistas)) == 11988 + 41, "R5: uma cláusula por pista (41 pistas)")
    try:
        n = count_solutions(pistas)
        check(n == 1, f"SAT solver: tabuleiro com 41 pistas tem {n} solução")
        impossivel = [row[:] for row in pistas]
        impossivel[0][1] = impossivel[0][0]          # dois números iguais na linha 1
        n = count_solutions(impossivel)
        check(n == 0, f"SAT solver: tabuleiro com pista repetida tem {n} soluções")
    except ImportError:
        print("  [AVISO] python-sat não instalado: testes com SAT solver pulados")
    print("\nRESULTADO:", "tudo certo" if ok else "há erros")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if _self_test() else 1)
