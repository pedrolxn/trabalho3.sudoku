"""Laço de reparo inspirado em MaxSAT (raciocínio simbólico sobre a KB).

Uso:
    from .maxsat_repair import repair
    result = repair(
        board     = [[1,0,0,0],[0,0,4,0],[0,3,0,0],[0,0,0,2]],
        solver_fn = lambda b: ltn_solve(b, max_iter=500),
        clauses   = build_kb(board),
        heuristic = 'degree',    # 'degree' | 'random' | 'greedy'
        max_iter  = 10,
    )
"""
from __future__ import annotations
import copy
import random
from typing import Dict, List
from .kb import build_kb, N


def _eval_literal(board, lit):
    r, c, k, sign = lit
    cell = board[r - 1][c - 1]
    is_true = (cell == k)
    return int(is_true) if sign == +1 else int(not is_true)


def clause_satisfied(board, clause) -> bool:
    return any(_eval_literal(board, lit) for lit in clause)


def count_violations(board, clauses) -> int:
    return sum(1 for cl in clauses if not clause_satisfied(board, cl))


def violated_clauses(board, clauses) -> List[int]:
    return [i for i, cl in enumerate(clauses)
            if not clause_satisfied(board, cl)]


def _cells_of_clause(clause):
    seen = set()
    cells = []
    for (r, c, _, _) in clause:
        if (r, c) not in seen:
            seen.add((r, c))
            cells.append((r, c))
    return cells


# Heurísticas: coordenadas 1-indexadas, como na KB.
def _candidates(clauses, violadas):
    counts = {}
    for i in violadas:
        for r, c in _cells_of_clause(clauses[i]):
            counts[r, c] = counts.get((r, c), 0) + 1
    return counts


def heuristic_degree(board, clauses, violadas, k=1):
    """Ordena células por quantidade de cláusulas violadas."""
    counts = _candidates(clauses, violadas)
    return sorted(counts, key=lambda cell: (-counts[cell], cell))[:k]


def heuristic_random(board, clauses, violadas, k=1, rng=None):
    """Sorteia células distintas entre as envolvidas nas violações."""
    rng = rng if rng is not None else random
    cells = sorted(_candidates(clauses, violadas))
    return rng.sample(cells, min(k, len(cells)))


def heuristic_greedy(board, clauses, violadas, k=1):
    # Avaliação temporária com a mesma avaliação booleana do LTN e do LBM.
    scores = []
    for r, c in _candidates(clauses, violadas):
        trial = copy.deepcopy(board)
        trial[r-1][c-1] = 0
        scores.append((count_violations(trial, clauses), (r, c)))
    return [cell for _, cell in sorted(scores)[:k]]


HEURISTICS = {'degree': heuristic_degree, 'random': heuristic_random,
              'greedy': heuristic_greedy}


def repair(board, solver_fn, clauses=None, heuristic="degree",
           max_iter=10, k_reset=1, seed=0, verbose=True) -> Dict:
    """Até max_iter reparos, com uma tentativa inicial e outra após cada reset.

    solved indica validade para a KB relaxada; original_solved para a KB inicial.
    reset_cells usa coordenadas 1-indexadas. Não altera a entrada.
    """
    if heuristic not in HEURISTICS:
        raise ValueError("heurística desconhecida")
    if max_iter < 0 or k_reset < 1:
        raise ValueError("max_iter >= 0 e k_reset >= 1 são necessários")
    current = [list(row) for row in board]
    original = copy.deepcopy(clauses if clauses is not None else build_kb(current))
    active = copy.deepcopy(original)
    rng = random.Random(seed)
    history = []
    n_repairs = 0
    for iteration in range(max_iter + 1):
        result = solver_fn(copy.deepcopy(current))
        solution = [list(row) for row in result['board']]
        build_kb(solution)  # valida dimensões e domínio
        bad = violated_clauses(solution, active)
        # Só pistas ainda ativas podem ser relaxadas. As heurísticas recebem
        # a proposta completa para pontuar conflitos, com filtro de candidatas.
        candidates = {cell for i in bad for cell in _cells_of_clause(active[i])
                      if current[cell[0]-1][cell[1]-1] != 0}
        chosen = []
        if bad and iteration < max_iter and candidates:
            if heuristic == 'random':
                ranked = heuristic_random(solution, active, bad, k=N*N, rng=rng)
            else:
                ranked = HEURISTICS[heuristic](solution, active, bad, k=N*N)
            chosen = [cell for cell in ranked if cell in candidates][:k_reset]
        history.append({'iter': iteration, 'n_viol': len(bad),
                        'reset_cells': chosen, 'board': copy.deepcopy(solution),
                        'input_board': copy.deepcopy(current),
                        'violated_clauses': bad, 'solver_trace': result.get('trace', [])})
        if verbose:
            print(f"MaxSAT {heuristic}: iter={iteration}, violações={len(bad)}, reset={chosen}")
        if not chosen:
            break
        for r, c in chosen:
            current[r-1][c-1] = 0
        # R5 contém somente cláusulas unitárias positivas. R1–R4 permanecem.
        active = [cl for cl in active if not (len(cl) == 1 and cl[0][3] == 1
                  and cl[0][:2] in chosen)]
        n_repairs += 1
    return {'solved': not bad, 'board': solution, 'n_repairs': n_repairs,
            'history': history, 'n_viol': len(bad),
            'original_solved': count_violations(solution, original) == 0,
            'original_n_viol': count_violations(solution, original)}
