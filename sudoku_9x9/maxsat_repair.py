"""Laço de reparo MaxSAT para o Sudoku 9x9 (bônus).

É o mesmo laço do 4x4 (sudoku/maxsat_repair.py): R1–R4 são obrigatórias e
as pistas (R5) podem ser relaxadas. As três heurísticas (degree, random e
greedy) são importadas do 4x4 sem mudança, porque só trabalham com as
cláusulas. Aqui muda apenas o tamanho do tabuleiro e a KB usada.

Uso:
    from sudoku_9x9.maxsat_repair import repair
    from sudoku_9x9.lbm_solver import solve
    res = repair(board, lambda b: solve(b, seed=0), heuristic="degree")
    res["solved"], res["original_solved"], res["n_repairs"], res["history"]
"""
from __future__ import annotations
import copy
import random
from typing import Dict

from sudoku.maxsat_repair import (HEURISTICS, _cells_of_clause,
                                  count_violations, heuristic_random,
                                  violated_clauses)
from .kb import N, build_kb


def repair(board, solver_fn, clauses=None, heuristic="degree",
           max_iter=10, k_reset=1, seed=0, verbose=False) -> Dict:
    """Até ``max_iter`` reparos: resolve, confere, relaxa uma pista e repete.

    solved          = a resposta não viola a KB relaxada (pistas restantes);
    original_solved = a resposta não viola a KB original (todas as pistas).
    """
    if heuristic not in HEURISTICS:
        raise ValueError("heurística desconhecida")
    current = [list(row) for row in board]
    original = copy.deepcopy(clauses if clauses is not None else build_kb(current))
    active = copy.deepcopy(original)
    rng = random.Random(seed)
    history, n_repairs = [], 0
    for iteration in range(max_iter + 1):
        result = solver_fn(copy.deepcopy(current))
        solution = [list(row) for row in result["board"]]
        bad = violated_clauses(solution, active)
        # Só pistas ainda ativas podem ser relaxadas.
        candidates = {cell for i in bad for cell in _cells_of_clause(active[i])
                      if current[cell[0] - 1][cell[1] - 1] != 0}
        chosen = []
        if bad and iteration < max_iter and candidates:
            if heuristic == "random":
                ranked = heuristic_random(solution, active, bad, k=N * N, rng=rng)
            else:
                ranked = HEURISTICS[heuristic](solution, active, bad, k=N * N)
            chosen = [cell for cell in ranked if cell in candidates][:k_reset]
        history.append({"iter": iteration, "n_viol": len(bad),
                        "reset_cells": chosen})
        if verbose:
            print(f"MaxSAT {heuristic}: iter={iteration}, violações={len(bad)}, reset={chosen}")
        if not chosen:
            break
        for r, c in chosen:
            current[r - 1][c - 1] = 0
        # Retira a cláusula R5 da pista relaxada; R1–R4 permanecem.
        active = [cl for cl in active if not (len(cl) == 1 and cl[0][3] == 1
                  and cl[0][:2] in chosen)]
        n_repairs += 1
    return {"solved": not bad, "board": solution, "n_repairs": n_repairs,
            "history": history, "n_viol": len(bad),
            "original_solved": count_violations(solution, original) == 0,
            "original_n_viol": count_violations(solution, original)}
