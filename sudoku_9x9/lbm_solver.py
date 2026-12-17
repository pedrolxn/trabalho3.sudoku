"""LBM para Sudoku 9x9 (bônus): raciocínio por amostragem.

Mesma ideia do 4x4 (sudoku/lbm_solver.py):
    - estado x em {0,1}^729, um bit por variável x_{r,c,k};
    - cada cláusula C_i vira phi_i(x) = PROD_{l em C_i} (1 - val_x(l));
    - E(x) = lambda * SUM_i phi_i(x) e p(x) ~ exp(-E(x));
    - simulated annealing com um bit invertido por passo;
    - pistas fixas: amostra de p(x_livres | pistas).

O que muda é só a forma de CALCULAR a energia. No 9x9 são 11.988 cláusulas,
e percorrer todas a cada passo ficaria lento. Como R1–R4 são 324 grupos
"exatamente um", basta saber quantos bits estão ligados em cada grupo (s):
    - a cláusula "pelo menos um" é violada só quando s = 0;
    - as 36 cláusulas "no máximo um" violadas são os pares ligados: s(s-1)/2.
Então a energia de um grupo é lambda * ([s = 0] + s(s-1)/2). É exatamente a
soma dos phi_i das 37 cláusulas do grupo (o autoteste confere isso contra a
contagem cláusula por cláusula). Cada bit está em 4 grupos, logo o Delta E de
uma inversão é calculado olhando só 4 contadores.

Uso:
    from sudoku_9x9.lbm_solver import solve
    res = solve(board, seed=0)
    res["board"], res["converged"], res["n_viol"], res["time"], res["steps"]
"""
from __future__ import annotations
import math
import time
from typing import List

import numpy as np

from .kb import N, N_VARS, build_kb, count_violations, groups, var_index


def _idx0(r: int, c: int, k: int) -> int:
    return var_index(r, c, k) - 1


# Grupos de cada bit (cada bit está em exatamente 4 grupos: R1, R2, R3, R4).
_GROUPS = groups()
_VAR_GROUPS: List[List[int]] = [[] for _ in range(N_VARS)]
for _g, (_regra, _vars) in enumerate(_GROUPS):
    for (_r, _c, _k) in _vars:
        _VAR_GROUPS[_idx0(_r, _c, _k)].append(_g)


def _group_energy(s: int) -> int:
    """Cláusulas violadas de um grupo com s bits ligados."""
    return (1 if s == 0 else 0) + s * (s - 1) // 2


def energy(x, lam: float = 10.0) -> float:
    """E(x) = lambda * número de cláusulas de R1–R4 violadas (pistas fixas)."""
    total = 0
    for _, variaveis in _GROUPS:
        s = sum(int(x[_idx0(r, c, k)]) for (r, c, k) in variaveis)
        total += _group_energy(s)
    return lam * total


def board_to_state(board, noise=0.1, rng=None):
    """Tabuleiro -> x (729,): one-hot das pistas e ruído nas casas vazias."""
    rng = rng if rng is not None else np.random.default_rng()
    x = np.zeros(N_VARS, dtype=np.int8)
    livres = []
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            k = int(board[r - 1][c - 1])
            if k != 0:
                x[_idx0(r, c, k)] = 1
            else:
                livres += [_idx0(r, c, kk) for kk in range(1, N + 1)]
    livres = np.array(livres, dtype=np.int64)
    if len(livres):
        flips = livres[rng.random(len(livres)) < noise]
        x[flips] = 1
    return x, livres


def state_to_board(x, original):
    """x -> tabuleiro (pistas preservadas). Casa sem bit ligado fica 0; com
    vários bits, recebe o primeiro. Igual ao 4x4."""
    board = [[0] * N for _ in range(N)]
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            fixo = int(original[r - 1][c - 1])
            if fixo:
                board[r - 1][c - 1] = fixo
            else:
                ligados = [k for k in range(1, N + 1) if x[_idx0(r, c, k)]]
                board[r - 1][c - 1] = ligados[0] if ligados else 0
    return board


def _anneal(x, livres, n_steps, tau_init, tau_final, lam, rng):
    """Simulated annealing (Metropolis) com resfriamento geométrico.

    Devolve (melhor estado, violações dele, passos usados). Para assim que a
    energia chega a zero.
    """
    x = x.copy()
    cont = [0] * len(_GROUPS)
    for g, (_, variaveis) in enumerate(_GROUPS):
        cont[g] = sum(int(x[_idx0(r, c, k)]) for (r, c, k) in variaveis)
    viol = sum(_group_energy(s) for s in cont)
    melhor, melhor_x = viol, x.copy()

    rho = (tau_final / tau_init) ** (1.0 / max(1, n_steps - 1))
    tau = tau_init
    sorteio = rng.integers(0, len(livres), size=n_steps)
    uniforme = rng.random(n_steps)
    xs = x.tolist()                                 # lista é mais rápida que numpy aqui
    for passo in range(n_steps):
        v = int(livres[sorteio[passo]])
        d = 1 - 2 * xs[v]                           # +1 liga, -1 desliga
        delta = 0
        for g in _VAR_GROUPS[v]:
            s = cont[g]
            delta += _group_energy(s + d) - _group_energy(s)
        dE = lam * delta
        if dE <= 0 or uniforme[passo] < math.exp(-dE / tau):
            xs[v] += d
            for g in _VAR_GROUPS[v]:
                cont[g] += d
            viol += delta
            if viol < melhor:
                melhor = viol
                melhor_x = np.array(xs, dtype=np.int8)
                if viol == 0:
                    return melhor_x, 0, passo + 1
        tau *= rho
    return melhor_x, melhor, n_steps


def solve(board, lam=10.0, n_restarts=3, n_steps=300_000, seed=0,
          tau_init=10.0, tau_final=0.5, noise=0.1) -> dict:
    """Resolve o tabuleiro por amostragem (até ``n_restarts`` rodadas).

    Parâmetros iguais aos do 4x4 (lambda = 10, tau de 10 a 0,5, ruído 0,1);
    só o número de passos por rodada aumenta, porque são 729 bits em vez de 64.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    clauses = build_kb(board)
    melhor = None
    passos = 0
    trace = []
    for rodada in range(1, n_restarts + 1):
        x0, livres = board_to_state(board, noise=noise, rng=rng)
        if len(livres) == 0:
            x, viol, usados = x0, energy(x0, lam) / lam, 0
        else:
            x, viol, usados = _anneal(x0, livres, n_steps, tau_init, tau_final, lam, rng)
        passos += usados
        trace.append({"rodada": rodada, "violacoes": int(viol), "passos": int(usados)})
        if melhor is None or viol < melhor[1]:
            melhor = (x, viol)
        if viol == 0:
            break
    final = state_to_board(melhor[0], board)
    n_viol = count_violations(final, clauses)
    return {"board": final, "converged": n_viol == 0, "n_viol": n_viol,
            "steps": passos, "restarts": len(trace),
            "time": time.perf_counter() - t0, "trace": trace}


def generate(seed=0, **kw) -> dict:
    """Gera um Sudoku 9x9 a partir do tabuleiro vazio (amostra de p(x))."""
    return solve([[0] * N for _ in range(N)], seed=seed, **kw)
