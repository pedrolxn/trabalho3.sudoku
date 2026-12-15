"""Solucionador LBM para Sudoku 4x4 (raciocínio por amostragem).

Ideia (docs/teoria.md, seção 4):
    - O estado é um vetor binário x com 64 posições, uma por variável
      x_{r,c,k} ("a célula (r,c) contém k"). Índice: var_index(r,c,k) - 1.
    - Cada cláusula C_i da KB vira um termo de energia
          phi_i(x) = PROD_{l em C_i} (1 - val_x(l))
      que vale 0 quando a cláusula é satisfeita e 1 quando é violada.
    - Energia: E(x) = lambda * SUM_i phi_i(x)  (lambda * número de violações).
    - A distribuição p(x) ~ exp(-E(x)) põe mais massa nos estados que
      satisfazem a KB. Amostrar dela por simulated annealing
      (Metropolis-Hastings) é raciocinar: o estado de energia 0 é uma solução.
    - As pistas são evidência: ficam fixas (clamp=True) e o SA amostra só as
      casas vazias, ou seja, amostra de p(x_livres | pistas). Sem pistas
      (tabuleiro vazio) ele amostra de p(x) e GERA Sudokus válidos.

Parâmetros padrão (ajustados nos 30 tabuleiros do benchmark, sementes 0–2):
    lambda=10, tau 10 -> 0.5 (resfriamento geométrico), 20.000 passos por
    rodada, até 3 rodadas, ruído inicial 0.1, proposta "bit" (um flip por
    passo, como no docs/teoria.md). Resultado: 30/30 nas 3 sementes,
    ~0.1 s por tabuleiro.

Uso no código das outras partes (mesmo formato do solve do LTN):
    from sudoku.lbm_solver import solve as solve_lbm
    res = solve_lbm(board, seed=0)
    res["board"], res["converged"], res["n_viol"], res["time"], res["trace"]

    # no MaxSAT:
    solver_fn = lambda b: solve_lbm(b, seed=0)

Experimento generativo (tabuleiro vazio, sementes diferentes):
    from sudoku.lbm_solver import generate
    for g in generate(n_samples=5, seed=0):
        print_board(g["board"])

Demonstração no terminal (na raiz do repositório):
    python -m sudoku.lbm_solver               # resolve o data/benchmark.csv
    python -m sudoku.lbm_solver --gerar 5     # gera 5 Sudokus do zero
"""
from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Optional

import numpy as np

from .kb import Clause, N, build_kb, rule_labels, var_index

N_VARS = N * N * N          # 64 variáveis proposicionais
EMPTY_BOARD = [[0] * N for _ in range(N)]


def _idx0(r: int, c: int, k: int) -> int:
    """(r, c, k) 1-indexado -> posição 0..63 no vetor x."""
    return var_index(r, c, k) - 1


class LogicalBoltzmannMachine:
    """LBM: energia construída a partir das cláusulas da KB."""

    def __init__(self, clauses: List[Clause], lam: float = 10.0):
        self.clauses = clauses
        self.lam = lam
        self._clause_idx = self._precompute()

        # Para cada variável v: lista de (i, sinal) das cláusulas onde v
        # aparece. Usado no SA para calcular só a parte da energia que muda
        # quando v é invertida (cada variável está em 16 cláusulas de R1–R4).
        self._var_clauses: List[List[tuple]] = [[] for _ in range(N_VARS)]
        for i, lits in enumerate(self._clause_idx):
            for (v, sign) in lits:
                self._var_clauses[v].append((i, sign))

    # ------------------------------------------------------------------
    # Energia
    # ------------------------------------------------------------------
    def _precompute(self):
        """Para cada cláusula, lista de (idx0, sign).

        idx0 é a posição 0..63 da variável no vetor x e sign é +1 (literal
        positivo, x) ou -1 (literal negado, NOT x).
        """
        return [[(_idx0(r, c, k), sign) for (r, c, k, sign) in clause]
                for clause in self.clauses]

    def clause_violation(self, x: np.ndarray, i: int) -> float:
        """phi_i(x) = PROD_{l em C_i} (1 - val_x(l)).

        val_x(l) = x[v] para literal positivo e 1 - x[v] para literal negado.
        Com x binário, phi_i é 0 (cláusula satisfeita) ou 1 (violada).
        Com x em [0, 1] (graus de verdade), phi_i fica entre 0 e 1.
        """
        phi = 1.0
        for (v, sign) in self._clause_idx[i]:
            val = x[v] if sign == +1 else 1.0 - x[v]
            phi *= (1.0 - val)
        return float(phi)

    def energy(self, x: np.ndarray) -> float:
        """E(x) = lambda * SUM_i phi_i(x)."""
        total = sum(self.clause_violation(x, i)
                    for i in range(len(self._clause_idx)))
        return self.lam * total

    def n_violations(self, x: np.ndarray) -> int:
        """Número de cláusulas violadas pelo estado x (x arredondado para 0/1)."""
        xb = (np.asarray(x) >= 0.5).astype(float)
        return sum(1 for i in range(len(self._clause_idx))
                   if self.clause_violation(xb, i) > 0.5)

    def violations_by_rule(self, x: np.ndarray, labels: List[str]) -> Dict[str, int]:
        """Violações de x separadas por regra (R1..R5).

        labels = rule_labels(board), alinhado com build_kb(board).
        Serve para a pergunta 5 (padrão de erro LTN x LBM).
        """
        xb = (np.asarray(x) >= 0.5).astype(float)
        out = {r: 0 for r in ("R1", "R2", "R3", "R4", "R5")}
        for i in range(len(self._clause_idx)):
            if self.clause_violation(xb, i) > 0.5:
                out[labels[i]] += 1
        return out

    # ------------------------------------------------------------------
    # Simulated annealing (Metropolis-Hastings)
    # ------------------------------------------------------------------
    def _flip(self, x, n_true, v) -> int:
        """Inverte o bit v de x (no lugar) e devolve a variação no número de
        cláusulas violadas. n_true é atualizado junto."""
        novo_valor = 1 - x[v]
        x[v] = novo_valor
        delta_viol = 0
        for (i, sign) in self._var_clauses[v]:
            if (novo_valor == 1) == (sign == +1):     # literal ficou verdadeiro
                n_true[i] += 1
                if n_true[i] == 1:
                    delta_viol -= 1                   # cláusula foi satisfeita
            else:                                     # literal ficou falso
                n_true[i] -= 1
                if n_true[i] == 0:
                    delta_viol += 1                   # cláusula foi violada
        return delta_viol

    def sample(self, x_init, n_steps=20_000, tau_init=10.0, tau_final=0.5,
               rng=None, log_every=200, move="bit", free_cells=None):
        """SA com Metropolis-Hastings. Retorna (best_x, best_energy, trace).

        A cada passo:
            1. propõe um estado vizinho x' (ver ``move``);
            2. aceita x' com probabilidade min(1, exp(-(E(x') - E(x)) / tau));
            3. guarda o melhor estado visto;
            4. esfria: tau <- rho * tau (de tau_init até tau_final).

        Tipos de proposta (``move``):
            "bit"  inverte UM bit x_{r,c,k} sorteado (pseudocódigo do
                   docs/teoria.md).
            "cell" sorteia uma casa (r,c) e um número k e propõe que a casa
                   passe a conter só k (liga x_{r,c,k} e desliga os outros
                   três bits da casa). É o mesmo Metropolis-Hastings sobre a
                   mesma energia, mas trocar o número de uma casa vira UM
                   passo, em vez de dois flips que passam por um estado com
                   violações a mais. Por isso escapa melhor de mínimos locais.

        ``free_cells``: casas (0..15, linha a linha) que o SA pode mexer.
        None = todas. O solve passa só as casas vazias quando clamp=True,
        e as pistas ficam fixas (evidência observada).

        Para por conta própria quando chega a energia 0 (solução encontrada).
        O trace é lista de (step, energy, n_viol), gravada a cada
        ``log_every`` passos e no último passo.
        """
        if move not in ("bit", "cell"):
            raise ValueError("move deve ser 'bit' ou 'cell'")
        if rng is None:
            rng = np.random.default_rng()
        x = (np.asarray(x_init) >= 0.5).astype(np.int8).copy()

        # n_true[i] = quantos literais da cláusula i estão verdadeiros.
        # A cláusula está violada quando n_true[i] == 0.
        n_true = np.zeros(len(self._clause_idx), dtype=np.int32)
        for i, lits in enumerate(self._clause_idx):
            n_true[i] = sum(1 for (v, sign) in lits
                            if (x[v] == 1) == (sign == +1))
        n_viol = int(np.sum(n_true == 0))
        energy = self.lam * n_viol

        best_x = x.copy()
        best_energy = energy
        trace = [(0, float(energy), n_viol)]

        # resfriamento geométrico: tau_init * rho^n_steps = tau_final
        rho = (tau_final / tau_init) ** (1.0 / max(1, n_steps))
        tau = tau_init

        # sorteios feitos de uma vez (mais rápido que um por passo)
        if free_cells is None:
            free_cells = list(range(N * N))
        casas_livres = np.array(free_cells, dtype=np.int64)
        vars_livres = np.array([casa * N + k for casa in free_cells
                                for k in range(N)], dtype=np.int64)
        if len(casas_livres) == 0:      # nada para mexer (tabuleiro cheio)
            n_steps = 0
        sorteio_var = vars_livres[rng.integers(0, max(1, len(vars_livres)),
                                               size=n_steps)]      # "bit"
        sorteio_casa = casas_livres[rng.integers(0, max(1, len(casas_livres)),
                                                 size=n_steps)]    # "cell"
        sorteio_k = rng.integers(0, N, size=n_steps)             # move="cell"
        uniformes = rng.random(n_steps)

        step = 0
        while step < n_steps and best_energy > 0:
            # bits que a proposta inverte
            if move == "bit":
                bits = [int(sorteio_var[step])]
            else:
                base = int(sorteio_casa[step]) * N    # x_{r,c,1} da casa
                alvo = base + int(sorteio_k[step])    # x_{r,c,k} sorteado
                bits = [v for v in range(base, base + N)
                        if x[v] != (1 if v == alvo else 0)]

            # aplica a proposta e mede a variação de energia
            delta_viol = 0
            for v in bits:
                delta_viol += self._flip(x, n_true, v)
            delta_e = self.lam * delta_viol

            # critério de Metropolis: aceita ou desfaz
            aceita = delta_e <= 0 or uniformes[step] < math.exp(-delta_e / tau)
            if aceita:
                n_viol += delta_viol
                energy = self.lam * n_viol
                if energy < best_energy:
                    best_energy = energy
                    best_x = x.copy()
            else:
                for v in bits:
                    self._flip(x, n_true, v)

            step += 1
            tau = max(tau_final, rho * tau)
            if step % log_every == 0 or step == n_steps or best_energy == 0:
                trace.append((step, float(energy), n_viol))

        return best_x, float(best_energy), trace

    def solve(self, board, n_restarts=3, n_steps=20_000, seed=0,
              tau_init=10.0, tau_final=0.5, noise=0.1, move="bit",
              clamp=True) -> dict:
        """Resolve o tabuleiro com até ``n_restarts`` rodadas de SA.

        Cada rodada começa de board_to_state(board) com ruído novo. Se uma
        rodada chega à energia 0, as outras não são rodadas.

        clamp=True: as pistas são evidência e ficam fixas; o SA amostra só
        as casas vazias, isto é, amostra de p(x_livres | pistas).
        clamp=False: as pistas são só cláusulas R5 (peso lambda cada) e
        também podem ser trocadas. Nesse modo a LBM costuma achar um Sudoku
        válido que contradiz alguma pista (energia lambda), porque voltar
        para a grade certa exige quebrar muitas cláusulas de R1–R4.

        Retorna dict com:
          'x'          melhor estado (64,) encontrado
          'board'      tabuleiro 4x4 decodificado (pistas preservadas)
          'energy'     energia do melhor estado (0 = satisfaz toda a KB)
          'n_viol'     cláusulas da KB violadas pelo tabuleiro decodificado
                       (mesma conta do LTN, para comparar os dois)
          'n_viol_x'   cláusulas violadas pelo estado x (= energy / lambda)
          'viol_by_rule' violações do estado x por regra (R1..R5)
          'converged'  True se o tabuleiro não viola nenhuma cláusula
          'restarts'   rodadas de SA executadas
          'steps'      passos de SA somados em todas as rodadas
          'time'       segundos gastos
          'trace'      lista de (step, energy, n_viol); os passos continuam
                       contando de uma rodada para a outra
        """
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)

        if clamp:
            livres = [(r * N + c) for r in range(N) for c in range(N)
                      if int(board[r][c]) == 0]
        else:
            livres = None

        best = None
        trace: List[tuple] = []
        passos_antes = 0
        restarts = 0
        while restarts < n_restarts and (best is None or best[1] > 0):
            x0 = board_to_state(board, noise=noise, rng=rng,
                                noisy_clues=not clamp)
            x, e, tr = self.sample(x0, n_steps=n_steps, tau_init=tau_init,
                                   tau_final=tau_final, rng=rng, move=move,
                                   free_cells=livres)
            trace += [(passos_antes + s, en, nv) for (s, en, nv) in tr]
            passos_antes += tr[-1][0]
            if best is None or e < best[1]:
                best = (x, e)
            restarts += 1

        x_best, e_best = best
        out_board = state_to_board(x_best, board)
        n_viol_board = _count_violations(out_board, build_kb(board))
        labels = rule_labels(board)
        by_rule = (self.violations_by_rule(x_best, labels)
                   if len(labels) == len(self.clauses) else None)
        return {
            "x": x_best,
            "board": out_board,
            "energy": e_best,
            "n_viol": n_viol_board,
            "n_viol_x": self.n_violations(x_best),
            "viol_by_rule": by_rule,
            "converged": n_viol_board == 0,
            "restarts": restarts,
            "steps": passos_antes,
            "time": time.perf_counter() - t0,
            "trace": trace,
        }


# ----------------------------------------------------------------------
# Conversões tabuleiro <-> estado
# ----------------------------------------------------------------------
def board_to_state(board, noise=0.1, rng=None, noisy_clues=False):
    """Tabuleiro 4x4 -> x (64,) com ruído Bernoulli.

    Primeiro faz o one-hot das pistas: x_{r,c,k} = 1 se board[r][c] = k.
    Casas vazias começam com tudo 0. Depois cada bit das casas vazias é
    invertido com probabilidade ``noise`` (ruído Bernoulli), para que
    sementes diferentes comecem de pontos diferentes. Com
    noisy_clues=True o ruído também atinge os bits das pistas.
    """
    if rng is None:
        rng = np.random.default_rng()
    x = np.zeros(N_VARS, dtype=np.int8)
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            k = int(board[r - 1][c - 1])
            if k != 0:
                x[_idx0(r, c, k)] = 1
    flips = rng.random(N_VARS) < noise
    if not noisy_clues:
        for r in range(1, N + 1):
            for c in range(1, N + 1):
                if int(board[r - 1][c - 1]) != 0:
                    for k in range(1, N + 1):
                        flips[_idx0(r, c, k)] = False
    x[flips] = 1 - x[flips]
    return x


def state_to_board(x, original):
    """x (64,) -> tabuleiro 4x4 preservando as pistas de ``original``.

    Para cada casa vazia do original: se x tem exatamente um k ligado,
    a casa recebe k; se tem vários, recebe o primeiro; se não tem nenhum,
    fica 0 (vazia). Assim um estado ruim continua aparecendo como violação
    quando o tabuleiro é conferido contra a KB.
    """
    xb = np.asarray(x) >= 0.5
    board = [[0] * N for _ in range(N)]
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            fixo = int(original[r - 1][c - 1])
            if fixo != 0:
                board[r - 1][c - 1] = fixo
            else:
                ligados = [k for k in range(1, N + 1) if xb[_idx0(r, c, k)]]
                board[r - 1][c - 1] = ligados[0] if ligados else 0
    return board


def _count_violations(board, clauses) -> int:
    """Cláusulas violadas pelo tabuleiro (mesma regra do ltn_solver).

    Casa vazia (0) deixa todos os literais positivos dela falsos.
    """
    viol = 0
    for clause in clauses:
        if not any((board[r - 1][c - 1] == k) == (sign == +1)
                   for (r, c, k, sign) in clause):
            viol += 1
    return viol


# ----------------------------------------------------------------------
# Atalhos para as outras partes do trabalho
# ----------------------------------------------------------------------
def solve(board, lam=10.0, n_restarts=3, n_steps=20_000, seed=0,
          tau_init=10.0, tau_final=0.5, noise=0.1, move="bit",
          clamp=True) -> dict:
    """Atalho: monta a KB do tabuleiro, cria a LBM e resolve.

    Mesmo formato de retorno de LogicalBoltzmannMachine.solve. É esta a
    função para usar em experiments.py e como solver_fn no MaxSAT.
    """
    lbm = LogicalBoltzmannMachine(build_kb(board), lam=lam)
    return lbm.solve(board, n_restarts=n_restarts, n_steps=n_steps,
                     seed=seed, tau_init=tau_init, tau_final=tau_final,
                     noise=noise, move=move, clamp=clamp)


def generate(n_samples=5, seed=0, n_steps=20_000, n_restarts=3,
             noise=0.5, lam=10.0) -> List[dict]:
    """Experimento generativo: amostra Sudokus a partir do tabuleiro vazio.

    Sem pistas, a KB tem só R1–R4 (448 cláusulas) e existem 288 soluções.
    Cada amostra usa a semente ``seed + j`` e começa de um estado aleatório
    (noise=0.5 = cada bit é 0 ou 1 com a mesma chance). Como o SA amostra
    de p(x) ~ exp(-E(x)), sementes diferentes caem em soluções diferentes:
    a LBM funciona como modelo generativo de Sudokus válidos.
    """
    lbm = LogicalBoltzmannMachine(build_kb(EMPTY_BOARD), lam=lam)
    return [lbm.solve(EMPTY_BOARD, n_restarts=n_restarts, n_steps=n_steps,
                      seed=seed + j, noise=noise)
            for j in range(n_samples)]


# ----------------------------------------------------------------------
# Demonstração: python -m sudoku.lbm_solver [--gerar N] [--seed S]
# ----------------------------------------------------------------------
def _main() -> None:
    from .benchmark import DEFAULT_CSV, load_boards, print_board

    ap = argparse.ArgumentParser(description="LBM para Sudoku 4x4")
    ap.add_argument("--benchmark", default=str(DEFAULT_CSV))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gerar", type=int, default=0,
                    help="gera N Sudokus a partir do tabuleiro vazio")
    args = ap.parse_args()

    if args.gerar > 0:
        amostras = generate(n_samples=args.gerar, seed=args.seed)
        distintas = {tuple(map(tuple, a["board"])) for a in amostras}
        for j, a in enumerate(amostras):
            status = "válido" if a["converged"] else f"{a['n_viol']} violações"
            print(f"\nSemente {args.seed + j}: {status}, "
                  f"{a['steps']} passos, {a['time']:.2f}s")
            print_board(a["board"])
        print(f"\n{len(distintas)} tabuleiros distintos em {len(amostras)} amostras")
        return

    itens = load_boards(args.benchmark)
    resolvidos = 0
    tempos = []
    print(f"{'id':>3} {'dific.':<7} {'resolvido':<9} {'viol':>4} "
          f"{'restarts':>8} {'passos':>7} {'tempo':>7}")
    for item in itens:
        res = solve(item["board"], seed=args.seed)
        resolvidos += int(res["converged"])
        tempos.append(res["time"])
        print(f"{item['id']:>3} {item['difficulty']:<7} "
              f"{str(res['converged']):<9} {res['n_viol']:>4} "
              f"{res['restarts']:>8} {res['steps']:>7} {res['time']:>6.2f}s")
    print(f"\nResolvidos: {resolvidos}/{len(itens)} | "
          f"tempo médio: {np.mean(tempos):.2f}s")


if __name__ == "__main__":
    _main()
