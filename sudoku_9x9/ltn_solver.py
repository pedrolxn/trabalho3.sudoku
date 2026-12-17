"""LTN para Sudoku 9x9 (bônus): raciocínio por diferenciação.

É o mesmo LTN do 4x4 (sudoku/ltn_solver.py), com o tamanho trocado:
    - 729 graus de verdade sigma(theta[r,c,k]), com r, c, k em 0..8;
    - as regras R1–R4 são as MESMAS funções compute_R1..compute_R4 do 4x4
      (importadas de lá), com os mesmos operadores (produto, Reichenbach,
      média-p do erro no FORALL e OU probabilístico no EXISTS);
    - perda = 1 - SatAgg(R1..R4) + lambda * perda das pistas;
    - extração pelo argmax de cada casa, conferida contra a KB 9x9.

Só mudam os domínios das variáveis LTN (0..8 e deslocamentos 0..2 dentro do
bloco 3x3) e a reorganização do tensor por bloco.

Uso:
    from sudoku_9x9.ltn_solver import solve
    res = solve(board, seed=0)
    res["board"], res["converged"], res["n_viol"], res["iters"], res["time"]
"""
from __future__ import annotations
import time

import torch
import ltn

from sudoku.ltn_solver import (SatAgg, compute_R1, compute_R2, compute_R3,
                               compute_R4)
from .kb import BLOCK, N, N_BLOCKS, build_kb, count_violations


def make_variables() -> dict:
    """Variáveis LTN sobre {0..8}; dr/dc são a posição dentro do bloco 3x3."""
    dom = torch.arange(N)
    dom_bloco = torch.arange(BLOCK)
    v = {n: ltn.Variable(n, dom)
         for n in ["r", "c", "k", "k1", "k2", "c1", "c2", "r1", "r2"]}
    v["b"] = ltn.Variable("b", torch.arange(N_BLOCKS))
    for n in ["dr", "dc", "dr1", "dc1", "dr2", "dc2"]:
        v[n] = ltn.Variable(n, dom_bloco)
    return v


class LTNSudoku9(torch.nn.Module):
    """Guarda os 729 logits de x[r,c,k]; o grau de verdade é sigmoid(logit)."""

    def __init__(self):
        super().__init__()
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N))
        self.x_pred = ltn.Predicate(func=lambda r, c, k: self.x(r, c, k))
        self.x_block_pred = ltn.Predicate(
            func=lambda b, dr, dc, k: self.x_block(b, dr, dc, k))

    def x(self, r, c, k):
        return torch.sigmoid(
            self.x_tensor[r.long().view(-1), c.long().view(-1), k.long().view(-1)])

    def x_block(self, b, dr, dc, k):
        # (r, c, k) -> (bloco, dr, dc, k), com bloco = 3*(r//3) + (c//3)
        xb = (self.x_tensor
              .reshape(BLOCK, BLOCK, BLOCK, BLOCK, N)
              .permute(0, 2, 1, 3, 4)
              .reshape(N_BLOCKS, BLOCK, BLOCK, N))
        return torch.sigmoid(
            xb[b.long().view(-1), dr.long().view(-1),
               dc.long().view(-1), k.long().view(-1)])


def rules_satisfaction(model, v) -> dict:
    x, xb = model.x_pred, model.x_block_pred
    return {
        "R1": compute_R1(x, v["r"], v["c"], v["k"], v["k1"], v["k2"]),
        "R2": compute_R2(x, v["r"], v["c"], v["k"], v["c1"], v["c2"]),
        "R3": compute_R3(x, v["r"], v["c"], v["k"], v["r1"], v["r2"]),
        "R4": compute_R4(xb, v["b"], v["k"], v["dr"], v["dc"],
                         v["dr1"], v["dc1"], v["dr2"], v["dc2"]),
    }


def _mascara_pistas(board) -> torch.Tensor:
    mask = torch.zeros(N, N, N)
    for r in range(N):
        for c in range(N):
            if board[r][c]:
                mask[r, c, board[r][c] - 1] = 1.0
    return mask


def extract_solution(model, board):
    """argmax_k de cada casa (+1), preservando as pistas."""
    with torch.no_grad():
        pred = (model.x_tensor.argmax(dim=-1) + 1).tolist()
    return [[board[r][c] if board[r][c] else int(pred[r][c]) for c in range(N)]
            for r in range(N)]


def solve(board, max_iter=1500, lr=0.05, lambda_prefilled=10.0, seed=0,
          init_std=0.01, log_every=10) -> dict:
    """Treino com Adam e parada quando o tabuleiro extraído não viola a KB.

    Parâmetros iguais aos do 4x4 (lr 0,05, lambda 10, ruído 0,01, até 1500
    iterações, conferência a cada 10).
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model = LTNSudoku9()
    with torch.no_grad():
        model.x_tensor.normal_(0.0, init_std)
    v = make_variables()
    clauses = build_kb(board)
    mask = _mascara_pistas(board)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    trace, converged, it = [], False, 0
    for it in range(1, max_iter + 1):
        opt.zero_grad()
        rules = rules_satisfaction(model, v)
        sat = SatAgg(rules["R1"], rules["R2"], rules["R3"], rules["R4"])
        pistas = ((1.0 - torch.sigmoid(model.x_tensor)) * mask).pow(2).sum()
        loss = (1.0 - sat) + lambda_prefilled * pistas
        loss.backward()
        opt.step()
        if it % log_every == 0 or it == max_iter:
            pred = extract_solution(model, board)
            n_viol = count_violations(pred, clauses)
            trace.append({"iter": it, "loss": float(loss), "sat": float(sat),
                          "n_viol": n_viol})
            if n_viol == 0:
                converged = True
                break

    final = extract_solution(model, board)
    return {"board": final, "converged": converged,
            "n_viol": count_violations(final, clauses), "iters": it,
            "sat": trace[-1]["sat"], "time": time.perf_counter() - t0,
            "trace": trace}
