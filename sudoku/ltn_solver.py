"""Solucionador LTN para Sudoku 4x4 (raciocínio por diferenciação).

Correção da biblioteca
----------------------
O template original chamava uma API funcional que não existe em nenhuma
versão do LTN (ex.: ``ltn.Exists(k, tensor)``, ``ltn.eq(k1, k2)``,
``ltn.SatAgg(...)``), e o ``requirements.txt`` pedia ``ltn>=2.0``, que é o
LTN para TensorFlow. Este arquivo usa o **LTNtorch** (``pip install
LTNtorch``, importado como ``ltn``), que é a versão em PyTorch citada no
enunciado. Nele, conectivos e quantificadores são objetos configurados com
um operador fuzzy, variáveis são ``ltn.Variable`` e o predicado x é um
``ltn.Predicate``. Os operadores estão definidos uma vez só, logo abaixo.
"""
from __future__ import annotations
import time
import torch
import ltn
from typing import List
from .kb import N, build_kb


# ---------------------------------------------------------------------------
# Agregador do EXISTS
# ---------------------------------------------------------------------------
class AggregProbSum(ltn.fuzzy_ops.AggregationOperator):
    """EXISTS como OU probabilístico: 1 - prod(1 - x_i).

    O EXISTS padrão do LTNtorch (média-p, p=2) dá só 0.5 para uma célula
    correta (1,0,0,0), porque tira a média dos 4 valores. Neste problema,
    "existe k" é exatamente a cláusula x_1 OR x_2 OR x_3 OR x_4, então usamos
    o OU fuzzy (soma probabilística) agregado sobre a dimensão quantificada:
    vale 1 se algum x_i = 1 e 0 se todos são 0.
    """

    def __call__(self, xs, dim=None, keepdim=False, mask=None):
        if dim is None:
            dim = tuple(range(xs.dim()))
        if mask is not None:
            xs = torch.where(mask, xs, torch.zeros_like(xs))
        # 1 - prod(1 - x) calculado em log para ser estável no gradiente
        log_not = torch.log(torch.clamp(1.0 - xs, min=1e-6))
        return 1.0 - torch.exp(torch.sum(log_not, dim=dim, keepdim=keepdim))


# ---------------------------------------------------------------------------
# Operadores fuzzy (semântica do LTN)
# ---------------------------------------------------------------------------
Not     = ltn.Connective(ltn.fuzzy_ops.NotStandard())          # 1 - a
And     = ltn.Connective(ltn.fuzzy_ops.AndProd())              # a * b
Or      = ltn.Connective(ltn.fuzzy_ops.OrProbSum())            # a + b - a*b
Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())   # 1 - a + a*b
Forall  = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2), quantifier="f")
Exists  = ltn.Quantifier(AggregProbSum(), quantifier="e")
SatAgg  = ltn.fuzzy_ops.SatAgg()

# Igualdade entre dois índices (substitui o ``ltn.eq`` do template):
# vale 1 se os índices são iguais e 0 caso contrário.
Eq = ltn.Predicate(func=lambda a, b: (a.view(-1) == b.view(-1)).float())


def make_variables() -> dict:
    """Cria as variáveis LTN usadas nas regras, todas sobre o domínio {0..3}.

    Cada variável é independente (o LTN faz o produto cartesiano entre
    variáveis com rótulos diferentes), por isso pares como (k1, k2) são
    duas variáveis distintas.
    """
    dom = torch.arange(N)
    dom2 = torch.arange(2)  # deslocamento dentro do bloco 2x2
    names = ["r", "c", "k", "k1", "k2", "c1", "c2", "r1", "r2", "b"]
    v = {n: ltn.Variable(n, dom) for n in names}
    for n in ["dr", "dc", "dr1", "dc1", "dr2", "dc2"]:
        v[n] = ltn.Variable(n, dom2)
    return v


class LTNSudoku(torch.nn.Module):
    """Guarda os 64 logits de x[r,c,k]; o grau de verdade é sigmoid(logit)."""

    def __init__(self):
        super().__init__()
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N))
        # Predicados LTN: recebem os índices já combinados pelo LTN
        # (tensores de forma (n, 1)) e devolvem n graus de verdade.
        # (o LTNtorch só aceita função "solta", por isso o lambda)
        self.x_pred = ltn.Predicate(func=lambda r, c, k: self.x(r, c, k))
        self.x_block_pred = ltn.Predicate(
            func=lambda b, dr, dc, k: self.x_block(b, dr, dc, k))

    def x(self, r, c, k):
        return torch.sigmoid(
            self.x_tensor[r.long().view(-1), c.long().view(-1), k.long().view(-1)])

    def x_block(self, b, dr, dc, k):
        # (r, c, k) -> (bloco, dr, dc, k), com bloco = 2*(r//2) + (c//2)
        xb = (self.x_tensor
              .reshape(2, 2, 2, 2, N)
              .permute(0, 2, 1, 3, 4)
              .reshape(4, 2, 2, N))
        return torch.sigmoid(
            xb[b.long().view(-1), dr.long().view(-1),
               dc.long().view(-1), k.long().view(-1)])


def compute_R1(x_fn, r, c, k, k1, k2) -> torch.Tensor:
    """R1: cada célula tem exatamente um número (referência do professor,
    adaptada para a API do LTNtorch). Retorna o grau de verdade em [0, 1]."""
    at_least = Exists(k, x_fn(r, c, k))
    neq      = Not(Eq(k1, k2))
    both     = And(x_fn(r, c, k1), x_fn(r, c, k2))
    at_most  = Forall([k1, k2], Implies(neq, Not(both)))
    return Forall([r, c], And(at_least, at_most)).value


def compute_R2(x_fn, r, c, k, c1, c2) -> torch.Tensor:
    """R2: cada número aparece exatamente 1x por linha.

    Para toda linha r e todo número k:
      - pelo menos uma coluna c tem k:      EXISTS c. x(r,c,k)
      - duas colunas diferentes não têm k:  FORALL c1,c2. c1!=c2 -> NOT(x(r,c1,k) AND x(r,c2,k))
    É o R1 com o papel de k (valor) trocado pelo de c (coluna).
    """
    at_least = Exists(c, x_fn(r, c, k))
    neq      = Not(Eq(c1, c2))
    both     = And(x_fn(r, c1, k), x_fn(r, c2, k))
    at_most  = Forall([c1, c2], Implies(neq, Not(both)))
    return Forall([r, k], And(at_least, at_most)).value


def compute_R3(x_fn, r, c, k, r1, r2) -> torch.Tensor:
    """R3: cada número aparece exatamente 1x por coluna.

    Igual ao R2 trocando linha por coluna: para toda coluna c e número k,
    existe uma linha r com k e duas linhas diferentes não têm k ao mesmo tempo.
    """
    at_least = Exists(r, x_fn(r, c, k))
    neq      = Not(Eq(r1, r2))
    both     = And(x_fn(r1, c, k), x_fn(r2, c, k))
    at_most  = Forall([r1, r2], Implies(neq, Not(both)))
    return Forall([c, k], And(at_least, at_most)).value


def compute_R4(x_fn_block, b, k, dr, dc, dr1, dc1, dr2, dc2) -> torch.Tensor:
    """R4: cada número aparece exatamente 1x por bloco 2x2.

    Usa o predicado reorganizado por bloco, x_block(b, dr, dc, k), em que
    (dr, dc) em {0,1}^2 é a posição da célula dentro do bloco b. Uma célula
    do bloco é o par (dr, dc), então "células diferentes" é
    NOT(dr1 = dr2 AND dc1 = dc2).
    """
    at_least = Exists([dr, dc], x_fn_block(b, dr, dc, k))
    neq      = Not(And(Eq(dr1, dr2), Eq(dc1, dc2)))
    both     = And(x_fn_block(b, dr1, dc1, k), x_fn_block(b, dr2, dc2, k))
    at_most  = Forall([dr1, dc1, dr2, dc2], Implies(neq, Not(both)))
    return Forall([b, k], And(at_least, at_most)).value


def rules_satisfaction(model, v=None) -> dict:
    """Grau de verdade de cada regra R1–R4 (útil para o trace e para a
    pergunta "quais regras o LTN viola" da seção 3.1)."""
    v = v if v is not None else make_variables()
    x, xb = model.x_pred, model.x_block_pred
    return {
        "R1": compute_R1(x, v["r"], v["c"], v["k"], v["k1"], v["k2"]),
        "R2": compute_R2(x, v["r"], v["c"], v["k"], v["c1"], v["c2"]),
        "R3": compute_R3(x, v["r"], v["c"], v["k"], v["r1"], v["r2"]),
        "R4": compute_R4(xb, v["b"], v["k"], v["dr"], v["dc"],
                         v["dr1"], v["dc1"], v["dr2"], v["dc2"]),
    }


def prefilled_loss(x_tensor, board):
    mask = torch.zeros(N, N, N)
    for r in range(N):
        for c in range(N):
            k = board[r][c]
            if k > 0:
                mask[r, c, k - 1] = 1.0
    probs = torch.sigmoid(x_tensor)
    return ((1.0 - probs) * mask).pow(2).sum()


def ltn_loss(model, board, lambda_prefilled=10.0, v=None):
    """L = (1 - SatAgg(R1,R2,R3,R4)) + lambda * prefilled_loss.

    - SatAgg junta as 4 regras num único grau de satisfação da KB em [0,1]
      (média-p do erro, o mesmo agregador do FORALL).
    - prefilled_loss puxa para 1 o x[r,c,k] de cada pista do tabuleiro (R5).
    - lambda controla o peso das pistas em relação às regras.

    ``v`` são as variáveis de make_variables(); pode ser passado pelo laço
    de treino para não recriá-las a cada iteração.
    """
    rules = rules_satisfaction(model, v)
    sat = SatAgg(rules["R1"], rules["R2"], rules["R3"], rules["R4"])
    return (1.0 - sat) + lambda_prefilled * prefilled_loss(model.x_tensor, board)


def _count_violations(board, clauses) -> int:
    """Quantas cláusulas da KB o tabuleiro completo viola (checagem simbólica).

    Cada literal é (r, c, k, sinal) com r, c, k de 1 a 4; o literal é
    verdadeiro quando (board[r-1][c-1] == k) coincide com o sinal.
    Não usa a resposta certa: só confere as regras R1–R5.
    """
    viol = 0
    for clause in clauses:
        if not any((board[r - 1][c - 1] == k) == (sign == +1)
                   for (r, c, k, sign) in clause):
            viol += 1
    return viol


def _trace_point(model, board, v, it, loss, clauses) -> dict:
    """Um ponto do trace: perda, satisfação da KB, R1–R4 e violações."""
    with torch.no_grad():
        rules = rules_satisfaction(model, v)
        sat = SatAgg(rules["R1"], rules["R2"], rules["R3"], rules["R4"])
    pred = extract_solution(model, board)
    return {
        "iter": it,
        "loss": float(loss),
        "sat": float(sat),
        **{name: float(val) for name, val in rules.items()},
        "n_viol": _count_violations(pred, clauses),
        "board": pred,
    }


def solve(board, max_iter=1500, lr=0.05, lambda_prefilled=10.0, seed=0,
          init_std=0.01, log_every=10) -> dict:
    """Laço de treino com Adam (raciocínio por diferenciação).

    Parâmetros (ajustados no benchmark de 30 tabuleiros, 3 sementes):
      - max_iter=1500: teto; na prática converge em < 100 iterações.
      - lr=0.05: com 0.01 leva ~3x mais iterações; 0.1 também funciona.
      - lambda_prefilled=10: 1, 10 e 50 deram o mesmo resultado nos
        tabuleiros com solução única.
      - init_std=0.01: ruído inicial nos logits. Sem ruído, a semente não
        muda nada (tudo começa em 0); com ruído alto (0.1 ou mais) o
        treino cai em mínimos locais.
      - log_every=10: de quanto em quanto tempo grava o trace e testa a
        parada antecipada.

    Parada antecipada: a cada ``log_every`` iterações o tabuleiro é extraído
    e conferido contra a KB; com 0 violações o treino para (converged=True).

    Retorna dict com:
      'board'     tabuleiro 4x4 extraído (pistas preservadas)
      'sat'       SatAgg(R1..R4) final, em [0, 1]
      'rules'     dict R1..R4 finais (para a pergunta "quais regras viola")
      'iters'     iterações executadas
      'converged' True se o tabuleiro final não viola nenhuma cláusula
      'n_viol'    cláusulas da KB violadas pelo tabuleiro final
      'time'      segundos gastos
      'trace'     lista de dicts {iter, loss, sat, R1..R4, n_viol, board}
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)

    model = LTNSudoku()
    if init_std > 0:
        with torch.no_grad():
            model.x_tensor.normal_(0.0, init_std)

    v = make_variables()                 # criado uma vez, fora do laço
    clauses = build_kb(board)            # usado só para conferir (R1–R5)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    trace = []
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        opt.zero_grad()
        loss = ltn_loss(model, board, lambda_prefilled, v)
        loss.backward()
        opt.step()

        if it % log_every == 0 or it == max_iter:
            point = _trace_point(model, board, v, it, loss.item(), clauses)
            trace.append(point)
            if point["n_viol"] == 0:
                converged = True
                break

    last = trace[-1]
    return {
        "board": last["board"],
        "sat": last["sat"],
        "rules": {k: last[k] for k in ("R1", "R2", "R3", "R4")},
        "iters": it,
        "converged": converged,
        "n_viol": last["n_viol"],
        "time": time.perf_counter() - t0,
        "trace": trace,
    }


def extract_solution(model, board):
    """Tabuleiro 4x4 a partir do modelo: argmax_k sigmoid(x_tensor[r,c,k]).

    Como a sigmoid é crescente, o argmax dos logits é o mesmo das
    probabilidades. Soma 1 porque k vai de 0..3 no tensor e de 1..4 no
    tabuleiro. As pistas originais (board != 0) são sempre preservadas.
    """
    with torch.no_grad():
        pred = (model.x_tensor.argmax(dim=-1) + 1).tolist()
    return [[board[r][c] if board[r][c] != 0 else int(pred[r][c])
             for c in range(N)]
            for r in range(N)]
