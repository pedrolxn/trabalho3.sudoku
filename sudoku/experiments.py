"""Experimentos do Trabalho 3 — Protocolo Experimental (LTN, LBM e MaxSAT).

Executa os métodos sobre um CSV de tabuleiros (ex.: data/benchmark.csv ou
data/sample_boards.csv), coleta as métricas exigidas na Seção 7 do enunciado
(taxa de solução, tempo médio, iterações/passos até convergir, violações
residuais e número de reparos), salva o CSV detalhado e imprime o resumo
agrupado por (method, difficulty).

Uso padrão:
    python -m sudoku.experiments \
        --benchmark data/benchmark.csv \
        --out data/results.csv \
        --methods ltn lbm ltn+maxsat lbm+maxsat \
        --timeout 120

Também aceita sufixo de heurística do MaxSAT ('degree', 'random', 'greedy'):
    python -m sudoku.experiments \
        --benchmark data/sample_boards.csv \
        --out data/results_heuristics.csv \
        --methods ltn+maxsat:degree ltn+maxsat:random ltn+maxsat:greedy
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from .kb import N, build_kb
from .lbm_solver import LogicalBoltzmannMachine, solve as solve_lbm
from .ltn_solver import solve as solve_ltn
from .maxsat_repair import count_violations, repair

warnings.filterwarnings("ignore")


def load_benchmark(path: Path) -> pd.DataFrame:
    """Lê CSV com 16 inteiros (0 = vazio, 1..4 = pista) + rótulo de dificuldade.

    Retorna um DataFrame com colunas:
        - 'board': matriz 4x4 (List[List[int]])
        - 'difficulty': rótulo ('easy', 'medium', 'hard', etc.)
        - 'n_clues': quantidade de pistas preenchidas
    """
    csv_path = Path(path)
    rows: List[Dict] = []
    for raw_line in csv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < N * N:
            continue
        try:
            vals = [int(v) for v in parts[: N * N]]
        except ValueError:
            # Ignora eventual linha de cabeçalho
            continue
        board = [vals[N * r : N * r + N] for r in range(N)]
        difficulty = parts[N * N] if len(parts) > N * N and parts[N * N] else "unknown"
        n_clues = sum(1 for v in vals if v != 0)
        rows.append(
            {
                "board": board,
                "difficulty": difficulty,
                "n_clues": n_clues,
            }
        )
    return pd.DataFrame(rows)


def _parse_method(method: str, default_heuristic: str = "degree") -> Tuple[str, str]:
    """Extrai o método base e a heurística opcional.

    Exemplos aceitos:
        'ltn'                  -> ('ltn', 'degree')
        'lbm'                  -> ('lbm', 'degree')
        'ltn+maxsat'           -> ('ltn+maxsat', default_heuristic)
        'ltn+maxsat:greedy'    -> ('ltn+maxsat', 'greedy')
        'lbm+maxsat(random)'   -> ('lbm+maxsat', 'random')
    """
    m = method.strip().lower()
    if ":" in m:
        base, heur = m.split(":", 1)
        return base.strip(), heur.strip()
    if "(" in m and m.endswith(")"):
        base, heur = m[:-1].split("(", 1)
        return base.strip(), heur.strip()
    return m, default_heuristic


def _copy_board(board: List[List[int]]) -> List[List[int]]:
    return [list(map(int, row)) for row in board]


def _run_with_maxsat(
    board: List[List[int]],
    base_solver_name: str,
    heuristic: str,
    seed: int,
    timeout: float,
    max_repair_iter: int = 10,
    ltn_max_iter: int = 1500,
) -> Tuple[Dict, int]:
    """Executa o laço MaxSAT acoplado ao solver escolhido ('ltn' ou 'lbm').

    Compatível tanto com `repair` esperando um tabuleiro 4x4 de `solver_fn`
    quanto esperando o dicionário completo retornado por `solve(...)`.
    """
    t_start = time.perf_counter()
    clauses = build_kb(board)

    def _call_base(b: List[List[int]]) -> Dict:
        if time.perf_counter() - t_start > timeout:
            return {
                "board": _copy_board(b),
                "converged": False,
                "n_viol": count_violations(b, clauses),
                "iters": 0,
                "steps": 0,
                "trace": [],
            }
        if base_solver_name == "ltn":
            return solve_ltn(b, max_iter=ltn_max_iter, seed=seed)
        return solve_lbm(b, seed=seed)

    for return_dict in (True, False):
        total_iters = 0

        def solver_fn(b: List[List[int]]):
            nonlocal total_iters
            res = _call_base(_copy_board(b))
            total_iters += int(res.get("iters", res.get("steps", 0)))
            return res if return_dict else res["board"]

        try:
            rep = repair(
                board=_copy_board(board),
                solver_fn=solver_fn,
                clauses=clauses,
                heuristic=heuristic,
                max_iter=max_repair_iter,
                seed=seed,
                verbose=False,
            )
            return rep, total_iters
        except (TypeError, KeyError, AttributeError):
            if not return_dict:
                raise
            continue

    raise RuntimeError("Falha inesperada ao invocar maxsat_repair.repair.")


def run_one(
    board,
    method: str,
    timeout: float = 120.0,
    seed: int = 0,
    heuristic: str = "degree",
    max_repair_iter: int = 10,
    ltn_max_iter: int = 1500,
) -> dict:
    """Roda um método ('ltn' | 'lbm' | 'ltn+maxsat' | 'lbm+maxsat').

    Retorna dicionário com:
        - 'method': nome do método executado
        - 'solved': bool indicando convergência sem violações
        - 'time': tempo gasto em segundos
        - 'n_viol': violações residuais ao final
        - 'iters': iterações (LTN) ou passos de SA (LBM) executados
        - 'n_repairs': número de reparos realizados pelo MaxSAT (0 sem MaxSAT)
    """
    board_copy = _copy_board(board)
    base_method, parsed_heur = _parse_method(method, default_heuristic=heuristic)
    t0 = time.perf_counter()

    if base_method == "ltn":
        res = solve_ltn(board_copy, max_iter=ltn_max_iter, seed=seed)
        elapsed = time.perf_counter() - t0
        return {
            "method": method,
            "solved": bool(res["converged"]) and elapsed <= timeout,
            "time": float(elapsed),
            "n_viol": int(res["n_viol"]),
            "iters": int(res["iters"]),
            "n_repairs": 0,
        }

    if base_method == "lbm":
        lbm = LogicalBoltzmannMachine(build_kb(board_copy))
        res = lbm.solve(board_copy, seed=seed)
        elapsed = time.perf_counter() - t0
        return {
            "method": method,
            "solved": bool(res["converged"]) and elapsed <= timeout,
            "time": float(elapsed),
            "n_viol": int(res["n_viol"]),
            "iters": int(res["steps"]),
            "n_repairs": 0,
        }

    if base_method in ("ltn+maxsat", "lbm+maxsat"):
        solver_name = "ltn" if base_method.startswith("ltn") else "lbm"
        rep, total_iters = _run_with_maxsat(
            board=board_copy,
            base_solver_name=solver_name,
            heuristic=parsed_heur,
            seed=seed,
            timeout=timeout,
            max_repair_iter=max_repair_iter,
            ltn_max_iter=ltn_max_iter,
        )
        elapsed = time.perf_counter() - t0
        history = rep.get("history") or []
        if "n_viol" in rep:
            n_viol = int(rep["n_viol"])
        elif history and "n_viol" in history[-1]:
            n_viol = int(history[-1]["n_viol"])
        elif rep.get("solved"):
            n_viol = 0
        else:
            n_viol = count_violations(rep["board"], build_kb(board_copy))

        n_repairs = int(rep.get("n_repairs", max(0, len(history) - 1)))
        return {
            "method": method,
            "solved": bool(rep["solved"]) and elapsed <= timeout,
            "time": float(elapsed),
            "n_viol": n_viol,
            "iters": int(total_iters),
            "n_repairs": n_repairs,
        }

    raise ValueError(
        f"Método desconhecido: {method!r}. "
        "Use 'ltn', 'lbm', 'ltn+maxsat' ou 'lbm+maxsat' "
        "(opcionalmente com ':degree', ':random' ou ':greedy')."
    )


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa por (method, difficulty) e calcula médias das métricas."""
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    if "solved" in work.columns:
        work["solved"] = work["solved"].astype(float)

    candidate_cols = ["solved", "time", "iters", "n_viol", "n_repairs"]
    metric_cols = [c for c in candidate_cols if c in work.columns]
    return work.groupby(["method", "difficulty"], sort=False)[metric_cols].mean()


def _warmup(board: List[List[int]], methods: List[str], seed: int = 0) -> None:
    """Descarta o custo único de inicialização do PyTorch/NumPy na 1ª chamada."""
    bases = {_parse_method(m)[0] for m in methods}
    if any(b.startswith("ltn") for b in bases):
        solve_ltn(_copy_board(board), max_iter=20, seed=seed)
    if any(b.startswith("lbm") for b in bases):
        solve_lbm(_copy_board(board), n_steps=100, n_restarts=1, seed=seed)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Executa protocolo experimental (LTN, LBM e MaxSAT) no Sudoku 4x4."
    )
    ap.add_argument("--benchmark", type=Path, required=True,
                    help="Caminho do CSV de tabuleiros (ex.: data/benchmark.csv)")
    ap.add_argument("--out", type=Path, required=True,
                    help="Caminho do CSV de saída com os resultados por instância")
    ap.add_argument("--methods", nargs="+",
                    default=["ltn", "lbm", "ltn+maxsat", "lbm+maxsat"],
                    help="Lista de métodos a avaliar")
    ap.add_argument("--timeout", type=float, default=120.0,
                    help="Tempo máximo (s) por execução")
    ap.add_argument("--seed", type=int, default=0,
                    help="Semente base para reprodutibilidade")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="Opcional: lista de sementes (ex.: --seeds 0 1 2)")
    ap.add_argument("--heuristic", default="degree",
                    choices=["degree", "random", "greedy"],
                    help="Heurística padrão para métodos +maxsat sem sufixo")
    ap.add_argument("--max-repair-iter", type=int, default=10,
                    help="Máximo de iterações do laço de reparo MaxSAT")
    ap.add_argument("--ltn-max-iter", type=int, default=1500,
                    help="Máximo de iterações de gradiente por chamada do LTN")
    args = ap.parse_args()

    bench = load_benchmark(args.benchmark)
    if bench.empty:
        raise SystemExit(f"Nenhum tabuleiro válido encontrado em {args.benchmark}")

    seeds = args.seeds if args.seeds else [args.seed]
    _warmup(bench.iloc[0]["board"], args.methods, seed=seeds[0])

    rows = []
    for seed in seeds:
        for i, row in bench.iterrows():
            for m in args.methods:
                r = run_one(
                    row["board"],
                    m,
                    timeout=args.timeout,
                    seed=seed,
                    heuristic=args.heuristic,
                    max_repair_iter=args.max_repair_iter,
                    ltn_max_iter=args.ltn_max_iter,
                )
                r["difficulty"] = row["difficulty"]
                r["board_idx"] = int(i)
                r["seed"] = int(seed)
                rows.append(r)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Resultados salvos em: {args.out} ({len(df)} execuções)")
    print("\n=== Resumo ===")
    print(summarize(df).to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
