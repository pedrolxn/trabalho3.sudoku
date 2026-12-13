"""Benchmark de tabuleiros do Sudoku 4x4 (Trabalho 3).

O benchmark tem 30 tabuleiros, 10 de cada dificuldade, todos com UMA solução:

    dificuldade   pistas (casas preenchidas)   casas vazias
    easy          8                            8
    medium        6                            10
    hard          4 (mínimo possível)          12

Formato do CSV (igual ao data/sample_boards.csv do professor):
    16 números (as casas, linha por linha; 0 = vazia) + a dificuldade
    ex.: 1,0,0,0,0,0,4,0,0,3,0,0,0,0,0,2,hard

Uso no terminal / Colab (na raiz do repositório):
    python -m sudoku.benchmark            # confere o data/benchmark.csv
    python -m sudoku.benchmark --gerar    # gera de novo (mesma semente = mesmos tabuleiros)

Uso no código das outras partes:
    from sudoku.benchmark import load_boards, print_board, solutions

    for item in load_boards("data/benchmark.csv"):
        board = item["board"]           # lista 4x4, 0 = vazio
        print(item["id"], item["difficulty"])
        print_board(board)
        resposta = solutions(board)[0]  # a solução certa (para conferir)
"""
from __future__ import annotations

import random
from itertools import permutations, product
from pathlib import Path
from typing import Dict, List, Tuple

from .kb import N

Board = List[List[int]]

# Quantas pistas cada dificuldade tem e quantos tabuleiros de cada.
CLUES = {"easy": 8, "medium": 6, "hard": 4}
PER_LEVEL = 10
SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "data" / "benchmark.csv"


# ---------------------------------------------------------------------------
# Todas as 288 soluções do Sudoku 4x4
# ---------------------------------------------------------------------------
_ALL: List[Tuple[Tuple[int, ...], ...]] = []


def _is_valid_grid(g) -> bool:
    """Tabuleiro completo respeita colunas e blocos (as linhas já são permutações)."""
    for c in range(N):
        if len({g[r][c] for r in range(N)}) != N:
            return False
    for br in (0, 2):
        for bc in (0, 2):
            if len({g[br + dr][bc + dc] for dr in (0, 1) for dc in (0, 1)}) != N:
                return False
    return True


def all_solutions() -> List[Tuple[Tuple[int, ...], ...]]:
    """As 288 grades 4x4 completas e corretas (calculadas uma vez e guardadas)."""
    if not _ALL:
        linhas = list(permutations(range(1, N + 1)))
        _ALL.extend(g for g in product(linhas, repeat=N) if _is_valid_grid(g))
    return _ALL


def solutions(board: Board) -> List[Board]:
    """Todas as soluções de um tabuleiro parcial (lista vazia = impossível)."""
    return [[list(row) for row in g] for g in all_solutions()
            if all(board[r][c] in (0, g[r][c]) for r in range(N) for c in range(N))]


def count_solutions(board: Board) -> int:
    """Quantas soluções o tabuleiro tem (0 = impossível, 1 = única)."""
    return len(solutions(board))


# ---------------------------------------------------------------------------
# Geração
# ---------------------------------------------------------------------------
def _make_board(solution, cells: List[int]) -> Board:
    """Mantém só as casas escolhidas (0..15) da solução; o resto vira 0."""
    board = [[0] * N for _ in range(N)]
    for i in cells:
        r, c = divmod(i, N)
        board[r][c] = solution[r][c]
    return board


def generate_benchmark(clues: Dict[str, int] = CLUES, per_level: int = PER_LEVEL,
                       seed: int = SEED) -> List[Dict]:
    """Gera os tabuleiros: para cada dificuldade, sorteia uma solução e as casas
    que ficam preenchidas, e só aceita se a solução continuar única.
    Dentro de uma mesma dificuldade, cada tabuleiro vem de uma solução diferente."""
    rng = random.Random(seed)
    todas = all_solutions()
    itens: List[Dict] = []
    for dificuldade, n_pistas in clues.items():
        usadas = set()
        while sum(1 for it in itens if it["difficulty"] == dificuldade) < per_level:
            sol = rng.choice(todas)
            if sol in usadas:
                continue
            board = _make_board(sol, rng.sample(range(N * N), n_pistas))
            if count_solutions(board) == 1:
                usadas.add(sol)
                itens.append({"id": len(itens), "board": board,
                              "difficulty": dificuldade})
    return itens


# ---------------------------------------------------------------------------
# Leitura, escrita e impressão
# ---------------------------------------------------------------------------
def save_csv(itens: List[Dict], path=DEFAULT_CSV) -> None:
    """Salva no mesmo formato do sample_boards.csv (16 números + dificuldade)."""
    linhas = [",".join(str(v) for row in it["board"] for v in row) + "," + it["difficulty"]
              for it in itens]
    Path(path).write_text("\n".join(linhas) + "\n")


def load_boards(path=DEFAULT_CSV) -> List[Dict]:
    """Lê um CSV de tabuleiros (benchmark.csv ou sample_boards.csv).

    Retorna uma lista de dicionários: {"id": 0, "board": [[...]*4], "difficulty": "easy"}.
    """
    itens = []
    for linha in Path(path).read_text().splitlines():
        if not linha.strip():
            continue
        partes = linha.strip().split(",")
        valores = [int(v) for v in partes[:N * N]]
        board = [valores[N * r:N * r + N] for r in range(N)]
        dificuldade = partes[N * N] if len(partes) > N * N else ""
        itens.append({"id": len(itens), "board": board, "difficulty": dificuldade})
    return itens


def board_to_str(board: Board, vazio: str = ".") -> str:
    """Texto do tabuleiro com a divisão dos blocos 2x2 (bom para traces)."""
    linhas = []
    for r in range(N):
        if r == 2:
            linhas.append("-----+-----")
        cel = [str(v) if v else vazio for v in board[r]]
        linhas.append(f" {cel[0]} {cel[1]} | {cel[2]} {cel[3]}")
    return "\n".join(linhas)


def print_board(board: Board, vazio: str = ".") -> None:
    """Imprime o tabuleiro com a divisão dos blocos 2x2."""
    print(board_to_str(board, vazio))


def n_clues(board: Board) -> int:
    """Número de casas preenchidas."""
    return sum(1 for row in board for v in row if v)


# ---------------------------------------------------------------------------
# python -m sudoku.benchmark: confere o CSV (e gera de novo com --gerar)
# ---------------------------------------------------------------------------
def _check(itens: List[Dict]) -> bool:
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        print(("  [OK]   " if cond else "  [FALHA] ") + msg)
        ok = ok and cond

    check(len(all_solutions()) == 288, f"{len(all_solutions())} Sudokus 4x4 completos (esperado 288)")
    check(len(itens) == PER_LEVEL * len(CLUES), f"{len(itens)} tabuleiros (esperado {PER_LEVEL * len(CLUES)})")
    for dif, n in CLUES.items():
        grupo = [it for it in itens if it["difficulty"] == dif]
        check(len(grupo) == PER_LEVEL and all(n_clues(it["board"]) == n for it in grupo),
              f"{dif}: {len(grupo)} tabuleiros, todos com {n} pistas")
    check(all(count_solutions(it["board"]) == 1 for it in itens), "todos têm exatamente 1 solução")
    distintos = {tuple(v for row in it["board"] for v in row) for it in itens}
    check(len(distintos) == len(itens), "nenhum tabuleiro repetido")
    return ok


if __name__ == "__main__":
    import sys

    # Sem argumentos: só confere o data/benchmark.csv oficial (não muda nada).
    # Com --gerar: gera os tabuleiros de novo e regrava o arquivo.
    if "--gerar" in sys.argv or not DEFAULT_CSV.exists():
        save_csv(generate_benchmark())
        print(f"Gerado: {DEFAULT_CSV.relative_to(ROOT)} (semente {SEED})\n")
    else:
        print(f"Conferindo {DEFAULT_CSV.relative_to(ROOT)} (para gerar de novo: --gerar)\n")

    itens = load_boards()
    print("Conferência")
    ok = _check(itens)

    print("\nUm exemplo de cada dificuldade (com a solução):")
    for dif in CLUES:
        it = next(i for i in itens if i["difficulty"] == dif)
        sol = solutions(it["board"])[0]
        print(f"\n#{it['id']} {dif} ({n_clues(it['board'])} pistas)")
        for a, b in zip(board_to_str(it["board"]).splitlines(), board_to_str(sol).splitlines()):
            print(f"  {a:12s}   ->   {b}")

    print("\nRESULTADO:", "tudo certo" if ok else "há falhas")
    sys.exit(0 if ok else 1)
