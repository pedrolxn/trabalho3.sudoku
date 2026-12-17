# Bônus: Sudoku 9×9

Extensão das três abordagens do trabalho (LTN, LBM e MaxSAT) para o Sudoku
9×9, reaproveitando o código do 4×4 sem alterá-lo. A análise completa está na
seção 5 do [`docs/ANALISE.md`](../docs/ANALISE.md).

## Arquivos

| Arquivo | O que faz |
|---|---|
| `kb.py` | Base de conhecimento 9×9 (R1–R5) e autoteste com SAT solver |
| `ltn_solver.py` | LTN 9×9: usa as mesmas regras `compute_R1`–`compute_R4` do 4×4 |
| `lbm_solver.py` | LBM 9×9: mesma energia do 4×4, calculada por contagem para ficar rápida |
| `maxsat_repair.py` | Laço de reparo MaxSAT com as três heurísticas do 4×4 |
| `experimentos.py` | Gera os 7 tabuleiros de teste, roda tudo e salva os CSVs |

## A base de conhecimento

| | 4×4 | 9×9 |
|---|---|---|
| Variáveis x[r,c,k] | 64 | 729 |
| Grupos "exatamente um" por regra | 16 | 81 |
| Cláusulas por grupo (1 + pares) | 1 + 6 = 7 | 1 + 36 = 37 |
| Cláusulas por regra | 112 | 2.997 |
| Total em R1–R4 | 448 | **11.988** |

A KB foi conferida contra as implementações 9×9 de outras cinco equipes da
turma: nos nossos 7 tabuleiros, as cláusulas são idênticas, uma a uma.

## Como rodar (na raiz do repositório)

```bash
python -m sudoku_9x9.kb              # autoteste da KB (contagens + SAT solver)
python -m sudoku_9x9.experimentos    # experimento completo (~8 min)
```

Uso no código:

```python
from sudoku_9x9.ltn_solver import solve as ltn
from sudoku_9x9.lbm_solver import solve as lbm
from sudoku_9x9.maxsat_repair import repair

res = lbm(board, seed=0)          # board: lista 9x9, 0 = casa vazia
res["board"], res["converged"], res["n_viol"]

rep = repair(board, lambda b: lbm(b, seed=0), heuristic="degree")
rep["solved"], rep["original_solved"], rep["n_repairs"]
```

## Resultados

Tabuleiros em `data/benchmark_9x9.csv` e resultados em
`data/resultados_9x9.csv` (sementes 0, 1 e 2).

| Tabuleiros | LTN | LBM |
|---|---|---|
| Fáceis (60 pistas) | 6/6 | 6/6 |
| Médios (45 pistas) | 6/6 | 6/6 |
| Difíceis (35 pistas) | 0/6 | 2/6 |
| Sem solução | 0/3 | 0/3 |

- Nos fáceis e médios, LTN e LBM chegam sempre à mesma solução, a mesma do
  SAT solver.
- No tabuleiro sem solução, o MaxSAT chega a uma grade válida relaxando de
  1 a 4 pistas, conforme o solver e a heurística.
- A partir do tabuleiro vazio, a LBM não gerou nenhuma grade válida em 5
  amostras, ao contrário do 4×4, em que gerou 100 de 100.
- A propagação unitária (bônus de estratégias, `sudoku/estrategias.py`)
  resolve todos esses tabuleiros com solução, inclusive os difíceis, e prova
  que o tabuleiro sem solução é impossível.
