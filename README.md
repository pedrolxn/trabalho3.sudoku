# Trabalho 3 — Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT

**Disciplina:** Fundamentos de IA / Inteligência Artificial Neuro-Simbólica  
**Professor:** Edjard Mota — ICOMP/UFAM  
**Repositório da equipe:** https://github.com/pedrolxn/trabalho3.sudoku

---

## Equipe e Divisão do Trabalho

| Integrante | Responsabilidade | Arquivos principais |
|---|---|---|
| **José Henrique da Cruz Costa** | Base de conhecimento (R1–R5), validação SAT, benchmark de 30 tabuleiros e organização da análise | `sudoku/kb.py`, `sudoku/benchmark.py`, `data/benchmark.csv`, `docs/ANALISE.md` |
| **Livia Karolina Gomes Do Nascimento** | Migração para `LTNtorch`, operador fuzzy do quantificador $\exists$, regras R2–R4 e função de perda | `sudoku/ltn_solver.py`, `docs/ANALISE.md` |
| **João Pedro do Nascimento Seixas** | Laço de treino por gradiente do LTN, ajuste de hiperparâmetros, parada antecipada e extração da solução | `sudoku/ltn_solver.py`, `docs/ANALISE.md` |
| **Antony Wesley Pimentel Oliveira** | Energia da LBM, inferência por *Simulated Annealing*, geração de Sudokus a partir do vazio e comparação par a par LTN × LBM | `sudoku/lbm_solver.py`, `sudoku/compara_ltn_lbm.py`, `data/compara_ltn_lbm.csv`, `docs/ANALISE.md` |
| **Kauã de Souza Viana** | Laço de reparo simbólico MaxSAT, heurísticas (`degree`, `random`, `greedy`) e traces de resolução | `sudoku/maxsat_repair.py`, `docs/ANALISE.md` |
| **Nelson Junior Rocha dos Santos** | Protocolo experimental automatizado, coleta/agregação de métricas, tabelas de resultados e documentação geral | `sudoku/experiments.py`, `data/results.csv`, `README.md`, `docs/ANALISE.md` |

---

## Sobre o Projeto

Este projeto implementa e compara **três mecanismos de raciocínio** da Inteligência Artificial Neuro-Simbólica (*NeSy AI*) operando sobre a **mesma base de conhecimento proposicional** do Sudoku $4\times 4$:

- **Base de Conhecimento (`R1–R5`):** $64$ variáveis proposicionais $x_{r,c,k}$ (*"a célula $(r,c)$ contém o valor $k$"*), formando **448 cláusulas base** (`R1`: valor único por célula; `R2`: por linha; `R3`: por coluna; `R4`: por bloco $2\times 2$) mais uma cláusula unitária por pista inicial (`R5`). No Sudoku $4\times 4$, essa KB restringe os $4^{16} \approx 4{,}3\times 10^9$ preenchimentos possíveis às **288 grades válidas**.
- **1. LTN (*Logic Tensor Networks* — raciocínio por diferenciação):** relaxa as variáveis para graus de verdade contínuos em $[0,1]$ parametrizados em PyTorch (`LTNtorch`) e minimiza $\mathcal{L} = (1 - \text{SatAgg}(R_1, R_2, R_3, R_4)) + \lambda \mathcal{L}_{\text{pistas}}$ via gradiente (Adam).
- **2. LBM (*Logical Boltzmann Machine* — raciocínio por amostragem):** converte cada cláusula $C_i$ em penalidade de energia $\phi_i(\mathbf{x}) = \prod_{\ell \in C_i}(1 - \text{val}_{\mathbf{x}}(\ell))$ com $E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_i \phi_i(\mathbf{x})$, amostrando de $p(\mathbf{x}) \propto e^{-E_{\text{LBM}}(\mathbf{x})}$ por *Simulated Annealing* (Metropolis-Hastings). Por estender um modelo generativo (RBM), gera Sudokus válidos distintos a partir do tabuleiro vazio.
- **3. MaxSAT Repair (raciocínio simbólico sobre a KB):** trata `R1–R4` como *hard clauses* e as pistas `R5` como *soft clauses*. Quando o solver contínuo ou estocástico deixa cláusulas violadas, identifica células em conflito por meio de três heurísticas (`degree`, `random`, `greedy`), relaxa pistas e re-invoca o solver.

---

## Estrutura do Repositório

```text
trabalho3.sudoku/
├── README.md                        ← instruções de instalação, reprodução e resultados
├── requirements.txt               ← dependências Python (PyTorch, LTNtorch, NumPy, SciPy, Pandas)
├── relatorio.pdf                  ← relatório final (LaTeX, compilado no Overleaf)
├── docs/
│   ├── ANALISE.md                   ← análise crítica completa, comparações e traces de execução
│   ├── teoria.md                    ← fundamentação teórica de LTN, LBM e MaxSAT
│   └── neurosymbolic_resumo.md      ← síntese conceitual de NeSy AI
├── sudoku/
│   ├── __init__.py
│   ├── kb.py                        ← geração da KB proposicional (R1–R5), exportação DIMACS e autoteste
│   ├── benchmark.py                 ← geração e validação dos 30 tabuleiros com solução única
│   ├── ltn_solver.py                ← solucionador LTN com LTNtorch (gradiente + trace)
│   ├── lbm_solver.py                ← solucionador LBM (energia + Simulated Annealing + modo generativo)
│   ├── maxsat_repair.py             ← laço de reparo MaxSAT com heurísticas degree, random e greedy
│   ├── compara_ltn_lbm.py           ← script de comparação par a par LTN × LBM nas mesmas sementes
│   ├── experiments.py               ← protocolo experimental unificado e geração de tabelas resumo
│   └── estrategias.py               ← bônus: propagação unitária, MaxSAT exato e híbrido
├── sudoku_9x9/                      ← bônus: KB, LTN, LBM, MaxSAT e experimentos para Sudoku 9×9
└── data/
    ├── benchmark.csv                ← benchmark oficial: 30 tabuleiros (10 easy, 10 medium, 10 hard)
    ├── sample_boards.csv            ← 6 tabuleiros de exemplo do template (inclui casos sem solução)
    ├── compara_ltn_lbm.csv          ← resultados brutos da comparação par a par (90 pares + casos extras)
    ├── results.csv                  ← resultados do protocolo experimental por instância e método
    ├── benchmark_9x9.csv            ← bônus: 7 tabuleiros 9×9
    ├── resultados_9x9.csv           ← bônus: resultados do 9×9
    └── resultados_estrategias.csv   ← bônus: resultados das estratégias de raciocínio
```

---

## Instalação

Requer **Python 3.10+**.

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Notas:**
> - Eventuais avisos amarelos (*warnings*) emitidos internamente pelo `LTNtorch`/PyTorch podem ser ignorados.
> - **(Opcional)** Para habilitar também a verificação via SAT solver externo (`Minisat22`) no autoteste de `sudoku.kb`, instale:
>   ```bash
>   pip install python-sat
>   ```

---

## Como Reproduzir Cada Etapa e os Experimentos

Execute todos os comandos a partir da **raiz do repositório** com o ambiente virtual ativado:

### 1. Validar a Base de Conhecimento (`R1–R5`) e o Benchmark (30 tabuleiros)
```bash
python -m sudoku.kb
python -m sudoku.benchmark
```
- `sudoku.kb` confere as 448 cláusulas base (112 por regra `R1–R4`), as cláusulas unitárias `R5`, a detecção de erros e (se `python-sat` estiver instalado) valida que o tabuleiro vazio admite exatamente **288 soluções**.
- `sudoku.benchmark` verifica que os 30 tabuleiros de `data/benchmark.csv` (10 `easy` com 8 pistas, 10 `medium` com 6 pistas, 10 `hard` com 4 pistas) são distintos e possuem **solução única**.

### 2. Executar e demonstrar o LBM (resolução + geração a partir do vazio)
```bash
# Resolver os 30 tabuleiros do benchmark com LBM
python -m sudoku.lbm_solver

# Gerar 5 Sudokus 4x4 válidos a partir do tabuleiro vazio
python -m sudoku.lbm_solver --gerar 5
```

### 3. Executar o Solver LTN rapidamente via Python
```bash
python -c "from sudoku.benchmark import load_boards, print_board; from sudoku.ltn_solver import solve; b = load_boards()[0]['board']; r = solve(b, seed=0); print('Convergiu:', r['converged'], '| Iters:', r['iters'], '| Tempo:', round(r['time'], 3), 's'); print_board(r['board'])"
```

### 4. Reproduzir a comparação par a par `LTN × LBM` (Seção 3.1 da Análise)
```bash
python -m sudoku.compara_ltn_lbm
```
Executa LTN e LBM com as **mesmas sementes (`0, 1, 2`)** nos 30 tabuleiros do benchmark (90 pares), além dos casos sem solução de `data/sample_boards.csv` e do tabuleiro vazio, salvando os dados em `data/compara_ltn_lbm.csv`.

### 5. Executar o Protocolo Experimental Completo (`sudoku.experiments`)
```bash
# Protocolo completo (LTN, LBM, LTN+MaxSAT e LBM+MaxSAT)
python -m sudoku.experiments \
    --benchmark data/benchmark.csv \
    --out data/results.csv \
    --methods ltn lbm ltn+maxsat lbm+maxsat \
    --timeout 120 \
    --seed 0
```
Para executar apenas os solvers base (`ltn` e `lbm`) ou comparar explicitamente as três heurísticas do MaxSAT (`degree`, `random`, `greedy`):
```bash
# Apenas LTN e LBM no benchmark de 30 tabuleiros
python -m sudoku.experiments \
    --benchmark data/benchmark.csv \
    --out data/results.csv \
    --methods ltn lbm \
    --seed 0

# Comparação das 3 heurísticas do MaxSAT
python -m sudoku.experiments \
    --benchmark data/sample_boards.csv \
    --out data/results_heuristics.csv \
    --methods ltn+maxsat:degree ltn+maxsat:random ltn+maxsat:greedy \
              lbm+maxsat:degree lbm+maxsat:random lbm+maxsat:greedy
```

### 6. Bônus: Sudoku 9×9 e estratégias de raciocínio

```bash
python -m sudoku_9x9.kb              # autoteste da KB 9×9 (11.988 cláusulas)
python -m sudoku_9x9.experimentos    # LTN, LBM e MaxSAT em 7 tabuleiros 9×9 (~8 min)
python -m sudoku.estrategias         # propagação, MaxSAT exato e híbrido (~5 min)
```

| Tabuleiros 9×9 | LTN | LBM | Propagação unitária |
|---|---|---|---|
| Fáceis (60 pistas) | 6/6 | 6/6 | resolve |
| Médios (45 pistas) | 6/6 | 6/6 | resolve |
| Difíceis (35 pistas) | 0/6 | 2/6 | resolve |
| Sem solução | 0/3 | 0/3 | prova a contradição |

Análise completa nas seções 5 e 6 do `docs/ANALISE.md`.

---


## Resultados Obtidos

### 1. Protocolo Experimental no Benchmark Oficial (`data/benchmark.csv`, 30 tabuleiros, `seed=0`)

Todos os 30 tabuleiros do benchmark possuem solução única (10 instâncias por nível de dificuldade).

| Dificuldade | Pistas | Método | Resolvidos | Tempo médio (s) | Iterações / Passos médios | Violações residuais | Nº médio de reparos |
|---|---:|---|---:|---:|---:|---:|---:|
| **Fácil** (`easy`) | 8 | LTN | 10/10 (100%) | 0,201 | 26,0 iter. | 0,0 | 0,0 |
| **Fácil** (`easy`) | 8 | LBM | 10/10 (100%) | 0,019 | 349,0 passos | 0,0 | 0,0 |
| **Fácil** (`easy`) | 8 | LTN + MaxSAT(`degree`) | 10/10 (100%) | 0,206 | 26,0 iter. | 0,0 | 0,0 |
| **Fácil** (`easy`) | 8 | LBM + MaxSAT(`degree`) | 10/10 (100%) | 0,018 | 349,0 passos | 0,0 | 0,0 |
| **Médio** (`medium`) | 6 | LTN | 10/10 (100%) | 0,373 | 48,0 iter. | 0,0 | 0,0 |
| **Médio** (`medium`) | 6 | LBM | 10/10 (100%) | 0,040 | 1.250,7 passos | 0,0 | 0,0 |
| **Médio** (`medium`) | 6 | LTN + MaxSAT(`degree`) | 10/10 (100%) | 0,374 | 48,0 iter. | 0,0 | 0,0 |
| **Médio** (`medium`) | 6 | LBM + MaxSAT(`degree`) | 10/10 (100%) | 0,045 | 1.250,7 passos | 0,0 | 0,0 |
| **Difícil** (`hard`) | 4 | LTN | 10/10 (100%) | 0,451 | 59,0 iter. | 0,0 | 0,0 |
| **Difícil** (`hard`) | 4 | LBM | 10/10 (100%) | 0,247 | 7.910,8 passos | 0,0 | 0,0 |
| **Difícil** (`hard`) | 4 | LTN + MaxSAT(`degree`) | 10/10 (100%) | 0,458 | 59,0 iter. | 0,0 | 0,0 |
| **Difícil** (`hard`) | 4 | LBM + MaxSAT(`degree`) | 10/10 (100%) | 0,256 | 7.910,8 passos | 0,0 | 0,0 |

### 2. Comparação das Heurísticas do MaxSAT (`degree`, `random`, `greedy`)

Como LTN e LBM já resolvem 100% dos 30 tabuleiros consistentes do benchmark sem violações na primeira chamada (`0,00` reparos), as três heurísticas também foram avaliadas nos tabuleiros de `data/sample_boards.csv` (que incluem instâncias inconsistentes onde o relaxamento de pistas `R5` é indispensável):

| Heurística | Reparos médios no `benchmark.csv` (60 exec.) | Tempo médio no `benchmark.csv` (s) | Total de reparos em `sample_boards.csv` (12 exec.) | Resolvidos na KB ativa (`sample_boards.csv`) |
|---|---:|---:|---:|---:|
| **`degree`** | 0,00 | 0,817 | 7 | 12/12 (100%) |
| **`random`** | 0,00 | 0,791 | 6 | 12/12 (100%) |
| **`greedy`** | 0,00 | 0,781 | 6 | 12/12 (100%) |

### 3. Resumo da Comparação Par a Par `LTN × LBM` (30 tabuleiros × 3 sementes = 90 pares)

| Métrica comparada | LTN (Diferenciação) | LBM (Amostragem / SA) | Observação |
|---|---|---|---|
| **Taxa de acerto no benchmark** | 90/90 (100%) | 90/90 (100%) | 0 células diferentes entre LTN e LBM nos 90 pares |
| **Tempo médio (3 sementes)** | 0,287 s (mediana 0,304 s) | **0,082 s** (mediana 0,014 s) | LBM mais rápido em **83 de 90** pares |
| **Variância média do tempo** | **0,0017 s²** (mais estável) | 0,0182 s² | LBM varia mais quando precisa de *restarts* nos difíceis |
| **Geração a partir do vazio** | 6/10 válidas (4,2 s/amostra) | **100/100 válidas** (0,06 s/amostra) | 78 grades distintas geradas pela LBM em 100 amostras |
| **Padrão de erro (tabuleiros impossíveis)** | Nunca viola `R1` (`argmax`); espalha erro entre `R2`, `R3`, `R4` | Menos cláusulas violadas no total; pode violar `R1` | LBM minimiza diretamente o nº de cláusulas violadas |

Para a discussão completa das cinco perguntas par a par, análise das heurísticas do MaxSAT, limitações de cada abordagem e traces detalhados de resolução, consulte **[docs/ANALISE.md](docs/ANALISE.md)**.
