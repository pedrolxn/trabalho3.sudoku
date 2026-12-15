# Análise Crítica — Trabalho 3

**Equipe:**
- José Henrique da Cruz Costa
- Livia Karolina Gomes Do Nascimento
- João Pedro do Nascimento Seixas
- Antony Wesley Pimentel Oliveira
- Kauã de Souza Viana
- Nelson Junior Rocha dos Santos

**Repositório:** https://github.com/pedrolxn/trabalho3.sudoku

## Divisão do trabalho

| Parte | Responsável | Arquivos |
|---|---|---|
| Base de conhecimento (R1–R5), validação e benchmark | José Henrique da Cruz Costa | `sudoku/kb.py`, `sudoku/benchmark.py`, `data/benchmark.csv` |
| LTN: correção da biblioteca (LTNtorch), regras R2–R4 e função de perda | Livia Karolina Gomes Do Nascimento | `sudoku/ltn_solver.py` |
| LTN: treino, extração da solução e parâmetros | João Pedro do Nascimento Seixas | `sudoku/ltn_solver.py` |
| LBM: energia, simulated annealing e geração | Antony Wesley Pimentel Oliveira | `sudoku/lbm_solver.py` |
| MaxSAT: laço de reparo e 3 heurísticas | Kauã de Souza Viana | `sudoku/maxsat_repair.py` |
| Experimentos, métricas, tabelas e README | Nelson Junior Rocha dos Santos | `sudoku/experiments.py`, `README.md` |
| Organização e revisão deste documento | José Henrique da Cruz Costa | `docs/ANALISE.md` |

> **Como preencher:** cada pessoa substitui os blocos marcados com
> **[A PREENCHER]** da sua seção e apaga a marcação. O autor de cada seção
> está indicado no título. Total exigido: pelo menos 1200 palavras.

---

## 1. Contexto e abordagens — por José Henrique da Cruz Costa

O Sudoku é um problema de **raciocínio**, e não de busca cega. Um tabuleiro
4×4 tem 4¹⁶ ≈ 4,3 bilhões de preenchimentos possíveis, mas as regras (cada
número uma vez por linha, coluna e bloco) reduzem esse espaço a apenas 288
grades válidas, e as pistas reduzem as 288 a uma única resposta. Resolver
é, portanto, **deduzir** a solução a partir de uma base de conhecimento:
cada pista elimina possibilidades das casas vizinhas, e essas eliminações
se propagam até sobrar uma única configuração consistente.

O trabalho compara três formas de raciocinar sobre a **mesma** base de
conhecimento (as regras R1–R5):

- **LTN (raciocínio por diferenciação):** as 64 variáveis viram graus de
  verdade em [0,1] e as regras viram fórmulas de lógica fuzzy. A rede
  ajusta esses graus por gradiente para maximizar a satisfação da KB
  (perda = 1 − SatAgg). Raciocinar vira **otimizar**.
- **LBM (raciocínio por amostragem):** cada cláusula violada acrescenta
  energia, e a distribuição p(x) ∝ e^(−E(x)) concentra a probabilidade nas
  configurações que respeitam as regras. O *simulated annealing* sorteia
  dessa distribuição. Raciocinar vira **amostrar**.
- **MaxSAT (raciocínio simbólico sobre a KB):** as regras R1–R4 são
  obrigatórias (*hard*) e as pistas R5 podem ser relaxadas (*soft*). O
  MaxSAT verifica de forma exata a resposta do LTN ou do LBM e, se ela
  viola a KB, escolhe pistas para relaxar e chama o solver de novo. Ele
  compensa uma limitação dos métodos neurais: graus de verdade contínuos
  não garantem uma resposta logicamente correta.

O LBM é chamado de **generativo** porque estende uma RBM, que modela uma
distribuição de probabilidade sobre configurações completas. Amostrar
dessa distribuição é **gerar** dados: partindo de um tabuleiro vazio, o
LBM produz Sudokus válidos diferentes a cada semente, em vez de apenas
completar um tabuleiro dado.

---

## 2. Resultados

### 2.0 Base de conhecimento e benchmark — por José Henrique da Cruz Costa

**Base de conhecimento.** As 64 variáveis x[r,c,k] ("a casa (r,c) contém o
número k") são restringidas por quatro regras do tipo "exatamente um":
cada casa tem um número (R1), cada número aparece uma vez por linha (R2),
por coluna (R3) e por bloco 2×2 (R4). Cada "exatamente um" sobre 4
variáveis vira uma cláusula "pelo menos um" e seis cláusulas binárias "no
máximo um" (¬a ∨ ¬b, uma por par). Como cada regra se aplica a 16 grupos,
cada uma gera 16 × 7 = 112 cláusulas, num total de **448**, mais uma
cláusula unitária por pista (R5). A função `rule_labels` registra de qual
regra veio cada cláusula, o que permite contar violações por regra na
seção 3.1.

**Validação.** O autoteste (`python -m sudoku.kb`) confere as contagens,
verifica que uma solução correta viola 0 cláusulas e que uma solução com
duas casas trocadas é detectada, e passa a KB por um SAT solver (Minisat22,
via pySAT). Com o tabuleiro vazio, o solver encontra **exatamente 288
soluções**, o número total de Sudokus 4×4. Esse é o teste mais forte: um
erro em qualquer regra alteraria essa contagem.

**Cláusulas repetidas.** Das 448 cláusulas, 64 aparecem duas vezes: duas
casas na mesma linha (ou coluna) **e** no mesmo bloco geram a mesma
restrição binária em R2 (ou R3) e em R4. Elas foram mantidas, pois fazem
parte da definição do enunciado, mas têm efeito nos métodos: no LBM, a
violação dessas restrições conta em dobro na energia, e na heurística
*degree* do MaxSAT elas pesam duas vezes na contagem.

**Tabuleiros de exemplo do professor.** O SAT solver mostrou que, dos 6
tabuleiros de `data/sample_boards.csv`, três têm solução única (linhas 0,
1 e 3), dois **não têm solução** (linhas 2 e 4, rotuladas *medium* e
*hard*) e um tem **duas soluções** (linha 5). Por isso eles não entram no
benchmark: um tabuleiro impossível derrubaria a taxa de acerto do LTN e do
LBM sem dizer nada sobre eles, e um tabuleiro com duas respostas tornaria
ambígua a pergunta "LTN e LBM chegaram à mesma solução?". Os tabuleiros
impossíveis são usados nos traces do MaxSAT (seção 4), que é justamente o
mecanismo pensado para relaxar pistas inconsistentes.

**Benchmark.** O benchmark (`data/benchmark.csv`) tem 30 tabuleiros, 10
por dificuldade, todos com **solução única**. A dificuldade é definida pelo
número de pistas: 8 (*easy*), 6 (*medium*) e 4 (*hard*). Quatro é o mínimo
possível: verificamos, testando todos os casos, que nenhum tabuleiro 4×4
com 3 pistas tem solução única. Cada tabuleiro foi gerado sorteando uma das
288 grades completas e as casas que ficam preenchidas, aceitando-o apenas
se a solução continuasse única; dentro de uma dificuldade, cada tabuleiro
vem de uma grade diferente. A geração usa semente fixa (42) e é
reproduzível (`python -m sudoku.benchmark --gerar`). Uma limitação: o
número de pistas é um critério simples, e dois tabuleiros com o mesmo
número de pistas podem exigir raciocínios de dificuldade diferente.

### 2.0.1 LTN: correção da biblioteca, regras R2–R4 e função de perda — por Livia Karolina Gomes Do Nascimento

**Correção da biblioteca.** O código do template não executava. O
`requirements.txt` pedia o pacote `ltn>=2.0`, que é a versão do LTN para
TensorFlow, enquanto todo o projeto usa PyTorch. Além disso, o código chamava
funções que não existem em nenhuma versão do LTN, como `ltn.Exists(k, tensor)`,
`ltn.eq(k1, k2)` e `ltn.SatAgg(...)` usadas como funções simples. Por isso nem a
regra R1 fornecida pelo professor rodava. Trocamos a dependência para o
**LTNtorch** (a versão em PyTorch citada no enunciado) e reescrevemos o código na
API dele: as variáveis `r, c, k, k1, k2, ...` viraram `ltn.Variable` sobre o
domínio {0,1,2,3}, o grau de verdade x[r,c,k] virou um `ltn.Predicate` que
devolve sigmoid(x_tensor[r,c,k]), e os conectivos e quantificadores passaram a
ser objetos configurados com um operador fuzzy: negação padrão (1 − a), E
produto (a·b), implicação de Reichenbach (1 − a + a·b), ∀ com média-p do erro
(p = 2) e SatAgg com o mesmo agregador. O `ltn.eq`, que não existe, foi
substituído por um predicado `Eq` que vale 1 quando os dois índices são iguais e
0 caso contrário.

**Correção do quantificador ∃.** Ao testar o R1 já na biblioteca correta, uma
solução válida obtinha satisfação de apenas 0,50. A causa era o ∃ padrão do
LTNtorch (média-p com p = 2): numa célula correta os graus de verdade são
(1, 0, 0, 0), e a média-p disso é √(1/4) = 0,5. Ou seja, o operador tratava uma
célula certa como "meio verdadeira". Como "existe k tal que x[r,c,k]" é
exatamente a cláusula x₁ ∨ x₂ ∨ x₃ ∨ x₄, implementamos um agregador próprio, o
OU probabilístico, 1 − ∏(1 − xᵢ), que vale 1 se algum xᵢ = 1 e 0 se todos são 0.
Com ele, uma solução válida passou a ter satisfação 0,999.

**Regras R2–R4.** Seguem o mesmo padrão do R1, trocando a dimensão sobre a qual
se aplica o "exatamente um":

- **R2 (linha):** ∀r,k [ ∃c x(r,c,k) ∧ ∀c₁,c₂ (c₁ ≠ c₂ → ¬(x(r,c₁,k) ∧ x(r,c₂,k))) ]
- **R3 (coluna):** igual, trocando linha por coluna: ∀c,k, com ∃r e pares (r₁, r₂).
- **R4 (bloco):** usa o tensor reorganizado de (4,4,4) para (4,2,2,4), em que o
  primeiro eixo é o bloco e (dr, dc) é a posição dentro dele. Uma célula do bloco
  é um par (dr, dc), então "células diferentes" é ¬(dr₁ = dr₂ ∧ dc₁ = dc₂).

**Função de perda.** L = (1 − SatAgg(R1, R2, R3, R4)) + λ · L_pistas, em que
L_pistas soma (1 − x[r,c,k*])² para cada pista k* do tabuleiro (R5), e λ (padrão
10) controla o peso das pistas em relação às regras. Também deixamos a função
`rules_satisfaction`, que devolve o grau de cada regra separadamente, para
mostrar no trace e responder quais regras o LTN viola (seção 3.1).

**Validação.** Testamos as regras nas soluções dos 30 tabuleiros do benchmark e
em soluções estragadas de propósito:

| Situação | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| Solução correta (menor valor nos 30 tabuleiros) | 0,999 | 0,999 | 0,999 | 0,999 |
| Dois números trocados na mesma linha (e no mesmo bloco) | 0,999 | 0,999 | 0,626 | 0,999 |
| Dois números trocados na mesma coluna | 0,999 | 0,626 | 0,999 | 0,626 |
| Uma célula com dois números | 0,912 | 0,912 | 0,912 | 0,912 |
| Uma célula vazia | 0,750 | 0,750 | 0,750 | 0,750 |

Cada erro derruba exatamente as regras que ele quebra, e a perda na solução
correta é 0,001. Ou seja, a resposta certa é o mínimo da perda, que é o que o
treino por gradiente procura.

### 2.1 Tabuleiros fáceis (10) — por Nelson Junior Rocha dos Santos

| Método | Resolvidos | Tempo (s) | Violações residuais |
|---|---|---|---|
| LTN | | | |
| LBM | | | |
| LTN + MaxSAT(degree) | | | |
| LBM + MaxSAT(degree) | | | |

### 2.2 Tabuleiros médios (10) — por Nelson Junior Rocha dos Santos

| Método | Resolvidos | Tempo (s) | Violações residuais |
|---|---|---|---|
| LTN | | | |
| LBM | | | |
| LTN + MaxSAT(degree) | | | |
| LBM + MaxSAT(degree) | | | |

### 2.3 Tabuleiros difíceis (10) — por Nelson Junior Rocha dos Santos

| Método | Resolvidos | Tempo (s) | Violações residuais |
|---|---|---|---|
| LTN | | | |
| LBM | | | |
| LTN + MaxSAT(degree) | | | |
| LBM + MaxSAT(degree) | | | |

> **[A PREENCHER — Nelson]** Um parágrafo comentando as três tabelas: como
> a taxa de acerto e o tempo mudam com a dificuldade e o que o MaxSAT
> acrescenta a cada método. Incluir também as iterações até convergir e o
> número de reparos, que o enunciado pede como métricas.

### 2.4 Heurísticas do MaxSAT — por Kauã de Souza Viana e Nelson Junior Rocha dos Santos

| Heurística | Nº médio de reparos | Tempo médio (s) |
|---|---|---|
| degree | | |
| random | | |
| greedy | | |

> **[A PREENCHER — Kauã]** Um parágrafo comentando a tabela.

---

## 3. Discussão

### 3.1 Comparação direta LTN × LBM — por Livia Karolina Gomes Do Nascimento, João Pedro do Nascimento Seixas e Antony Wesley Pimentel Oliveira (dados: Nelson Junior Rocha dos Santos)

Para cada tabuleiro do benchmark, LTN e LBM foram executados **com a mesma
semente** e comparados par a par.

1. **Solução idêntica?** Para cada tabuleiro, LTN e LBM chegaram ao *mesmo*
   tabuleiro final? Se não, quantas células diferem?

   > **[A PREENCHER]** Tabela "tabuleiro × células diferentes" (30 linhas)
   > e um comentário. Como todo tabuleiro tem solução única, se os dois
   > resolveram, as soluções têm de ser iguais; diferenças só aparecem
   > quando pelo menos um deles errou.

2. **Qual chegou primeiro?** Em média, qual método convergiu em menos
   tempo? Isso muda com a dificuldade?

   > **[A PREENCHER]** Tempo médio de cada método por dificuldade.

3. **Estabilidade:** rodando 3 vezes com sementes diferentes, as soluções
   do LTN variam? E as do LBM?

   > **[A PREENCHER]** Variância do tempo e das violações residuais de cada
   > método nas 3 sementes.

4. **Qualidade:** quando ambos resolvem, as soluções são igualmente
   válidas? Quando um falha, o outro também falha no mesmo tabuleiro?

   > **[A PREENCHER]** Matriz de concordância:
   >
   > | | LBM resolve | LBM falha |
   > |---|---|---|
   > | **LTN resolve** | | |
   > | **LTN falha** | | |

5. **Padrão de erro:** quando LTN falha, ele tende a violar quais regras
   (R1, R2, R3 ou R4)? E o LBM?

   > **[A PREENCHER]** Violações por regra de cada método (usar
   > `rule_labels` de `sudoku/kb.py`) e o que isso revela sobre cada
   > mecanismo de raciocínio.

### 3.2 Discussão geral

6. **Quando LTN foi melhor? Por quê?** — por Livia Karolina Gomes Do Nascimento e João Pedro do Nascimento Seixas

   > **[A PREENCHER]**

7. **Quando LBM foi melhor? Por quê?** — por Antony Wesley Pimentel Oliveira

   > **[A PREENCHER]**

8. **Qual heurística do MaxSAT teve melhor desempenho? Por quê?** — por Kauã de Souza Viana

   > **[A PREENCHER]**

9. **Qual dos dois métodos se beneficia mais do MaxSAT?** — por Kauã de Souza Viana

   > **[A PREENCHER]**

10. **O LBM gerou soluções a partir do vazio? O que isso ilustra?** — por Antony Wesley Pimentel Oliveira

    Sim. Rodamos `generate(n_samples=100, seed=0)` de `sudoku/lbm_solver.py`
    (sementes 0 a 99) a partir do tabuleiro vazio. Sem pistas, a KB tem só
    R1–R4 (448 cláusulas), e o simulated annealing amostra de
    p(x) ∝ exp(−E(x)) começando de um estado aleatório (cada um dos 64 bits
    sorteado com probabilidade 0,5). As 100 amostras terminaram com energia 0,
    ou seja, são Sudokus válidos; 78 delas são distintas, e todas estão entre
    as 288 grades 4×4 possíveis (conferido com `all_solutions` de
    `sudoku/benchmark.py`). Cada amostra levou em média 0,06 s (cerca de
    2.900 passos de SA). Quatro exemplos (sementes 0 a 3, gerados com
    `python -m sudoku.lbm_solver --gerar 4`):

    ```
    semente 0      semente 1      semente 2      semente 3
     4 3 | 1 2      3 4 | 1 2      4 3 | 2 1      4 3 | 1 2
     2 1 | 3 4      2 1 | 4 3      1 2 | 3 4      2 1 | 3 4
    -----+-----    -----+-----    -----+-----    -----+-----
     3 4 | 2 1      4 3 | 2 1      2 1 | 4 3      3 2 | 4 1
     1 2 | 4 3      1 2 | 3 4      3 4 | 1 2      1 4 | 2 3
    ```

    Isso ilustra que a LBM é um modelo generativo: a energia não descreve
    uma solução, e sim uma distribuição sobre todas as configurações, com a
    massa concentrada nas que satisfazem a KB. Resolver um tabuleiro e gerar
    um Sudoku são a mesma operação (amostrar); a diferença é que, ao
    resolver, as pistas ficam fixas como evidência e amostramos
    p(x_livres | pistas), e ao gerar nada é fixado e amostramos p(x). A
    variedade também parece próxima de uniforme: se as 100 amostras fossem
    sorteadas de modo uniforme entre as 288 soluções, esperaríamos cerca de
    85 distintas, e obtivemos 78; o valor da casa (1,1) saiu 22, 26, 29 e
    23 vezes para 1, 2, 3 e 4. Como todas as soluções têm energia 0, a
    distribuição não tem motivo para preferir uma delas.

    Para comparar, rodamos o LTN do tabuleiro vazio com 10 sementes. Ele
    também chegou a grades diferentes (10 distintas, das quais 6 válidas; as
    outras 4 pararam no limite de 1500 iterações com violações), em média
    4,9 s por semente. Mas a variedade vem de outro lugar: só do ruído
    inicial dos logits, que quebra a simetria do gradiente. O LTN maximiza um
    grau de satisfação e para no primeiro ótimo que encontra; não há uma
    distribuição definida da qual ele amostre. Por isso faz sentido chamar a
    LBM, e não o LTN, de generativa.

11. **Limitações de cada abordagem.** — cada responsável escreve sobre a sua parte

    **LTN (parte das regras e da perda — Livia):** a lógica fuzzy é uma
    relaxação da lógica clássica, então um grau de satisfação alto não garante
    uma solução correta: o tabuleiro final vem do argmax de cada célula, e pode
    violar uma regra mesmo com SatAgg perto de 1. O ∀ com média-p do erro tira
    uma média sobre os 16 grupos de cada regra, então um único grupo errado pesa
    pouco (trocar duas células baixa a regra só para 0,626), o que deixa o sinal
    de erro fraco no fim do treino. O ∃ por OU probabilístico é tolerante com
    valores intermediários (quatro graus de 0,5 já dão 0,94), e quem segura a
    solução é a parte "no máximo um". Por fim, o resultado depende de escolhas
    que não vêm da lógica: os operadores fuzzy, o peso λ das pistas e a
    inicialização. Por isso o LTN pode parar num mínimo local, e é nesse caso
    que o MaxSAT entra.

    > **[A PREENCHER]** LTN (João Pedro: treino e extração), LBM (Antony),
    > MaxSAT (Kauã). A limitação da base e do benchmark está no fim da seção 2.0.

---

## 4. Trace de resolução — organização: José Henrique da Cruz Costa (traces do MaxSAT: Kauã de Souza Viana)

Cada caso mostra: tabuleiro inicial; trace do LTN ou do LBM (satisfação ou
energia por iteração); trace do MaxSAT (violações e casas resetadas por
iteração); solução final e número total de reparos.

### Caso 1 — tabuleiro fácil do benchmark, resolvido pelo LTN

> **[A PREENCHER]**

### Caso 2 — tabuleiro difícil do benchmark, resolvido pelo LBM

> **[A PREENCHER]**

### Caso 3 — tabuleiro impossível do professor (`sample_boards.csv`, linha 2), com MaxSAT

> **[A PREENCHER]** Como esse tabuleiro não tem solução, nenhum método o
> resolve sem relaxar pistas: o trace deve mostrar quais pistas o MaxSAT
> resetou até chegar a uma solução válida.

---

## 5. Referências consultadas

- Tran, S., Mota, E., & d'Avila Garcez, A. (2026). *Reasoning in
  Neurosymbolic AI: Logical Boltzmann Machines.*
- Badreddine, S. et al. (2022). Logic Tensor Networks. *Artificial
  Intelligence*, 303.
- Hinton, G. (2002). Training products of experts by minimizing
  contrastive divergence. *Neural Computation*, 14(8).
- Morris, P. (1993). The Breakout Method for Escaping from Local Minima. AAAI.
- Dechter, R. (2003). *Constraint Processing*. Morgan Kaufmann.
- Selman, B., Kautz, H., & Cohen, B. (1994). Noise Strategies for Improving
  Local Search. AAAI.
- Cai, S., & Lei, Z. (2020). Tailored Local Search Algorithm Design for
  SATLike. AAAI.
- Orvalho, P., Alenyà, G., & Manyà, F. (2026). MaxSAT-Based Feedback for
  Sudoku. arXiv.
- PySAT (biblioteca de SAT solvers para Python), usada na validação da KB:
  https://pysathq.github.io
- LTNtorch: https://github.com/logictensornetworks/LTNtorch
- Claude (Anthropic), assistente de IA usado no apoio à implementação e à
  redação.

> **[A PREENCHER — todos]** Acrescentar o que cada um consultar (artigos,
> sites, LLMs, Stack Overflow etc.).
