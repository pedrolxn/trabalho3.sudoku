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
| Bônus: Sudoku 9×9 e estratégias de raciocínio | José Henrique da Cruz Costa | `sudoku_9x9/`, `sudoku/estrategias.py` |
| Organização e revisão deste documento | José Henrique da Cruz Costa | `docs/ANALISE.md` |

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
tabuleiros de `data/sample_boards.csv`, três têm solução única (1ª, 2ª e
4ª linhas do arquivo), dois **não têm solução** (3ª e 5ª linhas, rotuladas
*medium* e *hard*) e um tem **duas soluções** (6ª linha). Por isso eles não 
entram no benchmark: um tabuleiro impossível derrubaria a taxa de acerto do 
LTN e do LBM sem dizer nada sobre eles, e um tabuleiro com duas respostas 
tornaria ambígua a pergunta "LTN e LBM chegaram à mesma solução?". Os tabuleiros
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

| Método | Resolvidos | Tempo médio (s) | Iterações / Passos | Violações residuais | Nº médio de reparos |
|---|---|---|---|---|---|
| LTN | 10/10 (100%) | 0,201 | 26,0 iter. | 0,0 | 0,0 |
| LBM | 10/10 (100%) | 0,019 | 349,0 passos | 0,0 | 0,0 |
| LTN + MaxSAT(degree) | 10/10 (100%) | 0,206 | 26,0 iter. | 0,0 | 0,0 |
| LBM + MaxSAT(degree) | 10/10 (100%) | 0,018 | 349,0 passos | 0,0 | 0,0 |

### 2.2 Tabuleiros médios (10) — por Nelson Junior Rocha dos Santos

| Método | Resolvidos | Tempo médio (s) | Iterações / Passos | Violações residuais | Nº médio de reparos |
|---|---|---|---|---|---|
| LTN | 10/10 (100%) | 0,373 | 48,0 iter. | 0,0 | 0,0 |
| LBM | 10/10 (100%) | 0,040 | 1.250,7 passos | 0,0 | 0,0 |
| LTN + MaxSAT(degree) | 10/10 (100%) | 0,374 | 48,0 iter. | 0,0 | 0,0 |
| LBM + MaxSAT(degree) | 10/10 (100%) | 0,045 | 1.250,7 passos | 0,0 | 0,0 |

### 2.3 Tabuleiros difíceis (10) — por Nelson Junior Rocha dos Santos

| Método | Resolvidos | Tempo médio (s) | Iterações / Passos | Violações residuais | Nº médio de reparos |
|---|---|---|---|---|---|
| LTN | 10/10 (100%) | 0,451 | 59,0 iter. | 0,0 | 0,0 |
| LBM | 10/10 (100%) | 0,247 | 7.910,8 passos | 0,0 | 0,0 |
| LTN + MaxSAT(degree) | 10/10 (100%) | 0,458 | 59,0 iter. | 0,0 | 0,0 |
| LBM + MaxSAT(degree) | 10/10 (100%) | 0,256 | 7.910,8 passos | 0,0 | 0,0 |

Nos 30 tabuleiros consistentes do benchmark (`data/benchmark.csv`, semente 0, gerados com `python -m sudoku.experiments`), todos os quatro métodos atingiram **100% de taxa de solução (10/10 em cada nível)** com **0,0 violações residuais**. À medida que o número de pistas diminui de 8 (fácil) para 6 (médio) e 4 (difícil), o custo computacional cresce de forma distinta entre os dois mecanismos base. No **LTN**, o crescimento é gradual e previsível: a média de iterações de gradiente avança de **26,0** (`0,201 s`) nos fáceis para **48,0** (`0,373 s`) nos médios e **59,0** (`0,451 s`) nos difíceis, já que mais células livres precisam convergir simultaneamente antes que o `argmax` satisfaça todas as cláusulas. O **LBM** mantém tempos médios menores em todas as dificuldades (`0,019 s`, `0,040 s` e `0,247 s`) graças à avaliação incremental de energia por flip, mas o número médio de passos de *simulated annealing* cresce de maneira não linear — de **349,0 passos** nos fáceis para **1.250,7** nos médios e **7.910,8** nos difíceis (~22,7 vezes mais passos que nos fáceis), refletindo a presença de mínimos locais quando há apenas 4 pistas fixadas e a necessidade ocasional de reinícios (*restarts*). Nas combinações **`LTN + MaxSAT(degree)`** e **`LBM + MaxSAT(degree)`**, como os solvers base já convergem sem violações na primeira chamada nos tabuleiros consistentes, o número médio de reparos é **0,0** e o sobrecusto da verificação simbólica da KB é desprezível (poucos milissegundos: ex. `0,451 s` para `0,458 s` no LTN difícil e `0,247 s` para `0,256 s` no LBM difícil). O valor prático do acoplamento com o MaxSAT aparece quando há falhas ou pistas contraditórias — como nos tabuleiros sem solução de `data/sample_boards.csv` (detalhados na seção 2.4 e no Caso 3 da seção 4), em que LTN e LBM puros falham com violações residuais e o MaxSAT relaxa as pistas `R5` conflitantes até produzir uma grade válida na KB ativa.

### 2.4 Heurísticas do MaxSAT — por Kauã de Souza Viana

| Heurística | Nº médio de reparos | Tempo médio (s) |
|---|---|---|
| degree | 0,00 | 0,817 |
| random | 0,00 | 0,791 |
| greedy | 0,00 | 0,781 |

No benchmark, executamos cada heurística nos 30 tabuleiros com LTN e LBM, usando os parâmetros padrão e semente 0 (60 execuções por heurística). 
As 180 execuções terminaram com zero violações e sem relaxar pistas.
Os tempos incluem o solver e a verificação simbólica, sem descartar uma chamada de aquecimento.
Como não houve reparos, a tabela não permite comparar o custo das heurísticas quando elas são acionadas.
Nos seis exemplos do professor, foram realizadas outras 36 execuções: 24 preservaram todas as pistas e 12 exigiram reparo, todas terminando com zero violações na KB ativa. 
Degree realizou 7 reparos, random e greedy realizaram 6 cada.

---

## 3. Discussão

### 3.1 Comparação direta LTN × LBM — por Antony Wesley Pimentel Oliveira (dados: `python -m sudoku.compara_ltn_lbm`)

Para cada tabuleiro do benchmark, LTN e LBM foram executados **com a mesma
semente** e comparados par a par.

Os números desta seção foram gerados com `python -m sudoku.compara_ltn_lbm`,
que roda `ltn_solver.solve` e `lbm_solver.solve` com os parâmetros padrão nos
30 tabuleiros, com as sementes 0, 1 e 2 (90 pares), e grava tudo em
`data/compara_ltn_lbm.csv`. Antes de medir, o script faz uma chamada de
aquecimento descartada, porque a primeira chamada do PyTorch no processo leva
cerca de 8 s e distorceria o tempo do LTN no primeiro tabuleiro.

1. **Solução idêntica?** Para cada tabuleiro, LTN e LBM chegaram ao *mesmo*
   tabuleiro final? Se não, quantas células diferem?

   Sim, em todos. Tabela da semente 0 (as sementes 1 e 2 deram o mesmo
   resultado: 0 células diferentes nos 90 pares):

   | Tabuleiro | Dificuldade | LTN resolveu | LBM resolveu | Células diferentes |
   |---|---|---|---|---|
   | 0 | fácil | sim | sim | 0 |
   | 1 | fácil | sim | sim | 0 |
   | 2 | fácil | sim | sim | 0 |
   | 3 | fácil | sim | sim | 0 |
   | 4 | fácil | sim | sim | 0 |
   | 5 | fácil | sim | sim | 0 |
   | 6 | fácil | sim | sim | 0 |
   | 7 | fácil | sim | sim | 0 |
   | 8 | fácil | sim | sim | 0 |
   | 9 | fácil | sim | sim | 0 |
   | 10 | médio | sim | sim | 0 |
   | 11 | médio | sim | sim | 0 |
   | 12 | médio | sim | sim | 0 |
   | 13 | médio | sim | sim | 0 |
   | 14 | médio | sim | sim | 0 |
   | 15 | médio | sim | sim | 0 |
   | 16 | médio | sim | sim | 0 |
   | 17 | médio | sim | sim | 0 |
   | 18 | médio | sim | sim | 0 |
   | 19 | médio | sim | sim | 0 |
   | 20 | difícil | sim | sim | 0 |
   | 21 | difícil | sim | sim | 0 |
   | 22 | difícil | sim | sim | 0 |
   | 23 | difícil | sim | sim | 0 |
   | 24 | difícil | sim | sim | 0 |
   | 25 | difícil | sim | sim | 0 |
   | 26 | difícil | sim | sim | 0 |
   | 27 | difícil | sim | sim | 0 |
   | 28 | difícil | sim | sim | 0 |
   | 29 | difícil | sim | sim | 0 |

   Como todo tabuleiro do benchmark tem solução única, quando os dois
   resolvem as soluções têm de ser iguais, e foi o que aconteceu: os dois
   chegaram exatamente à solução conferida por `solutions` de
   `sudoku/benchmark.py`. Diferenças só poderiam aparecer se pelo menos um
   deles errasse, e nenhum errou no benchmark.

2. **Qual chegou primeiro?** Em média, qual método convergiu em menos
   tempo? Isso muda com a dificuldade?

   O LBM, na média e em todas as dificuldades. Tempo em segundos, média
   das 3 sementes (mediana entre parênteses):

   | Dificuldade | LTN | LBM | LBM mais rápido no par |
   |---|---|---|---|
   | fácil | 0,175 (0,125) | 0,012 (0,007) | 30 de 30 |
   | médio | 0,286 (0,305) | 0,021 (0,013) | 30 de 30 |
   | difícil | 0,401 (0,427) | 0,212 (0,057) | 23 de 30 |
   | todas | 0,287 (0,304) | 0,082 (0,014) | 83 de 90 |

   Sim, muda com a dificuldade, e de forma diferente nos dois. O tempo do
   LTN cresce de modo regular (mais casas vazias, mais iterações até o
   argmax ficar consistente). O do LBM fica quase parado nos fáceis e
   médios e salta nos difíceis: nos 60 pares fáceis e médios o simulated
   annealing achou a solução na primeira rodada, enquanto em 10 dos 30
   pares difíceis a primeira rodada parou num mínimo local e o solver
   recomeçou (8 vezes com 2 rodadas, 2 com 3). As execuções com uma rodada
   levaram em média 0,02 s; as que precisaram recomeçar, 0,56 s. Por isso
   no difícil a média do LBM (0,212 s) fica bem acima da mediana
   (0,057 s), e o LTN ganhou em 7 dos 30 pares.

3. **Estabilidade:** rodando 3 vezes com sementes diferentes, as soluções
   do LTN variam? E as do LBM?

   As soluções não variam em nenhum dos dois: nos 30 tabuleiros, as 3
   sementes deram o mesmo tabuleiro final, e as violações residuais foram
   sempre 0 (variância 0 nos dois métodos). O que varia é o tempo:

   | Método | Variância média do tempo entre sementes | Maior variância |
   |---|---|---|
   | LTN | 0,0017 s² | 0,0091 s² |
   | LBM | 0,0182 s² | 0,1971 s² |

   O LBM é mais rápido, mas cerca de 10 vezes mais variável. No LTN, a
   semente só muda um ruído inicial pequeno nos logits (desvio 0,01), e o
   gradiente leva quase sempre pelo mesmo caminho. No LBM, a semente decide
   o estado inicial e todos os sorteios do simulated annealing, inclusive se
   a primeira rodada chega à energia 0 ou se é preciso recomeçar; é aí que
   aparecem as maiores diferenças de tempo, sempre em tabuleiros difíceis.

4. **Qualidade:** quando ambos resolvem, as soluções são igualmente
   válidas? Quando um falha, o outro também falha no mesmo tabuleiro?

   Matriz de concordância nos 90 pares (30 tabuleiros × 3 sementes):

   | | LBM resolve | LBM falha |
   |---|---|---|
   | **LTN resolve** | 90 | 0 |
   | **LTN falha** | 0 | 0 |

   Quando ambos resolvem, as soluções são igualmente válidas: 0 cláusulas
   violadas e o mesmo tabuleiro (pergunta 1). No benchmark nenhum dos dois
   falhou, então a segunda pergunta só pode ser respondida fora dele. Nos
   dois tabuleiros sem solução do `data/sample_boards.csv` (linhas 3 e 5),
   os dois falham sempre, e aí concordam. No tabuleiro vazio (10 sementes)
   eles discordam: o LTN falhou em 4 e o LBM em nenhuma. Ou seja, as falhas
   do LTN não são um subconjunto das do LBM nem o contrário; dependem do
   tipo de tabuleiro.

5. **Padrão de erro:** quando LTN falha, ele tende a violar quais regras
   (R1, R2, R3 ou R4)? E o LBM?

   Como os dois resolvem todo o benchmark, usamos os casos em que falham.
   Violações do tabuleiro final por regra (contadas com `rule_labels` de
   `sudoku/kb.py`), somadas nas execuções que falharam:

   | Caso | Método | Falhas | R1 | R2 | R3 | R4 | Total | Tempo médio |
   |---|---|---|---|---|---|---|---|---|
   | sem solução (linha 3), 3 sementes | LTN | 3 de 3 | 0 | 12 | 12 | 12 | 36 | 9,4 s |
   | sem solução (linha 3), 3 sementes | LBM | 3 de 3 | 1 | 7 | 7 | 7 | 22 | 1,3 s |
   | sem solução (linha 5), 3 sementes | LTN | 3 de 3 | 0 | 20 | 20 | 20 | 60 | 9,4 s |
   | sem solução (linha 5), 3 sementes | LBM | 3 de 3 | 0 | 2 | 10 | 2 | 14 | 1,3 s |
   | tabuleiro vazio, 10 sementes | LTN | 4 de 10 | 0 | 16 | 12 | 12 | 40 | 4,2 s |
   | tabuleiro vazio, 10 sementes | LBM | 0 de 10 | 0 | 0 | 0 | 0 | 0 | 0,08 s |

   O LTN nunca viola R1, e isso vem do próprio mecanismo: o tabuleiro sai do
   argmax de cada casa, que sempre escolhe exatamente um número. O erro dele
   aparece como números repetidos, e espalhado por igual entre linhas,
   colunas e blocos (12/12/12 e 20/20/20). Isso combina com o raciocínio por
   diferenciação: o LTN acha um meio-termo contínuo entre todas as regras ao
   mesmo tempo, e o argmax transforma esse meio-termo em várias repetições.

   O LBM erra menos (22 contra 36 e 14 contra 60) e às vezes concentra o erro
   numa regra só (linha 5: 10 das 14 violações em R3, colunas). Isso combina
   com o raciocínio por amostragem: a energia é λ vezes o número de cláusulas
   violadas, então o simulated annealing procura diretamente a configuração
   que quebra menos cláusulas, que é o objetivo do MaxSAT. Em troca, o LBM
   pode violar R1 (uma casa ficou sem número na linha 3), porque os 64 bits
   são independentes e nada além das cláusulas obriga cada casa a ter
   exatamente um valor. Na prática, as falhas do LBM apontam para menos
   cláusulas, o que dá ao laço de reparo do MaxSAT um ponto de partida mais
   localizado.

### 3.2 Discussão geral

6. **Quando LTN foi melhor? Por quê?** — por Livia Karolina Gomes Do Nascimento e João Pedro do Nascimento Seixas

     O LTN foi melhor em três situações (números das seções 2.1–2.3 e 3.1):

   - **Previsibilidade.** O tempo do LTN variou cerca de 10 vezes menos
     entre sementes (variância média de 0,0017 s², contra 0,0182 s² do
     LBM), e o esforço cresceu de forma regular com a dificuldade: 26, 48 e
     59 iterações em média nos tabuleiros fáceis, médios e difíceis. No LBM,
     os passos de simulated annealing saltaram de 349 para 7.911 (cerca de 23
     vezes) quando as pistas caíram de 8 para 4.
   - **Tabuleiros difíceis em que o LBM recomeçou.** O LTN foi mais rápido
     em 7 dos 30 pares difíceis, justamente quando a primeira rodada do
     simulated annealing parou num mínimo local e o LBM precisou recomeçar.
   - **Forma do erro.** Quando falha, o LTN nunca viola R1: o tabuleiro sai
     do argmax de cada casa, que sempre escolhe exatamente um número. O LBM,
     por trabalhar com 64 bits independentes, pode deixar uma casa vazia ou
     com dois números.

   O motivo é o próprio mecanismo. O gradiente atualiza as 64 variáveis ao
   mesmo tempo, na direção que mais aumenta a satisfação de todas as regras,
   e a semente só muda um ruído inicial pequeno (desvio 0,01) nos logits; por
   isso o caminho até a solução é quase sempre o mesmo. Além disso, o LTN
   mede continuamente o quanto cada regra está satisfeita (R1–R4 no trace),
   o que mostra o progresso mesmo antes de o tabuleiro ficar correto. Em
   velocidade, porém, o LBM foi melhor na maior parte do benchmark (pergunta 7).

7. **Quando LBM foi melhor? Por quê?** — por Antony Wesley Pimentel Oliveira

   O LBM foi melhor em três situações (números da seção 3.1):

   - **Velocidade no benchmark.** Foi mais rápido em 83 dos 90 pares: cerca
     de 15 vezes nos fáceis (0,012 s contra 0,175 s) e 14 nos médios
     (0,021 s contra 0,286 s). Nos difíceis a vantagem cai na média (0,212 s contra
     0,401 s), mas a mediana continua bem menor (0,057 s contra 0,427 s).
   - **Tabuleiro vazio.** Resolveu as 10 sementes, contra 6 do LTN, em
     0,08 s contra 4,2 s em média (e gera Sudokus diferentes, pergunta 10).
   - **Tabuleiros sem solução.** Terminou com menos cláusulas violadas
     (22 contra 36 e 14 contra 60, somando 3 sementes) e desistiu cerca de
     7 vezes mais rápido (1,3 s contra 9,4 s).

   O motivo principal é que o LBM trabalha direto no espaço discreto. A
   energia é λ vezes o número de cláusulas violadas, então energia 0 já é
   uma solução exata: não há relaxação fuzzy nem passo de extração por
   argmax, e o solver para no mesmo passo em que encontra a solução. Cada
   passo também é barato: inverter um bit só mexe nas 16 cláusulas de R1–R4
   em que aquela variável aparece, enquanto cada passo do LTN recalcula os
   quantificadores de todas as regras sobre o tensor inteiro. No tabuleiro
   vazio, as 288 soluções são simétricas entre si e o gradiente do LTN pode
   ficar dividido entre várias delas, parando num meio-termo; a aleatoriedade
   do simulated annealing escolhe uma e segue. E, quando não há solução,
   minimizar o número de cláusulas violadas é exatamente o objetivo do
   MaxSAT, por isso o melhor estado do LBM fica mais perto de um ótimo do
   MaxSAT do que o tabuleiro do LTN.

   O LBM não foi melhor em previsibilidade: o tempo dele varia cerca de 10
   vezes mais entre sementes, e nos tabuleiros difíceis o LTN ganhou em 7
   dos 30 pares, justamente quando a primeira rodada do simulated annealing
   parou num mínimo local e precisou recomeçar.

8. **Qual heurística do MaxSAT teve melhor desempenho? Por quê?** — por Kauã de Souza Viana

   Random e greedy empataram em número de reparos nos exemplos do professor (6 cada, contra 7 de degree). 
   Todas chegaram a uma grade válida na KB ativa. 
   Degree prioriza as casas presentes em mais cláusulas violadas; random sorteia casas envolvidas nas violações; greedy avalia o número de violações após zerar temporariamente cada candidata. 
   O laço restringe os resets às pistas ainda ativas.  
   A contagem de greedy é uma estimativa local, não uma prova de que a pista escolhida é a melhor após nova execução do solver. 
   O empate observado não demonstra superioridade geral nem permite concluir qual heurística é mais rápida durante o reparo.

9. **Qual dos dois métodos se beneficia mais do MaxSAT?** — por Kauã de Souza Viana

   Nos 30 tabuleiros do benchmark, nenhum dos dois métodos precisou de reparo. Nos dois exemplos impossíveis, ambos passaram de uma resposta inválida para uma grade válida na KB relaxada em todas as três heurísticas. 
   O LTN precisou de 13 reparos no total, contra 6 do LBM, indicando maior necessidade de intervenção do MaxSAT nesses casos. 
   O ganho em taxa de resolução da KB relaxada foi igual para ambos. O LBM precisou de menos relaxamentos, mas isso não demonstra que o LTN se beneficie mais em qualquer conjunto de tabuleiros.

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

    **LTN (parte do treino e da extração — João Pedro):** o laço de treino só
    sabe que chegou a uma solução porque, a cada 10 iterações, o tabuleiro
    extraído é conferido de forma discreta contra a KB; o grau de satisfação
    sozinho não basta (no caso 3 da seção 4, SatAgg de 0,88 ainda
    correspondia a 12 cláusulas violadas). Quando não há solução, ou quando o
    gradiente fica preso entre várias soluções simétricas, o LTN não tem como
    perceber: continua até o limite de 1500 iterações. Foi o que aconteceu
    nos tabuleiros sem solução (cerca de 9 s por execução, contra 1,3 s do
    LBM) e em 4 das 10 sementes do tabuleiro vazio. A extração por argmax
    também esconde a incerteza: ela sempre escolhe um número por casa, mesmo
    quando os graus de verdade estão quase empatados. Por fim, os parâmetros
    (taxa de aprendizado 0,05 e ruído inicial 0,01) foram ajustados no próprio
    benchmark: com ruído inicial de 0,1 ou mais, o treino cai em mínimos
    locais, então eles podem não ser os melhores para outros tabuleiros.

    A limitação da base e do benchmark está no fim da seção 2.0.


    **LBM (Antony):** o resultado depende de parâmetros que não vêm da
    lógica: λ, a temperatura inicial e final, o número de passos e de
    rodadas. Só a razão τ/λ importa: com a temperatura do template
    (τ de 5 a 0,05, λ = 10), mesmo com as pistas fixas, o LBM resolveu 20
    dos 30 tabuleiros, porque esfriava rápido demais e congelava num mínimo
    local; com τ de 10 a 0,5 passou a resolver os 30. A codificação também
    cria barreiras: cada casa é um grupo de 4 bits, e trocar o número de uma
    casa exige dois flips que passam por um estado com violações a mais. Por
    isso a paisagem de energia tem muitos mínimos locais, e os tabuleiros
    difíceis às vezes precisam de várias rodadas. Outra limitação está nas
    pistas. Tratadas só como cláusulas R5 (uma cláusula de peso λ cada), o
    LBM resolveu entre 4 e 16 dos 30 tabuleiros, conforme a temperatura
    testada, com o mesmo orçamento de passos. O simulated annealing achava
    um Sudoku válido que contradizia uma pista (energia λ) e ficava preso
    ali, já que voltar para a grade certa exigia quebrar muitas cláusulas de
    R1–R4. A solução foi fixar as pistas como evidência, amostrando
    p(x_livres | pistas), mas com isso o LBM sozinho não consegue relaxar
    uma pista errada; isso fica para o MaxSAT. Por fim, a busca é
    estocástica: não há garantia de encontrar a solução, o tempo varia entre
    sementes, e uma falha não prova que o tabuleiro é impossível (nos
    tabuleiros sem solução ele só esgota o orçamento de passos). Aqui a LBM
    também não aprende nada de dados: a energia vem só das cláusulas.

    **MaxSAT (Kauã):** o laço é inspirado em MaxSAT e não resolve exatamente um problema de otimização MaxSAT. 
    As regras R1–R4 permanecem obrigatórias e somente as pistas R5 podem ser relaxadas. A escolha depende das cláusulas violadas na proposta do solver e da heurística utilizada. Uma pista correta pode ser relaxada quando o solver não converge, e não há garantia de minimizar o número de pistas removidas. O processo também pode terminar sem solução ao atingir o limite de reparos ou quando não há pistas candidatas. Por isso, distinguimos `solved` (validade na KB ativa) de `original_solved` (validade na KB original). Uma falha do solver não prova que o tabuleiro seja impossível.

---

## 4. Trace de resolução — por Kauã de Souza Viana

Cada caso mostra: tabuleiro inicial; trace do LTN ou do LBM (satisfação ou
energia por iteração); trace do MaxSAT (violações e casas resetadas por
iteração); solução final e número total de reparos.

### Caso 1 — tabuleiro fácil do benchmark, resolvido pelo LTN

Primeira linha de `benchmark.csv`, semente 0, degree.

```
Inicial          Final
1 3 | 0 2        1 3 | 4 2
0 0 | 0 0        4 2 | 1 3
----+----        ----+----
3 0 | 0 4        3 1 | 2 4
0 4 | 3 1        2 4 | 3 1
```

| Iteração LTN | SatAgg | Violações |
|---|---|---|
| 10 | 0,751352 | 0 |

| Iteração MaxSAT | Violações | Casas resetadas |
|---|---|---|
| 0 | 0 | nenhuma |

O LTN encontrou uma grade válida já no primeiro registro do trace. O MaxSAT verificou a KB e encerrou sem relaxar pistas. Total: 0 reparos.

### Caso 2 — tabuleiro difícil do benchmark, resolvido pelo LBM

Linha 21 de `benchmark.csv` (índice 20), semente 0, degree.

```
Inicial          Final
0 0 | 0 0        4 1 | 3 2
0 0 | 4 0        2 3 | 4 1
----+----        ----+----
0 4 | 0 3        1 4 | 2 3
0 2 | 0 0        3 2 | 1 4
```

| Passo LBM | Energia | Violações |
|---|---|---|
| 0 | 310 | 31 |
| 200 | 120 | 12 |
| 400 | 80 | 8 |
| 600 | 80 | 8 |
| 800 | 140 | 14 |
| 1000 | 120 | 12 |
| 1134 | 0 | 0 |

| Iteração MaxSAT | Violações | Casas resetadas |
|---|---|---|
| 0 | 0 | nenhuma |

A energia não diminui monotonicamente durante o simulated annealing, mas chegou a zero no passo 1134. Total: 0 reparos.

### Caso 3 — tabuleiro impossível do professor (`sample_boards.csv`, índice 2, terceira linha), com MaxSAT

LTN, semente 0, degree. A enumeração independente das 288 grades válidas confirmou que nenhuma satisfaz todas as pistas.

```
Inicial          Final
0 0 | 0 1        1 2 | 4 3
3 0 | 0 0        3 4 | 1 2
----+----        ----+----
0 2 | 0 0        4 3 | 2 1
0 0 | 3 0        2 1 | 3 4
```

Trace resumido do LTN (registros selecionados):

| Iteração MaxSAT | Iteração LTN | SatAgg | Violações |
|---|---|---|---|
| 0 | 10 | 0,750007 | 31 |
| 0 | 160 | 0,879019 | 12 |
| 0 | 1500 | 0,883350 | 12 |
| 1 | 10 | 0,749918 | 21 |
| 1 | 160 | 0,909980 | 6 |
| 1 | 1500 | 0,916590 | 6 |
| 2 | 10 | 0,749824 | 12 |
| 2 | 40 | 0,758473 | 24 |
| 2 | 80 | 0,782372 | 6 |
| 2 | 100 | 0,847617 | 0 |

| Iteração MaxSAT | Violações na KB ativa | Casas resetadas |
|---|---|---|
| 0 | 12 | (1,4) |
| 1 | 6 | (3,2) |
| 2 | 0 | nenhuma |

O LTN atingiu o limite de 1500 iterações nas duas primeiras chamadas. O MaxSAT relaxou primeiro a pista (1,4), de valor 1, e depois a pista (3,2), de valor 2. Na terceira chamada, o LTN encontrou uma grade válida após 100 iterações. As duas pistas restantes foram preservadas. Total: 2 reparos, zero violações na KB ativa e duas pistas originais contrariadas (`original_solved=False`). Isso mostra que a verificação discreta é necessária: a satisfação fuzzy não é, por si só, uma garantia de validade.

---
## 5. Bônus: Sudoku 9×9 — por José Henrique da Cruz Costa

**O que foi feito.** A pasta `sudoku_9x9/` estende as três abordagens para o
Sudoku 9×9, sem alterar o código do 4×4. A KB usa a mesma codificação: 729
variáveis x[r,c,k] e regras R1–R4 do tipo "exatamente um" em 81 grupos de 9
variáveis. Cada grupo vira 1 cláusula "pelo menos um" e C(9,2) = 36 cláusulas
"no máximo um", então cada regra tem 81 × 37 = 2.997 cláusulas e R1–R4 somam
**11.988** (contra 448 no 4×4), mais uma unitária por pista (R5).

- **LTN:** usa as mesmas funções `compute_R1`–`compute_R4` e os mesmos
  operadores do 4×4 (importados de `sudoku/ltn_solver.py`), com os mesmos
  parâmetros (Adam com taxa 0,05, λ = 10, até 1500 iterações). Só mudam os
  domínios das variáveis (0..8) e a reorganização do tensor em blocos 3×3.
- **LBM:** mesma energia E(x) = λ Σ φᵢ(x), com pistas fixas, um bit invertido
  por passo e τ de 10 a 0,5. Muda só a forma de calcular a energia: como R1–R4
  são grupos "exatamente um", um grupo com s bits ligados viola [s = 0] +
  s(s−1)/2 cláusulas, que é exatamente a soma dos φᵢ das 37 cláusulas do
  grupo. Cada passo olha só os 4 grupos do bit invertido. Usamos 300.000
  passos por rodada (contra 20.000 no 4×4).
- **MaxSAT:** o mesmo laço, com as três heurísticas importadas do 4×4.

**Validação.** O autoteste (`python -m sudoku_9x9.kb`) confere as contagens e
usa o SAT solver para verificar um tabuleiro com solução única e outro sem
solução. Conferimos também a KB contra as implementações 9×9 de outras cinco
equipes da turma: nos nossos 7 tabuleiros, as cláusulas geradas são
**idênticas, uma a uma**. A energia por contagem da LBM foi comparada com a
contagem cláusula por cláusula em estados aleatórios, com o mesmo valor em
todos. As 26 soluções encontradas por LTN e LBM são exatamente a solução
única dada pelo SAT solver.

**Protocolo** (`python -m sudoku_9x9.experimentos`, cerca de 8 minutos). Sete
tabuleiros, cada um a partir de uma grade diferente (semente 2026): 2 fáceis
(60 pistas), 2 médios (45) e 2 difíceis (35), todos com solução única
conferida pelo SAT solver, e 1 sem solução (45 pistas, com um número repetido
numa linha). LTN e LBM rodaram com as sementes 0, 1 e 2. Os dados estão em
`data/benchmark_9x9.csv` e `data/resultados_9x9.csv`.

| Tabuleiros | LTN resolve | LTN: tempo / iterações | LBM resolve | LBM: tempo / passos |
|---|---|---|---|---|
| Fáceis (60 pistas) | 6/6 | 0,90 s / 70 | 6/6 | 0,11 s / 9.843 |
| Médios (45 pistas) | 6/6 | 1,58 s / 155 | 6/6 | 0,10 s / 96.814 |
| Difíceis (35 pistas) | 0/6 | 15,2 s / 1500 (limite) | 2/6 | 0,71 s |
| Sem solução | 0/3 | 15,5 s | 0/3 | 0,87 s |

**Resultados.** Nos fáceis e médios, os dois métodos resolveram todas as
execuções e chegaram sempre à mesma solução, como no 4×4. A diferença aparece
nos difíceis: o LTN atingiu o limite de 1500 iterações em todas as execuções,
e a LBM resolveu 2 de 6, deixando 4 violações em média nas demais. O padrão de
erro se repete: nas falhas, o LTN nunca violou R1 (R2 = 40, R3 = 30, R4 = 42
violações somadas), porque o argmax escolhe um número por casa; a LBM violou
menos cláusulas no total (R1 = 4, R2 = 16, R3 = 12, R4 = 10), mas às vezes
viola R1, porque os bits são independentes.

**MaxSAT.** No tabuleiro sem solução, a LBM chegou a uma grade válida na KB
relaxada com as três heurísticas: 1 reparo com *degree*, 2 com *random* e 1
com *greedy*. O LTN chegou com *degree* e *greedy* (4 reparos cada), mas não
com *random*, que esgotou os 10 reparos. Nos difíceis, o MaxSAT com LBM
"resolveu" um deles depois de 3 reparos, mas a grade não respeita as pistas
originais: o tabuleiro tinha solução, e o laço relaxou pistas **corretas**
porque o solver falhou. Isso mostra uma limitação do laço: ele não distingue
um tabuleiro inconsistente de um solver que não convergiu.

**Geração.** No 4×4, a LBM gerou 100 Sudokus válidos em 100 amostras a partir
do vazio. No 9×9, não gerou nenhum em 5 amostras (8 a 12 violações). Com 729
bits, o simulated annealing para em mínimos locais: trocar o número de uma
casa exige desligar um bit e ligar outro, passando por um estado com mais
violações.

**Conclusão.** A codificação lógica escala sem mudanças, de 448 para 11.988
cláusulas, e os três mecanismos funcionam com o mesmo código. Mas a
dificuldade não escala junto: o que no 4×4 era resolvido sempre, no 9×9 só é
resolvido com muitas pistas. A seção 6 mostra que a dedução simbólica resolve
esses mesmos tabuleiros difíceis sem nenhuma busca.

---

## 6. Bônus: estratégias de raciocínio — por José Henrique da Cruz Costa

O arquivo `sudoku/estrategias.py` acrescenta três estratégias que trabalham
direto nas cláusulas de R1–R5, para o 4×4 e o 9×9
(`python -m sudoku.estrategias`, cerca de 5 minutos; dados em
`data/resultados_estrategias.csv`).

**1. Propagação unitária (dedução, sem busca).** Se todos os literais de uma
cláusula, menos um, já são falsos, o último precisa ser verdadeiro. Repetindo
isso até nada mudar, a KB deduz casas sozinha, e cada dedução guarda a
cláusula que a justifica. No Sudoku, isso corresponde às estratégias que uma
pessoa usa: o *naked single* (a casa só tem um número possível, quando a
cláusula "pelo menos um" de R1 fica com um literal), o *hidden single* (um
número só cabe numa casa da linha, coluna ou bloco, pela cláusula "pelo menos
um" de R2, R3 ou R4) e a eliminação (uma cláusula "no máximo um" tira um
número de uma casa).

| Tabuleiros | Resultado da propagação | Conferência com o SAT solver |
|---|---|---|
| 30 do benchmark 4×4 | 30 resolvidos (média de 2,2 *naked* e 7,8 *hidden singles*) | 1 solução cada |
| Exemplos do professor (3ª e 5ª linhas) | contradição provada (cláusula de R4) | 0 soluções |
| Exemplo do professor (6ª linha) | indeterminado (12 casas sem decisão) | 2 soluções |
| 9×9 fáceis, médios e difíceis (6) | 6 resolvidos | 1 solução cada |
| 9×9 sem solução | contradição provada (cláusula de R2) | 0 soluções |
| 9×9 com o mínimo de pistas (3, com 24 a 26) | indeterminados (30 a 44 casas sem decisão) | 1 solução cada |

A propagação nunca errou: quando deduz tudo, a grade é a solução do SAT
solver; quando acha contradição, o tabuleiro de fato não tem solução; e
quando há mais de uma solução, ela para sem decidir, em vez de escolher uma.
Dois resultados chamam a atenção. Primeiro, ela resolve sozinha **todo o
benchmark 4×4** e os 9×9 difíceis em que o LTN falhou em todas as execuções,
em menos de 0,1 s. Segundo, ela **prova** que os tabuleiros do professor não
têm solução, coisa que LTN e LBM não conseguem: eles só param no limite de
iterações. Por outro lado, a propagação é incompleta: nos 9×9 com o mínimo de
pistas, ela para no meio, mesmo com solução única.

**2. MaxSAT exato (RC2, do PySAT).** R1–R4 são obrigatórias e cada pista é
uma cláusula relaxável de peso 1; o RC2 acha o menor número de pistas a
relaxar. Nos três tabuleiros sem solução (dois do professor e o 9×9), o
mínimo é **1 pista**. Com a LBM, as heurísticas atingiram esse mínimo em 8
dos 9 casos; a exceção foi a *random* no 9×9, que relaxou 2. Com o LTN, as
heurísticas relaxaram mais pistas que o necessário: 13 reparos nos dois
tabuleiros do professor, onde bastariam 6 (seção 2.4). Isso acontece porque
o LTN às vezes não converge mesmo depois que o tabuleiro já ficou
consistente, e o laço continua relaxando pistas corretas.

**3. Híbrido: propagação + LTN ou LBM.** A propagação deduz o que for
possível, as casas deduzidas viram pistas novas, e só o resto vai para o
solver. Testamos nos três 9×9 com o mínimo de pistas, em que a propagação
sozinha não basta (sementes 0, 1 e 2):

| Método | Resolvidos |
|---|---|
| LTN sozinho | 0/9 |
| Propagação + LTN | 0/9 |
| LBM sozinha | 0/9 |
| Propagação + LBM | 2/9 |

A propagação deduziu de 13 a 27 casas, o que ajudou a LBM em 2 casos, mas não
foi suficiente para os solvers fecharem a maioria dos tabuleiros.

**Validação com outras equipes.** Rodamos a propagação unitária da equipe 6
nos mesmos 46 tabuleiros: o status, o número de deduções e as casas não
decididas foram iguais aos nossos em todos. O oráculo MaxSAT exato da equipe 7
deu o mesmo mínimo (1 pista) e as mesmas casas relaxadas nos dois tabuleiros
sem solução do professor.

**O que isso mostra.** As três estratégias usam a mesma KB de formas
diferentes. O LTN e a LBM **aproximam** a solução (por gradiente e por
amostragem) e não sabem quando um problema é impossível. A dedução
simbólica é exata e explicável, mas incompleta. O MaxSAT exato dá a resposta
ótima, mas exige um solver completo. A combinação, deduzir primeiro e
aproximar o resto, é a ideia central da IA neuro-simbólica.

---
## 7. Referências consultadas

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
- ChatGPT (OpenAI), assistente de IA utilizado no apoio à implementação, aos testes e à redação da parte MaxSAT.
- Documentação oficial do PyTorch, NumPy e Pandas (protocolo experimental e agregação de métricas em `sudoku/experiments.py`).
- Gemini (Google), assistente de IA utilizado no apoio à implementação de `sudoku/experiments.py`, execução experimental e documentação (`README.md` e seções 2.1–2.3).
