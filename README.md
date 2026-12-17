# ppgep-pep309-rastrigin-pso


## Conteúdo do repositório
- `rastrigin_pso.ipynb`: Notebook Jupyter autocontido, com todo o código do projeto (biblioteca, experimento final e busca em grade opcional). Já contém as saídas e os gráficos da última execução.
- `run.py`: Ponto de entrada multiplataforma (Windows, macOS, Linux).
- `src/tune.py`: Script de ajuste de parâmetros do PSO. O script realiza uma busca em grade (*grid search*) piloto para descobrir $N_p$, $w$, $c_1$, $c_2$ e $v_{max}$ de cada caso de teste.
- `src/experiment.py`: Experimento final. Roda 30 vezes cada caso de teste (C1, C2), calcula as estatísticas descritivas, o teste T pareado e a comparação com o Algoritmo Genético e a Evolução Diferencial, e grava os resultados em `results/` (`runs.csv`, `individuals.csv`, `summary.json`, `convergence.png`, `boxplot.png` e `boxplot_vs_previous.png`).
- `src/pso.py`: Biblioteca do PSO (*Particle Swarm Optimization*). Contém a função de Rastrigin, as topologias de vizinhança, os casos de teste (C1, C2) e a execução do PSO.
- `data/ga_runs.csv` e `data/de_runs.csv`: Resultados das 30 execuções do Algoritmo Genético e da Evolução Diferencial das atividades anteriores (os `runs.csv` de lá), usados na comparação.


## Como executar?

**Opção mais simples:** abra `rastrigin_pso.ipynb` (Jupyter ou VS Code) e execute todas as células (*Run All*) a partir da raiz do repositório. O notebook reproduz o experimento final e regenera os arquivos em `results/` (requer `numpy`, `scipy`, `matplotlib` e `jupyter`). Os passos abaixo são a alternativa via linha de comando.

1. (Opcional) No terminal, execute `python run.py setup` para criar o ambiente virtual (`.venv`) e instalar as dependências de `requirements.txt`.

2. (Opcional) No terminal, execute `python run.py tune` para realizar a *grid search* piloto (cerca de 15 minutos em 8 núcleos), gerando `results/tuning.csv` com todas as configurações testadas. Para serem utilizados, os parâmetros encontrados devem ser manualmente adicionados a `pso.py` (em `default_cases()`). **IMPORTANTE:** O script `pso.py` já possui os melhores parâmetros de uma rodagem passada.

3. No terminal, execute `python run.py experiment` para rodar o experimento final (30 execuções por caso de teste, com a ordem aleatorizada), gerando em `results/` os arquivos `runs.csv`, `individuals.csv`, `summary.json`, `convergence.png`, `boxplot.png` e `boxplot_vs_previous.png`. Use `--runs` e `--seed` para alterar o número de execuções e a semente (padrão: 30 e 2026).


## Estratégia de implementação

Entre as meta-heurísticas permitidas no enunciado [1], foi escolhido o PSO [2, 3]. Cada partícula $i$ tem uma posição $x_i$ (a solução), uma velocidade $v_i$ e a memória da melhor posição que já visitou ($p_i$). A cada geração:

$$v_i \leftarrow w \cdot v_i + c_1 \cdot r_1 \odot (p_i - x_i) + c_2 \cdot r_2 \odot (l_i - x_i)$$

$$x_i \leftarrow x_i + v_i$$

em que $w$ é o peso de inércia [4], $c_1$ e $c_2$ são os coeficientes cognitivo e social, $r_1$ e $r_2$ são vetores uniformes em $[0, 1)$ (sorteados por partícula e por dimensão) e $l_i$ é a melhor memória da vizinhança da partícula $i$.

Os três termos correspondem aos fatores de inércia, memória (termo cognitivo) e cooperação (termo social) das notas de aula [2], em que $c_1$ e $c_2$ são chamados de $\varphi_1$ e $\varphi_2$. A limitação da velocidade por $v_{max}$ também segue o algoritmo clássico apresentado nelas; o peso de inércia $w$ é uma variação posterior [4] (o algoritmo clássico equivale a $w = 1$, valor que não foi testado).


## Casos de teste

Características comuns aos dois casos:
- Representação real, com $n = 100$ variáveis em $[-5,12; 5,12]$.
- Inicialização aleatória uniforme das posições no domínio e das velocidades em $[-v_{max}; v_{max}]$.
- Critério de parada: 300 gerações.
- Cada componente da velocidade é limitado a $[-v_{max}; v_{max}]$, com $v_{max}$ definido como uma fração da amplitude do domínio ($10,24$).
- Se a partícula sai do domínio, a posição é limitada a $[-5,12; 5,12]$ e a velocidade na dimensão violada é zerada.
- Atualização síncrona: todo o enxame se move antes de as memórias serem atualizadas.
- Peso de inércia com decaimento linear de $w_{ini}$ a $w_{fim}$ (constante quando os dois são iguais).

Os casos diferem na topologia de vizinhança e nos parâmetros ajustados para cada uma:

### C1: PSO global (*gbest*)
$l_i$ é a melhor memória de **todo o enxame**.
- Tamanho do enxame ($N_p$) $= 800$
- Inércia ($w$) $= 0,729$ (constante)
- Coeficientes $c_1 = c_2 = 1,49445$
- $v_{max} = 0,005 \times 10,24 \approx 0,051$

### C2: PSO em anel (*lbest*)
$l_i$ é a melhor memória entre as partículas $i-1$, $i$ e $i+1$, com os índices dispostos em um anel [5].
- Tamanho do enxame ($N_p$) $= 400$
- Inércia ($w$) decaindo de $0,9$ a $0,2$
- Coeficientes $c_1 = 1,5$ e $c_2 = 2,5$
- $v_{max} = 0,02 \times 10,24 \approx 0,205$


## Escolha dos parâmetros

Os parâmetros foram escolhidos por uma busca em grade piloto, com `python run.py tune`. As duas topologias, que são os tipos de vizinhança vistos em aula (*GBest* e *LBest*) [2], foram fixadas antes da busca. A *gbest* é a forma mais difundida do PSO e serve de referência. A *lbest* em anel espalha a informação mais devagar pelo enxame, o que a literatura associa a uma convergência menos prematura em funções multimodais [5]. O objetivo é verificar se isso ajuda na Rastrigin com o limite de 300 gerações.

- Cada configuração foi executada 10 vezes, e o critério de comparação é a **média do custo final**.
- As sementes do ajuste (a partir de $1.000.000$) são diferentes das do experimento final.
- Os dois casos usaram a mesma grade: 384 configurações cada.

| Parâmetro | Valores (C1 e C2) |
|-----------|-------------------|
| $N_p$ | 200, 400, 800 |
| $w_{ini} \rightarrow w_{fim}$ | 0,9→0,4; 0,9→0,2; 0,7→0,4; 0,729 constante |
| $(c_1; c_2)$ | (1,49445; 1,49445), (2; 2), (2,5; 1,5), (1,5; 2,5) |
| $v_{max}$ (fração do domínio) | 0,002; 0,005; 0,01; 0,02; 0,05; 0,1; 0,2; 0,5 |

Três melhores configurações de cada caso (média ± desvio padrão do custo final em 10 execuções):

| Caso | $N_p$ | $w$ | $c_1$ | $c_2$ | $v_{max}$ | Custo final |
|------|-----:|-----|-----:|-----:|-----:|------------:|
| C1 | 800 | 0,729 | 1,49445 | 1,49445 | 0,005 | **49,8 ± 9,4** |
| C1 | 800 | 0,9→0,2 | 1,49445 | 1,49445 | 0,01 | 50,5 ± 10,6 |
| C1 | 800 | 0,9→0,4 | 2 | 2 | 0,005 | 51,0 ± 10,1 |
| C2 | 400 | 0,9→0,2 | 1,5 | 2,5 | 0,02 | **192,2 ± 21,5** |
| C2 | 800 | 0,9→0,2 | 1,5 | 2,5 | 0,02 | 197,3 ± 14,2 |
| C2 | 800 | 0,7→0,4 | 1,5 | 2,5 | 0,01 | 199,0 ± 18,2 |

Observações:
- **$v_{max}$** foi o parâmetro mais influente. Melhor média de cada valor da grade:

| $v_{max}$ | 0,002 | 0,005 | 0,01 | 0,02 | 0,05 | 0,1 | 0,2 | 0,5 |
|-----------|------:|------:|-----:|-----:|-----:|----:|----:|----:|
| C1 | 562,3 | **49,8** | 50,5 | 54,5 | 77,8 | 149,6 | 240,3 | 366,1 |
| C2 | 875,6 | 344,1 | 199,0 | **192,2** | 260,7 | 301,0 | 399,2 | 545,8 |

- **C1:** $0,729$ com $c_1 = c_2 = 1,49445$, uma combinação conhecida da literatura [6], teve a melhor média, mas as três primeiras configurações são praticamente indistinguíveis com 10 execuções.
- **C2:** o termo social maior ($c_2 = 2,5$) e a inércia final baixa ($0,2$) foram os melhores.
- Os valores escolhidos estão em `default_cases()`, em `src/pso.py`.


## Resultados

Resultados de `python run.py experiment` (30 execuções independentes por caso de teste, semente mestra $2026$, 300 gerações, $n = 100$ variáveis). O valor ótimo da função de Rastrigin é $0$, portanto **quanto menor o custo final, melhor**. Os dados completos estão em `results/`.

### Melhor e pior indivíduos, média e desvio padrão

Estatísticas do custo final (melhor posição de cada execução) nas 30 execuções:

| Caso | Melhor | Pior | Média | Desvio padrão |
|------|-------:|-----:|------:|--------------:|
| C1: PSO global (*gbest*) | 28,56 | 72,82 | 51,48 | 10,20 |
| C2: PSO em anel (*lbest*) | 157,28 | 245,04 | 201,16 | 20,68 |

- **Melhor** e **pior** são o menor e o maior custo final entre as 30 execuções.
- O desvio padrão é amostral ($ddof = 1$).
- Os **vetores** do melhor e do pior indivíduos de cada caso (as 100 variáveis, em precisão total) estão em `results/individuals.csv`, com uma linha por caso e tipo (`best`/`worst`), a execução de origem e o custo. O custo gravado é recalculado a partir do vetor, e pode ser conferido na Equação de Rastrigin:

$$f(x) = 10n + \sum_{i=1}^{n} \left[x_i^2 - 10\cos(2\pi x_i)\right]$$

### Tempo médio de execução

| Caso | Tempo médio por execução |
|------|-------------------------:|
| C1 | 0,686 s |
| C2 | 0,271 s |

### Convergência e distribuição dos resultados

![Convergência](results/convergence.png)

![Boxplot dos resultados finais](results/boxplot.png)

### Teste T pareado (C1 contra C2)

Hipóteses: $H_0: C_1 = C_2$ contra $H_1: C_1 \neq C_2$, com nível de significância $\alpha = 0,05$. O pareamento é feito pela execução: a execução $i$ de C1 e a execução $i$ de C2 usam a mesma semente de posições iniciais (os enxames têm tamanhos diferentes, pois $N_p$ difere), com fluxos aleatórios de evolução independentes.

| Estatística | Valor |
|-------------|------:|
| Diferença média ($C_1 - C_2$) | $-149,67$ |
| Estatística $t$ | $-32,26$ |
| Graus de liberdade | 29 |
| ***p-value*** | $2,83 \times 10^{-24}$ |

O teste de Shapiro-Wilk não rejeitou a normalidade das diferenças ($p \approx 0,31$), e o teste de Wilcoxon pareado leva à mesma conclusão ($p \approx 1,9 \times 10^{-9}$).

### Comparação com as atividades anteriores (AG e DE)

O melhor caso do PSO (menor média) é o C1. Ele foi comparado com o melhor caso do AG (C2: *crossover* aritmético + mutação não uniforme) e com o melhor caso, em média, do DE (C1: DE/rand/1/bin). Como as execuções de algoritmos diferentes não formam pares naturais, foi usado o teste T para amostras independentes (Welch). $H_0$: médias iguais; $H_1$: médias diferentes.

| Algoritmo | Melhor | Pior | Média | Desvio padrão | Tempo médio | Avaliações por execução |
|-----------|-------:|-----:|------:|--------------:|------------:|------------------------:|
| AG (C2) | 0,002381 | 0,010424 | 0,005181 | 0,001901 | 1,025 s | 800 × 301 |
| **PSO (C1)** | 28,56 | 72,82 | 51,48 | 10,20 | 0,686 s | 800 × 301 |
| DE (C1) | 128,79 | 231,37 | 168,89 | 25,03 | 0,273 s | 200 × 301 |

| Comparação | $t$ (Welch) | ***p-value*** | *p-value* (Mann-Whitney) | *p-value* (T pareado, conferência) |
|------------|------------:|--------------:|-------------------------:|-----------------------------------:|
| PSO × AG | $27,63$ | $2,21 \times 10^{-22}$ | $3,02 \times 10^{-11}$ | $2,21 \times 10^{-22}$ |
| PSO × DE | $-23,79$ | $1,41 \times 10^{-24}$ | $3,02 \times 10^{-11}$ | $1,34 \times 10^{-20}$ |

O teste T pareado, que emparelha as execuções pela ordem (as três atividades usaram as mesmas sementes), é apresentado apenas como conferência e leva às mesmas conclusões.

![PSO contra DE e AG](results/boxplot_vs_previous.png)


## Problemas durante o desenvolvimento

- **Velocidade máxima:** a primeira grade testava $v_{max}$ entre $0,05$ e $0,5$ do domínio, e o melhor valor ficou na borda ($0,05$) nos dois casos (melhores médias de $77,8$ em C1 e $260,7$ em C2). A grade foi ampliada com $0,01$ e $0,02$; o C1 continuou melhorando até a nova borda. Só na terceira rodada, com $0,002$ e $0,005$, os dois casos passaram a ter o ótimo no interior da grade. O `results/tuning.csv` contém a grade final, que inclui os valores das rodadas anteriores.
- **Faixa estreita de $v_{max}$ no C1:** de $0,005$ para $0,002$ a melhor média salta de $49,8$ para $562,3$. Uma explicação provável é que, com $v_{max} \approx 0,02$ por geração, as partículas não conseguem percorrer distância suficiente em 300 gerações. Essa hipótese não foi testada isoladamente.


## Considerações e conclusões

- **C1 contra C2:** o *p-value* ($2,83 \times 10^{-24}$) é muito menor que $0,05$, então **rejeita-se $H_0$**: os casos são estatisticamente diferentes, a favor da topologia global. O pior resultado do C1 ($72,82$) é melhor que o melhor do C2 ($157,28$).
- **Comportamento ao longo das gerações:** o C2 é melhor no início. O C1 acelera por volta da geração 130, ultrapassa o C2 perto da geração 140 e estabiliza depois da geração 250 (média de $53,6$ na geração 250 e $51,5$ na 300). O C2 ainda decresce na geração 300 (de $238,2$ na 250 para $201,2$), ou seja, não convergiu dentro do limite do enunciado.
- **Onde o PSO para:** os melhores indivíduos têm variáveis presas em mínimos locais vizinhos do ótimo. No melhor indivíduo do C1, 28 das 100 variáveis estão próximas de $\pm 1$ em vez de $0$, e cada uma contribui com cerca de $1$ no custo ($28,56$). No pior, são 63 variáveis fora da bacia central.
- **PSO contra DE:** o *p-value* ($1,41 \times 10^{-24}$) é menor que $0,05$, então **rejeita-se $H_0$**: há diferença estatisticamente significativa, a favor do PSO. O pior resultado do PSO C1 ($72,82$) é melhor que o melhor do DE nos dois casos dele ($122,78$). O DE comparado usou 4 vezes menos avaliações, mas o PSO C1 com $N_p = 200$ já alcançava média de $57,6$ no piloto, contra $165,2$ do DE no piloto.
- **PSO contra AG:** o *p-value* ($2,21 \times 10^{-22}$) também é menor que $0,05$, então **rejeita-se $H_0$**: há diferença estatisticamente significativa, a favor do AG, com o mesmo número de avaliações. O melhor resultado do PSO ($28,56$) é muito pior que o pior do AG ($0,0104$).
- **Ordem das três atividades**, nas configurações testadas: AG, PSO e DE.
- **Tempo:** o C1 levou cerca de 2,5 vezes mais tempo por execução que o C2 ($0,686$ s contra $0,271$ s), com um enxame 2 vezes maior.


## Limitações

- O melhor $N_p$ do C1 ficou na borda da grade ($800$). Valores maiores não foram testados, para manter o limite usado no AG e no DE.
- Os parâmetros foram ajustados com 10 execuções por configuração. Com esse número, configurações próximas não são distinguíveis.
- O esforço de ajuste não foi igual entre as atividades: o PSO teve 384 configurações por caso, contra 90 no DE e 144 (C1) e 36 (C2) no AG. A comparação vale para estas implementações e ajustes, não para os algoritmos em geral.
- Não foram testadas outras variantes (fator de constrição explícito, topologia de von Neumann, PSO adaptativo, reinicialização), nem mais de 300 gerações, que é o critério fixado no enunciado.
- Os tempos do AG e do DE foram medidos nas atividades anteriores, não na mesma sessão dos tempos do PSO.
- Todos os números dependem da semente mestra $2026$ e de 30 execuções.


## Referências

1. F. B. Oliveira. *PEP309 – Computação Evolucionária: Atividade Prática 3*. PPGEP/UFOP, 2026/2. Em `docs/`.
2. F. B. Oliveira. *PEP309 – Evolutionary Computation: Particle Swarm Optimization (notas de aula 07)*. PPGEP/UFOP, 2026/2. Em `docs/`.
3. J. Kennedy, R. Eberhart. *Particle swarm optimization*. Proceedings of the IEEE International Conference on Neural Networks, 1995.
4. Y. Shi, R. Eberhart. *A modified particle swarm optimizer*. Proceedings of the IEEE International Conference on Evolutionary Computation, 1998.
5. J. Kennedy, R. Mendes. *Population structure and particle swarm performance*. Proceedings of the IEEE Congress on Evolutionary Computation, 2002.
6. R. C. Eberhart, Y. Shi. *Comparing inertia weights and constriction factors in particle swarm optimization*. Proceedings of the IEEE Congress on Evolutionary Computation, 2000.
