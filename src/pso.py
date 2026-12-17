"""Otimização por Enxame de Partículas (PSO) para a Função de Rastrigin.

Comum a todos os casos de teste:
    * representação real
    * inicialização aleatória uniforme das posições em [-5,12; 5,12]^n e
      das velocidades em [-v_max; v_max]^n
    * peso de inércia (constante ou com decaimento linear)
    * limitação da velocidade (v_max) e das posições
    * atualização síncrona do enxame
    * parada após um número fixo de gerações

Os casos de teste diferem na topologia de vizinhança (global ou anel) e
nos parâmetros Np, w, c1, c2 e v_max (ver default_cases).
"""

# -------------------------------------------------------------------- #
# Importações
# -------------------------------------------------------------------- #
from dataclasses import dataclass

import numpy as np


# -------------------------------------------------------------------- #
# Constantes do Problema
# -------------------------------------------------------------------- #
A = 10.0                # Amplitude da função de Rastrigin (constante)
LB = -5.12              # Limite inferior (Lower Bound)
UB = 5.12               # Limite superior (Upper Bound)
N_VARS = 100            # Número de variáveis
N_GENERATIONS = 300     # Número de gerações

# Topologias de vizinhança implementadas
TOPOLOGIES = ("global", "ring")


# -------------------------------------------------------------------- #
# Gerador de População Inicial
# -------------------------------------------------------------------- #
def init_population(pop_size: int, seed: int) -> np.ndarray:
    """Gera as posições iniciais (matriz) das partículas, uniformemente
     distribuídas no espaço de busca definido pelos limites LB e UB.

    Args:
        pop_size (int): Tamanho do enxame (Np).
        seed (int): Semente do gerador de números aleatórios (permite
         reproduzibilidade).

    Returns:
        np.ndarray: Matriz de posições iniciais, no formato
         (pop_size, n_vars).
    """
    return np.random.default_rng(seed).uniform(LB, UB, (pop_size, N_VARS))


# -------------------------------------------------------------------- #
# Cálculo de Custos via Função de Rastrigin
# -------------------------------------------------------------------- #
def rastrigin(
    pop: np.ndarray
) -> np.ndarray:
    """Calcula um vetor de custos via função de Rastrigin a partir de
     uma matriz de população (ou vetor de indivíduo).

    Args:
        pop (np.ndarray): Matriz de população, no formato
         (n_individuos,n_vars) ou (n_vars,).

    Returns:
        np.ndarray: Vetor de custos (valores da função de Rastrigin), no
         formato (n_individuos,) ou (1,).
    """
    # Garante que pop seja vista como bidimensional
    pop = np.atleast_2d(pop)

    # Número de variáveis (colunas)
    n = pop.shape[1]

    # Retorna um vetor de custos (valores da função de Rastrigin)
    return A * n + np.sum(pop**2 - A * np.cos(2.0 * np.pi * pop), axis=1)


# -------------------------------------------------------------------- #
# Topologia de Vizinhança
# -------------------------------------------------------------------- #
def social_best(
    pbest: np.ndarray,
    pbest_costs: np.ndarray,
    topology: str
) -> np.ndarray:
    """Retorna, para cada partícula, a posição que a atrai no termo
     social: a melhor memória (pbest) da sua vizinhança.

    Args:
        pbest (np.ndarray): Melhores posições já visitadas por cada
         partícula, no formato (Np, n_vars).
        pbest_costs (np.ndarray): Custos de pbest, no formato (Np,).
        topology (str): "global" (a vizinhança é o enxame todo, gbest)
         ou "ring" (a própria partícula e uma vizinha de cada lado em um
         anel de índices, lbest).

    Returns:
        np.ndarray: No formato (n_vars,) para a topologia global (a mesma
         posição para todas) ou (Np, n_vars) para a topologia em anel.
    """
    if topology == "global":
        return pbest[pbest_costs.argmin()]

    if topology == "ring":
        n = len(pbest)

        # Índices da vizinhança de cada partícula: anterior, a própria e
        # posterior (o anel se fecha pelo módulo)
        idx = (np.arange(n)[:, None] + np.array([-1, 0, 1])) % n

        # Melhor vizinha de cada partícula
        best = idx[np.arange(n), pbest_costs[idx].argmin(axis=1)]
        return pbest[best]

    raise ValueError(f"Topologia desconhecida: {topology}")


# -------------------------------------------------------------------- #
# Definição de Parâmetros e Casos de Teste
# -------------------------------------------------------------------- #
@dataclass
class Config:
    """Classe de configuração de um caso de teste do PSO.

    Attributes:
        name (str): Nome do caso de teste.
        topology (str): Topologia de vizinhança (item de TOPOLOGIES).
        pop_size (int): Tamanho do enxame (Np).
        w_start (float): Peso de inércia na primeira geração.
        w_end (float): Peso de inércia na última geração (igual a
         w_start para inércia constante).
        c1 (float): Coeficiente cognitivo (atração para o pbest).
        c2 (float): Coeficiente social (atração para o melhor da
         vizinhança).
        v_max_frac (float): Velocidade máxima como fração da amplitude
         do domínio (UB - LB).
    """
    name: str
    topology: str
    pop_size: int = 100
    w_start: float = 0.9
    w_end: float = 0.4
    c1: float = 2.0
    c2: float = 2.0
    v_max_frac: float = 0.2


def default_cases() -> dict[str, Config]:
    """
    Define os casos de teste padrão (C1 e C2) com as topologias e
     parâmetros escolhidos na busca em grade piloto de tune.py.

    Args:
        None

    Returns:
        dict[str, Config]: Dicionário de casos de teste.
    """
    return {
        "C1": Config("C1: PSO global (gbest)", "global",
                     pop_size=800, w_start=0.729, w_end=0.729,
                     c1=1.49445, c2=1.49445, v_max_frac=0.005),
        "C2": Config("C2: PSO em anel (lbest)", "ring",
                     pop_size=400, w_start=0.9, w_end=0.2,
                     c1=1.5, c2=2.5, v_max_frac=0.02),
    }


# -------------------------------------------------------------------- #
# Execução do PSO
# -------------------------------------------------------------------- #
def run_pso(
    cfg: Config,
    rng: np.random.Generator,
    pop: np.ndarray,
    n_generations: int = N_GENERATIONS
) -> tuple[np.ndarray, float, np.ndarray]:
    """Executa o PSO para um caso de teste específico.

    Args:
        cfg (Config): Configuração do caso de teste.
        rng (np.random.Generator): Gerador de números aleatórios.
        pop (np.ndarray): Posições iniciais, no formato
         (pop_size, n_vars).
        n_generations (int): Número de gerações a serem executadas.

    Returns:
        tuple[np.ndarray, float, np.ndarray]: Tupla contendo a melhor
         posição encontrada, seu custo e o histórico de custos mínimos
         por geração, no formato (n_generations + 1,).
    """
    # Cria cópia das posições iniciais para não alterá-las fora da função
    x = pop.copy()

    # Velocidade máxima e velocidades iniciais aleatórias
    v_max = cfg.v_max_frac * (UB - LB)
    v = rng.uniform(-v_max, v_max, x.shape)

    # Memória inicial de cada partícula: a própria posição inicial
    pbest = x.copy()
    pbest_costs = rastrigin(x)

    # Peso de inércia de cada geração (decaimento linear)
    inertia = np.linspace(cfg.w_start, cfg.w_end, n_generations)

    # Histórico de custos mínimos por geração (inclui a geração 0)
    history = np.empty(n_generations + 1)
    history[0] = pbest_costs.min()

    for gen in range(1, n_generations + 1):

        # Atrator social de cada partícula, segundo a topologia
        lbest = social_best(pbest, pbest_costs, cfg.topology)

        # Números aleatórios sorteados por partícula e por dimensão
        r1 = rng.random(x.shape)
        r2 = rng.random(x.shape)

        # Atualização da velocidade: inércia + cognitivo + social
        v = (inertia[gen - 1] * v
             + cfg.c1 * r1 * (pbest - x)
             + cfg.c2 * r2 * (lbest - x))
        v = np.clip(v, -v_max, v_max)

        # Atualização da posição
        x = x + v

        # Partículas que saem do domínio param na borda: a posição é
        # limitada a [LB, UB] e a velocidade na dimensão violada é zerada
        outside = (x < LB) | (x > UB)
        x = np.clip(x, LB, UB)
        v[outside] = 0.0

        # Atualização das memórias (pbest)
        costs = rastrigin(x)
        better = costs <= pbest_costs
        pbest[better] = x[better]
        pbest_costs[better] = costs[better]

        history[gen] = pbest_costs.min()

    # Seleciona a melhor memória do enxame
    best = pbest_costs.argmin()

    # Retorna a melhor posição, seu custo, e o histórico de mínimos
    return pbest[best], pbest_costs[best], history
