#!/bin/sh
''''exec "$(d=$(dirname "$0"); [ -x "$d/../.venv/bin/python" ] && echo "$d/../.venv/bin/python" || echo python3)" "$0" "$@" # '''
"""Busca em grade (grid search) piloto utilizada para escolher Np, w, c1, c2 e v_max em cada caso de teste.

Usa sementes disjuntas das do experimento final (experiment.py) e a mesma
grade para os dois casos, de modo que nenhum seja favorecido.
Grava results/tuning.csv e imprime as 5 melhores configurações de cada caso.
"""

# -------------------------------------------------------------------- #
# Importações
# -------------------------------------------------------------------- #
import csv
import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

import pso


# -------------------------------------------------------------------- #
# Constantes da Busca
# -------------------------------------------------------------------- #
PILOT_RUNS = 10             # Execuções piloto por configuração
PILOT_SEED_BASE = 1_000_000 # O experimento final usa outra faixa de sementes

# Grade comum aos dois casos (a topologia é fixa em cada caso e vem de
# default_cases)
POP_SIZES = [200, 400, 800]
# Inércia (w na primeira geração, w na última)
INERTIAS = [(0.9, 0.4), (0.9, 0.2), (0.7, 0.4), (0.729, 0.729)]
# Coeficientes (cognitivo c1, social c2)
COEFFS = [(1.49445, 1.49445), (2.0, 2.0), (2.5, 1.5), (1.5, 2.5)]
V_MAX_FRACS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]


# -------------------------------------------------------------------- #
# Avaliação de uma Configuração
# -------------------------------------------------------------------- #
def evaluate(
    args: tuple[str, pso.Config]
) -> tuple[str, pso.Config, float, float]:
    """Executa PILOT_RUNS vezes o PSO com uma configuração e resume o
     custo final obtido.

    Args:
        args (tuple[str, pso.Config]): Chave do caso ("C1" ou "C2") e
         configuração a ser avaliada (uma tupla única, para ser usada
         com ProcessPoolExecutor.map).

    Returns:
        tuple[str, pso.Config, float, float]: Chave do caso, configuração
         avaliada, média e desvio padrão amostral (ddof=1) dos custos
         finais.
    """
    key, cfg = args
    finals = []

    for i in range(PILOT_RUNS):
        # A mesma semente define a população inicial e o gerador do PSO
        seed = PILOT_SEED_BASE + i
        pop = pso.init_population(cfg.pop_size, seed)
        rng = np.random.default_rng([seed, 1])

        # run_pso retorna (melhor posição, custo, histórico)
        finals.append(pso.run_pso(cfg, rng, pop)[1])

    return key, cfg, float(np.mean(finals)), float(np.std(finals, ddof=1))


# -------------------------------------------------------------------- #
# Busca em Grade
# -------------------------------------------------------------------- #
def main() -> None:
    """Monta a grade de cada caso, avalia todas as configurações em
     paralelo, grava results/tuning.csv e imprime as 5 melhores
     configurações de cada caso.
    """
    # Monta a lista de trabalhos (caso, configuração)
    jobs = []

    for key, base in pso.default_cases().items():
        for np_, (w0, w1), (c1, c2), vf in itertools.product(
                POP_SIZES, INERTIAS, COEFFS, V_MAX_FRACS):
            jobs.append((key, replace(base, pop_size=np_, w_start=w0,
                                      w_end=w1, c1=c1, c2=c2,
                                      v_max_frac=vf)))

    # Avalia as configurações em paralelo (um processo por núcleo)
    with ProcessPoolExecutor() as ex:
        results = list(ex.map(evaluate, jobs, chunksize=4))

    # Grava todos os resultados em results/tuning.csv
    out = Path("results")
    out.mkdir(exist_ok=True)

    with open(out / "tuning.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "topology", "pop_size", "w_start", "w_end",
                    "c1", "c2", "v_max_frac", "mean_final", "std_final"])

        for key, cfg, mean, std in results:
            w.writerow([key, cfg.topology, cfg.pop_size, cfg.w_start,
                        cfg.w_end, cfg.c1, cfg.c2, cfg.v_max_frac,
                        f"{mean:.4f}", f"{std:.4f}"])

    # Imprime as 5 melhores configurações de cada caso (menor custo médio)
    for key in pso.default_cases():
        subset = sorted((r for r in results if r[0] == key),
                        key=lambda r: r[2])

        print(f"\n{key}: 5 melhores de {len(subset)} configurações "
              f"(custo final médio em {PILOT_RUNS} execuções)")

        for _, cfg, mean, std in subset[:5]:
            print(f"  Np={cfg.pop_size} w={cfg.w_start}->{cfg.w_end} "
                  f"c1={cfg.c1} c2={cfg.c2} vmax={cfg.v_max_frac} "
                  f"-> {mean:.3f} +- {std:.3f}")


if __name__ == "__main__":
    main()
