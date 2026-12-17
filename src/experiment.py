#!/bin/sh
''''exec "$(d=$(dirname "$0"); [ -x "$d/../.venv/bin/python" ] && echo "$d/../.venv/bin/python" || echo python3)" "$0" "$@" # '''
"""Experimento final: 30 execuções aleatorizadas de cada caso de teste, estatísticas, teste T pareado e gráficos.

Uso:  python run.py experiment [--runs 30] [--seed 2026]
Saídas (pasta results/): runs.csv, individuals.csv, summary.json, convergence.png, boxplot.png,
boxplot_vs_previous.png
"""

# -------------------------------------------------------------------- #
# Importações
# -------------------------------------------------------------------- #
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Backend sem janela (apenas grava arquivos)
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import pso

DATA = Path(__file__).resolve().parent.parent / "data"

# Melhor caso (menor média) de cada atividade anterior:
# sigla -> (arquivo com as 30 execuções, caso, nome do caso)
PREVIOUS = {
    "AG": ("ga_runs.csv", "C2",
           "C2: Crossover Aritmético + Mutação Não Uniforme"),
    "DE": ("de_runs.csv", "C1", "C1: DE/rand/1/bin"),
}


# -------------------------------------------------------------------- #
# Experimento
# -------------------------------------------------------------------- #
def main() -> None:
    """Executa o experimento completo: roda o PSO nos casos de teste,
     grava runs.csv, individuals.csv e summary.json, gera os gráficos
     de convergência e de boxplot, e compara o melhor caso do PSO com os
     melhores casos do AG e do DE das atividades anteriores (data/).
    """
    # ---------------------------------------------------------------- #
    # Argumentos de linha de comando
    # ---------------------------------------------------------------- #
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2026,
                    help="semente mestra (reprodutibilidade)")
    args = ap.parse_args()

    cases = pso.default_cases()

    # Uma semente independente por execução, gerada a partir da semente
    # mestra. A execução i de C1 e a execução i de C2 usam a MESMA
    # semente de população inicial (é isso que forma os pares do teste T
    # pareado). Como Np difere, o enxame do caso menor coincide com as
    # primeiras partículas do enxame do caso maior. Os fluxos aleatórios
    # da evolução (inclusive as velocidades iniciais) são independentes.
    run_seeds = np.random.SeedSequence(args.seed).generate_state(args.runs)

    # Estruturas para armazenar os resultados de cada caso
    finals = {k: [] for k in cases}      # Custo final de cada execução
    times = {k: [] for k in cases}       # Tempo de cada execução (s)
    histories = {k: [] for k in cases}   # Histórico de mínimos por geração
    best_x = {}                          # Melhor (custo, solução) por caso
    worst_x = {}                         # Pior (custo, solução) por caso
    extreme_runs = {}                    # Execução do melhor e do pior

    # ---------------------------------------------------------------- #
    # Execuções do PSO
    # ---------------------------------------------------------------- #
    # Embaralha a ordem de execução dos pares (caso, execução)
    order = [(k, i) for k in cases for i in range(args.runs)]
    np.random.default_rng(args.seed).shuffle(order)

    results = {}

    for k, i in order:
        cfg = cases[k]

        # Mesma semente de população inicial para a execução i de todos os casos
        pop = pso.init_population(cfg.pop_size, int(run_seeds[i]))

        # Fluxo aleatório da evolução, independente entre os casos
        rng = np.random.default_rng([int(run_seeds[i]), int(k[1:])])

        t0 = time.perf_counter()
        x, cost, hist = pso.run_pso(cfg, rng, pop)

        results[(k, i)] = (cost, time.perf_counter() - t0, hist, x)
        print(f"{k} execução {i:2d}: {cost:.6f}")

    # Reorganiza os resultados por caso, na ordem das execuções
    for k in cases:
        for i in range(args.runs):
            cost, dt, hist, x = results[(k, i)]

            finals[k].append(cost)
            times[k].append(dt)
            histories[k].append(hist)

            # Guarda a melhor solução encontrada em todas as execuções
            if k not in best_x or cost < best_x[k][0]:
                best_x[k] = (cost, x)
                extreme_runs.setdefault(k, {})["best"] = i

            # Guarda a pior das melhores soluções (pior execução)
            if k not in worst_x or cost > worst_x[k][0]:
                worst_x[k] = (cost, x)
                extreme_runs.setdefault(k, {})["worst"] = i

    # ---------------------------------------------------------------- #
    # Resultados brutos (runs.csv)
    # ---------------------------------------------------------------- #
    out = Path("results")
    out.mkdir(exist_ok=True)

    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "seed"]
                   + [f"{k}_final" for k in cases]
                   + [f"{k}_time_s" for k in cases])

        for i in range(args.runs):
            w.writerow([i, int(run_seeds[i])]
                       + [f"{finals[k][i]:.10f}" for k in cases]
                       + [f"{times[k][i]:.4f}" for k in cases])

    # ---------------------------------------------------------------- #
    # Melhor e pior indivíduos (individuals.csv)
    # ---------------------------------------------------------------- #
    # Uma linha por (caso, tipo), com o vetor completo de n variáveis em
    # precisão total, para que possa ser conferido na função de
    # Rastrigin (o custo gravado é recalculado a partir do vetor)
    with open(out / "individuals.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "kind", "run", "cost"]
                   + [f"x{j + 1}" for j in range(pso.N_VARS)])

        for k in cases:
            for kind, (_, x) in (("best", best_x[k]), ("worst", worst_x[k])):
                w.writerow([k, kind, extreme_runs[k][kind],
                            repr(float(pso.rastrigin(x)[0]))]
                           + [repr(float(v)) for v in x])

    # ---------------------------------------------------------------- #
    # Estatísticas descritivas por caso
    # ---------------------------------------------------------------- #
    summary = {"master_seed": args.seed, "runs": args.runs, "cases": {}}

    for k, cfg in cases.items():
        a = np.array(finals[k])

        summary["cases"][k] = {
            "name": cfg.name,
            "best": a.min(),
            "worst": a.max(),
            "mean": a.mean(),
            "std": a.std(ddof=1),
            "median": float(np.median(a)),
            "mean_time_s": float(np.mean(times[k])),
            "best_solution_max_abs_x": float(np.abs(best_x[k][1]).max()),
        }

    # ---------------------------------------------------------------- #
    # Teste estatístico pareado (C1 vs. C2)
    # ---------------------------------------------------------------- #
    c1, c2 = np.array(finals["C1"]), np.array(finals["C2"])
    t, p = stats.ttest_rel(c1, c2)
    diff = c1 - c2

    summary["paired_t_test"] = {
        "t": float(t),
        "p_value": float(p),
        "df": args.runs - 1,
        "mean_difference_C1_minus_C2": float(diff.mean()),
        # Normalidade das diferenças (pressuposto do teste T) e
        # alternativa não paramétrica (Wilcoxon)
        "shapiro_p_differences": float(stats.shapiro(diff).pvalue),
        "wilcoxon_p": float(stats.wilcoxon(c1, c2).pvalue),
        "reject_H0_at_0.05": bool(p < 0.05),
    }

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(json.dumps(summary, indent=2, default=float))

    # ---------------------------------------------------------------- #
    # Comparação com as atividades anteriores (AG e DE)
    # ---------------------------------------------------------------- #
    # Melhor caso do PSO (menor média) contra o melhor caso de cada
    # atividade anterior. As execuções de algoritmos diferentes não são
    # tratadas como pares, então usa-se o teste T para amostras
    # independentes (Welch, variâncias diferentes). O teste T pareado
    # (pela ordem das execuções) é gravado apenas como conferência.
    best_pso = min(cases, key=lambda k: summary["cases"][k]["mean"])
    pso_final = np.array(finals[best_pso])
    previous = {}                        # Custos finais de AG e DE
    summary["pso_vs_previous"] = {}

    for alg, (filename, case, name) in PREVIOUS.items():
        with open(DATA / filename) as f:
            rows = list(csv.DictReader(f))

        other = np.array([float(r[f"{case}_final"]) for r in rows])
        other_time = np.array([float(r[f"{case}_time_s"]) for r in rows])
        previous[alg] = other

        t_w, p_w = stats.ttest_ind(pso_final, other, equal_var=False)

        summary["pso_vs_previous"][alg] = {
            "best_pso_case": best_pso,
            "case": name,
            "runs": len(other),
            "best": float(other.min()),
            "worst": float(other.max()),
            "mean": float(other.mean()),
            "std": float(other.std(ddof=1)),
            "mean_time_s": float(other_time.mean()),
            "pso_mean": float(pso_final.mean()),
            "welch_t": float(t_w),
            "welch_p_value": float(p_w),
            "mannwhitney_p": float(stats.mannwhitneyu(
                pso_final, other).pvalue),
            "paired_t_p_value": float(stats.ttest_rel(
                pso_final, other).pvalue),
            "reject_H0_at_0.05": bool(p_w < 0.05),
        }

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(json.dumps(summary["pso_vs_previous"], indent=2, default=float))

    # ---------------------------------------------------------------- #
    # Gráfico de convergência (média ± desvio padrão por geração)
    # ---------------------------------------------------------------- #
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for k in cases:
        h = np.array(histories[k])
        m, s = h.mean(0), h.std(0, ddof=1)

        ax.plot(m, label=cases[k].name)
        ax.fill_between(np.arange(len(m)), m - s, m + s, alpha=0.2)

    ax.set_yscale("log")
    ax.set_xlabel("Geração")
    ax.set_ylabel("Melhor valor de Rastrigin (escala log)")
    ax.set_title(
        f"Convergência (média ± desvio padrão em {args.runs} execuções)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=150)

    # ---------------------------------------------------------------- #
    # Boxplot dos resultados finais
    # ---------------------------------------------------------------- #
    fig, ax = plt.subplots(figsize=(5, 4.5))

    ax.boxplot([c1, c2], tick_labels=["C1", "C2"])
    ax.set_yscale("log")
    ax.set_ylabel("Melhor valor final (escala log)")
    ax.set_title("Resultados finais nas execuções")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out / "boxplot.png", dpi=150)

    # ---------------------------------------------------------------- #
    # Boxplot: melhor caso do PSO contra os melhores do AG e do DE
    # ---------------------------------------------------------------- #
    fig, ax = plt.subplots(figsize=(6, 4.5))

    ax.boxplot([pso_final, previous["DE"], previous["AG"]],
               tick_labels=[f"PSO {best_pso}",
                            f"DE {PREVIOUS['DE'][1]}",
                            f"AG {PREVIOUS['AG'][1]}"])
    ax.set_yscale("log")
    ax.set_ylabel("Melhor valor final (escala log)")
    ax.set_title("PSO contra as atividades anteriores")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out / "boxplot_vs_previous.png", dpi=150)


if __name__ == "__main__":
    main()
