# Quantum_Markov_Chains 
# Game of Risk



# ============================================================
# Quantum_Markov_Chains_V1.py
#
# Quantum Absorbing Markov Chains
# Quantum Transition Kernels
# Subset State Propagation
# Exact Absorption Probabilities
# Combinatorial Number System
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro - 16 GB RAM
#
# Lokalna kvantna simulacija.
#
# Svaki CSV se obradjuje zasebno.
# Redosled: od najstarijeg do najnovijeg kola.
#
# Osnovna ideja:
#
# - istorijski nauceni prelazi
# - dinamicka promena stanja
# - kvantno formiranje tranzicionih raspodela
# - apsorpcija nakon sedmog izbora
# - sabiranje svih putanja do iste kombinacije
#
# ============================================================


import random
import csv
import math

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations
from itertools import permutations

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)


# ============================================================
# 1. KONFIGURACIJA
# ============================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



N = 39
K = 7

MAX_RUN = 4

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

DETAILS = False

EPS = 1.0e-12
TOL = 1.0e-9

TOTAL_COMBINATIONS = math.comb(N, K)

TOTAL_PATHS = math.factorial(K)

# Velicina memorijske grupe za egzaktni dekoder.

STATE_BATCH = 65536

# Qiskit registar brojeva.
# 6 qubita predstavlja 64 bazna stanja.
# Koriste se stanja 0-38.

NUMBER_QUBITS = 6

NUMBER_DIM = 1 << NUMBER_QUBITS

# Kvantni ugao kombinovanja empirijske
# i vremenski uslovljene amplitude.

TEMPORAL_ANGLE_GRID = (
    0.25,
    0.65,
    1.10,
    1.60,
    2.10,
)

# Kvantni ugao kombinovanja empirijske amplitude
# i amplitude zajednickih istorijskih pojavljivanja.

ASSOCIATION_ANGLE_GRID = (
    0.30,
    0.85,
    1.40,
    2.00,
)

# Uticaj trenutno formiranog skupa
# na sledeci Markovljev prelaz.

INTERACTION_GRID = (
    0.15,
    0.50,
    1.00,
    2.00,
    4.00,
)


# ============================================================
# 2. STRUKTURE PODATAKA
# ============================================================

@dataclass(frozen=True)
class Parameters:

    temporal_angle: float
    association_angle: float
    interaction: float


@dataclass
class EmpiricalKernels:

    base: np.ndarray
    temporal: np.ndarray
    association: np.ndarray


@dataclass
class QuantumKernels:

    temporal: np.ndarray
    association: np.ndarray


@dataclass
class Result:

    filename: str
    parameters: Parameters
    validation_nll: float
    test_nll: float
    prediction: tuple
    probability: float
    initial_distribution: np.ndarray
    association: np.ndarray


# ============================================================
# 3. UCITAVANJE CSV-a
# ============================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        sample = handle.read(8192)

        handle.seek(0)

        try:

            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t|"
            )

            reader = csv.reader(
                handle,
                dialect
            )

        except csv.Error:

            reader = csv.reader(
                handle,
                delimiter=","
            )

        for line_number, row in enumerate(
            reader,
            start=1
        ):

            if not row:
                continue

            if all(not item.strip() for item in row):
                continue

            if len(row) == 1:

                row = row[0].strip().split()

            if len(row) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekivano 7 brojeva, dobijeno {len(row)}."
                )

            values = []

            try:

                for item in row:

                    value = float(item.strip())

                    if not math.isfinite(value):
                        raise ValueError

                    if not value.is_integer():
                        raise ValueError

                    values.append(int(value))

            except ValueError as exc:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravna numericka vrednost."
                ) from exc

            if len(set(values)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljen broj."
                )

            if min(values) < 1 or max(values) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan opsega 1-39."
                )

            rows.append(sorted(values))

    if len(rows) < 100:

        raise ValueError(
            f"{path.name}: premalo istorijskih kola."
        )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def encode_draws(draws):

    states = np.zeros(
        (len(draws), N),
        dtype=np.float64
    )

    states[
        np.arange(len(draws))[:, None],
        draws - 1
    ] = 1.0

    if not np.all(
        states.sum(axis=1) == K
    ):

        raise ArithmeticError(
            "Neispravno kodiranje kombinacija."
        )

    return states


def chronological_split(length):

    train_end = int(
        length * TRAIN_RATIO
    )

    validation_end = int(
        length *
        (TRAIN_RATIO + VALIDATION_RATIO)
    )

    if not (
        3 < train_end
        < validation_end
        < length
    ):

        raise ValueError(
            "Neispravna hronoloska podela."
        )

    return train_end, validation_end


# ============================================================
# 4. NORMALIZACIJA TRANZICIONIH RASPODELA
# ============================================================

def normalize_rows(
    matrix,
    fallback
):

    matrix = np.asarray(
        matrix,
        dtype=np.float64
    )

    totals = matrix.sum(
        axis=1,
        keepdims=True
    )

    normalized = np.divide(
        matrix,
        totals,
        out=np.zeros_like(matrix),
        where=totals > 0.0
    )

    missing = (
        totals[:, 0] <= 0.0
    )

    if np.any(missing):

        normalized[missing] = fallback

    if not np.all(np.isfinite(normalized)):

        raise ArithmeticError(
            "Neispravna tranziciona raspodela."
        )

    if np.any(normalized < 0.0):

        raise ArithmeticError(
            "Negativna tranziciona verovatnoca."
        )

    if not np.allclose(
        normalized.sum(axis=1),
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Tranzicione raspodele nisu normalizovane."
        )

    return normalized


# ============================================================
# 5. UCENJE ISTORIJSKIH PRELAZA
#
# T_ij:
#
# Koliko je broj j zastupljen u narednom kolu
# kada se broj i nalazi u prethodnom kolu.
#
# C_ij:
#
# Zajednicko prisustvo brojeva i i j
# unutar istorijskih kombinacija.
#
# T je vremenski usmerena povezanost.
# C opisuje unutrasnje veze kombinacije.
#
# Istorijski CSV ne mora sadrzati redosled
# stvarnog izvlacenja kuglica.
# ============================================================

def learn_empirical_kernels(history):

    if len(history) < 3:

        raise ValueError(
            "Premalo istorijskih prelaza."
        )

    previous = history[:-1]

    following = history[1:]

    base = following.sum(
        axis=0
    )

    support = np.count_nonzero(
        base > 0.0
    )

    if support < K:

        raise ArithmeticError(
            "Nedovoljna empirijska podrska."
        )

    base /= base.sum()

    temporal_counts = (
        previous.T
        @
        following
    )

    association_counts = (
        history.T
        @
        history
    )

    np.fill_diagonal(
        association_counts,
        0.0
    )

    temporal = normalize_rows(
        temporal_counts,
        base
    )

    association = normalize_rows(
        association_counts,
        base
    )

    return EmpiricalKernels(
        base=base,
        temporal=temporal,
        association=association
    )


# ============================================================
# 6. QISKIT KVANTNI TRANZICIONI OPERATOR
#
# Ukupno 8 qubita.
#
# q0-q5 : odredisni broj
# q6    : empirijska ili uslovna amplituda
# q7    : vremenska ili unutrasnja tranzicija
#
# Pocetne grane:
#
# q7=0, q6=0 : osnovna amplituda
# q7=0, q6=1 : vremenska amplituda
# q7=1, q6=0 : osnovna amplituda
# q7=1, q6=1 : amplituda unutrasnjih veza
#
# Kontrolisana Ry rotacija odredjuje razlicitu
# evoluciju dve vrste prelaza.
#
# Postselekcija q6=0 daje koherentno kombinovane
# amplitude za oba tranziciona jezgra.
# ============================================================

def build_quantum_transition_circuit(
    temporal_angle,
    association_angle
):

    circuit = QuantumCircuit(8)

    circuit.ry(
        -float(temporal_angle),
        6
    )

    circuit.cry(
        float(
            temporal_angle
            -
            association_angle
        ),
        7,
        6
    )

    return circuit


# ============================================================
# 7. DIREKTNA QISKIT SIMULACIJA PRELAZA
#
# Za svaki istorijski izvor i formira se zajednicko
# stanje vremenskih i unutrasnjih veza.
#
# Konacna tranziciona jezgra dobijaju se
# neposredno iz Qiskit amplituda.
# ============================================================

def quantum_transition_kernels(
    empirical,
    temporal_angle,
    association_angle,
    verify=False
):

    circuit = build_quantum_transition_circuit(
        temporal_angle,
        association_angle
    )

    temporal = np.zeros(
        (N, N),
        dtype=np.float64
    )

    association = np.zeros(
        (N, N),
        dtype=np.float64
    )

    base_amplitude = np.sqrt(
        empirical.base
    )

    for source in range(N):

        initial = np.zeros(
            (2, 2, NUMBER_DIM),
            dtype=np.complex128
        )

        initial[0, 0, :N] = (
            0.5 * base_amplitude
        )

        initial[0, 1, :N] = (
            0.5
            *
            np.sqrt(
                empirical.temporal[source]
            )
        )

        initial[1, 0, :N] = (
            0.5 * base_amplitude
        )

        initial[1, 1, :N] = (
            0.5
            *
            np.sqrt(
                empirical.association[source]
            )
        )

        norm = float(
            np.linalg.norm(
                initial.ravel()
            )
        )

        if not math.isclose(
            norm,
            1.0,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "Pocetno kvantno stanje nije normalizovano."
            )

        state = Statevector(
            initial.ravel()
        )

        evolved = state.evolve(
            circuit
        )

        amplitudes = np.asarray(
            evolved.data,
            dtype=np.complex128
        ).reshape(
            2,
            2,
            NUMBER_DIM
        )

        if verify:

            if np.max(
                np.abs(
                    amplitudes[:, :, N:]
                )
            ) > TOL:

                raise ArithmeticError(
                    "Amplituda je presla izvan prostora 1-39."
                )

        temporal_mass = (
            np.abs(
                amplitudes[0, 0, :N]
            ) ** 2
        )

        association_mass = (
            np.abs(
                amplitudes[1, 0, :N]
            ) ** 2
        )

        # U unutrasnjem prelazu vec izabrani broj
        # ne moze ponovo izabrati samog sebe.

        association_mass[source] = 0.0

        temporal_total = float(
            temporal_mass.sum()
        )

        association_total = float(
            association_mass.sum()
        )

        if (
            temporal_total <= EPS
            or association_total <= EPS
        ):

            raise ArithmeticError(
                "Neuspesna postselekcija tranzicionog jezgra."
            )

        temporal[source] = (
            temporal_mass
            /
            temporal_total
        )

        association[source] = (
            association_mass
            /
            association_total
        )

    if not np.allclose(
        temporal.sum(axis=1),
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Vremensko Quantum jezgro nije normalizovano."
        )

    if not np.allclose(
        association.sum(axis=1),
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Unutrasnje Quantum jezgro nije normalizovano."
        )

    if not np.allclose(
        np.diag(association),
        0.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Unutrasnje jezgro ima samoprelaze."
        )

    return QuantumKernels(
        temporal=temporal,
        association=association
    )


# ============================================================
# 8. POCETNA RASPODELA MARKOVLJEVOG LANCA
#
# Poslednja poznata kombinacija daje sedam
# istorijskih izvora.
#
# Njihova Qiskit tranziciona jezgra odredjuju
# raspodelu prvog izbora naredne kombinacije.
#
# Svi naredni izbori zavise i od vec formiranog skupa.
# ============================================================

def initial_distributions(
    previous_draws,
    kernels
):

    probabilities = (
        previous_draws
        @
        kernels.temporal
    ) / K

    totals = probabilities.sum(
        axis=1,
        keepdims=True
    )

    if np.any(totals <= 0.0):

        raise ArithmeticError(
            "Nulta pocetna raspodela."
        )

    probabilities /= totals

    if not np.all(np.isfinite(probabilities)):

        raise ArithmeticError(
            "Neispravna pocetna raspodela."
        )

    if np.any(probabilities < 0.0):

        raise ArithmeticError(
            "Negativna pocetna verovatnoca."
        )

    return probabilities


# ============================================================
# 9. APSORBUJUCI MARKOVLJEV LANAC
#
# Stanje S predstavlja skup vec izabranih brojeva.
#
# Za j koji nije u S:
#
# a(j | S) =
#
# p_j + alpha * suma_i C_ij
#
# gde i pripada S.
#
# Z(S) =
#
# suma_j a(j | S), j nije u S
#
# Markovljev prelaz:
#
# P(S -> S unija {j}) = a(j | S) / Z(S)
#
# Kada |S| = 7, stanje je apsorbujuce.
#
# Prazan skup:
#
# F(prazan skup) = 1
#
# Rekurzija:
#
# F(S) = suma_j F(S bez j) P(S bez j -> S)
#
# Time se sabiraju svi redosledi koji vode do S.
# ============================================================

def direct_transition_probabilities(
    initial,
    association,
    interaction,
    selected
):

    scores = initial.copy()

    if selected:

        indices = np.asarray(
            selected,
            dtype=np.int64
        )

        scores += (
            interaction
            *
            association[indices].sum(axis=0)
        )

        scores[indices] = 0.0

    if np.any(scores < -TOL):

        raise ArithmeticError(
            "Negativna Markovljeva masa."
        )

    total = float(
        scores.sum()
    )

    if total <= 0.0:

        raise ArithmeticError(
            "Stanje nema dozvoljen nastavak."
        )

    return scores / total


# ============================================================
# 10. EGZAKTNA VEROVATNOCA STVARNIH SEDMORKI
#
# Sedmorka ima 2^7 = 128 podskupova.
#
# Za validaciju i test dovoljno je obraditi podskupove
# stvarne sedmorke.
#
# Imenilac svakog prelaza obuhvata svih 39 brojeva.
#
# Ne koristi se aproksimacija putanja.
# ============================================================

def observed_absorption_probabilities(
    initial,
    association,
    interaction,
    actual_indices
):

    actual_indices = np.asarray(
        actual_indices,
        dtype=np.int64
    )

    batch = len(actual_indices)

    if initial.shape != (
        batch,
        N
    ):

        raise ValueError(
            "Neispravna dimenzija pocetnih raspodela."
        )

    if actual_indices.shape != (
        batch,
        K
    ):

        raise ValueError(
            "Neispravne ciljne kombinacije."
        )

    rows = np.arange(
        batch,
        dtype=np.int64
    )

    selected_initial = initial[
        rows[:, None],
        actual_indices
    ]

    local_association = association[
        actual_indices[:, :, None],
        actual_indices[:, None, :]
    ]

    # flow(S) = F(S) / Z(S)
    #
    # Za zavrsno stanje cuva se neposredno F(S).

    flow = np.zeros(
        (
            1 << K,
            batch
        ),
        dtype=np.float64
    )

    flow[0] = 1.0

    final_mask = (
        (1 << K) - 1
    )

    for mask in range(
        1,
        final_mask + 1
    ):

        members = [
            position
            for position in range(K)
            if mask & (1 << position)
        ]

        count = len(members)

        mass = np.zeros(
            batch,
            dtype=np.float64
        )

        excluded = np.zeros(
            batch,
            dtype=np.float64
        )

        for j in members:

            predecessor = (
                mask ^ (1 << j)
            )

            incoming = selected_initial[
                :,
                j
            ].copy()

            for i in members:

                if i == j:
                    continue

                incoming += (
                    interaction
                    *
                    local_association[:, i, j]
                )

            mass += (
                flow[predecessor]
                *
                incoming
            )

            excluded += incoming

        if mask == final_mask:

            flow[mask] = mass

        else:

            # Svaki red association ima masu 1.
            #
            # Od ukupne mase oduzima se doprinos
            # vec izabranih brojeva.

            denominator = (
                1.0
                +
                interaction * count
                -
                excluded
            )

            if np.any(denominator <= 0.0):

                raise ArithmeticError(
                    "Neispravna tranziciona normalizacija."
                )

            flow[mask] = (
                mass / denominator
            )

    probabilities = flow[
        final_mask
    ]

    if not np.all(np.isfinite(probabilities)):

        raise ArithmeticError(
            "Neispravne apsorpcione verovatnoce."
        )

    if np.any(probabilities < 0.0):

        raise ArithmeticError(
            "Negativna apsorpciona verovatnoca."
        )

    if np.any(probabilities > 1.0 + TOL):

        raise ArithmeticError(
            "Apsorpciona verovatnoca prelazi 1."
        )

    return probabilities


# ============================================================
# 11. NEGATIVNA LOG-VEROVATNOCA
# ============================================================

def absorption_nll(
    initial,
    association,
    interaction,
    actual_indices
):

    probabilities = (
        observed_absorption_probabilities(
            initial,
            association,
            interaction,
            actual_indices
        )
    )

    if np.any(probabilities <= 0.0):
        return math.inf

    return float(
        -np.mean(
            np.log(probabilities)
        )
    )


# ============================================================
# 12. HRONOLOSKA VALIDACIJA
#
# Empirijska jezgra uce se samo na treningu.
#
# Validacija bira:
#
# - vremenski kvantni ugao
# - unutrasnji kvantni ugao
# - intenzitet interakcije stanja
#
# Svaka validaciona predikcija koristi prethodno
# poznato kolo kao pocetni uslov.
#
# Test ne ucestvuje u izboru.
# ============================================================

def select_parameters(
    states,
    draws,
    train_end,
    validation_end
):

    empirical = learn_empirical_kernels(
        states[:train_end]
    )

    previous = states[
        train_end - 1:
        validation_end - 1
    ]

    actual_indices = (
        draws[
            train_end:
            validation_end
        ].astype(np.int64)
        -
        1
    )

    best_parameters = None
    best_loss = math.inf

    for temporal_angle in TEMPORAL_ANGLE_GRID:

        for association_angle in ASSOCIATION_ANGLE_GRID:

            kernels = quantum_transition_kernels(
                empirical,
                temporal_angle,
                association_angle
            )

            initial = initial_distributions(
                previous,
                kernels
            )

            for interaction in INTERACTION_GRID:

                loss = absorption_nll(
                    initial,
                    kernels.association,
                    interaction,
                    actual_indices
                )

                if DETAILS:

                    print(
                        f"T {temporal_angle:.3f} | "
                        f"C {association_angle:.3f} | "
                        f"A {interaction:.3f} | "
                        f"NLL {loss:.8f}"
                    )

                if loss < best_loss:

                    best_loss = loss

                    best_parameters = Parameters(
                        temporal_angle=float(
                            temporal_angle
                        ),
                        association_angle=float(
                            association_angle
                        ),
                        interaction=float(
                            interaction
                        )
                    )

    if best_parameters is None:

        raise ArithmeticError(
            "Validacija nije pronasla konacnu raspodelu."
        )

    return best_parameters, best_loss


# ============================================================
# 13. NEZAVISNI HRONOLOSKI TEST
# ============================================================

def evaluate_test(
    states,
    draws,
    validation_end,
    parameters
):

    empirical = learn_empirical_kernels(
        states[:validation_end]
    )

    kernels = quantum_transition_kernels(
        empirical,
        parameters.temporal_angle,
        parameters.association_angle
    )

    previous = states[
        validation_end - 1:
        -1
    ]

    actual_indices = (
        draws[
            validation_end:
        ].astype(np.int64)
        -
        1
    )

    initial = initial_distributions(
        previous,
        kernels
    )

    return absorption_nll(
        initial,
        kernels.association,
        parameters.interaction,
        actual_indices
    )


# ============================================================
# 14. KOMBINATORNO INDEKSIRANJE STANJA
#
# Za sortirane indekse:
#
# a_0 < a_1 < ... < a_(k-1)
#
# Colexicographic rank:
#
# rank(S) = suma_i C(a_i, i+1)
#
# Svaki podskup ima jedan jedinstven indeks.
#
# Nema potrebe za recnikom sa milionima Python objekata.
# ============================================================

def binomial_table(
    width,
    selected
):

    table = np.zeros(
        (
            width + 1,
            selected + 1
        ),
        dtype=np.int64
    )

    for n in range(width + 1):

        table[n, 0] = 1

        for k in range(
            1,
            min(n, selected) + 1
        ):

            table[n, k] = math.comb(
                n,
                k
            )

    return table


def unrank_batch(
    start,
    end,
    count,
    width,
    table
):

    remainder = np.arange(
        start,
        end,
        dtype=np.int64
    )

    subsets = np.empty(
        (
            end - start,
            count
        ),
        dtype=np.int16
    )

    for degree in range(
        count,
        0,
        -1
    ):

        sequence = table[
            :width + 1,
            degree
        ]

        indices = np.searchsorted(
            sequence,
            remainder,
            side="right"
        ) - 1

        indices = np.minimum(
            indices,
            width - 1
        )

        subsets[
            :,
            degree - 1
        ] = indices

        remainder -= table[
            indices,
            degree
        ]

    if np.any(remainder != 0):

        raise ArithmeticError(
            "Neispravno kombinatorno dekodiranje."
        )

    return subsets


def rank_batch(
    subsets,
    table
):

    batch, count = subsets.shape

    ranks = np.zeros(
        batch,
        dtype=np.int64
    )

    for position in range(count):

        ranks += table[
            subsets[:, position],
            position + 1
        ]

    return ranks


# ============================================================
# 15. INDEKSI PRETHODNIH STANJA
#
# Ako iz S uklonimo element na poziciji j,
# preostali elementi dobijaju kombinatorni indeks
# u prethodnom sloju.
#
# Racunanje koristi prefiksne i sufiksne doprinose.
# ============================================================

def predecessor_ranks(
    subsets,
    table
):

    batch, count = subsets.shape

    ranks = np.zeros(
        (
            batch,
            count
        ),
        dtype=np.int64
    )

    # Prvo se uklanja element na poziciji nula.

    current = np.zeros(
        batch,
        dtype=np.int64
    )

    for position in range(
        1,
        count
    ):

        current += table[
            subsets[:, position],
            position
        ]

    ranks[:, 0] = current

    # Pri svakom narednom uklanjanju menja se
    # samo jedan doprinos kombinatornom indeksu.

    for position in range(
        1,
        count
    ):

        current = (
            current
            +
            table[
                subsets[:, position - 1],
                position
            ]
            -
            table[
                subsets[:, position],
                position
            ]
        )

        ranks[:, position] = current

    return ranks


# ============================================================
# 16. PROVERA UZASTOPNIH BROJEVA
#
# Ogranicenje se primenjuje samo pri izboru NEXT-a.
#
# Istorijska raspodela i svi Markovljevi prelazi
# ostaju nepromenjeni.
# ============================================================

def legal_subsets(
    subsets,
    max_run
):

    batch, count = subsets.shape

    if count <= max_run:

        return np.ones(
            batch,
            dtype=bool
        )

    forbidden = np.zeros(
        batch,
        dtype=bool
    )

    for position in range(
        count - max_run
    ):

        difference = (
            subsets[:, position + max_run]
            -
            subsets[:, position]
        )

        forbidden |= (
            difference == max_run
        )

    return ~forbidden


# ============================================================
# 17. PROPAGACIJA JEDNE GRUPE STANJA
#
# F(S) =
#
# suma_j flow(S bez j)
# *
# [p_j + alpha * suma_i C_ij]
#
# gde i pripada S bez j.
#
# Za svako stanje racuna se njegova ukupna masa
# preko svih mogucih prethodnih stanja.
# ============================================================

def propagate_batch(
    subsets,
    previous_flow,
    initial,
    association,
    interaction,
    table
):

    batch, count = subsets.shape

    parents = predecessor_ranks(
        subsets,
        table
    )

    if (
        np.min(parents) < 0
        or np.max(parents) >= len(previous_flow)
    ):

        raise ArithmeticError(
            "Neispravan indeks prethodnog stanja."
        )

    mass = np.zeros(
        batch,
        dtype=np.float64
    )

    excluded = np.zeros(
        batch,
        dtype=np.float64
    )

    for j in range(count):

        destination = subsets[:, j]

        incoming = initial[
            destination
        ].copy()

        for i in range(count):

            if i == j:
                continue

            incoming += (
                interaction
                *
                association[
                    subsets[:, i],
                    destination
                ]
            )

        mass += (
            previous_flow[
                parents[:, j]
            ]
            *
            incoming
        )

        excluded += incoming

    denominator = (
        1.0
        +
        interaction * count
        -
        excluded
    )

    if not np.all(np.isfinite(mass)):

        raise ArithmeticError(
            "Neispravna masa Markovljevog stanja."
        )

    if np.any(mass < -TOL):

        raise ArithmeticError(
            "Negativna masa Markovljevog stanja."
        )

    return mass, denominator


# ============================================================
# 18. EGZAKTNI APSORPCIONI DEKODER
#
# Broj stanja po slojevima:
#
# C(39,0)
# C(39,1)
# ...
# C(39,7)
#
# U memoriji se cuvaju samo neposredni prethodni
# i trenutni tranzicioni sloj.
#
# Zavrsni sloj od 15.380.937 kombinacija
# obradjuje se u memorijskim grupama.
#
# Za svaki sloj proverava se zbir verovatnoca.
# ============================================================

def exact_absorption_map(
    initial,
    association,
    interaction,
    selected=K,
    max_run=MAX_RUN,
    batch_size=STATE_BATCH,
    details=False
):

    width = len(initial)

    if not 1 <= selected <= width:

        raise ValueError(
            "Neispravna kardinalnost apsorpcije."
        )

    if association.shape != (
        width,
        width
    ):

        raise ValueError(
            "Neispravna dimenzija tranzicionog jezgra."
        )

    if np.any(initial < 0.0):

        raise ArithmeticError(
            "Negativna pocetna raspodela."
        )

    if not np.isclose(
        initial.sum(),
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Pocetna raspodela nije normalizovana."
        )

    if not np.allclose(
        association.sum(axis=1),
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Tranziciona jezgra nisu normalizovana."
        )

    if not np.allclose(
        np.diag(association),
        0.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Nedozvoljeni samoprelazi."
        )

    if np.any(association < 0.0):

        raise ArithmeticError(
            "Negativno tranziciono jezgro."
        )

    if interaction < 0.0:

        raise ValueError(
            "Negativna jacina interakcije."
        )

    if batch_size <= 0:

        raise ValueError(
            "Neispravna velicina grupe."
        )

    table = binomial_table(
        width,
        selected
    )

    previous_flow = np.ones(
        1,
        dtype=np.float64
    )

    best_probability = -1.0

    best_indices = None

    final_checked = 0
    final_allowed = 0

    for count in range(
        1,
        selected + 1
    ):

        state_count = math.comb(
            width,
            count
        )

        if count < selected:

            current_flow = np.empty(
                state_count,
                dtype=np.float64
            )

        else:

            current_flow = None

        layer_mass = 0.0

        for start in range(
            0,
            state_count,
            batch_size
        ):

            end = min(
                start + batch_size,
                state_count
            )

            subsets = unrank_batch(
                start,
                end,
                count,
                width,
                table
            )

            mass, denominator = propagate_batch(
                subsets,
                previous_flow,
                initial,
                association,
                interaction,
                table
            )

            layer_mass += float(
                mass.sum(
                    dtype=np.float64
                )
            )

            if count < selected:

                if np.any(
                    denominator <= 0.0
                ):

                    raise ArithmeticError(
                        "Tranziciono stanje nema nastavak."
                    )

                current_flow[
                    start:end
                ] = (
                    mass / denominator
                )

            else:

                final_checked += len(subsets)

                allowed = legal_subsets(
                    subsets,
                    max_run
                )

                final_allowed += int(
                    np.count_nonzero(allowed)
                )

                if not np.any(allowed):
                    continue

                valid_scores = np.where(
                    allowed,
                    mass,
                    -np.inf
                )

                local_index = int(
                    np.argmax(valid_scores)
                )

                local_probability = float(
                    valid_scores[local_index]
                )

                if local_probability > best_probability:

                    best_probability = (
                        local_probability
                    )

                    best_indices = tuple(
                        int(value)
                        for value in subsets[
                            local_index
                        ]
                    )

        if not math.isclose(
            layer_mass,
            1.0,
            abs_tol=1.0e-8,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                f"Sloj {count} nije normalizovan. "
                f"Masa {layer_mass:.12f}"
            )

        if details:

            print(
                f"Sloj {count} | "
                f"Stanja {state_count} | "
                f"Masa {layer_mass:.12f}"
            )

        if count < selected:

            previous_flow = current_flow

    if final_checked != math.comb(
        width,
        selected
    ):

        raise ArithmeticError(
            "Nije pregledan kompletan apsorpcioni prostor."
        )

    if best_indices is None:

        raise ArithmeticError(
            "Nije pronadjena dozvoljena kombinacija."
        )

    if not (
        0.0 < best_probability <= 1.0
    ):

        raise ArithmeticError(
            "Neispravna maksimalna apsorpciona verovatnoca."
        )

    return (
        best_indices,
        best_probability,
        final_checked,
        final_allowed
    )


# ============================================================
# 19. NEZAVISNO SABIRANJE SVIH 5040 PUTANJA
#
# Za izabranu kombinaciju eksplicitno se obilaze
# sve permutacije njenih sedam brojeva.
#
# Za svaku putanju direktno se racunaju
# normalizovani Markovljevi prelazi.
#
# Suma mora odgovarati dinamickom programu.
# ============================================================

def exhaustive_path_probability(
    initial,
    association,
    interaction,
    selected_indices
):

    selected_indices = tuple(
        int(value)
        for value in selected_indices
    )

    transition_cache = {}

    total_probability = 0.0

    path_count = 0

    for ordering in permutations(
        selected_indices
    ):

        selected = []

        mask = 0

        path_probability = 1.0

        for number in ordering:

            if mask not in transition_cache:

                transition_cache[mask] = (
                    direct_transition_probabilities(
                        initial,
                        association,
                        interaction,
                        selected
                    )
                )

            transition = transition_cache[
                mask
            ]

            path_probability *= float(
                transition[number]
            )

            selected.append(number)

            mask |= (
                1 << number
            )

        total_probability += path_probability

        path_count += 1

    expected_count = math.factorial(
        len(selected_indices)
    )

    if path_count != expected_count:

        raise ArithmeticError(
            "Nisu obidjene sve putanje."
        )

    return total_probability, path_count


# ============================================================
# 20. PROVERA KOMBINATORNOG INDEKSIRANJA
# ============================================================

def verify_combinatorial_indexing():

    width = 12

    table = binomial_table(
        width,
        K
    )

    for count in range(
        1,
        K + 1
    ):

        size = math.comb(
            width,
            count
        )

        subsets = unrank_batch(
            0,
            size,
            count,
            width,
            table
        )

        if count > 1:

            if np.any(
                np.diff(
                    subsets,
                    axis=1
                ) <= 0
            ):

                raise ArithmeticError(
                    "Podskup nije strogo rastuci."
                )

        ranks = rank_batch(
            subsets,
            table
        )

        expected = np.arange(
            size,
            dtype=np.int64
        )

        if not np.array_equal(
            ranks,
            expected
        ):

            raise ArithmeticError(
                "Kombinatorno indeksiranje nije ispravno."
            )

        parents = predecessor_ranks(
            subsets,
            table
        )

        for removed in range(count):

            smaller = np.delete(
                subsets,
                removed,
                axis=1
            )

            direct_ranks = rank_batch(
                smaller,
                table
            )

            if not np.array_equal(
                parents[:, removed],
                direct_ranks
            ):

                raise ArithmeticError(
                    "Indeksiranje prethodnih stanja nije ispravno."
                )


# ============================================================
# 21. PROVERA QISKIT TRANZICIONIH JEZGARA
# ============================================================

def verify_quantum_kernels():

    positions = np.arange(
        N,
        dtype=np.float64
    )

    base = (
        1.0
        +
        0.30
        *
        np.sin(
            positions + 0.2
        )
    )

    base /= base.sum()

    first = positions[:, None]

    second = positions[None, :]

    temporal = (
        1.0
        +
        0.45
        *
        np.sin(
            first * 0.31
            +
            second * 0.27
        )
    )

    association = (
        1.0
        +
        0.40
        *
        np.cos(
            first * 0.19
            -
            second * 0.19
        )
    )

    np.fill_diagonal(
        association,
        0.0
    )

    temporal = normalize_rows(
        temporal,
        base
    )

    association = normalize_rows(
        association,
        base
    )

    empirical = EmpiricalKernels(
        base=base,
        temporal=temporal,
        association=association
    )

    temporal_angle = 0.83
    association_angle = 1.27

    quantum = quantum_transition_kernels(
        empirical,
        temporal_angle,
        association_angle,
        verify=True
    )

    # Nezavisna analiticka kontrola amplituda.

    expected_temporal = (
        math.cos(
            temporal_angle / 2.0
        )
        *
        np.sqrt(base)[None, :]
        +
        math.sin(
            temporal_angle / 2.0
        )
        *
        np.sqrt(temporal)
    ) ** 2

    expected_temporal /= expected_temporal.sum(
        axis=1,
        keepdims=True
    )

    expected_association = (
        math.cos(
            association_angle / 2.0
        )
        *
        np.sqrt(base)[None, :]
        +
        math.sin(
            association_angle / 2.0
        )
        *
        np.sqrt(association)
    ) ** 2

    np.fill_diagonal(
        expected_association,
        0.0
    )

    expected_association /= expected_association.sum(
        axis=1,
        keepdims=True
    )

    if not np.allclose(
        quantum.temporal,
        expected_temporal,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Qiskit vremensko jezgro nije ispravno."
        )

    if not np.allclose(
        quantum.association,
        expected_association,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Qiskit unutrasnje jezgro nije ispravno."
        )


# ============================================================
# 22. EGZAKTNA PROVERA APSORPCIONOG MAKSIMUMA
#
# Mali deterministicki prostor.
#
# Direktno se obilaze sve dozvoljene kombinacije
# i sve njihove permutacije.
#
# Rezultat se poredi sa kombinatornim dekoderom.
# ============================================================

def verify_absorption_decoder():

    width = 8
    selected = 4

    initial = np.asarray(
        [
            0.08,
            0.17,
            0.11,
            0.14,
            0.09,
            0.16,
            0.13,
            0.12
        ],
        dtype=np.float64
    )

    initial /= initial.sum()

    positions = np.arange(
        width,
        dtype=np.float64
    )

    association = (
        1.0
        +
        0.35
        *
        np.sin(
            positions[:, None] * 0.63
            +
            positions[None, :] * 0.37
        )
    )

    np.fill_diagonal(
        association,
        0.0
    )

    association /= association.sum(
        axis=1,
        keepdims=True
    )

    for interaction in (
        0.0,
        0.7,
        2.5
    ):

        exhaustive = {}

        total_mass = 0.0

        for candidate in combinations(
            range(width),
            selected
        ):

            probability, _ = (
                exhaustive_path_probability(
                    initial,
                    association,
                    interaction,
                    candidate
                )
            )

            exhaustive[candidate] = (
                probability
            )

            total_mass += probability

        if not math.isclose(
            total_mass,
            1.0,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "Iscrpna apsorpciona raspodela nije normalizovana."
            )

        for max_run in (
            1,
            2,
            3,
            4
        ):

            allowed = {}

            for candidate, probability in (
                exhaustive.items()
            ):

                longest = 1
                current = 1

                for first, second in zip(
                    candidate,
                    candidate[1:]
                ):

                    if second == first + 1:

                        current += 1

                    else:

                        current = 1

                    longest = max(
                        longest,
                        current
                    )

                if longest <= max_run:

                    allowed[candidate] = (
                        probability
                    )

            if not allowed:
                continue

            expected = max(
                allowed.values()
            )

            (
                best_indices,
                best_probability,
                checked,
                allowed_count
            ) = exact_absorption_map(
                initial,
                association,
                interaction,
                selected=selected,
                max_run=max_run,
                batch_size=13
            )

            if checked != len(exhaustive):

                raise ArithmeticError(
                    "Pogresan broj apsorpcionih stanja."
                )

            if allowed_count != len(allowed):

                raise ArithmeticError(
                    "Pogresan broj dozvoljenih stanja."
                )

            if best_indices not in allowed:

                raise ArithmeticError(
                    "Izabrano nedozvoljeno stanje."
                )

            if not math.isclose(
                best_probability,
                expected,
                abs_tol=TOL,
                rel_tol=1.0e-10
            ):

                raise ArithmeticError(
                    "Apsorpcioni maksimum nije ispravan."
                )

            if not math.isclose(
                allowed[best_indices],
                best_probability,
                abs_tol=TOL,
                rel_tol=1.0e-10
            ):

                raise ArithmeticError(
                    "Rekonstrukcija apsorpcione mase nije ispravna."
                )


# ============================================================
# 23. PROVERA DOZVOLJENE NEXT KOMBINACIJE
# ============================================================

def longest_run(numbers):

    numbers = tuple(
        sorted(int(value) for value in numbers)
    )

    if not numbers:
        return 0

    current = 1
    longest = 1

    for first, second in zip(
        numbers,
        numbers[1:]
    ):

        if second == first + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current
        )

    return longest


def validate_prediction(numbers):

    if len(numbers) != K:

        raise ArithmeticError(
            "NEXT nema sedam brojeva."
        )

    if len(set(numbers)) != K:

        raise ArithmeticError(
            "NEXT sadrzi ponovljene brojeve."
        )

    if min(numbers) < 1 or max(numbers) > N:

        raise ArithmeticError(
            "NEXT je izvan opsega 1-39."
        )

    if longest_run(numbers) > MAX_RUN:

        raise ArithmeticError(
            "NEXT sadrzi vise od cetiri uzastopna broja."
        )


# ============================================================
# 24. ZAVRSNO UCENJE NA CELOJ ISTORIJI
#
# Svih T-1 vremenskih prelaza ulazi u zavrsni model.
#
# Poslednje poznato kolo predstavlja pocetni
# istorijski uslov.
#
# Qiskit formira oba tranziciona jezgra.
#
# Egzaktna propagacija daje apsorpcione
# verovatnoce kompletnih sedmorki.
# ============================================================

def final_next(
    states,
    parameters
):

    empirical = learn_empirical_kernels(
        states
    )

    kernels = quantum_transition_kernels(
        empirical,
        parameters.temporal_angle,
        parameters.association_angle,
        verify=True
    )

    initial = initial_distributions(
        states[-1:],
        kernels
    )[0]

    (
        indices,
        probability,
        checked,
        allowed_count
    ) = exact_absorption_map(
        initial,
        kernels.association,
        parameters.interaction,
        selected=K,
        max_run=MAX_RUN,
        batch_size=STATE_BATCH,
        details=DETAILS
    )

    if checked != TOTAL_COMBINATIONS:

        raise ArithmeticError(
            "Nije pregledan ceo prostor NEXT kombinacija."
        )

    prediction = tuple(
        index + 1
        for index in indices
    )

    validate_prediction(
        prediction
    )

    # --------------------------------------------------------
    # Nezavisna provera preko svih 5040 putanja.
    # --------------------------------------------------------

    direct_probability, path_count = (
        exhaustive_path_probability(
            initial,
            kernels.association,
            parameters.interaction,
            indices
        )
    )

    if path_count != TOTAL_PATHS:

        raise ArithmeticError(
            "Nisu proverene sve putanje izabrane kombinacije."
        )

    if not math.isclose(
        direct_probability,
        probability,
        abs_tol=1.0e-16,
        rel_tol=1.0e-9
    ):

        raise ArithmeticError(
            "Egzaktna suma putanja se razlikuje od dekodera."
        )

    # --------------------------------------------------------
    # Provera metode koja se koristi za validaciju i test.
    # --------------------------------------------------------

    observed_probability = (
        observed_absorption_probabilities(
            initial[None, :],
            kernels.association,
            parameters.interaction,
            np.asarray(
                [indices],
                dtype=np.int64
            )
        )[0]
    )

    if not math.isclose(
        float(observed_probability),
        probability,
        abs_tol=1.0e-16,
        rel_tol=1.0e-9
    ):

        raise ArithmeticError(
            "Validaciona i zavrsna apsorpciona metoda se razlikuju."
        )

    if DETAILS:

        print()
        print("Zavrsna Markov dijagnostika")

        print(
            f"Istorijskih kola: {len(states)}"
        )

        print(
            f"Istorijskih prelaza: {len(states) - 1}"
        )

        print(
            f"Vremenski kvantni ugao: "
            f"{parameters.temporal_angle:.6f}"
        )

        print(
            f"Unutrasnji kvantni ugao: "
            f"{parameters.association_angle:.6f}"
        )

        print(
            f"Interakcija: "
            f"{parameters.interaction:.6f}"
        )

        print(
            f"Apsorpcionih stanja: "
            f"{checked}"
        )

        print(
            f"Dozvoljenih stanja: "
            f"{allowed_count}"
        )

        print(
            f"Provereno putanja: "
            f"{path_count}"
        )

        print(
            f"NEXT P: "
            f"{probability:.12e}"
        )

        print(
            f"NEXT log P: "
            f"{math.log(probability):.10f}"
        )

        print(
            f"Najduzi uzastopni niz: "
            f"{longest_run(prediction)}"
        )

    return (
        prediction,
        probability,
        initial,
        kernels.association
    )


# ============================================================
# 25. OBRADA JEDNOG CSV-a
# ============================================================

def process_file(path):

    draws = load_csv(
        path
    )

    states = encode_draws(
        draws
    )

    train_end, validation_end = (
        chronological_split(
            len(states)
        )
    )

    parameters, validation_nll = (
        select_parameters(
            states,
            draws,
            train_end,
            validation_end
        )
    )

    test_nll = evaluate_test(
        states,
        draws,
        validation_end,
        parameters
    )

    (
        prediction,
        probability,
        initial,
        association
    ) = final_next(
        states,
        parameters
    )

    return Result(
        filename=path.name,
        parameters=parameters,
        validation_nll=validation_nll,
        test_nll=test_nll,
        prediction=prediction,
        probability=probability,
        initial_distribution=initial,
        association=association
    )


# ============================================================
# 26. PROVERA ISTIH NEXT KOMBINACIJA
#
# Porede se:
#
# - pocetne tranzicione raspodele
# - unutrasnja kvantna jezgra
# - nauceni parametri
# - apsorpcione verovatnoce
#
# Rezultati se ne menjaju vestacki.
# ============================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.prediction != second.prediction:
            continue

        initial_difference = float(
            np.max(
                np.abs(
                    first.initial_distribution
                    -
                    second.initial_distribution
                )
            )
        )

        association_difference = float(
            np.max(
                np.abs(
                    first.association
                    -
                    second.association
                )
            )
        )

        probability_difference = abs(
            first.probability
            -
            second.probability
        )

        same_parameters = (
            first.parameters
            ==
            second.parameters
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if (
            initial_difference <= TOL
            and association_difference <= TOL
            and same_parameters
        ):

            print(
                "Upozorenje: gotovo identicni Markovljevi modeli."
            )

        else:

            print(
                "Razlicite tranzicione raspodele imaju isti maksimum."
            )

        if DETAILS:

            print(
                f"Razlika pocetnih raspodela: "
                f"{initial_difference:.12e}"
            )

            print(
                f"Razlika jezgra: "
                f"{association_difference:.12e}"
            )

            print(
                f"Razlika apsorpcione mase: "
                f"{probability_difference:.12e}"
            )


# ============================================================
# 27. KRATAK ISPIS
# ============================================================

def print_result(result):

    formatted = " ".join(
        f"{number:02d}"
        for number in result.prediction
    )

    print()
    print(result.filename)

    print(
        f"VALIDACIJA | NLL "
        f"{result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL "
        f"{result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {formatted}"
    )


# ============================================================
# 28. MAIN
# ============================================================

def main():

    print("=" * 66)
    print("Quantum Markov Chains V1")
    print("Qiskit Transition Kernels | Absorbing Markov Chain")
    print("Exact Subset Propagation | 5040 Paths per Combination")
    print("=" * 66)

    verify_combinatorial_indexing()

    verify_quantum_kernels()

    verify_absorption_decoder()

    if DETAILS:

        print("Kombinatorno indeksiranje: OK")
        print("Qiskit tranziciona jezgra: OK")
        print("Apsorpciona normalizacija: OK")
        print("Egzaktni maksimum: OK")

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_duplicate_predictions(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Markov Chains V1
Qiskit Transition Kernels | Absorbing Markov Chain
Exact Subset Propagation | 5040 Paths per Combination
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.54607375
TEST       | NLL 16.54542804
NEXT       | 07 08 11 23 26 33 34

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.55956548
TEST       | NLL 16.54730928
NEXT       | 08 16 21 22 23 35 39

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.56912853
TEST       | NLL 16.55018217
NEXT       | 02 07 08 11 23 26 34

==================================================================
"""



"""
Apsorbujući Markovljev lanac.
- Početno stanje određuje poslednja poznata kombinacija.
- Iz istorijskih prelaza učim verovatnoće promene stanja.
- Qiskit kontrolisanim rotacijama propagira amplitude između stanja.
- Svaka kompletirana sedmorka predstavlja apsorbujuće stanje.
- NEXT biram prema ukupnoj verovatnoći svih putanja koje vode do iste sedmorke.
Posebnost metode je akumulacija verovatnoća različitih putanja do zajedničkog konačnog ishoda.


Za svaku sedmorku treba sabrati 5.040 redosleda. 
Računam ih preko zajedničkih međustanja, tako da se svaki podskup obrađuje jednom. 
Za završni NEXT ukupna masa svih sedmorki i poredjenje verovatnoće izabrane sedmorke sa direktnim sabiranjem svih njenih redosleda.


V1 koristi apsorbujući Markovljev lanac sa 15.380.937 završnih stanja.
- Početna raspodela zavisi od poslednjeg poznatog kola.
- Qiskit amplitudama formira vremenske prelaze i međusobne veze brojeva.
- Svaki sledeći prelaz zavisi od već izabranog skupa.
- Sedam izabranih brojeva predstavlja apsorbujuće stanje.
- Za svaku sedmorku sabiraju se verovatnoće svih 5.040 mogućih redosleda.
- Završni dekoder koristi kombinatorno indeksiranje podskupova i egzaktno dinamičko programiranje.


Quantum deo — Qiskit simulacija sa osam qubita formira oba tranziciona jezgra. Njihove izlazne verovatnoće određuju sve naredne prelaze modela.

Klasični deo — procena istorijskih interakcija, hronološka validacija i sabiranje verovatnoća Markovljevih putanja.

Memorijska konstrukcija prilagođena je M1 sa 16 GB RAM-a. Završni sloj obrađuje se u grupama od 65.536 stanja.

Matematički sam pregledao rekurziju, normalizaciju i kombinatorno indeksiranje. Ugrađena je nezavisna provera svih 5.040 putanja izabrane sedmorke.
"""
