"""Sintetiza arquivos .wav de acordes em 3 timbres: Piano (padrao), Orgao e Dedilhado (Arpejo).

Quando voce tiver gravacoes reais de piano, basta substituir os arquivos em 'sons/'
ou editar 'config_acordes.json'.
"""

from pathlib import Path
import numpy as np
from scipy.io import wavfile

SAMPLE_RATE = 44100
DURATION_SEC = 2.0

NOTAS_BASE = {
    "C": 261.63,
    "D": 293.66,
    "E": 329.63,
    "F": 349.23,
    "G": 392.00,
}

TIPOS_ACORDE = {
    "maior": [0, 4, 7],
    "menor": [0, 3, 7],
    "7": [0, 4, 7, 10],
    "maj7": [0, 4, 7, 11],
    "sus4": [0, 5, 7],
}

ACORDES_PARA_GERAR = {
    "C_maior.wav": ("C", "maior"),
    "Cm_menor.wav": ("C", "menor"),
    "C7.wav": ("C", "7"),
    "Cmaj7.wav": ("C", "maj7"),
    "Csus4.wav": ("C", "sus4"),
    "D_maior.wav": ("D", "maior"),
    "Dm_menor.wav": ("D", "menor"),
    "D7.wav": ("D", "7"),
    "Dmaj7.wav": ("D", "maj7"),
    "Dsus4.wav": ("D", "sus4"),
    "E_maior.wav": ("E", "maior"),
    "Em_menor.wav": ("E", "menor"),
    "E7.wav": ("E", "7"),
    "Emaj7.wav": ("E", "maj7"),
    "Esus4.wav": ("E", "sus4"),
    "F_maior.wav": ("F", "maior"),
    "Fm_menor.wav": ("F", "menor"),
    "F7.wav": ("F", "7"),
    "Fmaj7.wav": ("F", "maj7"),
    "Fsus4.wav": ("F", "sus4"),
    "G_maior.wav": ("G", "maior"),
    "Gm_menor.wav": ("G", "menor"),
    "G7.wav": ("G", "7"),
    "Gmaj7.wav": ("G", "maj7"),
    "Gsus4.wav": ("G", "sus4"),
}


def nota_piano(freq: float, t: np.ndarray) -> np.ndarray:
    sinal = (
        1.00 * np.sin(2 * np.pi * freq * t)
        + 0.45 * np.sin(2 * np.pi * (2 * freq) * t) * np.exp(-1.5 * t)
        + 0.20 * np.sin(2 * np.pi * (3 * freq) * t) * np.exp(-2.5 * t)
        + 0.08 * np.sin(2 * np.pi * (4 * freq) * t) * np.exp(-3.5 * t)
    )
    return sinal * np.exp(-1.4 * t)


def nota_orgao(freq: float, t: np.ndarray) -> np.ndarray:
    """Som continuo (sem decaimento) ideal para segurar notas em loop."""
    return (
        1.00 * np.sin(2 * np.pi * freq * t)
        + 0.50 * np.sin(2 * np.pi * (2 * freq) * t)
        + 0.25 * np.sin(2 * np.pi * (3 * freq) * t)
        + 0.12 * np.sin(2 * np.pi * (0.5 * freq) * t)
    )


def envelope_adsr(n_samples: int, sr: int, attack_s: float = 0.015, release_s: float = 0.25) -> np.ndarray:
    env = np.ones(n_samples, dtype=np.float64)
    attack = int(attack_s * sr)
    release = int(release_s * sr)
    if attack > 0:
        env[:attack] = np.linspace(0.0, 1.0, attack)
    if release > 0 and release < n_samples:
        env[-release:] = np.linspace(1.0, 0.0, release)
    return env


def normalizar_int16(mix: np.ndarray) -> np.ndarray:
    pico = np.max(np.abs(mix))
    if pico > 0:
        mix = mix / pico * 0.85
    return (mix * 32767).astype(np.int16)


def sintetizar_acorde_piano(raiz: str, tipo: str) -> np.ndarray:
    t = np.linspace(0, DURATION_SEC, int(SAMPLE_RATE * DURATION_SEC), endpoint=False)
    freq_raiz = NOTAS_BASE[raiz]
    mix = 0.65 * nota_piano(freq_raiz / 2.0, t)
    for semitons in TIPOS_ACORDE[tipo]:
        mix += nota_piano(freq_raiz * (2.0 ** (semitons / 12.0)), t)
    mix *= envelope_adsr(len(t), SAMPLE_RATE)
    return normalizar_int16(mix)


def sintetizar_acorde_orgao(raiz: str, tipo: str) -> np.ndarray:
    # Numero inteiro de ciclos aproximado ou crossfade suave nas pontas
    t = np.linspace(0, DURATION_SEC, int(SAMPLE_RATE * DURATION_SEC), endpoint=False)
    freq_raiz = NOTAS_BASE[raiz]
    mix = 0.55 * nota_orgao(freq_raiz / 2.0, t)
    for semitons in TIPOS_ACORDE[tipo]:
        mix += nota_orgao(freq_raiz * (2.0 ** (semitons / 12.0)), t)
    mix *= envelope_adsr(len(t), SAMPLE_RATE, attack_s=0.04, release_s=0.04)
    return normalizar_int16(mix)


def sintetizar_acorde_arpejo(raiz: str, tipo: str) -> np.ndarray:
    """Dedilhado: dispara o baixo e depois cada nota do acorde a cada 95 ms."""
    t = np.linspace(0, DURATION_SEC, int(SAMPLE_RATE * DURATION_SEC), endpoint=False)
    freq_raiz = NOTAS_BASE[raiz]
    notas = [freq_raiz / 2.0] + [freq_raiz * (2.0 ** (s / 12.0)) for s in TIPOS_ACORDE[tipo]]

    mix = np.zeros_like(t)
    passo = int(0.095 * SAMPLE_RATE)
    for idx, freq in enumerate(notas):
        inicio = idx * passo
        if inicio >= len(t):
            break
        t_local = t[: len(t) - inicio]
        sinal = nota_piano(freq, t_local)
        ataque = min(int(0.01 * SAMPLE_RATE), len(sinal))
        if ataque > 0:
            sinal[:ataque] *= np.linspace(0.0, 1.0, ataque)
        mix[inicio:] += sinal

    mix *= envelope_adsr(len(t), SAMPLE_RATE, attack_s=0.005, release_s=0.20)
    return normalizar_int16(mix)


def main() -> None:
    raiz_projeto = Path(__file__).resolve().parent.parent
    pasta_sons = raiz_projeto / "sons"
    pasta_orgao = pasta_sons / "orgao"
    pasta_arpejo = pasta_sons / "arpejo"

    for p in (pasta_sons, pasta_orgao, pasta_arpejo):
        p.mkdir(parents=True, exist_ok=True)

    for nome_arquivo, (raiz, tipo) in ACORDES_PARA_GERAR.items():
        wavfile.write(pasta_sons / nome_arquivo, SAMPLE_RATE, sintetizar_acorde_piano(raiz, tipo))
        wavfile.write(pasta_orgao / nome_arquivo, SAMPLE_RATE, sintetizar_acorde_orgao(raiz, tipo))
        wavfile.write(pasta_arpejo / nome_arquivo, SAMPLE_RATE, sintetizar_acorde_arpejo(raiz, tipo))

    print(f"Gerados {len(ACORDES_PARA_GERAR)} acordes em 3 timbres: Piano, Orgao e Dedilhado (Arpejo).")


if __name__ == "__main__":
    main()
