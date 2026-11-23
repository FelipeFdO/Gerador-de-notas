"""Gerenciador de audio modular baseado em config_acordes.json e pygame.mixer."""

import json
from pathlib import Path
from typing import Optional
import pygame


TIMBRES = [
    ("Piano", ""),
    ("Orgao", "orgao"),
    ("Dedilhado", "arpejo"),
]


class TocadorAcordes:
    """Carrega os sons configurados em config_acordes.json, suportando timbres, sustain e volume."""

    def __init__(self, caminho_config: Path) -> None:
        self.raiz = caminho_config.parent
        with open(caminho_config, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
        pygame.mixer.set_num_channels(16)

        self.acordes: dict[str, dict] = self.config.get("acordes", {})
        self.timbre_idx = 0
        self.sons_carregados: dict[str, Optional[pygame.mixer.Sound]] = {}
        self.ultimo_gesto: Optional[str] = None
        self.canal_atual: Optional[pygame.mixer.Channel] = None
        self.volume_atual: float = 0.85
        self._carregar_sons()

    @property
    def nome_timbre(self) -> str:
        return TIMBRES[self.timbre_idx][0]

    def _carregar_sons(self) -> None:
        _, subpasta = TIMBRES[self.timbre_idx]
        self.sons_carregados.clear()

        for chave, info in self.acordes.items():
            arquivo = info.get("arquivo")
            if not arquivo:
                self.sons_carregados[chave] = None
                continue

            caminho_padrao = self.raiz / arquivo
            if subpasta:
                caminho_timbre = caminho_padrao.parent / subpasta / caminho_padrao.name
                caminho_som = caminho_timbre if caminho_timbre.exists() else caminho_padrao
            else:
                caminho_som = caminho_padrao

            if caminho_som.exists():
                self.sons_carregados[chave] = pygame.mixer.Sound(str(caminho_som))
            else:
                print(f"[AVISO] Arquivo de som nao encontrado para '{chave}': {caminho_som}")
                self.sons_carregados[chave] = None

    def trocar_timbre(self) -> str:
        """Alterna entre Piano, Orgao e Dedilhado."""
        if self.canal_atual is not None:
            self.canal_atual.fadeout(150)
            self.canal_atual = None
        self.ultimo_gesto = None
        self.timbre_idx = (self.timbre_idx + 1) % len(TIMBRES)
        self._carregar_sons()
        return self.nome_timbre

    def definir_volume(self, volume: float) -> None:
        self.volume_atual = max(0.1, min(1.0, volume))
        if self.canal_atual is not None:
            self.canal_atual.set_volume(self.volume_atual)

    def obter_nome(self, chave: str) -> str:
        info = self.acordes.get(chave)
        return info.get("nome", chave) if info else "Nao mapeado"

    def tocar_se_mudou(
        self,
        chave: str,
        forcar: bool = False,
        sustain: bool = True,
        volume: Optional[float] = None,
    ) -> str:
        """Toca ou sustenta o acorde; se sustain=True segura em loop, se False toca uma vez."""
        if volume is not None:
            self.definir_volume(volume)

        if chave == self.ultimo_gesto and not forcar:
            return self.obter_nome(chave)

        self.ultimo_gesto = chave
        if self.canal_atual is not None:
            self.canal_atual.fadeout(250)
            self.canal_atual = None

        som = self.sons_carregados.get(chave)
        if som is not None:
            loops = -1 if sustain else 0
            self.canal_atual = som.play(loops=loops, fade_ms=30)
            if self.canal_atual is not None:
                self.canal_atual.set_volume(self.volume_atual)
        return self.obter_nome(chave)

    def fechar(self) -> None:
        pygame.mixer.quit()
