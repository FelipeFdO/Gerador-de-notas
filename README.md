# Gerador de Acordes por Visão Computacional e IA

Projeto desenvolvido na disciplina de **Física Computacional** que transforma uma webcam comum em um **sintetizador de acordes controlado por gestos das mãos** em tempo real. Combinando **MediaPipe HandLandmarker** e uma **Rede Neural Convolucional (`HandCNN`) em PyTorch**, o sistema reconhece de `0` a `5` dedos em cada mão (1 ou 2 mãos simultaneamente) e dispara acordes musicais com controle expressivo de **volume pela altura**, **sustain por inclinação**, **ataque por profundidade (empurrão)** e **3 timbres** (*Piano*, *Órgão* e *Dedilhado/Arpejo*).

---

## Funcionalidades

- **Reconhecimento bimanual (até 36 combinações):**
  - **Mão Esquerda (nota raiz / tom):** `1 = C (Dó)`, `2 = D (Ré)`, `3 = E (Mi)`, `4 = F (Fá)`, `5 = G (Sol)`, `0 = modo 1 mão`.
  - **Mão Direita (variação do acorde):** `1 = Maior`, `2 = Menor`, `3 = Sétima (7)`, `4 = Sétima Maior (maj7)`, `5 = Sus4`, `0 = Silêncio`.
- **Dois modos de classificação (`[M]`):**
  - **Geométrico:** contagem pelos ângulos/distâncias dos 21 pontos do MediaPipe.
  - **IA (`HandCNN`):** rede neural convolucional treinada com silhuetas `128×128` coletadas pelos próprios autores.
- **Expressividade musical em tempo real:**
  - **Volume pela altura (`Y`):** duas linhas horizontais na tela dividem o volume em *Alto*, *Médio* e *Baixo* (controlado pela mão principal).
  - **Pedal de Sustain por inclinação (`[S]`):** inclinar a mão (`> 22°`) sustenta o acorde continuamente; voltar a mão para a posição vertical solta a nota.
  - **Gatilho de profundidade (`[P]`):** empurrar a mão para frente (crescimento de `> 15%` no tamanho aparente da palma) re-dispara o acorde como se pressionasse a tecla novamente.
  - **3 Timbres sintetizados (`[T]`):** *Piano*, *Órgão* e *Dedilhado (Arpejo)*.
- **Áudio totalmente modular:** basta substituir os `.wav`/`.mp3` na pasta `sons/` ou editar `config_acordes.json`.
- **Painel lateral ao vivo (`[H]`):** exibe todas as combinações disponíveis e destaca o acorde tocando no momento.

---

## Controles na Janela da Câmera

| Tecla | Ação |
| :---: | :--- |
| **`M`** | Alterna entre modo **Geométrico** e **IA (CNN)** |
| **`T`** | Alterna o timbre (**Piano** → **Órgão** → **Dedilhado**) |
| **`S`** | Alterna o Sustain (**Por inclinação** ↔ **Sempre ON**) |
| **`P`** | Liga/desliga o gatilho de ataque por **empurrão (profundidade)** |
| **`H`** | Mostra/oculta o **Guia de Acordes** lateral |
| **`F`** | Inverte o **espelhamento horizontal** da câmera |
| **`Q`** | Encerra o programa |

---

## Estrutura do Projeto

```text
Gerador de acordes/
├── Dados/Mao/                  # Base inicial externa (12.006 silhuetas 128x128)
├── kit_coleta_amigos/          # Kit leve e portatil para coleta colaborativa
│   ├── coletar_dados.py        # Coletor de silhuetas via webcam (sem PyTorch)
│   ├── iniciar_coleta.bat      # Auto-instalador de Python + deps para amigos
│   ├── hand_landmarker.task    # Modelo MediaPipe
│   └── Dados_Coletados/        # Base propria coletada (2.556+ imagens)
├── modelos/
│   ├── hand_cnn.pth            # Pesos treinados da HandCNN
│   └── hand_landmarker.task    # Modelo oficial MediaPipe HandLandmarker
├── sons/                       # Acordes .wav (Piano, orgao/ e arpejo/)
├── src/
│   ├── app_webcam.py           # Aplicacao principal em tempo real
│   ├── audio.py                # Gerenciador de audio (pygame.mixer)
│   ├── dataset.py              # Carregamento e divisao estratificada do dataset
│   ├── gerar_sons.py           # Sintetizador de acordes (NumPy + SciPy)
│   ├── modelo.py               # Arquitetura da rede HandCNN (PyTorch)
│   └── treinar.py              # Script de treinamento e validacao
├── config_acordes.json         # Mapeamento configuravel gestos -> arquivos de audio
├── iniciar_camera.bat          # Inicializador autossuficiente (verifica tudo e abre)
├── treinar_modelo.bat          # Atalho para re-treinar a IA com novos dados
├── RELATORIO_PROJETO.md        # Relatorio tecnico e discussao academica
└── requirements.txt            # Dependencias Python
```

---

## Como Executar (Windows)

### Forma rápida (recomendada para apresentação)
Dê um **duplo clique** em `iniciar_camera.bat`. Ele verifica automaticamente:
1. Se o Python 3.12 está instalado (e instala caso falte);
2. Se todas as bibliotecas de `requirements.txt` estão instaladas;
3. Se o modelo `hand_landmarker.task` e os áudios em `sons/` existem;
4. Se o modelo `modelos/hand_cnn.pth` já foi treinado (e treina automaticamente se necessário).

### Forma manual (terminal)
```bash
pip install -r requirements.txt
python src/gerar_sons.py
python src/treinar.py
python src/app_webcam.py
```

---

## Bases de Imagens (Dataset) e Re-treinamento

As bases completas de imagens usadas nos experimentos estão disponíveis no Google Drive:
- **[Acessar Bases de Imagens no Google Drive](https://drive.google.com/drive/folders/173zo6Y7tuHGPR5r2Pa1iWQtV7Miz9BXu)** (`Dados_Coletados_Equipe.zip` com 6.161 imagens próprias e `Dados_Mao_Externa.zip` com 12.006 imagens externas).

Para coletar novos dados e re-treinar:
1. Envie a pasta `kit_coleta_amigos/` compactada para colaboradores — o `iniciar_coleta.bat` instala Python e dependências leves automaticamente.
2. Coloque as imagens `.png` geradas em `kit_coleta_amigos/Dados_Coletados/`.
3. Dê um duplo clique em `treinar_modelo.bat` (ou execute `python src/treinar.py`).

---

## Tecnologias e Auxílio de IA

- **Linguagem:** Python 3.12
- **Visão Computacional e IA:** OpenCV, MediaPipe Tasks (`HandLandmarker`), PyTorch (`HandCNN`)
- **Áudio e Síntese:** NumPy, SciPy, Pygame (`pygame.mixer`)
- **Auxílio no desenvolvimento:** Google **Gemini** (via **Antigravity**)
