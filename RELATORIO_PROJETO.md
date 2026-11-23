# Relatório Técnico: Gerador de Acordes por Visão Computacional e Inteligência Artificial

**Disciplina:** Física Computacional  
**Auxílio de IA utilizado:** Google **Gemini** (via plataforma **Antigravity**)  

---

## 1. Resumo e Objetivo do Projeto

Este projeto desenvolve um **instrumento musical virtual sem contato físico** capaz de reconhecer gestos das duas mãos por meio de uma webcam comum e sintetizar acordes musicais em tempo real. Além da classificação dos gestos (`0` a `5` dedos por mão, totalizando até **36 combinações**), o sistema traduz grandezas físicas extraídas do movimento da mão — **posição vertical**, **inclinação angular** e **variação de profundidade** — em expressividade musical (volume, *sustain* e ataque de tecla).

---

## 2. Ferramentas e Tecnologias Utilizadas

| Ferramenta | Papel no Projeto |
| :--- | :--- |
| **Python 3.12** | Linguagem principal de desenvolvimento e integração. |
| **OpenCV (`cv2`)** | Captura de vídeo da webcam, espelhamento, desenho do esqueleto da mão, painel lateral de acordes e codificação das imagens `.png`. |
| **MediaPipe Tasks (`HandLandmarker`)** | Detecção de até 2 mãos e estimação dos **21 pontos anatômicos** (*landmarks*) em tempo real no modo contínuo (`RunningMode.VIDEO`). |
| **PyTorch (`torch` / `torchvision`)** | Construção, treinamento e inferência da Rede Neural Convolucional (`HandCNN`) para classificação das silhuetas `128×128`. |
| **NumPy & SciPy (`scipy.io.wavfile`)** | Síntese sonora aditiva (fundamental + série harmônica + envelope ADSR) e geração dos arquivos `.wav` em 3 timbres (*Piano*, *Órgão* e *Dedilhado*). |
| **Pygame (`pygame.mixer`)** | Reprodução de áudio de baixa latência com suporte a *loop* contínuo (*sustain*), *fade-in*, *fade-out* e controle dinâmico de volume. |
| **Pillow (`PIL`)** | Carregamento e padronização das imagens em escala de cinza durante o treinamento. |
| **GitHub** | Versionamento, documentação (`README.md`) e compartilhamento do código-fonte. |
| **Google Gemini (via Antigravity)** | Assistência técnica no planejamento da arquitetura, depuração de erros de ambiente/câmera, otimização do treinamento em CPU e documentação. |

---

## 3. Passo a Passo do Desenvolvimento

### Etapa 1: Análise da Base de Dados Externa (`Dados/Mao`)
Inicialmente, avaliamos a base já disponível no diretório `Dados/Mao/`, composta por **12.006 imagens** (`128×128` pixels, 1 canal em escala de cinza), perfeitamente balanceadas em 6 classes (`0` a `5` dedos, com 2.001 amostras por classe).

### Etapa 2: Arquitetura da Rede Neural (`HandCNN`) e Otimização em CPU
Projetamos uma CNN compacta em PyTorch (`src/modelo.py`) com 4 blocos convolucionais (`1 → 16 → 32 → 64 → 128` canais, `BatchNorm2d`, `ReLU`, `MaxPool2d`), `AdaptiveAvgPool2d(4, 4)` e classificador denso com `Dropout`.
- Como o ambiente executava PyTorch em CPU (`2.15.0+cpu`), otimizamos o `src/dataset.py` para pré-carregar todas as imagens em RAM como `uint8` (~196 MB), eliminando gargalos de leitura em disco e permitindo treinamento rápido.
- Na base `Dados/Mao`, o modelo atingiu **100,00%** de acurácia de validação (`Val Loss: 0.0003` na época 5).

### Etapa 3: Testes em Tempo Real e Diagnóstico de Problemas Reais
Ao conectar a webcam (via DroidCam) e executar o sistema ao vivo, identificamos desafios práticos importantes:
1. **Incompatibilidade de API e Caminho com Acento:** A versão `1.2.3` do `mediapipe` removeu `mp.solutions`, exigindo migração para `mediapipe.tasks.python.vision.HandLandmarker`. Além disso, caminhos com acentuação no Windows (`Física Computacional`) causavam falha de leitura em C++; resolvemos carregando o modelo em memória (`model_asset_buffer`) e salvando imagens com `cv2.imencode().tofile()`.
2. **Timestamp Monotônico e Estabilidade:** No modo `VIDEO`, quadros consecutivos no mesmo milissegundo geravam `ValueError`; garantimos incremento estrito de `timestamp_ms` e tolerância a quadros vazios na inicialização da câmera.
3. **Diferença de Domínio (*Domain Shift*):** Embora o modelo tivesse 100% de acurácia na base da internet, ao vivo a silhueta reconstruída pelos pontos do MediaPipe tinha dedos mais finos e palma menor do que as mãos segmentadas de `Dados/Mao`, causando confusões (ex.: mão aberta de 5 dedos classificada como 3).

### Etapa 4: Criação do Banco de Dados Próprio e Coleta Colaborativa
Para resolver o *domain shift*, criamos um kit leve e independente (`kit_coleta_amigos/`) contendo um coletor via webcam (`coletar_dados.py`) que **não exige PyTorch nem Pygame** e instala Python/dependências automaticamente (`iniciar_coleta.bat`).
- Coletamos ao todo **6.161 imagens próprias** com **5 participantes** (`felipe`: 1.319; `bruno`: 1.237; `marcela`: 1.212; `silas`: 1.211; `raphaela`: 1.182), distribuídas entre as 6 classes (`0`: 1.018; `1`: 1.055; `2`: 816; `3`: 1.066; `4`: 1.165; `5`: 1.041), utilizando **exatamente a mesma função geradora de silhuetas** da aplicação ao vivo.
- Tanto a base externa quanto a base própria estão arquivadas para download no **[Google Drive (Imagens Gerador de Acordes)](https://drive.google.com/drive/folders/173zo6Y7tuHGPR5r2Pa1iWQtV7Miz9BXu)**.
- Na primeira rodada com 2 participantes (2.556 imagens, 5 épocas), a acurácia de validação atingiu **94,30%**. Com a expansão para 5 participantes (6.161 imagens) e 10 épocas (`treinar_modelo.bat`), o modelo final convergiu para **96,10%** na validação sem *overfitting*.

### Etapa 5: Síntese Sonora e Controles Físicos de Expressividade
- **Síntese Aditiva (`src/gerar_sons.py`):** Geramos 25 acordes em 3 timbres distintos (*Piano*, *Órgão* contínuo e *Dedilhado/Arpejo* com atraso de `95 ms` entre notas), aplicando série harmônica e envelope ADSR para evitar cliques.
- **Mapeamento Espacial e Físico (`src/app_webcam.py`):**
  - **Volume pela altura (`Y`):** duas linhas horizontais dividem a tela em faixas (*Alto*, *Médio*, *Baixo*), modulando o ganho da mão principal em tempo real (`30%` a `100%`).
  - **Pedal de Sustain por Inclinação:** mede o ângulo do vetor pulso → base do dedo médio; inclinar a mão (`> 22°`) sustenta o acorde continuamente, enquanto mantê-la vertical toca com decaimento natural.
  - **Gatilho de Profundidade (Empurrão):** estima a aproximação da mão pelo crescimento súbito (`> 15%`) do tamanho aparente da palma em 2D, disparando novamente o ataque da tecla.
  - **Painel Guia Lateral e Autossuficiência:** barra lateral exibindo ao vivo as combinações disponíveis e `iniciar_camera.bat` verificando/instalando automaticamente Python, bibliotecas, modelo MediaPipe, áudios e treinamento.

---

## 4. Histórico Comparativo dos Treinamentos

Ao longo do desenvolvimento, executamos três ciclos principais de treinamento da `HandCNN` para validar a qualidade dos dados e o comportamento de convergência:

| Ciclo | Base de Dados | Total de Imagens (Treino / Val) | Épocas | Melhor Acurácia (Val) | Val Loss Final | Observação Principal |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1º Treino** | `Dados/Mao` (Externa) | 12.006 (9.606 / 2.400) | 5 | `100,00%` | `0.0003` | Sofreu *domain shift* ao vivo com silhuetas do MediaPipe. |
| **2º Treino** | `Dados_Coletados` (2 pessoas) | 2.556 (2.047 / 509) | 5 | `94,30%` | `0.2475` | Alinhou treino e câmera; ainda estava em curva ascendente na época 5. |
| **3º Treino (Final)** | `Dados_Coletados` (5 pessoas) | **6.161** (4.930 / 1.231) | 10 | **`96,10%`** | **`0.1384`** | Generalização sólida entre `felipe`, `bruno`, `marcela`, `silas` e `raphaela`. |

### Curva de Aprendizado do Modelo Final (10 Épocas)

![Curva de Treinamento da HandCNN](modelos/curva_treinamento.png)

Observa-se no gráfico gerado automaticamente pelo `src/treinar.py` que a acurácia de treino (`95,68%`) e de validação (`96,10%`) caminham juntas até a época 10, com queda consistente da *Cross-Entropy Loss* (`0.1381` no treino e `0.1384` na validação), demonstrando **ausência de *overfitting*** e boa capacidade de generalização entre diferentes pessoas e câmeras.

---

## 5. Decisões de Projeto e Justificativas

### 5.1. Por que criar nosso próprio banco de dados em vez de usar apenas o da internet?
O uso exclusivo da base externa (`Dados/Mao`) sofreu de **Domain Shift (mudança de domínio)**: as imagens da internet foram segmentadas por um método diferente, com mãos maiores, encostadas na borda inferior e proporções de dedos distintas das geradas em tempo real pelo MediaPipe. Além disso, dados coletados por apenas uma fonte não capturam a variação real de câmeras e mãos dos usuários. Ao criar nossa própria base (`Dados_Coletados`) com o **mesmo pipeline de pré-processamento da inferência** e com **5 participantes** (`felipe`, `bruno`, `marcela`, `silas` e `raphaela`), garantimos coerência visual entre treino e uso real.

### 5.2. Por que usar IA (CNN) e este método híbrido em vez de apenas telemetria pura?
Um sistema baseado **apenas em telemetria/regras geométricas** (comparar distâncias ou ângulos entre pontas e articulações dos dedos) funciona bem para contagem simples de dedos esticados, mas possui limitações importantes:
1. **Rigidez das regras manuais:** cada novo gesto (como sinais específicos, posturas inclinadas ou gestos que não sejam apenas "contar dedos") exige escrever novas fórmulas geométricas e limiares empíricos difíceis de calibrar.
2. **Escalabilidade e generalização:** com a abordagem híbrida (**MediaPipe como extrator de silhueta canônica + `HandCNN` como classificador**), o MediaPipe elimina a influência de fundo complexo, sombras e cor de pele (gerando uma máscara binária limpa `128×128`), enquanto a **CNN aprende automaticamente os padrões espaciais** a partir dos dados. Para ensinar novos gestos no futuro, basta coletar mais exemplos e re-treinar, sem alterar a lógica do programa.
3. **Comparação didática:** mantivemos no projeto a tecla **`M`** para alternar ao vivo entre o modo **Geométrico** e o modo **IA (`HandCNN`)**, permitindo demonstrar na apresentação o comportamento de ambas as abordagens.

---

## 6. Discussão e Trabalhos Relacionados

A construção de instrumentos musicais virtuais baseados em visão computacional (*Air Pianos* e controladores gestuais) é uma área ativa na interseção entre Interação Humano-Computador (IHC), Visão Computacional e Computação Musical. Na literatura e em projetos de código aberto, destacam-se abordagens semelhantes:

- **Pianos Virtuais com OpenCV e MediaPipe:** Projetos como *Virtual_Piano_Using_Hand_Gesture_Recognition* (`sherlannn`, GitHub — utilizando OpenCV, MediaPipe e `rtmidi`), *Virtual_Piano_With_Computer_Vision* (`kunal0230`, GitHub — usando MediaPipe e Pygame com detecção de borda) e *AirPiano* (`codyandersan`, GitHub) utilizam a detecção dos 21 pontos do MediaPipe para mapear regiões espaciais da tela como teclas virtuais, disparando notas MIDI ou arquivos de áudio quando o dedo indicador cruza um limiar vertical.
- **Estudos Acadêmicos sobre Rastreamento em Tempo Real:** Trabalhos como *"AR Piano Playing Using Real-Time Hand Tracking"* e publicações técnicas da arquitetura *MediaPipe Hands* analisam a viabilidade de rastreamento em CPU em tempo real, destacando dois desafios centrais dessa categoria de sistemas: **latência** entre o movimento físico e o retorno sonoro, e **ausência de feedback tátil** ao tocar "no ar".

### Diferenciais do Nosso Projeto em Relação aos Trabalhos Citados
Enquanto a maioria dos pianos virtuais encontrados foca em **colisão espacial 2D** (tocar caixas desenhadas na tela para disparar notas individuais), o nosso projeto inova em três frentes:
1. **Arquitetura Híbrida para Acordes Bimanuais:** combina o rastreamento do MediaPipe com uma CNN própria (`HandCNN`) para mapear **36 combinações bimanuais** (mão esquerda define a nota raiz/tom; mão direita define a qualidade harmônica do acorde), reduzindo a fadiga de acertar teclas pequenas no ar.
2. **Feedback Visual e Guia Harmônico Integrado:** inclui painel lateral dinâmico com as combinações possíveis e linhas de referência de altura, compensando a falta de feedback tátil.
3. **Mapeamento Físico Contínuo:** utiliza inclinação angular da palma como pedal de *sustain* e variação do tamanho aparente da palma em 2D como gatilho de profundidade (re-ataque da tecla), aproximando a experiência gestual da física de um instrumento real.

---

## 7. Conclusão e Trabalhos Futuros

O projeto demonstrou com sucesso que é possível construir um gerador de acordes expressivo, portátil e de baixo custo usando apenas uma webcam comum e algoritmos modernos de Visão Computacional e Deep Learning em CPU. Como próximos passos naturais, destacam-se:
- Substituição dos áudios sintetizados por *samples* gravados de um piano acústico real (via `config_acordes.json`);
- Ampliação da base colaborativa com mais participantes e aumento das classes para incluir acordes menores relativos e inversões;
- Implementação da "trava de acorde" por gesto de pinça (polegar + indicador) e suporte a saída MIDI nativa para integração com DAWs profissionais.
