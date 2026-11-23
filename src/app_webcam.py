"""Aplicacao em tempo real: webcam + deteccao de 1 ou 2 maos + HandCNN/Geometrico + audio."""

from collections import deque
from pathlib import Path
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import torch

from audio import TocadorAcordes
from modelo import HandCNN


CONEXOES_DEDOS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Polegar
    (0, 5), (5, 6), (6, 7), (7, 8),        # Indicador
    (0, 9), (9, 10), (10, 11), (11, 12),   # Medio
    (0, 13), (13, 14), (14, 15), (15, 16), # Anelar
    (0, 17), (17, 18), (18, 19), (19, 20), # Mindinho
]
PALMA_IDX = [0, 1, 2, 5, 9, 13, 17]


def desenhar_esqueleto(frame: np.ndarray, landmarks) -> None:
    """Desenha os 21 pontos e conexoes da mao no frame."""
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for i, j in CONEXOES_DEDOS:
        cv2.line(frame, pts[i], pts[j], (0, 220, 120), 2)
    for p in pts:
        cv2.circle(frame, p, 4, (255, 255, 255), -1)


def landmarks_para_silhueta(landmarks, tamanho: int = 128) -> np.ndarray:
    """Converte os 21 pontos da mao do MediaPipe em uma silhueta 128x128 (branco no preto)."""
    pts = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    span = max(float(max_xy[0] - min_xy[0]), float(max_xy[1] - min_xy[1]), 1e-4)

    margem = 0.12
    escala = (1.0 - 2 * margem) / span
    centro = (min_xy + max_xy) / 2.0
    pts_norm = (pts - centro) * escala + 0.5
    pts_px = np.clip((pts_norm * tamanho).astype(np.int32), 0, tamanho - 1)

    mascara = np.zeros((tamanho, tamanho), dtype=np.uint8)
    cv2.fillPoly(mascara, [pts_px[PALMA_IDX]], 255)

    espessura = max(6, int(tamanho * 0.08))
    for i, j in CONEXOES_DEDOS:
        cv2.line(mascara, tuple(pts_px[i]), tuple(pts_px[j]), 255, espessura)
    for p in pts_px:
        cv2.circle(mascara, tuple(p), espessura // 2, 255, -1)

    return mascara


def contar_dedos_geometrico(landmarks) -> int:
    """Conta dedos levantados (0..5) usando geometria dos 21 pontos (independe da mao esq/dir)."""
    # Polegar: compara distancia da ponta (4) ao mindinho base (17) vs articulacao (3) ao (17)
    p4 = np.array([landmarks[4].x, landmarks[4].y])
    p3 = np.array([landmarks[3].x, landmarks[3].y])
    p17 = np.array([landmarks[17].x, landmarks[17].y])
    dedos = 1 if np.linalg.norm(p4 - p17) > np.linalg.norm(p3 - p17) * 1.08 else 0

    # Outros 4 dedos: ponta mais distante do pulso (0) do que a articulacao PIP
    pulso = np.array([landmarks[0].x, landmarks[0].y])
    for tip_idx, pip_idx in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        p_tip = np.array([landmarks[tip_idx].x, landmarks[tip_idx].y])
        p_pip = np.array([landmarks[pip_idx].x, landmarks[pip_idx].y])
        if np.linalg.norm(p_tip - pulso) > np.linalg.norm(p_pip - pulso) * 1.05:
            dedos += 1

    return dedos


def tamanho_palma(landmarks) -> float:
    """Estima proximidade da camera pelo tamanho aparente da palma (pulso 0 ate base do medio 9)."""
    p0 = np.array([landmarks[0].x, landmarks[0].y])
    p9 = np.array([landmarks[9].x, landmarks[9].y])
    return float(np.linalg.norm(p9 - p0))


def inclinacao_mao_graus(landmarks) -> float:
    """Retorna o angulo de inclinacao da mao em graus (0 = vertical em pe, >22 = inclinada)."""
    dx = landmarks[9].x - landmarks[0].x
    dy = landmarks[0].y - landmarks[9].y  # positivo para cima
    return float(abs(np.degrees(np.arctan2(dx, max(dy, 1e-4)))))


def classificar_mascara(model: HandCNN, mascara: np.ndarray, device: torch.device) -> int:
    tensor = torch.from_numpy(mascara.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        return int(logits.argmax(dim=1).item())


def desenhar_painel_lateral(
    altura: int,
    dedos_esq: int,
    dedos_dir: int,
    tocador: TocadorAcordes,
) -> np.ndarray:
    """Cria um painel lateral com as combinacoes de acordes e destaque ao vivo."""
    largura = 340
    painel = np.full((altura, largura, 3), (24, 24, 28), dtype=np.uint8)

    cv2.putText(painel, "GUIA DE ACORDES", (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (120, 220, 255), 2)
    cv2.line(painel, (18, 46), (largura - 18, 46), (65, 65, 75), 1)

    cv2.putText(painel, "Mao Esq (Tom / Raiz):", (18, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    cv2.putText(painel, "0: 1 mao   1: C   2: D", (18, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 190), 1)
    cv2.putText(painel, "3: E       4: F   5: G", (18, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 190), 1)

    cv2.putText(painel, "Mao Dir (Variacao):", (18, 152),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    cv2.putText(painel, "1: Maior  2: Menor  3: 7", (18, 176),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 190), 1)
    cv2.putText(painel, "4: maj7   5: sus4", (18, 198),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 190), 1)

    cv2.line(painel, (18, 216), (largura - 18, 216), (65, 65, 75), 1)
    titulo_esq = "1 Mao (Esq=0):" if dedos_esq == 0 else f"Com Esq={dedos_esq}:"
    cv2.putText(painel, titulo_esq, (18, 244),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 220, 120), 2)

    y = 274
    for d in range(1, 6):
        chave = f"{dedos_esq}_{d}"
        nome = tocador.obter_nome(chave)
        ativo = d == dedos_dir
        if ativo:
            cv2.rectangle(painel, (12, y - 20), (largura - 12, y + 10), (35, 95, 55), -1)
            cor = (120, 255, 160)
        else:
            cor = (200, 200, 205)
        cv2.putText(painel, f"Dir {d} -> {nome}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, cor, 2 if ativo else 1)
        y += 34

    if altura > 460:
        cv2.putText(painel, "[H] Guia [F] Espelhar [T] Timbre", (18, altura - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 160, 175), 1)

    return painel


def abrir_webcam() -> cv2.VideoCapture | None:
    for idx in (0, 1, 2):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                print(f"Webcam aberta no indice {idx}.")
                return cap
            cap.release()
    return None


def main() -> None:
    raiz = Path(__file__).resolve().parent.parent
    caminho_modelo = raiz / "modelos" / "hand_cnn.pth"
    caminho_landmarker = raiz / "modelos" / "hand_landmarker.task"
    caminho_config = raiz / "config_acordes.json"

    if not caminho_modelo.exists():
        print(f"Modelo nao encontrado em {caminho_modelo}.")
        print("Execute primeiro: python src/treinar.py")
        return

    if not caminho_landmarker.exists():
        print(f"Modelo do MediaPipe nao encontrado em {caminho_landmarker}.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HandCNN(num_classes=6).to(device)
    model.load_state_dict(torch.load(caminho_modelo, map_location=device))
    model.eval()

    tocador = TocadorAcordes(caminho_config)

    base_options = mp_python.BaseOptions(model_asset_buffer=caminho_landmarker.read_bytes())
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    cap = abrir_webcam()
    if cap is None:
        print("Nao foi possivel abrir a webcam (tente fechar outros apps usando a camera).")
        detector.close()
        tocador.fechar()
        return

    historico_chaves: deque[str] = deque(maxlen=4)
    acorde_atual = "Silencio"
    usar_cnn = False  # Comeca no modo Geometrico (preciso antes da coleta propria); 'm' alterna
    usar_empurrao = True  # 'p' alterna gatilho de empurrao para frente
    sustain_por_inclinacao = True  # 's' alterna entre sustain por inclinacao e sempre ligado
    ultimo_sustain = False
    mostrar_guia = True  # 'h' mostra/oculta painel lateral de acordes
    espelhar_camera = True  # 'f' alterna espelhamento horizontal
    palma_base: float | None = None
    empurrao_pressionado = False
    ultimo_ataque = 0.0
    t_inicio = time.monotonic()
    ultimo_ts = -1

    print("Gerador de Acordes iniciado! Teclas: 't' Timbre | 's' Sustain | 'm' Modo | 'p' Empurrao | 'h' Guia | 'f' Espelhar | 'q' sair.")

    falhas_consecutivas = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                falhas_consecutivas += 1
                if falhas_consecutivas > 30:
                    print("A camera parou de enviar quadros.")
                    break
                time.sleep(0.03)
                continue
            falhas_consecutivas = 0

            if espelhar_camera:
                frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.monotonic() - t_inicio) * 1000)
            if timestamp_ms <= ultimo_ts:
                timestamp_ms = ultimo_ts + 1
            ultimo_ts = timestamp_ms
            resultado = detector.detect_for_video(mp_image, timestamp_ms)

            dedos_esq = 0
            dedos_dir = 0
            mascaras_preview = []
            forcar_ataque = False
            sustain_ativo = not sustain_por_inclinacao
            volume_atual = 0.85

            if resultado.hand_landmarks:
                maos_detectadas = []
                tamanhos_palma = []
                inclinacoes = []
                alturas_y = []
                for hand_lms in resultado.hand_landmarks:
                    desenhar_esqueleto(frame, hand_lms)
                    mascara = landmarks_para_silhueta(hand_lms, 128)
                    dedos = (
                        classificar_mascara(model, mascara, device)
                        if usar_cnn
                        else contar_dedos_geometrico(hand_lms)
                    )
                    centro_x = float(np.mean([lm.x for lm in hand_lms]))
                    centro_y = float(np.mean([lm.y for lm in hand_lms]))
                    maos_detectadas.append((centro_x, dedos, mascara, centro_y))
                    tamanhos_palma.append(tamanho_palma(hand_lms))
                    inclinacoes.append(inclinacao_mao_graus(hand_lms))

                if sustain_por_inclinacao:
                    sustain_ativo = max(inclinacoes) > 22.0

                # Ordena da esquerda para a direita; volume usa a mao principal (Direita ou unica)
                maos_detectadas.sort(key=lambda item: item[0])
                y_principal = maos_detectadas[-1][3]
                volume_atual = float(np.clip(1.15 - y_principal * 0.9, 0.30, 1.0))

                # Gatilho de profundidade: empurrar a mao para frente re-dispara a tecla
                palma_atual = max(tamanhos_palma)
                agora = time.monotonic()
                if palma_base is None:
                    palma_base = palma_atual
                else:
                    if usar_empurrao and not empurrao_pressionado:
                        if palma_atual > palma_base * 1.15 and (agora - ultimo_ataque) > 0.30:
                            forcar_ataque = True
                            empurrao_pressionado = True
                            ultimo_ataque = agora
                    elif palma_atual < palma_base * 1.04 or (agora - ultimo_ataque) > 1.2:
                        empurrao_pressionado = False

                    # Atualiza referencia lentamente para nunca travar em uma distancia fixa
                    if not empurrao_pressionado:
                        palma_base = 0.92 * palma_base + 0.08 * palma_atual
                    else:
                        palma_base = 0.98 * palma_base + 0.02 * palma_atual

                if len(maos_detectadas) >= 2:
                    dedos_esq = maos_detectadas[0][1]
                    dedos_dir = maos_detectadas[-1][1]
                    mascaras_preview.append(("Esq", dedos_esq, maos_detectadas[0][2]))
                    mascaras_preview.append(("Dir", dedos_dir, maos_detectadas[-1][2]))
                elif len(maos_detectadas) == 1:
                    cx, dedos, masc, _ = maos_detectadas[0]
                    # 1 mao: sempre joga em dedos_dir se estiver na direita (ou trata como mao unica)
                    if cx < 0.45:
                        dedos_esq = dedos
                        mascaras_preview.append(("Esq", dedos, masc))
                    else:
                        dedos_dir = dedos
                        mascaras_preview.append(("Dir", dedos, masc))
            else:
                palma_base = None
                empurrao_pressionado = False

            chave = f"{dedos_esq}_{dedos_dir}"
            historico_chaves.append(chave)

            if len(historico_chaves) == historico_chaves.maxlen and len(set(historico_chaves)) == 1:
                ativou_sustain = sustain_ativo and not ultimo_sustain
                if ativou_sustain and chave != "0_0":
                    forcar_ataque = True
                acorde_atual = tocador.tocar_se_mudou(
                    chave,
                    forcar=forcar_ataque,
                    sustain=sustain_ativo,
                    volume=volume_atual,
                )
                ultimo_sustain = sustain_ativo
            else:
                tocador.definir_volume(volume_atual)

            # Duas linhas horizontais de referencia de altura (Volume Alto / Medio / Baixo)
            h_img, w_img = frame.shape[:2]
            y_linha1 = int(h_img * 0.33)
            y_linha2 = int(h_img * 0.66)
            cv2.line(frame, (0, y_linha1), (w_img, y_linha1), (90, 150, 200), 1)
            cv2.line(frame, (0, y_linha2), (w_img, y_linha2), (90, 150, 200), 1)
            cv2.putText(frame, "Vol: Alto", (w_img - 95, y_linha1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 200, 255), 1)
            cv2.putText(frame, "Vol: Medio", (w_img - 105, y_linha2 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 200, 255), 1)
            cv2.putText(frame, "Vol: Baixo", (w_img - 100, h_img - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 200, 255), 1)

            modo_txt = "IA (CNN)" if usar_cnn else "Geometrico"
            if sustain_por_inclinacao:
                sus_txt = "Inclinacao (SEGURANDO)" if sustain_ativo else "Inclinacao (normal)"
            else:
                sus_txt = "Sempre ON"
            cv2.rectangle(frame, (10, 10), (545, 148), (20, 20, 20), -1)
            cv2.putText(frame, f"Esq: {dedos_esq}  |  Dir: {dedos_dir}", (25, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 255, 255), 2)
            cv2.putText(frame, f"Acorde: {acorde_atual}", (25, 76),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.80, (80, 230, 140), 2)
            cv2.putText(frame, f"Timbre [T]: {tocador.nome_timbre} | Nota [S]: {sus_txt} | Vol: {int(volume_atual * 100)}%", (25, 108),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1)
            cv2.putText(frame, f"Modo [M]: {modo_txt} | Ataque [P]: {'ON' if usar_empurrao else 'OFF'} | [Q] Sair", (25, 132),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 175, 195), 1)
            if usar_empurrao and (time.monotonic() - ultimo_ataque) < 0.35:
                cv2.putText(frame, "TECLA PRESSIONADA!", (25, 165),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 220, 255), 2)

            for idx, (lado, dedos, masc) in enumerate(mascaras_preview):
                mini = cv2.cvtColor(cv2.resize(masc, (96, 96)), cv2.COLOR_GRAY2BGR)
                x0 = frame.shape[1] - 106 * (idx + 1)
                frame[10:106, x0:x0 + 96] = mini
                cv2.putText(frame, f"{lado}:{dedos}", (x0 + 5, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            if mostrar_guia:
                painel = desenhar_painel_lateral(frame.shape[0], dedos_esq, dedos_dir, tocador)
                tela = np.hstack([frame, painel])
            else:
                tela = frame

            cv2.imshow("Gerador de Acordes", tela)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            elif tecla == ord("m"):
                usar_cnn = not usar_cnn
                historico_chaves.clear()
            elif tecla == ord("p"):
                usar_empurrao = not usar_empurrao
                empurrao_pressionado = False
            elif tecla == ord("h"):
                mostrar_guia = not mostrar_guia
            elif tecla == ord("f"):
                espelhar_camera = not espelhar_camera
            elif tecla == ord("t"):
                tocador.trocar_timbre()
                historico_chaves.clear()
            elif tecla == ord("s"):
                sustain_por_inclinacao = not sustain_por_inclinacao
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        tocador.fechar()


if __name__ == "__main__":
    main()
