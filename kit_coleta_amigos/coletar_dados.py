"""Coletor de silhuetas 128x128 (0 a 5 dedos) para treino da IA.

Nao precisa de PyTorch nem Pygame — apenas opencv-python, mediapipe e numpy.
Salva as imagens em 'Dados_Coletados/<nome>_<indice>_<dedos>.png'.
"""

from pathlib import Path
import re
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np


CONEXOES_DEDOS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]
PALMA_IDX = [0, 1, 2, 5, 9, 13, 17]
META_POR_CLASSE = 200


def landmarks_para_silhueta(landmarks, tamanho: int = 128) -> np.ndarray:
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


def desenhar_esqueleto(frame: np.ndarray, landmarks) -> None:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for i, j in CONEXOES_DEDOS:
        cv2.line(frame, pts[i], pts[j], (0, 220, 120), 2)
    for p in pts:
        cv2.circle(frame, p, 4, (255, 255, 255), -1)


def abrir_webcam() -> cv2.VideoCapture | None:
    for idx in (0, 1, 2):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
            cap.release()
    return None


def main() -> None:
    pasta_atual = Path(__file__).resolve().parent
    caminho_landmarker = pasta_atual / "hand_landmarker.task"
    if not caminho_landmarker.exists():
        caminho_landmarker = pasta_atual.parent / "modelos" / "hand_landmarker.task"

    if not caminho_landmarker.exists():
        print("ERRO: arquivo 'hand_landmarker.task' nao encontrado.")
        return

    nome_raw = input("Digite seu nome (sem espacos/acentos, ex: felipe): ").strip().lower()
    nome = re.sub(r"[^a-z0-9]", "", nome_raw) or "usuario"

    pasta_saida = pasta_atual / "Dados_Coletados"
    pasta_saida.mkdir(parents=True, exist_ok=True)

    # Conta quantas fotos ja existem por classe
    contagem = {d: 0 for d in range(6)}
    for f in pasta_saida.glob(f"{nome}_*_*.png"):
        partes = f.stem.split("_")
        if len(partes) == 3 and partes[2].isdigit():
            d = int(partes[2])
            if d in contagem:
                contagem[d] += 1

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
        print("Nao foi possivel abrir a webcam.")
        detector.close()
        return

    classe_atual = 0
    gravando = False
    ultimo_salvo = 0.0
    intervalo_seg = 0.07  # ~14 fotos por segundo por mao
    t_inicio = time.monotonic()
    ultimo_ts = -1
    idx_global = int(time.time() * 100)

    print("\nControles na janela da camera:")
    print("  [0 a 5]  -> Escolhe quantos dedos voce esta fazendo")
    print("  [ESPACO] -> Liga/desliga a gravacao")
    print("  [Q]      -> Sair\n")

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

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.monotonic() - t_inicio) * 1000)
            if timestamp_ms <= ultimo_ts:
                timestamp_ms = ultimo_ts + 1
            ultimo_ts = timestamp_ms
            resultado = detector.detect_for_video(mp_image, timestamp_ms)

            agora = time.monotonic()
            mascara_preview = None

            if resultado.hand_landmarks:
                for hand_lms in resultado.hand_landmarks:
                    desenhar_esqueleto(frame, hand_lms)
                    mascara = landmarks_para_silhueta(hand_lms, 128)
                    mascara_preview = mascara

                    if gravando and (agora - ultimo_salvo) >= intervalo_seg:
                        idx_global += 1
                        arquivo = pasta_saida / f"{nome}_{idx_global}_{classe_atual}.png"
                        ok_enc, buf = cv2.imencode(".png", mascara)
                        if ok_enc:
                            buf.tofile(str(arquivo))
                            contagem[classe_atual] += 1

                if gravando and (agora - ultimo_salvo) >= intervalo_seg:
                    ultimo_salvo = agora

            # Painel informativo
            cor_status = (0, 0, 230) if gravando else (40, 40, 40)
            cv2.rectangle(frame, (10, 10), (500, 135), cor_status, -1)
            status_txt = "GRAVANDO!" if gravando else "PAUSADO (aperte ESPACO)"
            cv2.putText(frame, f"Gesto atual: {classe_atual} dedos | {status_txt}", (20, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

            resumo_1 = f"0:{contagem[0]}  1:{contagem[1]}  2:{contagem[2]}"
            resumo_2 = f"3:{contagem[3]}  4:{contagem[4]}  5:{contagem[5]}  (Meta: {META_POR_CLASSE})"
            cv2.putText(frame, resumo_1, (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 255, 200), 2)
            cv2.putText(frame, resumo_2, (20, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 255, 200), 2)
            cv2.putText(frame, "Teclas: [0-5] gesto | [ESPACO] gravar | [Q] sair", (20, 128),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)

            if mascara_preview is not None:
                mini = cv2.cvtColor(cv2.resize(mascara_preview, (96, 96)), cv2.COLOR_GRAY2BGR)
                x0 = frame.shape[1] - 106
                frame[10:106, x0:x0 + 96] = mini

            cv2.imshow("Coletor de Gestos", frame)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            elif tecla == ord(" "):
                gravando = not gravando
            elif tecla in (ord("0"), ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                classe_atual = int(chr(tecla))
                gravando = False
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print(f"\nColeta finalizada! Arquivos salvos em: {pasta_saida}")


if __name__ == "__main__":
    main()
