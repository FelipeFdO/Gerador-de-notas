"""Treina a HandCNN, salva o melhor modelo e gera grafico de acuracia/loss."""

import json
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import MaoDataset, dividir_treino_validacao
from modelo import HandCNN


def avaliar(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    acertos = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            acertos += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)
    return total_loss / total, acertos / total


def salvar_grafico(historico: dict, caminho_png: Path) -> None:
    epocas = historico["epocas"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

    ax1.plot(epocas, [a * 100 for a in historico["train_acc"]], marker="o", label="Treino")
    ax1.plot(epocas, [a * 100 for a in historico["val_acc"]], marker="s", label="Validacao")
    ax1.set_title("Acuracia por Epoca")
    ax1.set_xlabel("Epoca")
    ax1.set_ylabel("Acuracia (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(epocas, historico["train_loss"], marker="o", label="Treino")
    ax2.plot(epocas, historico["val_loss"], marker="s", label="Validacao")
    ax2.set_title("Perda (Loss) por Epoca")
    ax2.set_xlabel("Epoca")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.suptitle("Treinamento HandCNN - Gerador de Acordes", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(caminho_png)
    plt.close(fig)


def main() -> None:
    raiz = Path(__file__).resolve().parent.parent
    pasta_coletados = raiz / "kit_coleta_amigos" / "Dados_Coletados"
    pasta_mao = raiz / "Dados" / "Mao"

    if pasta_coletados.exists() and any(pasta_coletados.glob("*.png")):
        pasta_dados = pasta_coletados
    else:
        pasta_dados = pasta_mao

    pasta_modelos = raiz / "modelos"
    pasta_modelos.mkdir(parents=True, exist_ok=True)
    caminho_modelo = pasta_modelos / "hand_cnn.pth"
    caminho_grafico = pasta_modelos / "curva_treinamento.png"
    caminho_historico = pasta_modelos / "historico_treinamento.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}", flush=True)
    print(f"Base de dados selecionada: {pasta_dados}", flush=True)

    amostras_treino, amostras_val = dividir_treino_validacao(pasta_dados, proporcao_val=0.2)
    print(f"Carregando imagens em RAM... Treino: {len(amostras_treino)} | Validacao: {len(amostras_val)}", flush=True)

    t_load = time.time()
    ds_treino = MaoDataset(amostras_treino, espelhar_aleatorio=True)
    ds_val = MaoDataset(amostras_val, espelhar_aleatorio=False)
    print(f"Imagens carregadas em {time.time() - t_load:.1f}s!", flush=True)

    loader_treino = DataLoader(ds_treino, batch_size=128, shuffle=True, num_workers=0)
    loader_val = DataLoader(ds_val, batch_size=128, shuffle=False, num_workers=0)

    model = HandCNN(num_classes=6).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epocas = 10
    melhor_acc = 0.0
    total_batches = len(loader_treino)

    historico = {
        "epocas": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoca in range(1, epocas + 1):
        t0 = time.time()
        model.train()
        loss_treino_soma = 0.0
        acertos_treino = 0
        total_treino = 0

        for step, (x, y) in enumerate(loader_treino, start=1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            loss_treino_soma += loss.item() * x.size(0)
            acertos_treino += (logits.argmax(dim=1) == y).sum().item()
            total_treino += x.size(0)

            if step % 25 == 0 or step == total_batches:
                print(f"  Epoca {epoca}/{epocas} - batch {step}/{total_batches} ({time.time() - t0:.1f}s)", flush=True)

        train_loss = loss_treino_soma / total_treino
        train_acc = acertos_treino / total_treino
        val_loss, val_acc = avaliar(model, loader_val, criterion, device)
        dur = time.time() - t0

        historico["epocas"].append(epoca)
        historico["train_loss"].append(round(train_loss, 5))
        historico["train_acc"].append(round(train_acc, 5))
        historico["val_loss"].append(round(val_loss, 5))
        historico["val_acc"].append(round(val_acc, 5))

        print(
            f"Epoca {epoca:02d}/{epocas} ({dur:.1f}s) | "
            f"Treino Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}",
            flush=True,
        )

        if val_acc > melhor_acc:
            melhor_acc = val_acc
            torch.save(model.state_dict(), caminho_modelo)
            print(f"  -> Novo melhor modelo salvo em {caminho_modelo} (Acc: {melhor_acc:.4f})", flush=True)

    salvar_grafico(historico, caminho_grafico)
    with open(caminho_historico, "w", encoding="utf-8") as f:
        json.dump(historico, f, indent=2)

    print(f"Grafico salvo em: {caminho_grafico}", flush=True)
    print(f"Treinamento finalizado! Melhor acuracia na validacao: {melhor_acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
