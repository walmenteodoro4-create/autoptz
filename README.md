<div align="center">

<img src="autoptz/assets/AutoPTZLogo.png" alt="WITA CAM — projeto derivado do AutoPTZ" width="140" />

# WITA CAM

**Cameraman virtual para câmeras PTZ — selecione o pregador e deixe o sistema acompanhar sua movimentação automaticamente, com processamento local.**

[Installation](docs/installation.md) · [Configuration](docs/configuration.md) · [Performance](docs/performance.md) · [Building](docs/building.md) · [Architecture](docs/architecture.md) · [Troubleshooting](docs/troubleshooting.md)

</div>

---

WITA CAM é um aplicativo desktop multiplataforma, derivado do projeto open-source AutoPTZ (Qt Widgets / PySide6), que executa
um pipeline de visão computacional em tempo real por câmera — **detectar → rastrear → reidentificar → estimar pose →
enquadrar → controlar PTZ** — e envia comandos suaves de pan/tilt/zoom para manter a câmera
enquadrada na pessoa selecionada. O objetivo é oferecer operação ao vivo com múltiplas câmeras, identidade persistente
mesmo durante oclusões e funcionamento degradado quando um modelo ou
dispositivo estiver indisponível (mantendo a pré-visualização sempre que possível).

## Recursos principais

- **Múltiplas câmeras** — cada câmera executa seu próprio processo de trabalho; as identidades são mantidas por
  câmera, sem misturar os alvos entre câmeras.
- **Rastreamento por identidade** — selecione uma pessoa para torná-la o alvo; reconhecimento facial opcional
  e reidentificação visual ajudam a recuperar a pessoa correta após oclusões.
- **Controle PTZ suave** — previsão de movimento, suavização e controle de velocidade
  para evitar movimentos bruscos, zoom fixo por padrão e
  manutenção do enquadramento quando o alvo desaparece temporariamente.
- **Processamento local** — ONNX Runtime seleciona o melhor acelerador disponível
  (Apple CoreML, NVIDIA TensorRT/CUDA, Windows DirectML, Intel OpenVINO ou CPU)
  com ajustes específicos por plataforma. Consulte a documentação de desempenho.

- **Protocolos PTZ** — VISCA por USB, VISCA por IP, ONVIF e NDI.




## Iniciar a partir do código-fonte

Requer **Python 3.12 ou superior**.

```bash
git clone https://github.com/AutoPTZ/autoptz
cd autoptz

# Create a venv at the PROJECT ROOT (not inside autoptz/)
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Full stack (detection + tracking + UI), editable source checkout:
python tools/install.py --editable

python -m autoptz                # launch the app
python -m autoptz --selftest     # verify the foundations and exit
```

Use **Engine → Models...** to cache the detector tiers and pose model in
the platform app-data dir. Without required models, AutoPTZ disables the affected
feature controls and still keeps live preview available where possible. Missing
detector tiers are not fetched on switch unless automatic model downloads are
enabled in that window.

### Picking your accelerator

`tools/install.py` detects the OS/GPU and prints every pip command before it
runs it. Use `--dry-run` to review the plan. Static requirements files cannot
inspect CUDA/TensorRT, so you can still force the ONNX Runtime wheel explicitly:

```bash
python tools/install.py --dry-run
python tools/install.py --accelerator nvidia --editable
python tools/install.py --accelerator openvino --editable
python tools/install.py --accelerator cpu --editable
```

Only one `onnxruntime*` wheel can be installed at a time — see
[Performance](docs/performance.md).

## Instaladores

Pre-built installers are published on the
[Releases page](https://github.com/AutoPTZ/autoptz/releases): a macOS `.dmg`, a
Windows installer (`.exe`), and a Linux `AppImage`. To build them yourself see
[docs/building.md](docs/building.md).

After install, **Help → Updates → Check Now…** downloads the matching OS asset,
starts it, and closes AutoPTZ so the update can finish. If a release is missing
your OS asset, AutoPTZ opens the release page instead.

## Documentação

| Doc | What's in it |
| --- | --- |
| [Installation](docs/installation.md)   | From source + pre-built installers, per platform. |
| [Configuration](docs/configuration.md) | Every tuning knob: detector tier, detect interval, framing, smoothing, PTZ gains. |
| [Performance](docs/performance.md)     | Cross-platform device/precision matrix + the `ep_compare` benchmark. |
| [Building](docs/building.md)           | PyInstaller bundles → DMG / Windows installer / AppImage. |
| [Architecture](docs/architecture.md)   | Module map and the per-frame data flow. |
| [Troubleshooting](docs/troubleshooting.md) | Common issues (no boxes, wrong camera, slow tracking). |
| [Contributing](CONTRIBUTING.md)        | Dev setup, lint/type/test gates, branch policy. |

## Licença e modelos

O projeto-base AutoPTZ é licenciado sob GNU Affero General Public License v3.0. Como obra derivada, o WITA CAM deve preservar os termos da licença. Consulte
[LICENSE.md](LICENSE.md) e [NOTICE.md](NOTICE.md) para avisos de modelos e
dependências opcionais de terceiros.
